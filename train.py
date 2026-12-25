"""
Training loop for the MMDiT + Rectified Flow model.

Kaggle-specific engineering baked in (per the shared checklist):
  - checkpoint every `ckpt_every` steps to a single rolling file, storing
    model + optimizer + LR scheduler + EMA + step count, so a killed session
    resumes where it left off (`--resume path/to/ckpt.pt`), reseeded so it
    does not replay the first session's batches
  - EMA weights maintained alongside raw weights; sampling always uses EMA
  - bf16 autocast + optional gradient accumulation for larger effective batch
  - W&B logging of loss curve + periodic sample grids

Usage:
    python train.py --cache_dir /kaggle/working/cache \
        --out_dir /kaggle/working/run1 --batch_size 128 --steps 180000
"""

import argparse
import copy
import os
import time

import torch
from torch.utils.data import DataLoader

from dataset import LatentCaptionDataset
from model import MMDiT, count_params
from rf import euler_sample, rf_loss

LOG_EVERY = 50


def update_ema(ema_model, model, decay=0.9999):
    """In-place EMA update: ema = decay * ema + (1 - decay) * model."""
    with torch.no_grad():
        ema_params = dict(ema_model.named_parameters())
        for name, p in model.named_parameters():
            ema_params[name].mul_(decay).add_(p.data, alpha=1 - decay)


def ema_decay_at(step, max_decay, warmup):
    """Constant decay, or with warmup min(max_decay, (1 + step) / (10 + step)).

    Without warmup a decay of 0.9999 keeps 0.9999 ** 20000 ~ 13.5% of the random initial weights in the
    EMA model after 20k steps, and sampling and evaluation always use the EMA model.
    """
    return min(max_decay, (1 + step) / (10 + step)) if warmup else max_decay


def warmup_lambda(warmup_steps):
    """Linear LR warmup over `warmup_steps`, then constant."""

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return 1.0  # constant after warmup; simplest robust choice for short RF runs

    return lr_lambda


def save_ckpt(path, model, ema_model, optimizer, scheduler, step, args):
    """Atomically write a resumable checkpoint.

    `step` is the number of optimizer steps already completed, i.e. the step
    index training should continue from.
    """
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "args": vars(args),
        },
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)  # atomic write, avoids corrupt ckpt on kill


def build_parser():
    ap = argparse.ArgumentParser(description="Train an MMDiT with rectified flow on cached latents.")
    ap.add_argument("--cache_dir", default="/kaggle/working/cache")
    ap.add_argument("--out_dir", default="/kaggle/working/run1")
    ap.add_argument(
        "--resume", default=None, help="checkpoint to resume from; ignored (fresh start) if the file does not exist yet"
    )
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=180_000, help="total optimizer steps (including resumed ones)")
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument(
        "--ema_warmup",
        action="store_true",
        help="ramp the EMA decay up from 0 (recommended for short runs; the reported run did not use it)",
    )
    ap.add_argument("--caption_dropout", type=float, default=0.1)
    ap.add_argument("--ckpt_every", type=int, default=1500)
    ap.add_argument("--sample_every", type=int, default=2000)
    ap.add_argument("--hidden_size", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--num_heads", type=int, default=6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb_project", default="mmdit-rf-pokemon")
    ap.add_argument("--no_wandb", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)  # seeds CPU + all GPUs (init, noise, t, shuffling, caption dropout)

    train_ds = LatentCaptionDataset(os.path.join(args.cache_dir, "train.pt"), caption_dropout=args.caption_dropout)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=device == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model = MMDiT(hidden_size=args.hidden_size, depth=args.depth, num_heads=args.num_heads).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"MMDiT params: {count_params(model) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda(args.warmup_steps))

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            # Checkpoints written before the scheduler was saved: fast-forward it
            # so warmup is not repeated after every resume.
            scheduler.last_epoch = start_step
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = base_lr * scheduler.lr_lambdas[0](start_step)
        # Reseed per resume: the seed alone would replay the first session's shuffling, noise, t and caption dropout.
        torch.manual_seed(args.seed + start_step)
        print(f"Resumed from {args.resume} at step {start_step}")
    elif args.resume:
        print(f"No checkpoint at {args.resume} yet, starting from scratch")

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb

        wandb.init(project=args.wandb_project, config=vars(args), resume="allow")

    def cycle(loader):
        while True:
            yield from loader

    data_iter = cycle(train_loader)
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    autocast_device = "cuda" if device == "cuda" else "cpu"

    model.train()
    t0 = time.time()
    running_loss, steps_since_log = 0.0, 0
    for step in range(start_step, args.steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            batch = next(data_iter)
            latents = batch["latent"].to(device, non_blocking=True)
            text_seq = batch["text_seq"].to(device, non_blocking=True)
            text_pooled = batch["text_pooled"].to(device, non_blocking=True)
            attn_mask = batch["attn_mask"].to(device, non_blocking=True)
            drop_mask = batch["drop_text"].to(device, non_blocking=True)

            with torch.autocast(device_type=autocast_device, dtype=torch.bfloat16):
                loss = rf_loss(model, latents, text_seq, text_pooled, attn_mask, drop_mask)
                loss = loss / args.grad_accum

            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_model, model, decay=ema_decay_at(step, args.ema_decay, args.ema_warmup))

        running_loss += step_loss
        steps_since_log += 1
        if step % LOG_EVERY == 0:
            avg_loss = running_loss / steps_since_log
            running_loss, steps_since_log = 0.0, 0
            elapsed = time.time() - t0
            lr = scheduler.get_last_lr()[0]
            print(f"step {step} | loss {avg_loss:.4f} | {elapsed:.1f}s elapsed | lr {lr:.2e}")
            if use_wandb:
                wandb.log({"loss": avg_loss, "lr": lr, "step": step})

        if step > start_step and step % args.ckpt_every == 0:
            save_ckpt(ckpt_path, model, ema_model, optimizer, scheduler, step + 1, args)
            print(f"  saved checkpoint at step {step}")

        if use_wandb and step > start_step and step % args.sample_every == 0:
            grid = quick_sample_grid(ema_model, train_ds, device, n=4)
            wandb.log({"samples": wandb.Image(grid), "step": step})

    save_ckpt(ckpt_path, model, ema_model, optimizer, scheduler, max(args.steps, start_step), args)
    print("Training complete, final checkpoint saved.")


@torch.no_grad()
def quick_sample_grid(ema_model, dataset, device, n=4, num_steps=30, cfg_scale=5.0):
    """Small in-training preview grid (cheap: n=4, 30 steps) using real
    captions from the dataset so you can eyeball caption-image alignment
    while training runs. Returns an image tensor for W&B logging."""
    import torchvision.utils as vutils

    idx = torch.randperm(len(dataset))[:n].tolist()
    text_seq = dataset.text_seq[idx].to(device)
    text_pooled = dataset.text_pooled[idx].to(device)
    attn_mask = dataset.attn_mask[idx].to(device)

    n = len(idx)
    null_seq = ema_model.null_text_seq.expand(n, -1, -1)
    null_pooled = ema_model.null_text_pooled.expand(n, -1)
    null_mask = torch.ones_like(attn_mask)

    z = euler_sample(
        ema_model,
        (n, 4, 32, 32),
        text_seq,
        text_pooled,
        attn_mask,
        null_seq,
        null_pooled,
        null_mask,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        device=device,
    )
    # NOTE: this returns raw latents; decode_latents() in sample_eval.py
    # runs the VAE decoder for actual viewable images. Kept separate here
    # so train.py never needs to load the VAE.
    grid = vutils.make_grid(z[:, :3], nrow=n, normalize=True)  # rough preview only
    return grid


if __name__ == "__main__":
    main()
