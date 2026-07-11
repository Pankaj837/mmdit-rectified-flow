"""
Training loop for the MMDiT + Rectified Flow model.

Kaggle-specific engineering baked in (per the shared checklist):
  - checkpoint every `ckpt_every` steps to a single rolling file, storing
    model + optimizer + EMA + step count, so a killed session resumes
    exactly where it left off (`--resume path/to/ckpt.pt`)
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
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import LatentCaptionDataset
from model import MMDiT, count_params
from rf import rf_loss, euler_sample


def update_ema(ema_model, model, decay=0.9999):
    with torch.no_grad():
        ema_params = dict(ema_model.named_parameters())
        for name, p in model.named_parameters():
            ema_params[name].mul_(decay).add_(p.data, alpha=1 - decay)


def save_ckpt(path, model, ema_model, optimizer, step, args):
    torch.save({
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "args": vars(args),
    }, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic write, avoids corrupt ckpt on kill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="/kaggle/working/cache")
    ap.add_argument("--out_dir", default="/kaggle/working/run1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=180_000)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--caption_dropout", type=float, default=0.1)
    ap.add_argument("--ckpt_every", type=int, default=1500)
    ap.add_argument("--sample_every", type=int, default=2000)
    ap.add_argument("--hidden_size", type=int, default=384)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--num_heads", type=int, default=6)
    ap.add_argument("--wandb_project", default="mmdit-rf-pokemon")
    ap.add_argument("--no_wandb", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = LatentCaptionDataset(
        os.path.join(args.cache_dir, "train.pt"), caption_dropout=args.caption_dropout
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=4, drop_last=True, pin_memory=True, persistent_workers=True,
    )

    model = MMDiT(hidden_size=args.hidden_size, depth=args.depth, num_heads=args.num_heads).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"MMDiT params: {count_params(model) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        return 1.0  # constant after warmup; simplest robust choice for short RF runs

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"Resumed from {args.resume} at step {start_step}")

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, config=vars(args), resume="allow")

    def cycle(loader):
        while True:
            for batch in loader:
                yield batch

    data_iter = cycle(train_loader)
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")

    model.train()
    t0 = time.time()
    running_loss = 0.0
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

            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16):
                loss = rf_loss(model, latents, text_seq, text_pooled, attn_mask, drop_mask)
                loss = loss / args.grad_accum

            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_model, model, decay=args.ema_decay)

        running_loss += step_loss
        if step % 50 == 0:
            avg_loss = running_loss / (50 if step > start_step else 1)
            running_loss = 0.0
            elapsed = time.time() - t0
            print(f"step {step} | loss {avg_loss:.4f} | {elapsed:.1f}s elapsed | lr {scheduler.get_last_lr()[0]:.2e}")
            if use_wandb:
                wandb.log({"loss": avg_loss, "lr": scheduler.get_last_lr()[0], "step": step})

        if step > start_step and step % args.ckpt_every == 0:
            save_ckpt(ckpt_path, model, ema_model, optimizer, step, args)
            print(f"  saved checkpoint at step {step}")

        if step > start_step and step % args.sample_every == 0:
            model.eval()
            grid = quick_sample_grid(ema_model, train_ds, device, n=4)
            model.train()
            if use_wandb:
                import wandb as _wandb
                wandb.log({"samples": _wandb.Image(grid), "step": step})

    save_ckpt(ckpt_path, model, ema_model, optimizer, args.steps, args)
    print("Training complete, final checkpoint saved.")


@torch.no_grad()
def quick_sample_grid(ema_model, dataset, device, n=4, num_steps=30, cfg_scale=5.0):
    """Small in-training preview grid (cheap: n=4, 30 steps) using real
    captions from the dataset so you can eyeball caption-image alignment
    while training runs. Returns an image tensor for W&B logging."""
    import torchvision.utils as vutils

    idx = torch.randint(0, len(dataset), (n,))
    text_seq = torch.stack([dataset[i]["text_seq"] for i in idx]).to(device)
    text_pooled = torch.stack([dataset[i]["text_pooled"] for i in idx]).to(device)
    attn_mask = torch.stack([dataset[i]["attn_mask"] for i in idx]).to(device)

    null_seq = ema_model.null_text_seq.expand(n, -1, -1)
    null_pooled = ema_model.null_text_pooled.expand(n, -1)
    null_mask = torch.ones_like(attn_mask)

    z = euler_sample(
        ema_model, (n, 4, 32, 32), text_seq, text_pooled, attn_mask,
        null_seq, null_pooled, null_mask,
        num_steps=num_steps, cfg_scale=cfg_scale, device=device,
    )
    # NOTE: this returns raw latents; decode_latents() in sample_eval.py
    # runs the VAE decoder for actual viewable images. Kept separate here
    # so train.py never needs to load the VAE.
    grid = vutils.make_grid(z[:, :3], nrow=n, normalize=True)  # rough preview only
    return grid


if __name__ == "__main__":
    main()
