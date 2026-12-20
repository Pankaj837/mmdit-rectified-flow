"""
Post-training eval: CFG-scale sweep with sample grids, plus a CLIP-score
against held-out captions. This is what turns "trust me it works" into a
number + pictures for the README.

Usage:
    python sample_eval.py --ckpt /kaggle/working/run1/ckpt.pt \
        --cache_dir /kaggle/working/cache --out_dir /kaggle/working/eval
"""

import argparse
import os

import torch
import torchvision.utils as vutils
from diffusers import AutoencoderKL
from transformers import CLIPModel, CLIPProcessor

from dataset import LatentCaptionDataset
from model import MMDiT
from rf import euler_sample

SD_VAE_ID = "stabilityai/sd-vae-ft-mse"
CLIP_SCORE_ID = "openai/clip-vit-base-patch32"  # standard CLIP-score model


@torch.no_grad()
def decode_latents(vae, latents):
    """SD-VAE latents (scaled by `scaling_factor`) -> images in [0, 1]."""
    latents = latents / vae.config.scaling_factor
    imgs = vae.decode(latents).sample  # [-1,1]
    imgs = (imgs.clamp(-1, 1) + 1) / 2  # [0,1]
    return imgs


def load_model(ckpt_path, device):
    """Build an MMDiT from the config stored in a train.py checkpoint and load its EMA weights."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["args"]
    model = MMDiT(hidden_size=cfg["hidden_size"], depth=cfg["depth"], num_heads=cfg["num_heads"]).to(device)
    model.load_state_dict(ckpt["ema"])  # always sample from EMA weights
    model.eval()
    return model


@torch.no_grad()
def cfg_sweep(model, vae, val_ds, device, out_dir, n_samples=8, num_steps=30, cfg_scales=(1, 3, 5, 7), seed=0):
    """Save one `cfg_<w>.png` grid per guidance scale. The same captions and the
    same starting noise are used for every scale, so the grids differ only by w."""
    gen = torch.Generator().manual_seed(seed)
    n_samples = min(n_samples, len(val_ds))
    idx = torch.randperm(len(val_ds), generator=gen)[:n_samples].tolist()  # distinct captions
    text_seq = val_ds.text_seq[idx].to(device)
    text_pooled = val_ds.text_pooled[idx].to(device)
    attn_mask = val_ds.attn_mask[idx].to(device)
    captions = [val_ds.captions[i] for i in idx]

    null_seq = model.null_text_seq.expand(n_samples, -1, -1)
    null_pooled = model.null_text_pooled.expand(n_samples, -1)
    null_mask = torch.ones_like(attn_mask)

    os.makedirs(out_dir, exist_ok=True)
    for w in cfg_scales:
        noise_gen = torch.Generator(device=device).manual_seed(seed)
        z = euler_sample(
            model,
            (n_samples, 4, 32, 32),
            text_seq,
            text_pooled,
            attn_mask,
            null_seq,
            null_pooled,
            null_mask,
            num_steps=num_steps,
            cfg_scale=float(w),
            device=device,
            generator=noise_gen,
        )
        imgs = decode_latents(vae, z)
        grid = vutils.make_grid(imgs, nrow=n_samples)
        vutils.save_image(grid, os.path.join(out_dir, f"cfg_{w}.png"))
        print(f"cfg={w}: saved grid, captions used: {captions}")


def summarize_scores(scores):
    """mean / median / min / max of a 1-D tensor of per-caption CLIP scores."""
    scores = scores.float()
    return {
        "mean": scores.mean().item(),
        "median": scores.median().item(),
        "min": scores.min().item(),
        "max": scores.max().item(),
    }


@torch.no_grad()
def clip_score(model, vae, val_ds, device, num_steps=30, cfg_scale=5.0, n_eval=200, batch_size=16, seed=0, seen=None):
    """CLIP cosine similarity between generated images and their held-out
    captions — standard proxy for text-image alignment when the held-out
    set (41 captions here) is far too small for a stable FID.
    Returns mean/median/min/max over the evaluated captions. `seen` (one bool per caption of val_ds) marks captions
    that also appear in training; the score is then also reported without them, because the model may have
    memorised those images."""
    clip = CLIPModel.from_pretrained(CLIP_SCORE_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_SCORE_ID)

    gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator(device=device).manual_seed(seed)
    n_eval = min(n_eval, len(val_ds))
    idx = torch.randperm(len(val_ds), generator=gen)[:n_eval].tolist()

    scores = []
    for start in range(0, n_eval, batch_size):
        batch_idx = idx[start : start + batch_size]
        b = len(batch_idx)
        text_seq = val_ds.text_seq[batch_idx].to(device)
        text_pooled = val_ds.text_pooled[batch_idx].to(device)
        attn_mask = val_ds.attn_mask[batch_idx].to(device)
        captions = [val_ds.captions[i] for i in batch_idx]

        null_seq = model.null_text_seq.expand(b, -1, -1)
        null_pooled = model.null_text_pooled.expand(b, -1)
        null_mask = torch.ones_like(attn_mask)

        z = euler_sample(
            model,
            (b, 4, 32, 32),
            text_seq,
            text_pooled,
            attn_mask,
            null_seq,
            null_pooled,
            null_mask,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            device=device,
            generator=noise_gen,
        )
        imgs = decode_latents(vae, z)  # (b,3,256,256) in [0,1]
        imgs_uint8 = (imgs * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()

        inputs = processor(
            text=captions,
            images=list(imgs_uint8),
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        out = clip(**inputs)
        img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        batch_scores = (img_emb * txt_emb).sum(-1)  # cosine sim, diagonal pairs
        scores.append(batch_scores.cpu())

    scores = torch.cat(scores)
    stats = summarize_scores(scores)
    print(
        f"CLIP-score over {n_eval} held-out captions (cosine sim, higher=better): "
        f"mean {stats['mean']:.4f} | median {stats['median']:.4f} | "
        f"min {stats['min']:.4f} | max {stats['max']:.4f}"
    )
    if seen is not None:
        new = ~torch.tensor([seen[i] for i in idx])
        for name, keep in (("new captions only", new), ("captions also in training", ~new)):
            if keep.any():
                part = summarize_scores(scores[keep])
                print(f"  {name} ({int(keep.sum())}): mean {part['mean']:.4f} | median {part['median']:.4f}")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="CFG-scale sweep grids + CLIP-score for a trained checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="/kaggle/working/cache")
    ap.add_argument("--out_dir", default="/kaggle/working/eval")
    ap.add_argument("--num_steps", type=int, default=30)
    ap.add_argument("--cfg_scales", type=float, nargs="+", default=[1, 3, 5, 7])
    ap.add_argument("--clip_cfg_scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_ds = LatentCaptionDataset(os.path.join(args.cache_dir, "val.pt"), caption_dropout=0.0)

    model = load_model(args.ckpt, device)
    vae = AutoencoderKL.from_pretrained(SD_VAE_ID).to(device).eval()

    cfg_scales = [int(w) if float(w).is_integer() else w for w in args.cfg_scales]  # cfg_5.png, not cfg_5.0.png
    print(f"Running CFG-scale sweep (w = {', '.join(map(str, cfg_scales))})...")
    cfg_sweep(model, vae, val_ds, device, args.out_dir, num_steps=args.num_steps, cfg_scales=cfg_scales, seed=args.seed)

    print(f"Computing CLIP-score at cfg={args.clip_cfg_scale:g}...")
    seen = None
    train_path = os.path.join(args.cache_dir, "train.pt")
    if os.path.exists(train_path):
        from check_memorization import seen_captions

        seen = seen_captions(val_ds.captions, torch.load(train_path, map_location="cpu", weights_only=True)["captions"])
    clip_score(
        model, vae, val_ds, device, num_steps=args.num_steps, cfg_scale=args.clip_cfg_scale, seed=args.seed, seen=seen
    )


if __name__ == "__main__":
    main()
