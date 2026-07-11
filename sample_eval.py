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

from model import MMDiT
from rf import euler_sample

SD_VAE_ID = "stabilityai/sd-vae-ft-mse"
CLIP_SCORE_ID = "openai/clip-vit-base-patch32"  # standard CLIP-score model


@torch.no_grad()
def decode_latents(vae, latents):
    latents = latents / vae.config.scaling_factor
    imgs = vae.decode(latents).sample  # [-1,1]
    imgs = (imgs.clamp(-1, 1) + 1) / 2  # [0,1]
    return imgs


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["args"]
    model = MMDiT(hidden_size=cfg["hidden_size"], depth=cfg["depth"], num_heads=cfg["num_heads"]).to(device)
    model.load_state_dict(ckpt["ema"])  # always sample from EMA weights
    model.eval()
    return model


@torch.no_grad()
def cfg_sweep(model, vae, val_ds, device, out_dir, n_samples=8, num_steps=30, cfg_scales=(1, 3, 5, 7)):
    idx = torch.randint(0, len(val_ds), (n_samples,))
    text_seq = torch.stack([val_ds[i]["text_seq"] for i in idx]).to(device)
    text_pooled = torch.stack([val_ds[i]["text_pooled"] for i in idx]).to(device)
    attn_mask = torch.stack([val_ds[i]["attn_mask"] for i in idx]).to(device)
    captions = [val_ds.captions[i] for i in idx]

    null_seq = model.null_text_seq.expand(n_samples, -1, -1)
    null_pooled = model.null_text_pooled.expand(n_samples, -1)
    null_mask = torch.ones_like(attn_mask)

    os.makedirs(out_dir, exist_ok=True)
    for w in cfg_scales:
        z = euler_sample(
            model, (n_samples, 4, 32, 32), text_seq, text_pooled, attn_mask,
            null_seq, null_pooled, null_mask,
            num_steps=num_steps, cfg_scale=float(w), device=device,
        )
        imgs = decode_latents(vae, z)
        grid = vutils.make_grid(imgs, nrow=n_samples)
        vutils.save_image(grid, os.path.join(out_dir, f"cfg_{w}.png"))
        print(f"cfg={w}: saved grid, captions used: {captions}")


@torch.no_grad()
def clip_score(model, vae, val_ds, device, num_steps=30, cfg_scale=5.0, n_eval=200, batch_size=16):
    """Average CLIP cosine similarity between generated images and their
    held-out captions — standard proxy for text-image alignment when FID's
    reference-set size (5-13k images) is too small for a stable FID."""
    clip = CLIPModel.from_pretrained(CLIP_SCORE_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_SCORE_ID)

    n_eval = min(n_eval, len(val_ds))
    idx = torch.randperm(len(val_ds))[:n_eval]

    scores = []
    for start in range(0, n_eval, batch_size):
        batch_idx = idx[start:start + batch_size]
        b = len(batch_idx)
        text_seq = torch.stack([val_ds[i]["text_seq"] for i in batch_idx]).to(device)
        text_pooled = torch.stack([val_ds[i]["text_pooled"] for i in batch_idx]).to(device)
        attn_mask = torch.stack([val_ds[i]["attn_mask"] for i in batch_idx]).to(device)
        captions = [val_ds.captions[i] for i in batch_idx]

        null_seq = model.null_text_seq.expand(b, -1, -1)
        null_pooled = model.null_text_pooled.expand(b, -1)
        null_mask = torch.ones_like(attn_mask)

        z = euler_sample(
            model, (b, 4, 32, 32), text_seq, text_pooled, attn_mask,
            null_seq, null_pooled, null_mask,
            num_steps=num_steps, cfg_scale=cfg_scale, device=device,
        )
        imgs = decode_latents(vae, z)  # (b,3,256,256) in [0,1]
        imgs_uint8 = (imgs * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()

        inputs = processor(text=captions, images=list(imgs_uint8), return_tensors="pt", padding=True).to(device)
        out = clip(**inputs)
        img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        batch_scores = (img_emb * txt_emb).sum(-1)  # cosine sim, diagonal pairs
        scores.append(batch_scores.cpu())

    scores = torch.cat(scores)
    mean_score = scores.mean().item()
    print(f"CLIP-score over {n_eval} held-out captions: {mean_score:.4f} (cosine sim, higher=better)")
    return mean_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="/kaggle/working/cache")
    ap.add_argument("--out_dir", default="/kaggle/working/eval")
    ap.add_argument("--num_steps", type=int, default=30)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from dataset import LatentCaptionDataset
    val_ds = LatentCaptionDataset(os.path.join(args.cache_dir, "val.pt"), caption_dropout=0.0)

    model = load_model(args.ckpt, device)
    vae = AutoencoderKL.from_pretrained(SD_VAE_ID).to(device).eval()

    print("Running CFG-scale sweep (w = 1, 3, 5, 7)...")
    cfg_sweep(model, vae, val_ds, device, args.out_dir, num_steps=args.num_steps)

    print("Computing CLIP-score at cfg=5...")
    clip_score(model, vae, val_ds, device, num_steps=args.num_steps, cfg_scale=5.0)


if __name__ == "__main__":
    main()
