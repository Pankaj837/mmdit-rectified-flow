"""
How much does the predicted velocity depend on the caption?

For held-out (validation) latents z_1 and seeded noise z_0, at each flow time t the script builds
z_t = (1 - t) * z_0 + t * z_1 (the training distribution of z_t) and compares the EMA model's velocity
with the real caption, v_cond, against its velocity with the learned null caption, v_uncond:

    ratio = mean_i ||v_cond_i - v_uncond_i|| / mean_i ||v_cond_i||

with per-sample L2 norms over the 4x32x32 latent. A ratio near 0 means the caption is ignored; a large ratio
means the text conditioning really steers the prediction. If guided samples barely change with the CFG scale
while this ratio is large, the model uses the caption but has not learned to turn it into visual structure.

Usage:
    python diagnose_conditioning.py --ckpt run1/ckpt.pt --cache_dir cache
"""

import argparse
import os

import torch

from dataset import LatentCaptionDataset
from sample_eval import load_model


@torch.no_grad()
def conditioning_gap(model, latents, text_seq, text_pooled, attn_mask, t, seed=0):
    """Mean per-sample ||v_cond - v_uncond||, mean ||v_cond|| and their ratio at flow time t."""
    device = latents.device
    b = latents.shape[0]
    z0 = torch.randn(latents.shape, generator=torch.Generator().manual_seed(seed)).to(device)
    t_vec = torch.full((b,), float(t), device=device)
    z_t = (1 - t) * z0 + t * latents
    v_cond = model(z_t, t_vec, text_seq, text_pooled, attn_mask).float()
    drop_all = torch.ones(b, dtype=torch.bool, device=device)
    v_uncond = model(z_t, t_vec, text_seq, text_pooled, attn_mask, drop_mask=drop_all).float()
    diff = (v_cond - v_uncond).flatten(1).norm(dim=1).mean().item()
    cond = v_cond.flatten(1).norm(dim=1).mean().item()
    return {"t": float(t), "diff_norm": diff, "cond_norm": cond, "ratio": diff / cond if cond > 0 else float("nan")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--times", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device)
    val = LatentCaptionDataset(os.path.join(args.cache_dir, "val.pt"), caption_dropout=0.0)
    batch = [x.to(device) for x in (val.latents, val.text_seq, val.text_pooled, val.attn_mask)]

    print(f"{len(val)} held-out captions, EMA weights, seed {args.seed}\n")
    print("| t | mean ‖v_cond − v_uncond‖ | mean ‖v_cond‖ | ratio |\n| --- | ---: | ---: | ---: |")
    results = []
    for t in args.times:
        r = conditioning_gap(model, *batch, t=t, seed=args.seed)
        results.append(r)
        print(f"| {t:.1f} | {r['diff_norm']:.2f} | {r['cond_norm']:.2f} | {r['ratio']:.1%} |")
    return results


if __name__ == "__main__":
    main()
