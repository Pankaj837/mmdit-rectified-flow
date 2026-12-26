"""
Does the model generate new images, or replay training images?

For every validation caption the script samples one latent and finds its nearest training latent, using the L2
distance divided by the mean norm of the training latents (0 = identical). The same distance for the *real*
validation latents shows how close a different (not copied) image usually gets: samples far below that are copies.

It also lists validation captions that appear word for word in the training set. The split is made by image, so
repeated captions end up on both sides, and those prompts do not test generalisation.

Usage:
    python check_memorization.py --ckpt run1/ckpt.pt --cache_dir cache
"""

import argparse
import os

import torch

from dataset import LatentCaptionDataset
from rf import euler_sample
from sample_eval import load_model


def seen_captions(val_captions, train_captions):
    """One bool per validation caption: True when the same caption (ignoring case and spacing) is in training."""

    def norm(c):
        return " ".join(c.lower().split())

    train = {norm(c) for c in train_captions}
    return [norm(c) in train for c in val_captions]


def nearest_training_distance(query, train):
    """Relative L2 distance from each query latent to its nearest training latent, and that latent's index."""
    q, t = query.flatten(1).float(), train.flatten(1).float()
    dist, idx = (torch.cdist(q, t) / t.norm(dim=1).mean()).min(dim=1)
    return dist, idx


@torch.no_grad()
def sample_for_captions(model, ds, device, num_steps=30, cfg_scale=5.0, batch_size=8, seed=0):
    """One guided sample (latent) per caption of `ds`, in order."""
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, len(ds), batch_size):
        seq, pooled, mask = (x[i : i + batch_size].to(device) for x in (ds.text_seq, ds.text_pooled, ds.attn_mask))
        b = seq.shape[0]
        null = (model.null_text_seq.expand(b, -1, -1), model.null_text_pooled.expand(b, -1), torch.ones_like(mask))
        shape = (b, *ds.latents.shape[1:])
        z = euler_sample(
            model,
            shape,
            seq,
            pooled,
            mask,
            *null,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            device=device,
            generator=gen,
        )
        out.append(z.cpu())
    return torch.cat(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--num_steps", type=int, default=30)
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument(
        "--copy_threshold", type=float, default=0.1, help="relative distance below which a sample is a copy"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = LatentCaptionDataset(os.path.join(args.cache_dir, "train.pt"), caption_dropout=0.0)
    val = LatentCaptionDataset(os.path.join(args.cache_dir, "val.pt"), caption_dropout=0.0)
    model = load_model(args.ckpt, device)

    seen = torch.tensor(seen_captions(val.captions, train.captions))
    samples = sample_for_captions(model, val, device, args.num_steps, args.cfg_scale, seed=args.seed)
    gen_dist, nearest = nearest_training_distance(samples, train.latents)
    real_dist, _ = nearest_training_distance(val.latents, train.latents)
    copies = gen_dist < args.copy_threshold

    print(f"validation captions that also appear in training: {int(seen.sum())} of {len(val)}\n")
    print("| latents | n | nearest training latent: min | median | copies |\n| --- | ---: | ---: | ---: | ---: |")
    rows = [
        ("samples, caption seen in training", gen_dist[seen]),
        ("samples, new caption", gen_dist[~seen]),
        ("real validation images", real_dist),
    ]
    for name, d in rows:
        if len(d):
            n_copies = int((d < args.copy_threshold).sum())
            print(f"| {name} | {len(d)} | {d.min():.3f} | {d.median():.3f} | {n_copies} |")
    print("\nclosest samples:")
    for i in gen_dist.argsort()[:10].tolist():
        print(f"  {gen_dist[i]:.3f}  {val.captions[i]!r} -> training image captioned {train.captions[nearest[i]]!r}")
    return {"seen": seen, "gen_dist": gen_dist, "real_dist": real_dist, "copies": copies}


if __name__ == "__main__":
    main()
