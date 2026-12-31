"""
What does a CLIP-score mean on this dataset? Two reference points for sample_eval.py, without any model of ours:

    ceiling: the real validation image with its own caption
    floor:   real training images paired with a validation caption at random

Images are resized to 256x256 first, the size the model generates.

Usage:
    python clip_baselines.py
"""

import argparse

import torch
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor

from check_memorization import seen_captions
from sample_eval import CLIP_SCORE_ID


def floor_and_ceiling(val_img, train_img, txt, seen):
    """Mean cosine similarities; rows of the three embedding matrices must have length 1."""
    real, random = (val_img * txt).sum(dim=1), (train_img @ txt.T).mean(dim=0)
    return {
        "real image, all captions": real.mean().item(),
        "real image, new captions": real[~seen].mean().item(),
        "random training image, all captions": random.mean().item(),
        "random training image, new captions": random[~seen].mean().item(),
    }


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="reach-vb/pokemon-blip-captions")
    ap.add_argument("--val_fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="must match data_cache.py")
    args = ap.parse_args(argv)

    ds = load_dataset(args.dataset, split="train")
    ds = ds.train_test_split(test_size=max(1, int(len(ds) * args.val_fraction)), seed=args.seed)
    clip = CLIPModel.from_pretrained(CLIP_SCORE_ID).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_SCORE_ID)

    def unit(x):
        x = x if torch.is_tensor(x) else x.pooler_output
        return x / x.norm(dim=-1, keepdim=True)

    def images(split):
        out = []
        for start in range(0, len(split), 32):
            batch = [im.convert("RGB").resize((256, 256)) for im in split[start : start + 32]["image"]]
            out.append(unit(clip.get_image_features(**processor(images=batch, return_tensors="pt"))))
        return torch.cat(out)

    captions = list(ds["test"]["text"])
    txt = unit(clip.get_text_features(**processor(text=captions, return_tensors="pt", padding=True, truncation=True)))
    seen = torch.tensor(seen_captions(captions, list(ds["train"]["text"])))
    for name, value in floor_and_ceiling(images(ds["test"]), images(ds["train"]), txt, seen).items():
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    main()
