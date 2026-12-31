"""
One-time preprocessing: encode all images with a frozen SD-VAE and all
captions with a frozen CLIP text encoder, then cache everything to disk
as .pt shards. Run this once at the start of a Kaggle session (~30-60 min
for ~5-13k images), then `train.py` never touches the VAE or CLIP again.

Usage (Kaggle):
    python data_cache.py --dataset reach-vb/pokemon-blip-captions \
        --out /kaggle/working/cache --image_size 256

The dataset must have an `image` column and a `text` (or `caption`)
column. The default is the public mirror `reach-vb/pokemon-blip-captions`
(the original `lambdalabs/pokemon-blip-captions` is no longer public); pass
any dataset with the same columns via `--dataset`.

Why cache instead of encoding on-the-fly:
    Running a full VAE forward pass every training step is the single
    biggest waste of GPU time in a project like this — the VAE never
    changes, so its output for a given image never changes either.
    Caching turns every training step into "load a 32x32x4 tensor",
    which is what lets you hit 150-200k steps in ~16h on a single GPU.
"""

import argparse
import os

import torch
from datasets import load_dataset
from diffusers import AutoencoderKL
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer

SD_VAE_ID = "stabilityai/sd-vae-ft-mse"  # 8x downsample, frozen
CLIP_ID = "openai/clip-vit-large-patch14"  # SD3-style text tower
MAX_TOKENS = 77


def get_transform(image_size: int):
    """PIL image -> (3, image_size, image_size) tensor in [-1, 1]."""
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),  # [0,1]
            transforms.Normalize([0.5] * 3, [0.5] * 3),  # [-1,1], what SD-VAE expects
        ]
    )


@torch.no_grad()
def encode_images(vae, pixel_values, device, dtype):
    """pixel_values: (B,3,H,W) in [-1,1] -> latents (B,4,H/8,W/8), SD scaling applied."""
    pixel_values = pixel_values.to(device=device, dtype=dtype)
    latent_dist = vae.encode(pixel_values).latent_dist
    latents = latent_dist.sample() * vae.config.scaling_factor
    return latents.float().cpu()


@torch.no_grad()
def encode_text(tokenizer, text_encoder, captions, device, dtype):
    """Returns full token sequence (for MMDiT text stream) + pooled embedding
    (for AdaLN vector conditioning). SD3 uses the second-to-last hidden states; this is the last."""
    tok = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
    ).to(device)
    out = text_encoder(**tok)
    seq = out.last_hidden_state.float().cpu()  # (B, 77, 768)
    pooled = out.pooler_output.float().cpu()  # (B, 768)
    attn_mask = tok["attention_mask"].cpu()  # (B, 77) 1=real token
    return seq, pooled, attn_mask


def encode_split(split_ds, vae, tokenizer, text_encoder, tfm, batch_size, device, dtype, name="split"):
    """Encode every (image, caption) example in batches; returns the dict saved as <split>.pt."""
    all_latents, all_seq, all_pooled, all_mask, all_captions = [], [], [], [], []
    batch_imgs, batch_caps = [], []

    def flush():
        if not batch_imgs:
            return
        pv = torch.stack(batch_imgs)
        lat = encode_images(vae, pv, device, dtype)
        seq, pooled, mask = encode_text(tokenizer, text_encoder, batch_caps, device, dtype)
        all_latents.append(lat)
        all_seq.append(seq)
        all_pooled.append(pooled)
        all_mask.append(mask)
        all_captions.extend(batch_caps)
        batch_imgs.clear()
        batch_caps.clear()

    for i, ex in enumerate(split_ds):
        img = ex["image"].convert("RGB")
        cap = ex.get("text") or ex.get("caption") or ""
        batch_imgs.append(tfm(img))
        batch_caps.append(cap)
        if len(batch_imgs) == batch_size:
            flush()
            print(f"[{name}] {i + 1}/{len(split_ds)}")
    flush()

    return {
        "latents": torch.cat(all_latents, 0),  # (N,4,32,32)
        "text_seq": torch.cat(all_seq, 0),  # (N,77,768)
        "text_pooled": torch.cat(all_pooled, 0),  # (N,768)
        "attn_mask": torch.cat(all_mask, 0),  # (N,77)
        "captions": all_captions,
    }


def main():
    ap = argparse.ArgumentParser(description="Cache frozen SD-VAE latents + CLIP text embeddings to train.pt / val.pt.")
    ap.add_argument("--dataset", default="reach-vb/pokemon-blip-captions")
    ap.add_argument("--out", default="/kaggle/working/cache")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--val_fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="seeds the train/val split and the VAE latent sample")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)  # latent_dist.sample() draws from the global RNG
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("Loading dataset...")
    ds = load_dataset(args.dataset, split="train")
    n_val = max(1, int(len(ds) * args.val_fraction))
    ds = ds.train_test_split(test_size=n_val, seed=args.seed)
    splits = {"train": ds["train"], "val": ds["test"]}

    print("Loading frozen VAE + CLIP...")
    vae = AutoencoderKL.from_pretrained(SD_VAE_ID).to(device, dtype).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    text_encoder = CLIPTextModel.from_pretrained(CLIP_ID).to(device, dtype).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    tfm = get_transform(args.image_size)

    for split_name, split_ds in splits.items():
        out = encode_split(split_ds, vae, tokenizer, text_encoder, tfm, args.batch_size, device, dtype, split_name)
        path = os.path.join(args.out, f"{split_name}.pt")
        torch.save(out, path)
        print(f"Saved {split_name}: {out['latents'].shape[0]} samples -> {path}")
        print(f"  latent stats: mean={out['latents'].mean():.4f} std={out['latents'].std():.4f}")


if __name__ == "__main__":
    main()
