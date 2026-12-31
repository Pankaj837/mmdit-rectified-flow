# Text-Conditioned Latent MMDiT + Rectified Flow (Pokémon Captions)

![CI](https://github.com/Pankaj837/mmdit-rectified-flow/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/HF-diffusers%20%7C%20transformers-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

A from-scratch implementation of an SD3-style **MMDiT** (Multi-Modal
Diffusion Transformer) trained with **Rectified Flow**, built to
understand, not just call, the training recipe behind modern
text-to-image diffusion transformers (Stable Diffusion 3, Flux).

Every module below is written from scratch (structurally referencing
`cloneofsimo/minRF`) so each line is one I can explain, not just import.

**Status: trained end-to-end, evaluated, results analyzed and documented
in [RESULTS.md](RESULTS.md).** Trained on free-tier Kaggle (single T4,
~9h session limit), which shaped several of the design and scale
decisions below.

## What this demonstrates

- A working RF training loop: bf16, EMA, gradient accumulation,
  checkpoint/resume across killed sessions.
- Correct classifier-free guidance implementation, both at training time
  (learned null embedding + caption dropout) and inference time (Euler
  CFG sampler).
- Measuring what a model does instead of only looking at samples: whether it
  reacts to the caption, whether it copies training images, and how its
  CLIP-score compares with random and with real images.

## Architecture

Frozen SD-VAE (256×256×3 → 32×32×4 latents) + frozen CLIP text encoder
feed a from-scratch MMDiT: image and text tokens each get their own
QKV/MLP/AdaLN weights (two full transformer streams), concatenated for
one joint self-attention op per block, then split back apart. Unlike
plain cross-attention conditioning, text tokens are updated too, SD3's
claimed improvement over earlier DiT-style designs. (In the last block the
updated text is not used any more, so about 2% of the weights do nothing.)

Rectified Flow trains the model to predict a constant velocity field
along the straight line between noise and data (`z_1 - z_0`), rather
than DDPM's noise-schedule/epsilon-prediction setup. Only the training
paths are straight: the model learns the average velocity of all lines through
a point, so its sampling paths still bend. All samples here use 30 Euler steps;
fewer were not tested.

**Differences from SD3:** timesteps are uniform (SD3 favours the middle ones,
"logit-normal sampling"); one CLIP-L text encoder instead of CLIP-L, CLIP-G and
T5; a 4-channel VAE instead of 16; no normalisation of queries and keys.

## Files

| file                       | purpose                                                                  |
| -------------------------- | ------------------------------------------------------------------------ |
| `data_cache.py`            | one-time: VAE-encode images, CLIP-encode captions, cache to `.pt`        |
| `dataset.py`               | loads cached tensors, flags samples for caption dropout (CFG training)   |
| `model.py`                 | MMDiT: dual-stream image/text blocks, joint attention, AdaLN-Zero        |
| `rf.py`                    | rectified flow loss + Euler CFG sampler                                  |
| `train.py`                 | training loop: bf16, EMA, grad accum, checkpoint/resume, W&B             |
| `sample_eval.py`           | CFG-scale sweep grids + CLIP-score, also without captions seen in training |
| `diagnose_conditioning.py` | how much the predicted velocity depends on the caption                   |
| `check_memorization.py`    | are samples new, or copies of training images?                           |
| `clip_baselines.py`        | CLIP-score of random and of real images, to compare with                 |
| `tests/`                   | fast CPU-only pytest suite (tiny configs, random tensors, no downloads)  |
| `eval/`                    | loss curve and CFG-sweep grids (original run; `retrained/` for the new one) |
| [`RESULTS.md`](RESULTS.md) | full write-up: numbers, images, and interpretation                       |

## Run order

```bash
pip install -r requirements.txt

# 1. Cache latents + text embeddings (~30-60 min, one time)
python data_cache.py --out cache --image_size 256

# 2. Sanity check the model before burning GPU hours
python model.py

# 3. Train. A checkpoint (model, EMA, optimizer, LR schedule, step) is written
#    to run1/ckpt.pt every --ckpt_every steps. --resume starts fresh if the file
#    does not exist yet, so the same command works for every Kaggle session.
python train.py --cache_dir cache --out_dir run1 --batch_size 128 --steps 180000 --resume run1/ckpt.pt

# 4. CFG sweep (eval/cfg_<w>.png) + CLIP-score eval
python sample_eval.py --ckpt run1/ckpt.pt --cache_dir cache --out_dir eval

# 5. Does the model use the caption? Does it copy training images?
python diagnose_conditioning.py --ckpt run1/ckpt.pt --cache_dir cache
python check_memorization.py --ckpt run1/ckpt.pt --cache_dir cache
python clip_baselines.py
```

Both runs in [RESULTS.md](RESULTS.md) used an effective batch of 64 and 20,000
steps. The retrained one, on a 6 GB GPU:

```bash
python data_cache.py --dataset reach-vb/pokemon-blip-captions --out cache
python train.py --cache_dir cache --out_dir run1 --resume run1/ckpt.pt --batch_size 32 --grad_accum 2 \
    --steps 20000 --ema_warmup --no_wandb --num_workers 0
```

Useful extra flags: `--seed` (all five
scripts), `--no_wandb` / `--num_workers` / `--grad_accum` (`train.py`),
`--cfg_scales` / `--clip_cfg_scale` / `--num_steps` (`sample_eval.py`);
run any script with `--help` for the full list.

`data_cache.py` expects a Hugging Face dataset with an `image` column and a
`text` (or `caption`) column. The default is the public mirror
`reach-vb/pokemon-blip-captions`, because the original `lambdalabs/pokemon-blip-captions`
is no longer public; pass any dataset with the same columns via `--dataset`.

### Changes since the original run

The code was fixed and made reproducible after the original Kaggle run:

- resuming now restores the LR scheduler (the original run re-did the
  1,000-step warmup after each resume) and no longer repeats the
  checkpoint's last step;
- all scripts are seeded (`--seed`, default 0); the CFG sweep now uses the
  same captions (distinct, no repeats) and the same starting noise for every
  guidance scale, so the grids differ only by `w`;
- a resume reseeds with `--seed` plus the checkpoint step, so a resumed
  session does not replay the first session's batches, noise and timesteps;
- `--ema_warmup` was added: with a constant decay of 0.9999, about 13% of the
  EMA weights are still the random initialization after 20,000 steps;
- `sample_eval.py` now prints median/min/max as well as the mean CLIP-score,
  and the score without captions that also appear in training.

## Tests

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
ruff check . && ruff format --check .
pytest -q   # CPU only, about a minute, no dataset or model downloads
```

The suite checks the 65.1M parameter count, AdaLN-Zero identity init, patch
ordering, text padding masks, null-embedding caption dropout, the RF
interpolation and velocity target, Euler/CFG integration on analytic
velocity fields, checkpoint resume (step, LR schedule, seeding) and the
caching/eval helpers with fake VAE/CLIP stand-ins.

## Results (summary)

The model was retrained with the fixed code, for the same 20,000 steps and
batch size as the original Kaggle run:

| | Original run | Retrained |
| --- | ---: | ---: |
| CLIP-score, 41 validation captions | 0.223 | **0.256** |
| CLIP-score, the 35 captions not seen in training | not measured | **0.253** |
| *For comparison: random training images / the real images (35 captions)* | 0.224 / 0.285 | 0.224 / 0.285 |

![retrained samples, cfg=5](eval/retrained/cfg_5.png)

- **Better aligned with the caption, still not good.** Samples for new
  captions have the right colours and clean outlines but no clear subject.
  The score is about halfway between random images and the real ones. The
  original run scored no better than random images.
- **It memorises.** Six validation captions also occur word for word in the
  training set, and for all six the model reproduces the training image almost
  exactly. For the 35 new captions it produced no such copies. (Two near-copies
  are left out of the grid above.)
- **The caption is not ignored.** Replacing it with the null caption changes the
  predicted velocity a lot, and captions seen in training bring back their own
  image. That does not prove that new captions are understood. The most likely
  reason for the weak images is the small dataset (about 800 images), but no
  other size was tried.
- **It overfits.** On validation images close to the end of the path, the
  prediction is about as wrong as predicting zero (see [RESULTS.md](RESULTS.md)).

Full numbers, protocol, and the original run: **[RESULTS.md](RESULTS.md)**.

## Design notes

- **RF vs DDPM**: no noise schedule, no SNR weighting. `z_t` is a literal
  straight line between noise and data; the model predicts constant
  velocity `z_1 - z_0` along that line.
- **MMDiT vs cross-attention conditioning**: text tokens are not
  frozen/read-only - each block updates both streams via one joint
  attention op with separate QKV/MLP/AdaLN weights per modality.
- **AdaLN-Zero**: every block's modulation MLP is zero-initialized, so
  each block starts as an identity function on its residual branch -
  what makes 12+ layer transformers like this trainable without careful
  warmup schedules.
- **CFG training**: a learned "null" text embedding (not just zeros) is
  substituted with probability `caption_dropout` (default 0.1), enabling
  classifier-free guidance at inference via extrapolation away from the
  null-conditioned prediction.
- **Why cache VAE/CLIP outputs**: both are frozen, so their outputs never
  change - caching turns each training step into a fast tensor load
  instead of a VAE forward pass. Caveat: `data_cache.py` samples the VAE
  latent distribution once and caches that sample, so every epoch sees
  the identical latent (not a fresh draw from the distribution) - worth
  knowing if the model overfits on a small dataset like this one.

## Params / scale

Default config (hidden_size=384, depth=12, heads=6) → 65.1M params.
`python model.py` prints the exact count for any chosen config.

## What I'd do with more compute

- Cache `latent_dist.mean()` instead of `.sample()`, or re-cache with a
  fresh seed periodically, for latent-level augmentation on a small dataset.
- Use a larger, more diverse dataset. About 800 images is the binding
  constraint: more steps on the same images would mostly add memorisation.
- Split train and validation by caption as well as by image.

## One-line summary

> Built a text-conditioned latent Diffusion Transformer (MMDiT architecture) trained with Rectified Flow, following the design of SD3 on a small scale, using a frozen VAE for latent compression to fit large-scale training under constrained compute.

## License

[MIT](LICENSE)
