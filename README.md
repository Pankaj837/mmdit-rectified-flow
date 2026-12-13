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
- The ability to diagnose _why_ a model's outputs look weak, distinguishing
  a broken-conditioning bug from an undertrained-but-correct model using a
  quantitative test, not just eyeballing images.

## Architecture

Frozen SD-VAE (256×256×3 → 32×32×4 latents) + frozen CLIP text encoder
feed a from-scratch MMDiT: image and text tokens each get their own
QKV/MLP/AdaLN weights (two full transformer streams), concatenated for
one joint self-attention op per block, then split back apart. Unlike
plain cross-attention conditioning, text tokens are updated at every
layer, SD3's claimed improvement over earlier DiT-style designs.

Rectified Flow trains the model to predict a constant velocity field
along the straight line between noise and data (`z_1 - z_0`), rather
than DDPM's noise-schedule/epsilon-prediction setup, fewer sampling
steps needed since the learned path is already close to straight.

## Files

| file                       | purpose                                                                  |
| -------------------------- | ------------------------------------------------------------------------ |
| `data_cache.py`            | one-time: VAE-encode images, CLIP-encode captions, cache to `.pt`        |
| `dataset.py`               | loads cached tensors, flags samples for caption dropout (CFG training)   |
| `model.py`                 | MMDiT: dual-stream image/text blocks, joint attention, AdaLN-Zero        |
| `rf.py`                    | rectified flow loss + Euler CFG sampler                                  |
| `train.py`                 | training loop: bf16, EMA, grad accum, checkpoint/resume, W&B             |
| `sample_eval.py`           | CFG-scale sweep grids + CLIP-score (mean/median/min/max)                 |
| `tests/`                   | fast CPU-only pytest suite (tiny configs, random tensors, no downloads)  |
| `eval/`                    | loss curve and CFG-sweep grids from the reported run                     |
| [`RESULTS.md`](RESULTS.md) | full write-up: numbers, images, and honest interpretation                |

`diagnose_conditioning.py`, the script behind the text-vs-null velocity
diagnostic in the results, is not committed to this repository yet; the
numbers quoted below come from the original run.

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
```

The run reported below used `--batch_size 64` and stopped at 20,000 steps
(see [RESULTS.md](RESULTS.md)). Useful extra flags: `--seed` (all three
scripts), `--no_wandb` / `--num_workers` / `--grad_accum` (`train.py`),
`--cfg_scales` / `--clip_cfg_scale` / `--num_steps` (`sample_eval.py`);
run any script with `--help` for the full list.

`data_cache.py` expects a Hugging Face dataset with an `image` column and a
`text` (or `caption`) column. If `lambdalabs/pokemon-blip-captions` is no
longer available on the Hub, pass a mirror with the same columns via
`--dataset`.

### Changes since the reported run

The numbers and images in this README and RESULTS.md come from the original
Kaggle run. The code has since been fixed and made reproducible, so a re-run
will not match them bit for bit:

- resuming now restores the LR scheduler (the original run re-did the
  1,000-step warmup after each resume) and no longer repeats the
  checkpoint's last step;
- all scripts are seeded (`--seed`, default 0); the CFG sweep now uses the
  same captions (distinct, no repeats) and the same starting noise for every
  guidance scale, so the grids differ only by `w`;
- `sample_eval.py` now prints median/min/max as well as the mean CLIP-score.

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

Trained 20,000 steps on a single free-tier Kaggle T4. Loss converged
smoothly, 0.139 → 0.103, no instability.

![loss curve](eval/loss_curve.png)
![cfg=5 sample grid](eval/cfg_5.png)

CLIP-score (image↔caption alignment): **0.223 mean** over 41 held-out
captions - below the 0.28–0.35 range typical of well-aligned generations.
CFG sweep (w=1→7) shows little visual divergence, which would normally
suggest broken conditioning. A text-vs-null velocity diagnostic
(`diagnose_conditioning.py` in the original run, not yet in this repo)
rules that out directly: text-vs-null velocity divergence is **30–72%**
depending on sampling timestep, meaning the model substantially uses the
caption - it just hasn't learned to convert that signal into resolved
visual structure at this scale (~65M params, ~820 training images, 20k
steps). Full reasoning and numbers in **[RESULTS.md](RESULTS.md)**.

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
- Train past 20k steps - the loss curve was still decreasing with no
  sign of plateau at cutoff.
- Try a larger/more diverse dataset; ~820 images is the binding constraint
  identified by the results, not the architecture or training loop.

## One-line summary

> Built a text-conditioned latent Diffusion Transformer (MMDiT architecture) trained with Rectified Flow, mirroring the SD3/Flux training recipe, using a frozen VAE for latent compression to fit large-scale training under constrained compute.

## License

[MIT](LICENSE)
