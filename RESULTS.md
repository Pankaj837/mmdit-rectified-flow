# Results

This page has two runs. The **retrained run** uses the fixed code in this repository; the **original run**
below it is kept as it was reported.

## Retrained run (December 2026)

Same architecture, data split, batch size (64) and 20,000 optimizer steps as the original run, on a 6 GB
RTX 3050 Laptop GPU (`--batch_size 32 --grad_accum 2`). What differs: the learning-rate warmup no longer
restarts on resume, `--ema_warmup` keeps the random initial weights out of the EMA model, and everything is
seeded. The dataset came from the mirror `reach-vb/pokemon-blip-captions`, because the original is no longer
public.

| | Original run | Retrained |
| --- | ---: | ---: |
| CLIP-score, all 41 validation captions (mean) | 0.223 | **0.256** |
| CLIP-score, median | 0.220 | **0.248** |
| CLIP-score, range | 0.13-0.30 | 0.21-0.32 |
| CLIP-score, the 35 captions not seen in training (mean) | not measured | **0.253** |

Both runs use the same 41 captions but different sampling noise, and 41 is a small sample, so read this as a
clear improvement rather than a precise one. It is still below the 0.28-0.35 typical of well-aligned
text-to-image output. The training loss averaged 0.120 over the last 1,000 steps.

### The model memorises training images

Six of the 41 validation captions also appear **word for word in the training set**: the split is made by image,
and different images share captions such as "a drawing of a blue and black pokemon". `check_memorization.py`
compares every sample with its nearest training latent (relative L2 distance, 0 = identical):

| Samples | n | Closest | Median | Copies (distance < 0.1) |
| --- | ---: | ---: | ---: | ---: |
| Caption seen in training | 6 | 0.029 | 0.031 | **6 of 6** |
| New caption | 35 | 0.387 | 0.641 | 0 of 35 |
| *Real validation images, for comparison* | 41 | 0.439 | 0.765 | 0 of 41 |

- Given a caption it was trained on, the model reproduces that training image almost exactly. With about 800
  images seen roughly 1,600 times each, that is what a 65M-parameter model does.
- For new captions it does not copy, but it does not draw well either: the samples have plausible colours and
  clean outlines without a clear subject.
- One new caption ("a butterfly with a flag on it's wings") gives a crisp image at distance 0.387, closer than any
  real validation image. It is a near-copy of a similar training image.
- The original run used the same split, so its 0.223 also includes these six captions.

### Samples

![retrained, cfg=1](eval/retrained/cfg_1.png)
![retrained, cfg=5](eval/retrained/cfg_5.png)

Top: w = 1. Bottom: w = 5. Captions, left to right: pink and green cartoon character with large eyes; red and white
paper model of a dragon; very cute looking pokemon; stone dragon; cartoon character sitting with a cell phone; pink
animal on a white floor. `sample_eval.py` draws eight samples per grid. Two are left out here because they are
the copies described above (the butterfly and one caption seen in training), so **these grids show the weaker
samples, not a selection of the best**. Grids for w = 3 and 7 are in [`eval/retrained/`](eval/retrained/).

### How much does the caption matter?

`diagnose_conditioning.py` compares the velocity predicted with the caption and with the learned null caption, on
the 41 validation latents:

| t | mean ‖v_cond − v_uncond‖ | mean ‖v_cond‖ | ratio |
| --- | ---: | ---: | ---: |
| 0.1 | 33.41 | 89.52 | 37.3% |
| 0.5 | 76.98 | 104.34 | 73.8% |
| 0.9 | 189.28 | 185.45 | 102.1% |

The caption changes the prediction strongly, and more so near the end of sampling, so weak images are not caused by
ignored conditioning. This script was written after the original run. Its exact protocol (noise, norm, averaging) may
differ from the one behind the original table below, so the two tables should not be compared line by line.

### Not published

The retrained weights are not released, because the model can reproduce copyrighted training images.

---

# Original run (Kaggle, 2026)

## Setup

- **Architecture:** MMDiT-lite (dual-stream image/text transformer, joint
  self-attention, AdaLN-Zero conditioning), 65.1M params —
  hidden_size=384, depth=12, heads=6.
- **Training method:** Rectified Flow (straight-line noise→data
  interpolation, velocity prediction), matching the SD3/Flux training
  objective.
- **Data:** `lambdalabs/pokemon-blip-captions`, ~820 images total (5%
  held out → 41 val captions), frozen SD-VAE latents (32×32×4) + frozen
  CLIP-ViT-L/14 text embeddings, cached once.
- **Compute:** Single Kaggle T4, free tier, no paid compute. Trained
  20,000 steps total (resumed from step 7,500 to 20,000 in this session).

## Training

Loss dropped from 0.139 (step 7,500) to a final 0.103 (step 19,950), min
0.101 at step 18,650 — smooth, monotonic convergence with no divergence
or instability. At batch_size=64 this represents roughly 1,500+ epochs
over the ~780-image training set, i.e. the model saw the same small
image set an extreme number of times rather than a large, diverse corpus
once.

![loss curve](eval/loss_curve.png)

## Qualitative results (CFG sweep, w = 1/3/5/7)

Generated samples are recognizable as "roughly Pokémon-colored blobs" —
plausible color association with captions (pink for "pink eyes," red for
"red and white ball") but no resolved structure: no clear eyes, limbs,
or silhouette edges. The four CFG scales produce near-identical images
rather than the expected sharpening/divergence as guidance strength
increases.

![cfg=1](eval/cfg_1.png)
![cfg=3](eval/cfg_3.png)
![cfg=5](eval/cfg_5.png)
![cfg=7](eval/cfg_7.png)

## Quantitative results

**CLIP-score** (cosine similarity, image↔caption) over 41 held-out
captions: mean **0.223**, median 0.220, range [0.13–0.30]. For
reference, well-aligned text-to-image output typically scores 0.28–0.35;
this sits in weak/inconsistent-alignment territory.

**Text-conditioning strength diagnostic**
(from a script used in the original Kaggle session, which was not kept;
`diagnose_conditioning.py` in this repository is a later version): measures
`‖v_cond − v_uncond‖ / ‖v_cond‖` — how much the predicted velocity
actually depends on the caption vs. the learned null embedding, at three
points in the denoising trajectory.

| t   | ‖v_cond − v_uncond‖ | ‖v_cond‖ | ratio |
| --- | ------------------- | -------- | ----- |
| 0.1 | 27.29               | 92.18    | 29.6% |
| 0.5 | 60.23               | 124.29   | 48.5% |
| 0.9 | 132.13              | 184.71   | 71.5% |

This rules out a "CFG has nothing real to pull toward" bug — the model
_is_ using the text signal substantially, more so as sampling
progresses. The weak CFG-sweep divergence and low CLIP-score are
therefore not caused by missing/dead conditioning; they're a symptom of
the model not having learned to convert that conditioning into fine,
caption-specific spatial detail.

## Interpretation

The pipeline (RF loss, MMDiT architecture, CFG training/inference, eval
harness) is implemented correctly — verified both by code audit and by
the quantitative diagnostic above. The limiting factor is scale: a
from-scratch 65M-parameter, dual-stream diffusion transformer trained on
~820 images for 20k steps is far below the data/compute regime such
architectures are normally trained in (SD3/Flux train equivalent
architectures on billions of images for hundreds of thousands to
millions of steps). The model learned to route color/coarse-shape
correctly but not fine caption-conditioned structure — expected behavior
at this scale, not a defect.

## What this demonstrates

- Correct from-scratch implementation of a modern (SD3-style) MMDiT +
  Rectified Flow training pipeline, including CFG training/inference.
- Understanding of the failure mode: distinguishing "broken
  conditioning" from "undertrained conditioning" via a direct numerical
  diagnostic, rather than guessing from images alone.
- Practical engineering under real constraints (free-tier Kaggle,
  session kill/resume, no paid compute).

## What I'd do with more compute

- Cache `latent_dist.mean()` instead of `.sample()`, or re-cache with a
  fresh seed periodically, for latent-level augmentation on a small
  dataset.
- Train past 20k steps — the loss curve was still decreasing with no
  sign of plateau at cutoff.
- Use a larger/more diverse dataset — ~820 images is the binding
  constraint identified above, not the architecture or training loop.
