# OBS-Diff-Video: One-Shot Structured Pruning of Video Diffusion Models

*And why the metrics you'd naturally reach for will tell you the wrong story.*

---

## TL;DR

We applied [OBS-Diff](https://arxiv.org/abs/2510.06751) — a one-shot, training-free pruning method
originally built for image diffusion models — to **Wan2.1-T2V-1.3B**, and compared it against the
standard structured-pruning baseline (L1 magnitude) at matched sparsity.

Three things came out of it:

1. **OBS-Diff prunes video models well.** At 15% structured sparsity it cuts block MACs by 15.5%
   and runs 1.17× faster, with subject consistency, background consistency, motion smoothness and
   imaging quality all at or above the dense model (aesthetic quality −6.7%). At 25% it is 1.27×
   faster with imaging quality intact (−0.2%) and aesthetic quality at −14.8%.
2. **Pruning does not degrade a video model uniformly.** It takes the *motion* first. At 25%,
   subject consistency, background consistency, motion smoothness and imaging quality all stay
   within noise of dense — but dynamic degree drops 45%. Any evaluation that only looks at
   per-frame quality will report "almost lossless" and miss this entirely.
3. **A bad pruning method can look better than it is.** L1 magnitude pruning collapses the output
   into high-frequency noise, and that noise *raises* dynamic degree by 61%. The same outputs also
   produce 4.8× the bitrate and lose 61% of aesthetic quality. If you only reported dynamic degree,
   you'd rank the broken method first.

---

## The setup

**Model.** Wan2.1-T2V-1.3B (1.42B transformer parameters, 30 blocks, 12 heads per block).
Generation at 480p, 81 frames, 50 steps, CFG 5 — the model's standard settings.

**What we prune.** In every block: attention heads in the spatio-temporal self-attention, attention
heads in the text cross-attention, and FFN neurons. All at the same ratio, all physically removed —
the layers really do get smaller, this is not a mask.

**How.** OBS-Diff uses a timestep-weighted input Hessian to pick which heads and neurons cost the
least, then compensates the surviving weights in closed form. The baseline ranks structures by the
L1 norm of their weights and does no compensation. Both are **one-shot**: no finetuning after
pruning. Both were given identical calibration data (100 GCC3M captions), identical seeds, and
identical generation settings, so every difference below is attributable to the pruning decision
alone.

**Measurement.** VBench, six dimensions, 5 samples per prompt — 1,255 videos per config in total.
Prompt sets are the benchmark's own: 72 for consistency/motion/degree, 93 for aesthetic/imaging,
and 86 disjoint prompts for background consistency.

---

## Results

Wan2.1-T2V-1.3B · 480p · 81 frames · 50 steps · CFG 5 · VBench, 5 samples per prompt (1,255 videos
per config) · single NVIDIA H20.

#### 15% sparsity — 15.5% MACs ↓ · 12.1% parameters ↓ · 1.17× faster

| Method | Time (s) ↓ | SC ↑ | BC ↑ | MS ↑ | DD | AQ ↑ | IQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 341.7 | 0.9445 | 0.9647 | 0.9808 | 0.6222 | 0.6135 | 0.6819 |
| L1 | 291.9 | 0.9000 | 0.9675 | 0.9417 | 0.9222 | 0.2695 | 0.4592 |
| **OBS-Diff** | 291.9 | **0.9617** | **0.9749** | **0.9885** | 0.3861 | **0.5727** | **0.6889** |

#### 25% sparsity — 23.8% MACs ↓ · 19.5% parameters ↓ · 1.27× faster

| Method | Time (s) ↓ | SC ↑ | BC ↑ | MS ↑ | DD | AQ ↑ | IQ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 341.7 | 0.9445 | 0.9647 | 0.9808 | 0.6222 | 0.6135 | 0.6819 |
| L1 | 268.9 | 0.9108 | 0.9554 | 0.9273 | 1.0000 | 0.2413 | 0.5411 |
| **OBS-Diff** | 268.8 | **0.9621** | **0.9786** | **0.9913** | 0.3417 | **0.5230** | **0.6808** |

*SC: subject consistency · BC: background consistency · MS: motion smoothness · DD: dynamic
degree · AQ: aesthetic quality · IQ: imaging quality. Times are per-video wall-clock on a single
NVIDIA H20. **Bold** marks the better of the two pruning methods; Dense is the unpruned reference.
DD is deliberately shown without an improvement arrow — see below.*

At 15%, four of six dimensions are flat or better (aesthetic quality is down 6.7%) and the model is
17% faster. At 25% you get 27% more speed and additionally pay 14.8% of aesthetic quality.

---

## The part that's actually interesting

### What OBS-Diff keeps, and what it loses

Look at the panda. Eight frames evenly sampled across five seconds, one row per model. (These
figures use eight hand-picked prompts chosen to stress motion, not VBench prompts — they are
qualitative illustrations, all numbers come from the VBench runs below.)

![Panda dunking a basketball: frame strips across dense, OBS-Diff at 15% and 25%, and L1 at 15% and 25%](assets/hero_panda.jpg)

The dense model does what you asked — the panda moves, the ball arcs, the net swings.
OBS-Diff at 15% is still recognizably the same scene. OBS-Diff at 25% has gone nearly **static**:
eight frames, and you can barely tell them apart.

That is what a 45% drop in dynamic degree looks like. And note what *didn't* break: every frame is
sharp, the subject is consistent, imaging quality is at the dense level (0.6808 vs 0.6819). If you
only measured per-frame quality, this model would look like a free lunch.

Composition drifts as well — the dense model frames the whole court, the 25% model frames the hoop.
That is a separate effect from the motion loss, and it is the one our limitations section is about.

The hummingbird makes the same point on a harder case — a high-frequency wingbeat is exactly the
kind of motion a compressed model has the least capacity for:

![Hummingbird hovering at a flower: frame strips across all five configurations](assets/hummingbird.jpg)

### L1 doesn't degrade gracefully — it collapses

The bottom two rows of both figures are L1, and what they show is not a blurry or static video but a
**failed one**: high-frequency noise in the panda and boxing clips, flat colour fields in the
hummingbird clip. The precise failure varies; the point is that no frame contains the scene.

That matters for measurement. Noise has a large frame-to-frame difference, and dynamic degree is
computed from optical flow magnitude — so L1 scores **1.0000**, the maximum, on dynamic degree while
producing nothing that resembles a video. (The flat-colour variant fails the other way and scores
*low*. Either way the number tells you nothing about quality.)

Independent corroboration comes free from the file sizes. At matched resolution and codec, average
bitrate per video:

| | Dense | OBS-Diff 25% | OBS-Diff 15% | L1 25% | L1 15% |
|---|---|---|---|---|---|
| MB / video | 0.83 | 0.66 | 0.68 | **3.99** | **3.96** |

H.264 cannot compress noise. 4.8× the bitrate is the codec telling you the content is not
compressible structure. Aesthetic quality agrees (−61%), imaging quality agrees (−21%), and motion
smoothness — which measures temporal coherence directly — also drops (−5.5%), so even the "extra
motion" is bad motion.

This is why the tables report DD without an arrow. Higher is normally better; here it isn't.

---

## Why we think this happens

A diffusion transformer spends capacity on two very different things: making each frame look right,
and making consecutive frames agree with each other. Structured pruning removes whole heads and
neurons, and the cheapest heads to remove — by any saliency measure — are rarely the ones doing
per-frame detail work. What goes is the capacity for *change over time*.

The L1 result is the same mechanism seen from the other end: pruning by weight magnitude removes
structures that were doing fine-grained spatiotemporal work, the model loses its ability to produce
coherent structure at all, and what's left is the residual high-frequency energy.

Neither failure is visible in a single frame. That's the practical takeaway: **for video
compression, report a motion-aware dimension, and check bitrate.** Both are cheap.

The clips are in the repository under `videos/` — one folder per configuration, same filenames across
folders, so `videos/dense/panda.mp4` and `videos/obs_s25/panda.mp4` are a direct comparison.

---

## Using the checkpoints

We release the pruned transformers for all four configurations (OBS-Diff and L1 at 15% and 25%),
plus the exact head/neuron index lists used for each block:

```python
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from obs_diff_video import load_pruned_transformer

vae  = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                                        subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                                   vae=vae, torch_dtype=torch.bfloat16)

# restructures the blocks to the pruned shapes, then loads the weights
load_pruned_transformer(pipe.transformer, "Alrightlone/OBS-Diff-Video", subfolder="obs_s15")
pipe.to("cuda")
```

`load_pruned_transformer` is **required** — you cannot call `from_pretrained` on these directly.
Wan normalizes Q and K with a single RMSNorm across all heads, so removing a head's Q/K rows would
rescale every surviving head. We keep the removed heads' Q/K rows at the tail of those two
projections purely so the normalization statistic stays exact; they never enter attention. This is
why parameter reduction (19.5% at 25%) is smaller than MAC reduction (23.8%) — Q/K rows of pruned
heads are the only thing still being computed that doesn't have to be.

---

## Limitations

- **One model, one backbone.** Wan2.1-T2V-1.3B only. We have not verified this on 14B models, on
  other video backbones, or on image-to-video.
- **Content fidelity is the weak spot, and our metrics don't measure it well.** On the boxing prompt
  both OBS-Diff configurations drop the requested cat-vs-dog match and generate people standing in a
  room, while remaining sharp and static enough to score well on consistency and imaging quality.
  The drift is milder at 15% but it is present at both sparsities. The six VBench dimensions capture
  subject consistency, not prompt adherence — treat the tables as measuring *degradation under
  compression*, not *faithfulness*. A prompt-following benchmark would be the right next test.
- **25% is past the comfortable point** on the metrics we do measure: aesthetic quality −15%.
- **Not finetuned.** These are one-shot results; a short recovery finetune would likely buy back
  much of the motion loss, at which point it stops being a training-free method.
- **Calibration cost is real.** Computing the OBS-Diff Hessians took 3.5 hours of wall-clock on
  8 GPUs (100 prompts), i.e. ~28 GPU-hours. It's paid once and is independent of the sparsity level,
  but for a 1.3B model it is not free.

For completeness, the boxing prompt, where OBS-Diff at 25% visibly drifts from the request while
staying clean and static:

![Cat and dog boxing: frame strips showing content drift under OBS-Diff at 25%](assets/boxing.jpg)

---

## Citation

If you use these checkpoints or the video extension, please cite the original method:

```bibtex
@article{zhu2025obs,
  title   = {OBS-Diff: Accurate Pruning For Diffusion Models in One-Shot},
  author  = {Zhu, Junhan and Wang, Hesong and Su, Mingluo and Wang, Zefang and Wang, Huan},
  journal = {arXiv preprint arXiv:2510.06751},
  year    = {2025}
}
```

Code: [github.com/Alrightlone/OBS-Diff-Video](https://github.com/Alrightlone/OBS-Diff-Video) ·
Method: [OBS-Diff (ICLR 2026)](https://github.com/Alrightlone/OBS-Diff) ·
Weights: [huggingface.co/Alrightlone/OBS-Diff-Video](https://huggingface.co/Alrightlone/OBS-Diff-Video)
