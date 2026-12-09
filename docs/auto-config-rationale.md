# Auto-config rationale

> Why these defaults are these defaults.

Most segmentation toolkits ship defaults that work well on public benchmarks
(DAGM, MVTec AD, COCO-Stuff, etc.) and rely on the user to tune them for
their actual deployment. Seg-Studio's auto-config picks training defaults
from a different source: a large-scale ablation on **real industrial
inspection projects**, not benchmark performance. This document explains
what was measured, what the data showed, and which findings have been
turned into code-level defaults so far.

> **Reading the numbers.** Everything below is a **ΔF1** — a difference between
> two arms of the same sweep, on the same data, under the same pipeline. That
> is what the sweep was designed to measure and it is what the defaults rest
> on. The underlying absolute F1 values are not quoted here and should not be
> reconstructed from these deltas: they were produced before the v0.9.8
> corrections to per-sample weighting, gradient accumulation and best-model
> selection, so they are not comparable with what the current code reports. The
> comparisons survive those corrections because both arms carried the same
> bias; the absolute levels do not.

## Sweep overview

| metric | value |
|---|---|
| projects | 37 (real industrial inspection workloads) |
| domains covered | precision manufacturing, electronics inspection, SEM imagery, consumer-product QA, packaging defects |
| image width range | 377 – 10,400 px (≈ 28×) |
| foreground ratio range | 0.0001 – 0.13 (≈ 1300×) |
| architectures swept | `simpleunet`, `stdc` |
| base channels | 32, 64, 128 |
| distillation | DINOv2 ViT-B/14 (on/off, Apache-2.0) |
| learning rates | 1e-3, 2e-4, 1e-4 |
| other axes | `fg_patch_prob`, `dice_weight`, `loss_type` (ce/focal/lovasz), `class_weight_strength` |
| training budget per cell | 80 epochs |
| total training runs | ~7,000 unique (project × condition) cells |
| compute | 4 GPUs (1× RTX 3090, 2× RTX 3080 Ti, 1× brief RTX PRO 6000) over ~6 weeks |
| success rate | 99.79% (13 errors out of 6,308 success-row sample) |

We hold the underlying images private (each project is contractually confidential),
so the report below is aggregate statistics only — no per-project values,
no representative image samples from the dataset.

We do not currently cross-validate against a public benchmark: the
widely-known industrial-defect datasets (MVTec AD, DAGM 2007) are released
under research-only / non-commercial licenses that are incompatible with
this project's Apache-2.0 license and with commercial deployment, so we
neither bundle them nor recommend them as a validation step here.
Independent verification of the trends below requires bringing your own
labelled industrial dataset.

## Findings implemented in code

### 1. Scratch epoch budget sized by training volume (2026-11)

The 2026-11 epoch study trained eight benchmark projects from scratch,
58 to 244 training images each with validation sets of 11 to 44 images,
at 1×, 2×, 4× and 10× the default training volume. Volume is training
images × epochs × patches per image; the default is 80 epochs at 8
patches per image. Each volume was reached three ways: a longer
schedule, plain copies of the training images, and synthesised images.

| route to 4× the default volume | projects ahead of the default | median ΔF1 |
|---|---|---:|
| longer schedule (320 epochs) | 6 of 7 | +0.057 |
| plain copies of the images | 7 of 8 | +0.050 |
| synthesised images | 6 of 8 | +0.041 |

How the volume was reached mattered less than how much there was: no
route was ahead on every project. Ten times the volume, by synthesis,
was ahead of four times on all eight projects (median +0.039), but two
projects, among them the largest, gained under 0.01 there. Ten times by
schedule was run on one project only and matched four times. Training
time grows with the volume, so the rule takes four times.

One project did best at the default volume and lost 0.04 to 0.17 with
any extra volume. Nothing in its validation curve set it apart in
advance, so the rule cannot leave such a project out; the slope-based
early stop (finding 1d) ends such a run once its trend is flat, which
saves time but not the F1.

The rule, for the default 8 patches per image:

| training images | epochs |
|---|---:|
| up to 250 | 320 |
| 300 | 260 |
| 400 | 200 |
| 500 | 160 |
| 1,000 or more | 80 |

That is four times the default volume in epochs, `4 × 80 × (8 /
patches_per_image)`, capped so that images × epochs × patches stays at or
below 640,000 patches (about where the largest project had flattened),
rounded down to a multiple of 10, never below 80 and never above 500.

Code: [`app/core/auto_select_utils.py::_recommend_scratch_epochs`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/app/core/auto_select_utils.py),
applied by [`app/core/auto_orchestrator.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/app/core/auto_orchestrator.py).
It acts when all of these hold:

- auto-config is on (`auto_mode` other than `"off"`);
- the request's epoch count is the default 80, which the training screen
  sends unless the user changes it, or is unset;
- `auto_epochs` is on (the screen's **Auto Epoch Adjustment**, on by
  default);
- the run trains from scratch: not an iterative chain, no checkpoint to
  start from. Each fold of a k-fold run counts as such a run.

Any other epoch count is used as sent. The budget is written to the run's
`train_config.json`. On a small project at default settings, training
takes about four times as long as before.

This replaces the 2026-06 rule that picked 60, 80 or 100 epochs from the
smallest image width. That rule was fitted to where the best epoch fell
inside 80-epoch runs, so it could not see gains past 80, and it acted
only on a config with no epoch count, which neither the screen nor the
HTTP API ever sent.

### 1b. The learning rate anneals to zero; the convergence extension is off by default (2026-11)

`lr_final_factor`, the floor the cosine schedule anneals to as a share of
the peak rate, now defaults to 0 (it was 0.1). At 320 epochs, annealing
to zero scored a small edge over the 0.1 floor in the epoch study, within
run-to-run noise. The convergence extension, which continued a run in
20-epoch slices while it was still improving at the cap, trains at that
floor, so at 0 it no longer runs; the epoch budget above now sizes
training up front instead. A request that sets `lr_final_factor` above 0
gets the extension back.

### 1c. Learning rate by model width (2026-11)

The wave6 sweep and a later fill trained `stdc` at four rates, 1e-4,
2e-4, 5e-4 and 1e-3, for 80 epochs. Paired within project and recipe,
with distillation off:

| `stdc` width | rate | evidence (ΔF1) |
|---|---|---|
| 32 or fewer | 1e-3 | 1e-3 best in every recipe; +0.030 over 2e-4 and +0.079 over 1e-4 in the recipe run on the most projects (33) |
| 64 | 5e-4 (unchanged) | 5e-4 and 2e-4 within 0.005; both ahead of 1e-3 by 0.013 to 0.023 |
| more than 64 | 2e-4 | 5e-4 behind 2e-4 by 0.013 and 0.026 in the two recipes run at 5e-4; 2e-4 ahead of 1e-4 by 0.026 to 0.034 at class-weight strength 0 to 0.5, behind by 0.021 at 0.8 with dice weight 1 |

2e-4 rather than 1e-4 for the widest model because the trainer runs
class-weight strength 0.3 or 0.5 (0.8 is rewritten by the sanity rule
below), and those recipes favoured 2e-4. Which rate won followed the
width and the architecture; the optimizer update count and the effective
batch explained almost none of it (R² 0.004 and 0.003, against 0.21 for
width, architecture and update count together).

Code: [`segcore/auto_select/lr_rule.py`](https://github.com/segmen-pixel/seg-studio/blob/main/packages/segcore/segcore/auto_select/lr_rule.py),
applied by `AutoOrchestrator` after the recipe and the sanity rules. It
acts only while the learning rate is the default 5e-4 (or unset), with
auto-config on, for a single from-scratch run of `stdc`; other
architectures keep the requested rate. A rate the user typed is kept; to
train at 5e-4 regardless, turn auto-config off.

Limits: the sweep's effective batch was mostly 27 or more, the trainer's
default is 16; the sweep trained 80 epochs, the budget above trains up to
320; the class-weight 0.3 and 0.5 recipes cover 9 to 11 projects. The
rate rule and the 320-epoch budget were measured separately and have not
been run together.

### 1d. Early stopping on the trend of the series, and a monitoring floor (2026-11)

Between epochs, training scores a fixed subset of the validation set:
`ceil(sqrt(N))` images. Up to 16 images the whole set was scored, so a
17-image set dropped to 5 images, and on so few images one lucky round
set a best the run could not beat for a while. The subset is now never
smaller than 16 (16 images for sets of 17 to 256, `ceil(sqrt(N))`
above), at the cost of more validation time per round on such sets.

Early stopping counted validation rounds since the best single round.
Replayed on 15 runs of the epoch study, 160 to 800 epochs each, with the
default patience of 15, that count stopped two runs of one project at
epochs 105 and 115, keeping checkpoints 0.17 and 0.21 validation F1
below what the runs went on to reach, and cost three other runs 0.002 to
0.040.

Early stopping now follows the trend of the series. At each validation
round the Theil-Sen slope (the median of the slopes between every pair
of rounds) of validation F1 against the epoch is fitted over the last 12
rounds, and training stops once that slope has been at or below zero
three rounds in a row. No round is judged before epoch 40, so no run
stops before epoch 50. The patience keeps its unit (rounds): the slope
is fitted over the patience less the three confirming rounds, and never
over fewer than four. The saved model is still the best single round.

Three rules were replayed on 26 runs of 320 epochs (13 projects, each
trained twice) with the default patience of 15, and the model each rule
kept was scored on the test set against the model of the full run:

| rule | runs stopped | epochs saved | kept models below the full run's | worst test F1 difference |
|---|---:|---:|---:|---:|
| rounds since the best single round | 21 of 26 | 24 % | 3 | −0.057 |
| rounds since the best five-round mean | 16 of 26 | 11 % | 0 | 0 |
| slope over 12 rounds, three in a row | 21 of 26 | 26 % | 1 | −0.005 |

On 160-epoch runs of the same projects the slope rule stopped 2 of 26
and saved under 1 % of the epochs; the five-round mean stopped none.

The saving is uneven. Where a project had 57 to 113 training images
(eight projects) the slope rule stopped all 16 runs and saved about
35 % of the epochs. Where it had 131 or more (five projects) it stopped
5 of 10 runs and saved about 13 %; two of those projects were not
stopped in either run, and none of the 10 kept models scored below the
full run's.

On the 15 runs of the epoch study the slope rule stopped 8: none of the
four 160-epoch runs, and seven of the ten 320-epoch runs, each within
0.009 validation F1 of its later best. The 320-epoch run the old count
cut at epoch 105 ran to the end. The 800-epoch run was stopped at epoch
405, 0.067 validation F1 below the best it reached at epoch 655.

Limits:

- A run much longer than 320 epochs can be stopped on a long plateau
  that it would later have left: the 800-epoch run was. Nothing between
  320 and 800 epochs was replayed. Auto asks for at most 320 epochs at
  the default patches per image and for up to 500 below it, and the
  convergence extension is off by default.
- The rule was not replayed on runs of the default 80 epochs.
- The replayed series were scored on the monitoring subset as it was
  before the floor above was added.
- A run whose validation F1 stays at zero is stopped at epoch 50.
- Patience values other than 15 were not replayed on the 26 runs.
- A `min_epochs` below 50 no longer has any effect.
- The figures are epochs saved, not training time.

Code: [`segcore/training/train_phase_eval.py`](https://github.com/segmen-pixel/seg-studio/blob/main/packages/segcore/segcore/training/train_phase_eval.py)
(`update_slope_stop`, `monitor_subset_size`).

### 1e. Combo predictor retrained with the learning rate (2026-11)

The combo predictor (schema v7.0) is the v6 model retrained on a rebuilt
table: every sweep wave, one row per project × configuration × learning
rate × sweep protocol with repeated runs averaged, 10,151 rows over 35
projects. Two datasets that the 2026-07 table had counted twice under
different names are merged. The model now reads the learning rate and the
sweep protocol, and scores each candidate at the rate finding 1c gives it.
Leave-one-project-out, both retrained per fold on the same table:

| model | median gap to the project's best | within 0.05 | top-1 exact | Spearman |
|---|---:|---:|---:|---:|
| v6 configuration, without the learning rate | 0.0504 | 48.6% | 8.6% | 0.483 |
| v7, with the learning rate | 0.0479 | 51.4% | 20.0% | 0.525 |

For the choice auto-config acts on, the `stdc` width and distillation at
the rule's learning rate, no model, v6 or v7, was distinguishable from
always picking 128 channels without distillation: the differences were
0.002 to 0.005 F1, under the 0.02 to 0.03 run-to-run noise. The wider
model also costs more memory and inference time, which the predictor
does not weigh. See
[`auto_select_v6_combo_predictor.md`](auto_select_v6_combo_predictor.md) §2.4.

### 1f. Augmentation off for the end of the run

Augmentation (flips, quarter turns, shifts, brightness, contrast, noise)
lets a small training set stand for variation it does not hold. Taken
away for the last part of a run, it lowered the regions the model reports
where nothing is labelled ("off-label"), and more labelled regions were
found. Measured on 15 projects (3889 labelled regions in validation, 2096
in test), the 64-channel model with distillation under Auto's own
settings, three runs of each setting, the regions read as the product
reads them (its threshold and minimum area), means of the three runs:

| Setting | Val off-label | Val found | Test off-label | Test found | Time |
|---|---:|---:|---:|---:|---:|
| Early stop, augmentation to the end | 810 | 3022 | 366 | 1657 | 1.00 |
| Early stop, augmentation off at the stop | 765 | 3166 | 328 | 1723 | 1.17 |
| 320 epochs, augmentation to the end | 936 | 3167 | 425 | 1725 | 1.52 |
| 320 epochs, augmentation off after 240 | 739 | 3215 | 308 | 1726 | 1.53 |

Time is the training time against the first row. On test, each of the
three runs with the cut reported fewer off-label regions than each of
the three without it, in both pairs; on validation the three runs
overlap in the early-stop pair and do not in the 320-epoch pair. Every
run with the cut at the early stop found more labelled regions than
every run without it. Read without the threshold and the minimum area
(the raw argmax), the cut at the early stop took off-label regions from
1825 to 1370 on validation and from 1156 to 799 on test.

The fixed 320 epochs with the cut came out slightly ahead of the early
stop with it, for about 30 % more time. Auto-config takes the cut at the
early stop: it keeps the early stop (finding 1d) and costs about a sixth
more time than stopping there.

The rule (`segcore/training/augment_cut.py`): where the early stop would
end the run, the augmentation goes off and the run goes on for a third
of the epochs it has had, rounded up to a validation round, then ends;
the part without augmentation is then about a quarter of the run. A run
the early stop has not ended by three quarters of its epoch budget goes
without augmentation from there to the budget. After the cut the early
stop is not read again, the learning-rate schedule is unchanged, and the
checkpoint is still the best validation F1 of the whole run. Auto-config
turns it on for a single from-scratch run whose request left
`augment_off_at_stop` unset; a value sent either way is kept, and with
Auto-config off the run keeps its augmentation to the end.

Limits:

- One model family and 15 projects, three runs a setting. Two runs of
  the same settings differ by up to a third on single projects, so the
  result is about the totals, not about any one project.
- Fine-tunes from a checkpoint and iterative chains were not measured;
  they keep their augmentation to the end.
- Patch sampling is not augmentation and is not changed by the cut.

Code: `segcore/training/augment_cut.py`, the early-stop step of
`segcore/training/train.py`, and `_apply_augment_cut_rule` in
`apps/trainer_api/app/core/auto_orchestrator.py`.

## Empirical findings (not yet enforced in code)

The findings below are statistically robust but have not been turned into
code defaults yet — they live here as guidance for users who tune
manually and as a roadmap for future auto-config changes.

### 2. Capacity-aware learning rate

> Applied for `stdc` since 2026-11; see finding 1c for the rule and the
> four-rate evidence behind it.

The single most important hyperparameter we measured. Paired within-condition
F1 differences (same project, same arch, bc, distill, loss, fp, dw, cws —
only `lr` varies) at n=800+ pairs each:

| comparison | mean ΔF1 | Cohen's d | win / tie / loss |
|---|---|---|---|
| `lr=1e-3` vs `lr=1e-4` | **+0.048** | 0.41 (med) | 58% / 18% / 25% |
| `lr=1e-3` vs `lr=2e-4` | +0.019 | 0.20 (small) | 47% / 21% / 32% |
| `lr=2e-4` vs `lr=1e-4` | +0.033 | 0.39 (med) | 57% / 21% / 22% |

**But the effect reverses with model capacity** (same `lr=1e-3 vs 1e-4`
ΔF1, broken down by arch × base_channels):

| arch × bc | mean ΔF1 (1e-3 vs 1e-4) | direction |
|---|---|---|
| `simpleunet` bc=32 | **+0.179** | high-lr essential |
| `stdc` bc=32 | +0.079 | high-lr helpful |
| `simpleunet` bc=64 | +0.063 | high-lr helpful |
| `stdc` bc=64 | +0.009 | indifferent |
| `stdc` bc=128 | **-0.039** | **high-lr hurts** |

**Take-away.** "Default to `lr=1e-3`" is wrong for high-capacity models;
"default to `lr=1e-4`" is wrong for small models. Out of 35 projects with
full lr-triplet coverage, `1e-4` was the best lr for only 2; we recommend
dropping `1e-4` from sweeps entirely.

### 3. Architecture × base-channels Pareto front

Median F1 across all configs per arch × bc × distill bucket:

| arch | bc | distill | n | F1 median | F1 p90 |
|---|---|---|---|---|---|
| **stdc** | 128 | off | 805 | **0.819** | 0.911 |
| stdc | 64 | on | 788 | 0.811 | 0.901 |
| stdc | 64 | off | 827 | 0.809 | 0.906 |
| simpleunet | 64 | off | 749 | 0.793 | 0.908 |
| stdc | 32 | off | 849 | 0.763 | 0.878 |
| simpleunet | 32 | off | 749 | **0.690** | 0.873 |

**Take-aways.**
- `stdc bc128` is the production sweet-spot for 24 GB GPUs.
- `simpleunet bc32` is consistently the weakest baseline; remove from
  serious sweeps.

### 4. Distillation × learning rate are independent

The `lr=1e-3 vs 1e-4` effect is the same magnitude regardless of whether
DINOv2 distillation is on (n=198 pairs, ΔF1 = +0.025) or off (n=179
pairs, ΔF1 = +0.026). Auto-config can tune them separately.

### 5. Loss type depends on arch (stdc loves focal)

Paired within-condition `focal vs lovasz` (n=716 total):

| arch × bc | mean ΔF1 (focal − lovasz) |
|---|---|
| stdc × 128 | **+0.059** (focal strongly preferred) |
| stdc × 64 | +0.025 |
| simpleunet × 64 | +0.021 |
| stdc × 32 | +0.012 |
| simpleunet × 32 | −0.009 (lovasz slightly better) |

### 6. Convergence: large-image projects undershoot 80 epochs

Saturating-exponential fits (R² 0.90–0.97) to per-arch median curves
predict the F1 ceiling. Most groups are within 1pt of the ceiling at
epoch 80, with two caveats:

- **`stdc bc32`**: median gains another +0.8pt by epoch 200.

These observations drove the 2026-06 epoch rule by image width, which the
2026-11 training-volume budget (finding 1) replaced.

## What was *not* useful

- `num_train`, `num_val`, `fg_ratio`, `mean_fg_ratio_per_image`,
  `num_classes` — all uncorrelated with growth potential (|ρ| < 0.15)
  once `min_width` was in the model. This was about where the best
  epoch fell inside an 80-epoch run; the 2026-11 study measured gains
  past 80 epochs, where the training image count sets the volume.
- `class_weight_strength`, `dice_weight`, `fg_patch_prob` — within the
  ranges swept, paired diffs were within ±0.005 F1 across all
  comparisons. They likely matter at extreme values not swept here.

## 7. Per-axis best-hit distribution (2026-07-07 update, n=37)

The findings above look at *paired mean-F1 diffs* across sub-sweeps.
A complementary view — how often does each axis level actually **land
on the per-project best-F1 combo** — was computed on the wave1-6
unified table (12,362 rows, 37 projects) after `features_v2.json` was
rebuilt with all 26 scalar feature columns filled. This exposes three
values that the pre-existing defaults sat on but that win the
per-project best in <= 15% of projects:

| axis | value | best-hit | dominant target | best-hit |
|---|---|---:|---|---:|
| `fg_patch_prob` | `0.5` | 1/37 (3%) | `0.7` | **13/37** |
| `class_weight_strength` | `0.8` | 3/37 (8%) | `0.5` | **19/37** |
| `base_channels` | `64` | 5/37 (14%) | `128` | **29/37** |
| `patch_size` | any non-256 | 0/37 (0%) | `256` | **37/37** |

`base_channels=64` and `patch_size=256` were already the code
convention; the other three were nudged in the same update. See
[`apps/trainer_api/app/schemas.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/app/schemas.py)
and [`apps/trainer_ui/src/training/hooks/useTrainForm.ts`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_ui/src/training/hooks/useTrainForm.ts).

### Post-ML sanity rules (`AutoOrchestrator`)

`AutoOrchestrator._apply_evidence_based_sanity_rules` fires after the
recipe layer runs and nudges the three dominated values back to their
majority target. It fires whether the offending value came from a stale
saved config, an explicit user override, or an unusual ML pick — the
recipe layer's picks on other axes are untouched. Unit tests: [`apps/trainer_api/tests/test_auto_sanity_rules.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/tests/test_auto_sanity_rules.py).

### Loss tier revised: very-sparse FG now gets focal

The 2026-04-26 auto tier handed `lovasz` to every project with
`fg_ratio < 0.03` — which is most industrial-defect projects (median
fg_ratio across the 37-project library is 0.0026). That tier was set
from the pooled cross-project mean (`ce 0.825 > lovasz 0.819 > focal
0.784`), a lens that penalises focal for its bad cells across all
recipe combos. Comparing per-project mean F1 per loss (paired within
each project, |gain| > 0.01) inverts the ranking, and the result holds
on the wave1-4 table alone — i.e. it is not an artefact of wave6's
focal-heavy sampling:

| contrast (fg < 0.03, wave1-4 only) | wins | mean gain |
|---|---|---:|
| focal vs lovasz | **17 : 1** (17 tie) | **+0.026** |
| focal vs ce | 7 : 4 (24 tie) | +0.002 |
| lovasz vs ce (all fg) | 1 : 17 (19 tie) | −0.023 |

`TuningPolicy.LOSS_TYPE_VERY_SPARSE` is now `focal`; the dense/middle
default stays `ce` (only n=2 projects have fg ≥ 0.03 and both prefer
ce there). The wave4 instability pair (focal + cws=0.8) is not
reachable via auto — the cws tier hands out 0.5/0.3.

### Dynamic fg_patch_prob bounds aligned with sweep evidence

Training adjusts `fg_patch_prob` each epoch from validation P/R
balance (FP-heavy → more background patches, FN-heavy → more FG
patches). The adjuster's old bounds contradicted the sweep evidence in
both directions:

- **Cap was 0.90.** fp above 0.80 was never swept, and fp=0.8 already
  loses to fp=0.7 in paired per-project means (10:6, wave1-4). Above
  0.80 patches lose the background context needed to suppress false
  positives — a documented no-go. The cap is now **0.80**.
- **Floor was fg-tiered at 0.60/0.50/0.30**, locking sparse-FG
  projects (fg < 0.03 — most of the library) out of fp=0.3, which is
  the per-project best in about a third of them (0.3 beats 0.8 by
  9:2, beats 0.5 by 13:2 in the sparse tier on wave1-4). The floor is
  now a flat **0.30**.
- **Bug: the decrease branch dragged low values up.** `max(floor,
  old - step)` yanks a below-floor starting value (e.g. an explicit
  fp=0.3 with the old 0.60 floor) up to the floor through the branch
  whose purpose is to *decrease* it. Bounds now gate movement only —
  a value outside the range is left where the user put it.

fp=0.3 and fp=0.7 split the sparse tier almost exactly (5:7 with 23
ties), which is why this axis stays with the dynamic controller
rather than a static rule: the right value is project-specific, and
the controller now has the full evidence-backed range to find it.

### cws subdivision rule tested and rejected (2026-07-07)

The per-axis EDA left one open thread: within the sparse tier, the
0.3-vs-0.5 `class_weight_strength` split correlates with dataset
features (`class_imbalance_ratio` ρ = −0.33, `edge_canny_density`
ρ = +0.32, `num_active_classes` ρ = −0.28 on wave1-4, n = 37). We
tested whether a feature-threshold rule ("hand out 0.3 when …")
should replace the flat 0.5 default:

- Head-to-head is nearly all noise: 0.3 wins 7, 0.5 wins 10, and 20
  of 37 projects are within |ΔF1| ≤ 0.01.
- The best in-sample decision stump gains only +0.003 mean F1 — and
  that number is inflated by searching 9 features × ~37 thresholds.
- Leave-one-project-out, the stump's realised gain is **−0.0003**
  (16 projects up, 13 down), and the feature chosen per fold is
  unstable (`mean_width` 33/37 folds, the EDA-suggested
  `class_imbalance_ratio` only 2/37).

The correlations are real but too weak to act on at n = 37: a rule
would reshuffle projects by ±0.04 F1 with zero expected value. The
flat **0.5 default stands**; revisit only if a future wave sweeps cws
densely enough to give the stump a stable out-of-sample gain.

### Feature cache repaired

The pre-existing `features_v2.json` cache populated 12 of 26 scalar
columns; the remaining 14 (`fg_ratio`, `num_train`, `mean_width`,
`log_img_pixels`, `class_imbalance_ratio`, …) were silently
zero-filled. This crippled the two cross-interactions the model was
built around (`fp × fg_ratio` and `focal × class_imbalance`). Repairing
the cache from `prepared/dataset_stats.json` (fast path) and
`compute_basic_stats_fallback` (fallback for wave6-only projects) and
re-fitting `best_model_v6` on the wave1-6 table lifts LOPO metrics for
the regressor from top-5 hit 5.4% to 10.8% and close-within-0.05 from
43% to 51%.

## 8. Measured ranking (2026-11 update, n=25)

Since 0.10.0 Auto-config takes the model -- architecture, width, patch size
and distillation -- from a ranking that was measured, and no longer from the
learned predictor. Every project gets the same model: the first entry of the
table below, or, on a device other than CUDA, the first entry without
distillation.

**What was measured.** 25 industrial inspection projects that no predictor
here had seen were each trained with six models and four training recipes:
600 runs of 80 epochs at learning rate 5e-4, with the training code of
0.10.0. Every run was scored the same way: the whole validation set at full
resolution, 256-pixel windows at stride 128, foreground F1.

**A project's noise.** A score from a handful of validation images moves by
chance, so each project has a noise figure: the standard deviation of the F1
difference between two of its conditions when its validation images are
resampled with replacement. It ran from 0.006 to 0.125 across the projects,
and cells that were trained twice differed by 1.03 times it on median. A
difference smaller than a project's noise is a tie.

**The ranking.** For every project and recipe a model's loss is the best F1
among the six models minus its own, divided by the project's noise. The mean
is over the 100 project-recipe pairs.

| model (`<arch>_bc<width>_p<patch>_distill<On/Off>`) | mean loss, in noise | within the noise of the best |
|---|---|---|
| `stdc_bc64_p256_distillOn` | 0.81 | 65% |
| `stdc_bc64_p256_distillOff` | 1.35 | 58% |
| `stdc_bc128_p256_distillOff` | 1.76 | 42% |
| `stdc_bc32_p256_distillOff` | 2.00 | 38% |
| `simpleunet_bc64_p256_distillOff` | 2.60 | 29% |
| `simpleunet_bc32_p256_distillOff` | 4.43 | 17% |

The first two entries kept their places in all four recipes. The table is
`segcore.auto_select.measured_ranking.MEASURED_RANKING`.

**Against the learned predictor.** With the loss averaged over the recipes,
the first entry was within the noise of the project's best model on 17 of
the 25 projects. The schema v6.0 predictor, which chose the model through
0.9.13, picked such a model on 13. The v7.0 retrain of finding 1e, which is
the bundle now in `models/best_model_v6` and which no release chose the
model with, has not been measured this way; choosing among all 24
conditions it was within the noise of the best on 7 of the 25 projects, and
the v6.0 predictor on 5.

**Why the pick is not made per project.** A rebuilt predictor was tried
before settling on one pick for every project: 258 combinations of method
and feature set, and PLS, lasso, random forest, Gaussian process and
gradient boosting besides, over the statistics the app computes, mask
statistics recounted over every mask, and DINOv2 image features. Each was
scored on projects left out of the fit and compared with the same features
shuffled between projects. On these 25 projects the best combination gained
0.02 of a project's noise over the fixed pick, and shuffled features did as
well 83% of the time. Choosing a model from half of a project's own runs and
scoring it on the other half did not beat the fixed pick either (-0.23).
With the six models offered, which one wins changes too little from project
to project to be told from the images.

**What is still set per project.** Only the model is fixed. Batch size and
gradient accumulation, learning rate, the loss tier, Dice weight, foreground
patch share, class weights and the epoch budget are set from the project and
the device as the sections above describe.

**The predictor.** It stays in the package and answers a caller that asks
for it (`recommend_combo(..., method="predictor")`); the app does not ask.
The app therefore no longer extracts the per-image features the predictor
read (DINOv2 over sample images) before a run, and the training log names
the pick and the next two entries where it used to print a predicted F1 and
training time.

## Limitations

1. **n = 37 projects.** Decision-tree analysis past depth 2 overfits
   (LOOCV R² goes negative), so each rule here keeps to one or two
   thresholds.
2. **Private data and no public cross-check.** We can show aggregate
   statistics but cannot release the underlying images; readers cannot
   fully reproduce. The obvious public industrial-defect benchmarks
   (MVTec AD, DAGM) are research-only and license-incompatible with
   this project, so we have not validated the trends against an
   external dataset here.
3. **Single inspection regime.** All 37 projects are 2D defect
   localisation; the rules above may not transfer to 3D, video,
   medical, or natural-scene segmentation.
4. **Few projects past 80 epochs.** The 2026-07 sweep never trained past
   80 epochs, so the extrapolation in finding #6 is a model fit. The
   2026-11 epoch study went to ten times the default volume, but on eight
   projects of 58 to 244 training images; the epoch budget's cap rests on
   the largest of them.
5. **Rules measured apart.** The epoch study's longer schedules trained
   at 5e-4; the learning-rate sweep trained 80 epochs. The learning-rate
   rule and the 320-epoch budget have not been run together.
6. **One model for every project (section 8).** It is the best single
   pick measured on 25 projects, not the best model for each: on 8 of
   the 25 another of the six models was better by more than the
   project's noise. All six were measured on CUDA, at 256-pixel patches.

## How to opt in or out (`auto_mode`)

The recommendations above are enabled through a single `auto_mode` field
on the training request (ADR-005 Phase D). Set it in the training config
before starting a run:

| value | behaviour |
|---|---|
| `"recipe_only"` (default) | Auto-config on — arch/bc/patch/distill recommendations, the learning rate by model width while it is the default 5e-4 (finding 1c), and the epoch budget while the epoch count is the default 80 or unset (finding 1) |
| `"off"` | Nothing runs — the values in the request body are used verbatim |

The former `"full"` mode (automatic donor warm-start from a similar past
project) was retired as a product decision (ADR-005 addendum), and the
similarity library it drew on was removed in 0.9.9 -- see CHANGELOG. Stale
requests sending `"full"` coerce to `"recipe_only"`.

The legacy toggle `auto_config` is still honoured when explicitly
present in the request body and wins over `auto_mode`; the legacy
`auto_select` field is accepted but ignored (its donor behaviour is
gone). This is the pre-Phase-D backward-compat window; the legacy
fields are marked for removal in v1.0.0.

Unknown or mistyped `auto_mode` values silently coerce to
`"recipe_only"` — a noisy failure was tempting but a mistyped mode
should not brick a training run.

## Reproducibility

- Auto-config code: [`apps/trainer_api/app/core/auto_select_utils.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/app/core/auto_select_utils.py)
- Unit tests for the epoch budget: [`apps/trainer_api/tests/test_recommend_scratch_epochs.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/tests/test_recommend_scratch_epochs.py),
  [`apps/trainer_api/tests/test_apply_auto_select_epochs_writeback.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/tests/test_apply_auto_select_epochs_writeback.py)
- Unit tests for the learning-rate rule: [`packages/segcore/tests/test_lr_rule.py`](https://github.com/segmen-pixel/seg-studio/blob/main/packages/segcore/tests/test_lr_rule.py),
  [`apps/trainer_api/tests/test_auto_lr_rule.py`](https://github.com/segmen-pixel/seg-studio/blob/main/apps/trainer_api/tests/test_auto_lr_rule.py)
- Unit tests for the slope-based early stop and the monitoring floor: [`packages/segcore/tests/test_slope_early_stop.py`](https://github.com/segmen-pixel/seg-studio/blob/main/packages/segcore/tests/test_slope_early_stop.py)
- Sweep harness (research): `scripts/research/ablation_sweep_wave4.py` (private dev repo)
- `scripts/cli_train.py` runs the same training recipe on any existing
  Seg-Studio project (`--arch`, `--base-channels`, `--loss` options), so
  users can verify the architecture ordering on their own
  data. No third-party dataset is bundled.

## Changelog

- 2026-11-19 — Section 8 added. Auto-config recommends the model from a
  ranking measured on 25 further projects (600 runs); the learned
  predictor stays in the package for callers that ask for it.
- 2026-11-11 — Findings 1 to 1e. The epoch budget is sized by training
  volume (four times the default for small projects) and acts on the
  default epoch count the screen sends; the learning rate is set by
  `stdc` width; the cosine anneals to zero, which leaves the convergence
  extension off by default; early stopping follows the slope of
  validation F1 and monitoring scores at least 16 validation images; the
  combo predictor is retrained with the learning rate on a rebuilt table
  (schema v7.0).
- 2026-07-07 — Section 7 added. Per-project best-hit distributions
  computed on the wave1-6 unified table after `features_v2.json` was
  rebuilt with 26/26 scalar columns. Defaults updated for `arch`,
  `fg_patch_prob`, `class_weight_strength`, `base_channels`,
  `useDinov2` (distill); `best_model_v6` refreshed with full-feature
  cache + wave1-6; post-ML sanity rules added to `AutoOrchestrator`;
  auto loss tier for very-sparse FG revised lovasz → focal (17:1 on
  bias-free wave1-4 paired means).
- 2026-06-25 — Initial document. Wave6 sweep 79% complete (6,308 unique
  cells); statistics above are from this checkpoint. Numbers will be
  refreshed at sweep completion (expected mid-July).
