# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""End-to-end golden-run regression for segcore.training.train().

The pre-OSS refactoring decomposes train.py while promising numerically
identical behavior. This test pins the FULL pipeline — dataset build,
training loop (incl. dynamic epoch extension), evaluation, threshold
search, per-image metrics, artifact writing — with a tiny deterministic
CPU run: fixed seeds + fixed synthetic data -> the scrubbed contents of
metrics.json and per_image_metrics.json must match the committed golden
fixture.

The fixture is machine/env-pinned (CPU float32 on the machine that
generated it). If the environment legitimately changes (torch upgrade),
delete the fixture and re-run twice to regenerate and verify.

Fixture extended 2026-12-01: ``min_area_calibration`` gains ``f1_only`` and an
``ng_images_flagged`` count for every size tried (min_area_calibration.py):
16 entries, all of them counts. They come from a run on a torch 2.11 build,
where this test reproduces every other entry of the fixture but ``loss``
(1.46007869 there against 1.46032473). The 515 entries the fixture had are
untouched, the entries ``min_area_calibration`` already had came out the same,
and the size chosen (5) did not move. The fixture stays pinned to torch 2.6 on
the CPU.

Fixture regenerated 2026-11-25: the validation scores in metrics.json are
measured with the saved best model and not with the last epoch's weights
(the report pass in train.py). Ten of the fixture's 515 entries moved --
F1_val 0.15466667 -> 0.17122683, mIoU_val, the four per-class values of
class 1 and the four confusion-matrix cells -- and the other 505 are the same
to the last digit, loss, best_F1_val, best_epoch and optimal_threshold among
them. Regenerated in the torch 2.6 CPU environment the fixture is pinned to.

Fixture regenerated 2026-11-19 (second time, same day): the search under
``fg_prob`` starts at 0.5 and not at 0.20
(metrics_threshold.FG_PROB_THRESHOLD_FLOOR). What moved is again what hangs
off the search: f1_curve and pro_curve (25 candidates where there were 40),
aupro's fpr_max, operating_points, optimal_threshold 0.2 -> 0.5 with its F1,
and min_area_calibration and the per-image numbers, which are measured at the
run's threshold. loss, F1_val, mIoU_val, best_F1_val, best_epoch and the
optimized stride are the same to the last digit. Regenerated in the same torch
2.6 CPU environment; there the change gave 105 differing entries against the
previous fixture, all of the kinds above.

Fixture regenerated 2026-11-19: a new run searches its inference threshold
under ``fg_prob`` (prediction_rules.THRESHOLD_RULES), from 0.20 up. What moved
is what hangs off the search and the threshold it ships: f1_curve and pro_curve
(40 candidates where there were 49), aupro, operating_points, optimal_threshold
0.02 -> 0.2 with its F1, the new threshold_rule key, and min_area_calibration
and the per-image numbers, which are measured at the run's threshold. Nothing
the training produced moved -- loss, F1_val, mIoU_val, best_F1_val, best_epoch
and the optimized stride are the same to the last digit -- which is the check
that the rule changes the decision and not the weights. Regenerated in the
torch 2.6 CPU environment the fixture is pinned to; there the change gave 100
differing entries against the previous fixture, all of the kinds above.

Fixture regenerated 2026-11-18: a patch run trains at its patch size
(segcore ``model_input_size``). This run's 32-pixel patches used to be resized
to the 64-pixel input_size before the network, while the sliding window fed it
32-pixel windows unresized, so it learned at twice the scale it was scored at.
It now trains at 32, and every trained number moves. The regeneration also
brings in ``min_area_calibration``, which metrics.json has carried since
2026-11-05 without the fixture following. It was regenerated with torch 2.6 on
the CPU: with that environment the previous fixture matched to the last digit
apart from that one missing key, so it is the environment the fixture is
pinned to.

Fixture regenerated 2026-08-27: the sliding-window stride is chosen on
precision rather than macro F1. What a coarse stride costs is false positives
-- fewer overlapping windows are averaged, the seams go unblended and speckle
survives the threshold -- and F1 halves that signal by averaging it against a
recall the stride does not move. A fine stride that removed every
false-positive region at unchanged recall moved F1 by only half as much as
precision, and judged on F1 the coarse stride shipped.

The fixture moves because the toy run picks a different stride under the new
rule: sw_stride_optimized 16 -> 24 (coarser here -- on eight synthetic images
the coarse stride is the more precise one), which carries optimal_threshold
0.6 -> 0.82 and the 367 sweep values that hang off it (f1_curve 144, pro_curve
113, aupro, ece, operating_points). F1_val and mIoU_val do not move.

Fixture regenerated 2026-08-25: the threshold sweep now also reports the
precision and recall the macro F1 is made of, the defect-level recall that
rides along on PRO's coverage fractions, and the named operating points
(balanced / recall-first / precision-first) derived from those curves. Purely
additive: the regeneration diff was 246 "present on one side only" entries --
f1_curve 49x2 + pro_curve 49x3 + operating_points -- and not one existing
number moved, which is the check that the new keys are read-only passengers on
stats that were already being accumulated.

Fixture regenerated 2026-07-26: every supervised loss now applies the
per-sample weight. That required dice_loss and tversky_loss to reduce per sample
((2, 3)) rather than pooling the batch ((0, 2, 3)), and deep_supervision_loss to
average CE per sample. A batch-pooled Dice is not the mean of the per-image
Dices, so the training loss -- and with it the weights -- move for EVERY run,
not only for runs that use a weight.

Fixture regenerated 2026-07-25 (second time, same day): the Tversky defaults
were transposed back to the recall-biased pair the loss's own docstring and
signature specify (alpha=0.3 on false positives, beta=0.7 on false negatives);
every config layer had shipped alpha=0.7 / beta=0.3. tversky_weight defaults to
1.0, so this term is active in every step and the golden run's WEIGHTS change --
unlike the first regeneration below, this moves real metrics (F1_val,
best_F1_val, best_mIoU_val, confusion_matrix_val) and not just reported
confidences. The threshold sweep also now scores every candidate over a class
set fixed by gt_present_classes, which moves f1_curve, optimal_threshold and ece.

Fixture regenerated 2026-07-25: the sliding-window blend stopped dividing by
``max(sum(w), 1.0)`` and started dividing by the true summed Gaussian weight
(see ``blend_accumulated_probs``). Only the reported confidences moved --
``fg_conf_at_gt``, ``mean_fg_conf_at_gt`` and ``fp_conf_mass`` rose by
1.4-1.55x, which is the dilution the old floor was applying. Not one tp/fp/fn,
F1, precision, recall, IoU or mIoU changed, because the floor scaled every
class channel by the same factor and argmax cannot see that. The previous
values in this fixture were the diluted ones.

Runtime is ~5 s on CPU, cheap enough to keep in the default suite so
every refactor commit exercises it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from segcore.training.train import train
from segcore.training.train_config import TrainConfig

# The committed fixture is machine/env-pinned (see module docstring): it was
# generated on the Windows dev box, and cross-platform float differences
# (BLAS kernels, epoch selection) produce legitimate drift on other OSes.
pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="golden fixture is machine/env-pinned to the Windows dev box; "
    "delete the fixture and re-run twice to regenerate on this platform",
)

FIXTURE = Path(__file__).parent / "fixtures" / "golden_run_summary.json"
RTOL = 1e-6
ATOL = 1e-8

NORMALIZE = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

# Keys whose values are inherently unstable between runs (timings, temp paths).
_VOLATILE = ("time", "duration", "sec", "path", "dir", "date", "host", "speed")


def _build_prepared(root: Path) -> Path:
    prepared = root / "prepared"
    (prepared / "images").mkdir(parents=True)
    (prepared / "masks").mkdir(parents=True)
    (prepared / "splits").mkdir(parents=True)
    rng = np.random.default_rng(20260703)
    ids = [f"g_{i:02d}" for i in range(6)]
    for i, stem in enumerate(ids):
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(img, "RGB").save(prepared / "images" / f"{stem}.png")
        mask = np.zeros((64, 64), dtype=np.uint8)
        y0, x0 = 4 + 4 * i, 3 + 3 * i
        mask[y0 : y0 + 20, x0 : x0 + 20] = 1
        Image.fromarray(mask, "L").save(prepared / "masks" / f"{stem}.png")
    (prepared / "splits" / "train.txt").write_text("\n".join(ids[:4]) + "\n")
    (prepared / "splits" / "val.txt").write_text("\n".join(ids[4:]) + "\n")
    return prepared


def _make_config() -> TrainConfig:
    return TrainConfig(
        input_size=[64, 64],
        output_stride=2,
        epochs=3,  # auto_epochs extends this to 9 — pins the extension path too
        # The extension needs a learning-rate floor above zero; the default
        # has been 0 since 2026-11, so the historical 0.1 is set here to keep
        # the extension path pinned.
        lr_final_factor=0.1,
        batch_size=2,
        lr=1e-3,
        ignore_index=255,
        normalize=NORMALIZE,
        arch="simpleunet",
        base_channels=8,
        patch_size=32,
        sw_stride=24,
        patches_per_image=2,
        fg_patch_prob=0.7,
        augment_enabled=False,
        use_class_weights=True,
        early_stopping_patience=10,
        min_epochs=1,
        device="cpu",
        active_class_ids=[0, 1],
    )


def _scrub(obj):
    if isinstance(obj, dict):
        return {
            k: _scrub(v)
            for k, v in sorted(obj.items())
            if not any(t in k.lower() for t in _VOLATILE)
        }
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 8)
    return obj


def _diff(a, b, path=""):
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: present on one side only")
            else:
                diffs += _diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: len {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diffs += _diff(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL):
            diffs.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def test_golden_training_run(tmp_path):
    torch.manual_seed(1234)
    np.random.seed(1234)

    prepared = _build_prepared(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    train(prepared, run_dir, 2, _make_config(), lambda s: None, lambda: False)

    produced = {f.name for f in run_dir.iterdir()}
    assert {"metrics.json", "model.pt", "per_image_metrics.json"} <= produced

    summary = {
        name: _scrub(json.loads((run_dir / name).read_text(encoding="utf-8")))
        for name in ("metrics.json", "per_image_metrics.json")
    }

    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    if not FIXTURE.exists():
        FIXTURE.write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
        pytest.skip(f"Golden fixture created: {FIXTURE.name}. Re-run to verify.")

    golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
    diffs = _diff(summary, golden)
    assert not diffs, (
        f"train() output drifted from golden ({len(diffs)} diffs):\n"
        + "\n".join(diffs[:15])
    )
