# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""RF-DETR-Seg fine-tune wrapper for instance-mode training.

Runs inside the training child process. rfdetr is imported lazily with an
install hint (same pattern as the OpenVINO backend) so environments without
the dependency fail with a clear message instead of an import crash.

Writes into the run dir:
  rfdetr/                  — checkpoints + lightning metrics.csv
  metrics.json             — translated metrics for the UI
  instance_inference.json  — checkpoint / threshold / dedup contract for predict
"""
from __future__ import annotations

import contextlib
import csv
import gc
import json
import math
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..training.metrics_threshold import build_operating_points
from .count import count_instances_by_class, kept_instances_by_class
from .match import match_to_labels


def _write_json_atomic(path: Path, data: Any, **dump_kwargs) -> None:
    """Write JSON via a temp file + os.replace so readers never see partials."""
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, **dump_kwargs)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

# RF-DETR-Seg checkpoints are Apache-2.0 across all Seg sizes (license
# trail: dev commit 2dd655b, verified against the upstream repo 2026-07-20).
# The non-Seg large detection variants and the "plus"-tier models are under
# a more restrictive (non-Apache) license and are deliberately NOT mapped
# here — do not add them without re-running the license check.
# "nano" is no longer offered for new training (trainer_api's
# INSTANCE_MODEL_SIZES) but stays mapped so checkpoints from earlier runs
# remain loadable for prediction and export.
_MODEL_CLASSES = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
}

#: The square input each size takes. Composition uses it as the patch size so a
#: composed canvas is already the model's input and nothing is resized away;
#: sliding-window inference tiles at the same size, so the object reaches the
#: model at the size the camera gave it in both.
#:
#: Fallback only. The live value comes from the SDK's own config (see
#: model_resolution) because this copy drifted: it claimed 384 for nano, which
#: takes 312, and 432 for large, which takes 504. Composition doubles this
#: number, so a wrong entry silently breaks the one invariant the patch mode
#: exists to hold -- that the canvas is the model's input and the object
#: reaches it at capture scale. `large` is selectable, so that one shipped.
_MODEL_RESOLUTION = {
    "nano": 312,
    "small": 384,
    "medium": 432,
    "large": 504,
}


def model_resolution(model_size: str) -> int:
    """Input size of *model_size*, read from the SDK when it is importable.

    Building the config is cheap -- it is a plain settings object, no weights
    are loaded -- so the authoritative number is available at the one moment
    it matters. The table above is the answer when rfdetr is absent, which is
    every environment that never installed the instance extra.
    """
    key = str(model_size).lower()
    name = _MODEL_CLASSES.get(key)
    if name is not None:
        try:
            import rfdetr.config as _rf_config

            return int(getattr(_rf_config, f"{name}Config")().resolution)
        except Exception:
            pass
    return int(_MODEL_RESOLUTION.get(key, 432))
_THRESHOLD_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
_DEDUP_IOU = 0.7
#: Epochs between COCO evaluations during the fine-tune.
#:
#: An evaluation is a pass over the whole validation split through the trained
#: weights and a second one through the EMA weights, so both metric families
#: can be logged (eval_base_model, in train_instance). Semantic runs already
#: evaluate on a 5-epoch cadence and nothing here asked for a finer one. On
#: the epochs between, rfdetr does not run its validation loop at all.
#:
#: The trade is checkpoint granularity. BestModelCallback is a no-op on an
#: epoch whose evaluation was skipped, so the best checkpoint is chosen among
#: evaluated epochs only, and a run stopped before the first one has nothing
#: to keep (write_run_contract reports that instead of raising). The final
#: epoch always evaluates.
_EVAL_INTERVAL = 5


#: How far a label's box may sit from the object it frames once the training
#: pipeline has resized and cropped the two, in pixels of the model input.
#: Measured with label_box_drift: 0.06 on rfdetr 1.13.2 where the boxes are the
#: labels' own and 0.94 where the crop has put the bounds of a resized mask in
#: their place; 0.24 on rfdetr 1.8.3, whose resize does not antialias.
_BOX_DRIFT_PX = 0.4

#: Times the test picture goes through the pipeline for one measurement. Each
#: takes the crop or not on the toss of a coin, so sixteen with no crop among
#: them do not happen.
_BOX_DRIFT_DRAWS = 16


def label_box_drift(coco_module: Any, resolution: int = 384,
                    draws: int = _BOX_DRIFT_DRAWS) -> float:
    """The farthest a training target's box lands from its object, in input pixels.

    White rectangles on black, each labelled with itself, go through rfdetr's
    own dataset and training transforms *draws* times. Each time the edges of
    every rectangle well inside the frame are read off the transformed picture
    -- from the sum and the centre of the bright run along the row and along
    the column through its middle, so to a fraction of a pixel -- and set
    against the transformed box.

    The random generators are put back as they were found: a check made before
    a fit must not change what the fit goes on to draw.
    """
    import random
    import warnings

    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    side = 2 * resolution
    image = Image.new("RGB", (side, side), (0, 0, 0))
    pen = ImageDraw.Draw(image)
    labels = []
    for row, top in enumerate(range(48, side - 96, 112)):
        for col, left in enumerate(range(48, side - 96, 112)):
            # Sizes and offsets that differ from one rectangle to the next,
            # odd and even both, so no one rounding suits them all.
            w, h = 23 + 5 * ((row + 2 * col) % 5), 22 + 7 * ((2 * row + col) % 4)
            x, y = left + (3 * row + col) % 11, top + (row + 5 * col) % 13
            pen.rectangle([x, y, x + w - 1, y + h - 1], fill=(255, 255, 255))
            labels.append((x, y, w, h))
    manifest = {
        "images": [{"id": 1, "file_name": "a.png", "width": side, "height": side}],
        "categories": [{"id": 1, "name": "object", "supercategory": "none"}],
        "annotations": [
            {"id": i + 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h],
             "area": w * h, "iscrowd": 0,
             "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]}
            for i, (x, y, w, h) in enumerate(labels)],
    }

    def seen(profile, lo: int, hi: int):
        """Where the bright run inside [lo, hi) starts and ends (pixel i spans i..i+1)."""
        part = profile[lo:hi]
        total = float(part.sum())
        if total < 3:
            return None
        centre = float((part * (np.arange(lo, hi) + 0.5)).sum()) / total
        return centre - total / 2, centre + total / 2

    worst = 0.0
    measured = 0
    states = random.getstate(), torch.get_rng_state()
    try:
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image.save(os.path.join(folder, "a.png"))
            ann = os.path.join(folder, "_annotations.coco.json")
            with open(ann, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh)
            transforms = coco_module.make_coco_transforms_square_div_64(
                "train", resolution, multi_scale=False)
            dataset = coco_module.CocoDetection(folder, ann, transforms=transforms,
                                                include_masks=True)
            torch.manual_seed(0)
            for _ in range(draws):
                picture, target = dataset[0]
                grey = picture.float().mean(0).numpy()
                grey = (grey - grey.min()) / max(float(grey.max() - grey.min()), 1e-9)
                h, w = grey.shape
                cx, cy, bw, bh = (target["boxes"].float().numpy().reshape(-1, 4) * [w, h, w, h]).T
                for x0, y0, x1, y1 in zip(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2,
                                          strict=True):
                    if min(x0, y0) < 8 or x1 > w - 8 or y1 > h - 8 or min(x1 - x0, y1 - y0) < 6:
                        continue
                    across = seen(grey[int((y0 + y1) / 2), :], max(0, int(x0) - 6), min(w, int(x1) + 7))
                    down = seen(grey[:, int((x0 + x1) / 2)], max(0, int(y0) - 6), min(h, int(y1) + 7))
                    if across is None or down is None:
                        continue
                    measured += 1
                    worst = max(worst, abs(x0 - across[0]), abs(x1 - across[1]),
                                abs(y0 - down[0]), abs(y1 - down[1]))
    finally:
        random.setstate(states[0])
        torch.set_rng_state(states[1])
    if not measured:
        raise RuntimeError("no box of the test picture came through the training pipeline")
    return worst


def _keep_label_boxes(log_fn: Callable[[str], None], coco_module: Any = None) -> bool:
    """Leave each object the box its label gives it through the training crop.

    rfdetr's training pipeline reaches the model input one of two ways, picked
    at random for every sample: a plain resize, or a resize, a random crop and
    a second resize, which is where its variation in scale comes from. On the
    second way the crop replaces the box of every object that has a mask with
    the bounds of that mask. That tightens the box of an object the crop has
    cut, and it is done to the objects it has not cut as well. The mask has
    been through a nearest-neighbour resize by then, so its bounds lie on
    whole pixels of an in-between size and, on average, half of one to the
    lower right of the object: label_box_drift finds boxes up to 0.94 px off
    in the model input, where the label's own box scaled along with the
    picture stays within 0.06. A detector learns the boxes it is shown.

    So the crop is told to keep the boxes it is handed. The switch is its own
    (recompute_boxes_from_masks, which the SDK turns off itself on its GPU
    augmentation path), and with it off an object the crop cuts keeps its
    label's box clipped to the crop, as under rfdetr 1.8. It is set in this
    process only, by wrapping the function that builds the resize step, and
    only when label_box_drift shows both halves of the case: that the boxes
    are off as the SDK ships, and that they are not with the switch off. An
    SDK that keeps them itself is left alone and nothing is said; one this
    does not work on is left alone and the run says so.

    True when the switch was set here.
    """
    import inspect

    if coco_module is None:
        import rfdetr.datasets.coco as coco_module
    name = "_build_train_resize_transforms"
    original = getattr(coco_module, name, None)
    if getattr(original, "_keeps_label_boxes", False):
        return True
    wrapped = False
    try:
        if label_box_drift(coco_module) <= _BOX_DRIFT_PX:
            return False
        if (original is None
                or "recompute_boxes_from_masks" not in inspect.signature(original).parameters):
            problem = "its resize step is not the one this was written against"
        else:
            def _build_train_resize_transforms(*args, **kwargs):
                kwargs["recompute_boxes_from_masks"] = False
                return original(*args, **kwargs)

            _build_train_resize_transforms._keeps_label_boxes = True  # type: ignore[attr-defined]
            _build_train_resize_transforms.__doc__ = original.__doc__
            setattr(coco_module, name, _build_train_resize_transforms)
            wrapped = True
            kept = label_box_drift(coco_module)
            problem = None if kept <= _BOX_DRIFT_PX else f"boxes still land {kept:.2f} px off"
    except Exception as exc:  # an API that moved is a reason to leave it alone
        problem = f"{type(exc).__name__}: {exc}"
    if problem is None:
        return True
    if wrapped:
        setattr(coco_module, name, original)
    log_fn(f"[instance] NOTE: label boxes go through the training crop as the SDK ships "
           f"({problem}); the boxes of small objects are learned less exactly\n")
    return False


#: CPU threads torch keeps for itself while RF-DETR trains. The GPU does the
#: training; the process's own CPU work is launching kernels and waiting on
#: them, and a large OpenMP pool only spins against the DataLoader workers for
#: the cores. Measured on a 16-core / 24-thread machine (RTX 3090, small,
#: 1280x960 composites): with all 24 the process used 16-20 cores and a
#: non-evaluated epoch took 18.1 s; with 4 it used about 3 and took 16.7 s.
_FIT_CPU_THREADS = 4


@contextlib.contextmanager
def _fit_cpu_threads(log_fn: Callable[[str], None]):
    """Hold torch to _FIT_CPU_THREADS during the fit, then give the rest back.

    Calibration runs after the fit in the same process and does its mask work
    on the CPU, so the original count is restored rather than left lowered.
    """
    import torch

    before = torch.get_num_threads()
    want = max(1, min(_FIT_CPU_THREADS, os.cpu_count() or 1, before))
    if want < before:
        torch.set_num_threads(want)
        log_fn(f"[instance] torch CPU threads while fitting: {want} of {before}\n")
    try:
        yield want
    finally:
        torch.set_num_threads(before)
# Calibration evaluates the threshold grid against every prediction's masks;
# on full-resolution photos the pairwise mask-IoU dedup dominates wall time
# (tens of minutes on 16MP sources). IoU is scale-invariant for blob-sized
# masks, so calibration shrinks them to this bound first (measured: identical
# counts, minutes -> seconds).
_CALIB_MASK_MAX_SIDE = 1024


def shrink_masks_for_iou(masks: list, max_side: int = _CALIB_MASK_MAX_SIDE) -> list:
    """Downscale binary masks (nearest) so their long side is <= max_side.

    Only IoU *ratios* between the masks are consumed downstream, so scaling
    every mask identically preserves dedup and count decisions.
    """
    if not masks:
        return masks
    import cv2
    import numpy as np

    h, w = masks[0].shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return masks
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return [
        cv2.resize(np.asarray(m).astype("uint8"), (nw, nh),
                   interpolation=cv2.INTER_NEAREST).astype(bool)
        for m in masks
    ]


def loader_steps_per_epoch(dataset_dir: Path, batch_size: int) -> int | None:
    """Batches the train loader yields per epoch, or None when unreadable.

    Counted from the COCO manifest the composer just wrote, because that is
    the population the loader iterates. Only used to cap worker count, so an
    unreadable manifest degrades to "do not cap" rather than failing.
    """
    if batch_size <= 0:
        return None
    try:
        with open(dataset_dir / "train" / "_annotations.coco.json",
                  encoding="utf-8") as fh:
            images = json.load(fh).get("images") or []
    except (OSError, ValueError, AttributeError):
        return None
    if not images:
        return None
    return max(1, math.ceil(len(images) / batch_size))


def plan_num_workers(steps_per_epoch: int | None = None) -> tuple[int, list[str]]:
    """DataLoader workers for the rfdetr fine-tune, sized against this host.

    Returns ``(num_workers, reasoning)``. The count itself is decided by
    ``runtime.plan_instance_workers``, which sits in the same module as the
    semantic path's planner so both DataLoader sizing policies stay in one
    auditable place and both answer against measured host resources -- a
    constant here would be tuned to whichever machine the author had.

    Escape hatches, in priority order, matching the semantic path:
      ``SEG_INSTANCE_NUM_WORKERS=<n>``  use exactly n (0 disables workers)
      ``SEG_DISABLE_AUTO_PLAN=1``       skip planning, use 0

    Verified 2026-07-23: workers>0 is safe in a fresh training process. The
    crash that once justified a hard 0 came from calling train() twice in
    one process, which this path cannot do -- the subprocess entry point
    (trainer_api's _instance_train_subprocess_worker) calls train_instance
    once and exits.

    Measured 2026-08-19 on the reference box, identical config across arms:
    66.5 s/epoch at 0 workers, 57.9 s at 2, 59.1 s at 4 (-13% at the knee).
    The remaining wall time is main-thread bound, not decode bound, which is
    why the planner's ceiling is low rather than "as many as fit".
    """
    raw = os.environ.get("SEG_INSTANCE_NUM_WORKERS", "").strip()
    if raw:
        try:
            n = max(0, int(raw))
        except ValueError:
            return 0, [f"workers: SEG_INSTANCE_NUM_WORKERS={raw!r} is not an "
                       f"integer -> 0"]
        return n, [f"workers: SEG_INSTANCE_NUM_WORKERS={raw!r} -> {n}"]

    if os.environ.get("SEG_DISABLE_AUTO_PLAN") == "1":
        return 0, ["workers: SEG_DISABLE_AUTO_PLAN=1 -> 0"]

    try:
        from ..runtime import ProcessRegistry, plan_instance_workers, probe_host

        host = probe_host()
        try:
            peers = ProcessRegistry().others_total_ram()
        except Exception:
            peers = 0
        return plan_instance_workers(host, steps_per_epoch=steps_per_epoch,
                                     peers_ram_bytes=peers)
    except Exception as exc:  # pragma: no cover - host-dependent
        # The plan is an optimisation; never let probing failure stop a run.
        return 0, [f"workers: host probe failed ({type(exc).__name__}: {exc})"
                   f" -> 0"]


def _load_model_class(model_size: str):
    name = _MODEL_CLASSES.get(model_size)
    if name is None:
        raise ValueError(f"unknown instance_model_size: {model_size!r}")
    try:
        import rfdetr
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "rfdetr is not installed. Instance-mode training requires it: "
            "pip install \"rfdetr[train]\""
        ) from exc
    return getattr(rfdetr, name)


def amp_train_kwargs(device: str | None) -> dict[str, Any]:
    """What rfdetr's train() is told about mixed precision, from the shared policy.

    Left alone, rfdetr trains under autocast: bf16 where the card has it
    natively, fp16 on anything below Ampere -- and the second is exactly the
    combination segcore.training.amp_policy exists to keep away from this
    project's models. Where the policy says no, ``amp_dtype=None`` turns
    autocast off. Where it says yes the SDK's own choice stands; the two draw
    the line at the same place (compute capability 8), so that choice is bf16.

    Measured on a GTX 1650 Max-Q (Turing, cc 7.5), RF-DETR-Seg nano over the
    same composed dataset at batch 2 / grad_accum 8: one epoch took 8.8 min
    under fp16 autocast and 4.0 min with it off. The correctness half weighs
    more than the speed -- on the semantic side the same card returns all-NaN
    logits under fp16 autocast once a forward batch reaches four.

    Training is all this touches: predict() and the exports run in fp32
    whatever the card.
    """
    import torch

    from segcore.training.amp_policy import amp_supported

    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return {} if amp_supported(resolved) else {"amp_dtype": None}


def build_model(model_size: str, **kwargs):
    """An rfdetr model by size name; *kwargs* are the SDK's own."""
    return _load_model_class(model_size)(**kwargs)


#: What rfdetr ranks a segmentation run by (rfdetr.training.trainer): the
#: trained weights' segm mAP and the EMA weights'. Its BestModelCallback keeps
#: the best of each and ships the EMA one only when it is strictly higher
#: (checkpoint_best_total, the checkpoint this module uses); its early
#: stopping watches the higher of the two.
_SEGM_MAP = "val/segm_mAP_50_95"
_EMA_SEGM_MAP = "val/ema_segm_mAP_50_95"


def _csv_num(row: dict, key: str) -> float | None:
    """A metrics.csv cell as a float; None when absent, empty, bad or NaN."""
    raw = row.get(key)
    try:
        val = float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return None if val is None or math.isnan(val) else val


def _parse_metrics_csv(csv_path: Path) -> dict[str, Any]:
    """The shipped checkpoint's validation metrics, chosen as rfdetr chooses it.

    The best trained-weights epoch and the best EMA epoch are tracked apart,
    and the EMA one wins only when strictly higher -- BestModelCallback's rule
    for checkpoint_best_total. Reading the trained weights' column alone
    reported another model than the one shipped: 0.877 at epoch 25, when the
    run kept the EMA weights' 0.881 from epoch 15.

    Every value comes from the winner's own columns. rfdetr logs F1 for the
    trained weights only, so F1_val is None when the EMA weights win rather
    than another model's number.
    """
    if not csv_path.exists():
        return {}
    best_trained: tuple[float, dict] | None = None
    best_ema: tuple[float, dict] | None = None
    last_epoch = 0
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                last_epoch = max(last_epoch, int(float(row.get("epoch") or 0)))
            except (TypeError, ValueError):
                continue
            m = _csv_num(row, _SEGM_MAP)
            if m is not None and (best_trained is None or m > best_trained[0]):
                best_trained = (m, row)
            e = _csv_num(row, _EMA_SEGM_MAP)
            if e is not None and (best_ema is None or e > best_ema[0]):
                best_ema = (e, row)
    if best_trained is None and best_ema is None:
        return {"epochs_effective": last_epoch + 1}
    use_ema = best_ema is not None and (best_trained is None or best_ema[0] > best_trained[0])
    value, row = best_ema if use_ema else best_trained  # type: ignore[misc]
    pre = "val/ema_" if use_ema else "val/"
    return {
        "segm_mAP_50_95_val": value,
        "segm_mAP_50_val": _csv_num(row, pre + "segm_mAP_50"),
        "mAP_50_95_val": _csv_num(row, pre + "mAP_50_95"),
        "AR_val": _csv_num(row, pre + "mAR"),
        "F1_val": None if use_ema else _csv_num(row, "val/F1"),
        "best_epoch": int(float(row.get("epoch") or 0)),
        "best_weights": "ema" if use_ema else "trained",
        "segm_mAP_50_95_val_trained": best_trained[0] if best_trained else None,
        "segm_mAP_50_95_val_ema": best_ema[0] if best_ema else None,
        "epochs_effective": last_epoch + 1,
    }


def read_epoch_val_metrics(
    csv_path: Path, after_epoch: int = -1,
) -> list[dict[str, Any]]:
    """Per-epoch validation rows from lightning's metrics.csv.

    Returns rows with ``epoch > after_epoch`` sorted by epoch, each as
    ``{"epoch", "segm_map", "segm_map50", "f1", "ema_segm_map", "best_of",
    "best_weights"}`` (metric values may be None when the column is absent).
    ``best_of`` is what rfdetr ranks the epoch by -- the higher of the trained
    and the EMA weights' segm mAP -- and ``best_weights`` says which. The parent training monitor uses this
    to stream per-epoch progress into the run log while the child trains —
    the child's own stdout (rich progress bars) is never forwarded.
    """
    if not csv_path.exists():
        return []
    rows: dict[int, dict[str, Any]] = {}
    train_loss: dict[int, float] = {}
    with csv_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                epoch = int(float(row.get("epoch") or 0))
            except (TypeError, ValueError):
                continue

            def _f(key: str) -> float | None:
                v = row.get(key)
                try:
                    val = float(v) if v not in (None, "") else None
                except (TypeError, ValueError):
                    return None
                return None if val is None or math.isnan(val) else val

            tl = _f("train/loss")
            if tl is not None:
                train_loss[epoch] = tl  # keep the last train row per epoch
            m = _f("val/segm_mAP_50_95")
            if m is None or epoch <= after_epoch:
                continue
            ema = _f(_EMA_SEGM_MAP)
            ema_wins = ema is not None and ema > m
            rows[epoch] = {
                "epoch": epoch,
                "segm_map": m,
                "segm_map50": _f("val/segm_mAP_50"),
                "f1": _f("val/F1"),
                "ema_segm_map": ema,
                "best_of": ema if ema_wins else m,
                "best_weights": "ema" if ema_wins else "trained",
            }
    for e, r in rows.items():
        r["train_loss"] = train_loss.get(e)
    return [rows[e] for e in sorted(rows)]


def count_curve_point(
    threshold: float,
    predicted: dict[str, dict[int, int]],
    truth: dict[str, dict[int, int]],
    categories: list[int],
) -> dict[str, float]:
    """One point of the count sweep, measured in objects rather than pixels.

    An object counted beyond the true number is a false positive and one short
    of it is a miss, so precision and recall answer "did it over-call" and
    "did it under-call" -- the two ways a counting line goes wrong, which a
    single exact-match tally cannot separate.

    ``exact_images`` keeps the older, stricter question (did EVERY class in
    this image match) because that is what picks the threshold the run ships.
    The two are reported side by side rather than one being derived from the
    other: a threshold can improve precision while matching fewer images
    exactly, and an operator choosing a preset deserves to see that.

    Counts are agreements, not matches. Nothing here checks WHERE an object
    was, so this is a different judgement from the semantic runs' defect
    recall, which asks whether half of a specific region was covered.
    """
    exact = 0
    found = over = missed = 0
    for name, truth_counts in truth.items():
        got = predicted.get(name, {})
        if all(got.get(cid, 0) == n for cid, n in truth_counts.items()):
            exact += 1
        # The union of categories, so a class predicted into an image that
        # never had one still costs precision: truth is zero-filled per
        # manifest, and with two manifests they need not list the same ones.
        for cid in categories:
            n_true = int(truth_counts.get(cid, 0))
            n_pred = int(got.get(cid, 0))
            found += min(n_pred, n_true)
            over += max(0, n_pred - n_true)
            missed += max(0, n_true - n_pred)
    precision = found / (found + over) if found + over else 0.0
    recall = found / (found + missed) if found + missed else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "threshold": float(threshold),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "objects_found": found,
        "objects_total": found + missed,
        "exact_images": exact,
    }


def placement_point(matched: int, labelled: int, detected: int) -> dict[str, float]:
    """What a threshold costs when a detection has to be ON the object it counts.

    ``objects_matched`` of the labelled objects have a detection of their class
    on them (segcore.instseg.match), ``objects_missed`` have none, and
    ``detections_unmatched`` detections are on no labelled object -- one where
    nothing is labelled, or a second one on an object another already holds.

    Kept apart from count_curve_point's precision and recall, under names of
    its own: those say whether the numbers agreed, these whether the objects
    did, and a photo with one object missed and one invented agrees perfectly
    on the first and not at all on the second.
    """
    precision = matched / detected if detected else 0.0
    recall = matched / labelled if labelled else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "objects_matched": int(matched),
        "objects_missed": int(labelled - matched),
        "detections_unmatched": int(detected - matched),
        "precision_matched": precision,
        "recall_matched": recall,
        "f1_matched": f1,
    }


def labelled_views(annotations: list[dict], height: int, width: int,
                   max_side: int = _CALIB_MASK_MAX_SIDE) -> list[tuple[Any, int]]:
    """Each labelled object of one photo as ``(mask view, category id)``.

    Drawn from the polygons the composer wrote, on the photo's own frame, and
    then shrunk by shrink_masks_for_iou as the detections are -- so a labelled
    object and a detection of it are compared at one scale.
    """
    import cv2
    import numpy as np

    from .mask_view import mask_view

    out: list[tuple[Any, int]] = []
    for ann in annotations:
        segmentation = ann.get("segmentation")
        if not isinstance(segmentation, list):
            continue
        full = np.zeros((int(height), int(width)), dtype=np.uint8)
        drawn = False
        for poly in segmentation:
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            points = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            cv2.fillPoly(full, [np.round(points).astype(np.int32)], 1)
            drawn = True
        if not drawn:
            continue
        small = shrink_masks_for_iou([full.astype(bool)], max_side)[0]
        out.append((mask_view(small), int(ann.get("category_id", 1))))
    return out


def sweep_count_thresholds(
    preds: dict[str, tuple[list, list[float], list[int]]],
    truth: dict[str, dict[int, int]],
    categories: list[int],
    labelled: dict[str, list[tuple[Any, int]]] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[float, int, list[dict[str, float]]]:
    """Count the validation photos at every grid threshold and choose one.

    *preds* holds, per photo, everything detected at the lowest grid value:
    ``(masks, confidences, category ids)``. Returns
    ``(threshold, exact photos at it, curve)``.

    The threshold is the one that counts the most photos exactly, as it always
    was. What is new is what happens between thresholds that tie on that,
    which with a handful of validation photos is most of them: the lowest used
    to win, whatever it detected. Given *labelled* -- the labelled objects of
    each photo, as labelled_views makes them -- each point also says how many
    objects have a detection ON them and how many detections are on nothing
    (placement_point), and a tie goes to the threshold where those agree best,
    and only then to the lowest. A count is still what is optimised; where the
    objects are decides between counts that are equally good.
    """
    curve: list[dict[str, float]] = []
    best_thr, best_score = _THRESHOLD_GRID[0], (-1, -1.0)
    for thr in _THRESHOLD_GRID:
        predicted = {
            fn: count_instances_by_class(masks, confs, cids, thr, _DEDUP_IOU)
            for fn, (masks, confs, cids) in preds.items()
        }
        point = count_curve_point(thr, predicted, truth, categories)
        placed = ""
        if labelled is not None:
            matched = detected = objects = 0
            for fn, (masks, confs, cids) in preds.items():
                kept = kept_instances_by_class(masks, confs, cids, thr, _DEDUP_IOU)
                there = labelled.get(fn, [])
                pairs, _extra, _missed = match_to_labels(
                    [masks[i] for i in kept], [confs[i] for i in kept],
                    [int(cids[i]) for i in kept],
                    [view for view, _cid in there], [cid for _view, cid in there])
                matched += len(pairs)
                detected += len(kept)
                objects += len(there)
            point.update(placement_point(matched, objects, detected))
            placed = (f"  in place {matched}/{objects}, "
                      f"{detected - matched} on no labelled object")
        curve.append(point)
        ok = int(point["exact_images"])
        if log_fn is not None:
            log_fn(f"[instance] thr={thr:.2f} val exact {ok}/{len(truth)}  "
                   f"P {point['precision']:.3f} R {point['recall']:.3f} "
                   f"objects {int(point['objects_found'])}/"
                   f"{int(point['objects_total'])}{placed}\n")
        score = (ok, round(float(point.get("f1_matched", 0.0)), 6))
        if score > best_score:
            best_score, best_thr = score, thr
    chosen = next(p for p in curve if p["threshold"] == float(best_thr))
    if (log_fn is not None and "objects_matched" in chosen
            and int(chosen["objects_matched"]) < int(chosen["objects_found"])):
        # The count curve cannot see this, and it has hidden it: a validation
        # photo read as "21 of 21 found" with five of the 21 undetected and
        # five detections elsewhere.
        matched = int(chosen["objects_matched"])
        log_fn(f"[instance] NOTE: at thr={best_thr:.2f} the counts agree on "
               f"{int(chosen['objects_found'])} of {int(chosen['objects_total'])} "
               f"objects; object for object, {matched} of "
               f"{matched + int(chosen['objects_missed'])} have a detection on them, "
               f"and on no labelled object: {int(chosen['detections_unmatched'])} of "
               f"{matched + int(chosen['detections_unmatched'])} detections. A miss "
               f"and an extra cancel in a count. If an object in a validation photo "
               f"is not labelled, a correct detection of it reads as an extra here.\n")
    return best_thr, best_score[0], curve


def _calibrate_threshold(
    model_cls, checkpoint: Path, dataset_dir: Path, log_fn: Callable[[str], None],
    patch_size: int | None = None,
    object_span_px: int | None = None,
    seam_test: str = "box",
) -> tuple[float, int | None, int, list[dict[str, float]]]:
    """Calibrate the count threshold on the real validation images.

    Predict once per image at the lowest grid threshold, then evaluate every
    grid value by confidence filtering + dedup. Returns
    (threshold, exact_matches, n_images, curve), with exact_matches None when
    there were no real validation images to calibrate against -- distinguishing
    "no threshold matched" from "this never ran", which a plain 0 does not.

    *curve* is what the sweep measured at every grid value and used to be
    thrown away: the loop already counted each image at each threshold, so the
    precision/recall the results view needs cost no extra inference. It is
    counted in objects -- an over-count is a false positive and an under-count
    a miss -- which is a different judgement from the semantic runs' defect
    recall ("was half of this region covered"), and so travels under different
    names.

    *patch_size* must be the one inference will tile at. Counting the
    validation photos a different way than production counts them would
    optimise the threshold for a pipeline that never runs: the model sees each
    object several times larger through a patch than through a whole
    2560x2048 frame resized to its 384 input.

    *seam_test* likewise: what a view on a tile's edge is asked with
    (tiled.SEAM_TESTS), which is the one the contract will record.
    """
    from PIL import Image

    from .compose import REAL_ANNOTATIONS_NAME

    val_dir = dataset_dir / "valid"
    # Photos larger than one inference tile travel in their own manifest,
    # deliberately kept out of the COCO the detector trains and evaluates on
    # (see compose_dataset_split). They are exactly the ones calibration wants:
    # whole frames, counted the way production counts them. Both files are read
    # so a dataset composed before the manifest existed still calibrates.
    annotation_files = [val_dir / "_annotations.coco.json",
                        val_dir / REAL_ANNOTATIONS_NAME]
    # Per-category GT counts: with several classes an image only counts as
    # exact when EVERY class matches, so a model that trades screws for
    # nuts cannot look calibrated.
    categories: list[int] = []
    gt_counts: dict[str, dict[int, int]] = {}
    # The same annotations as objects, not as a number: where each one is.
    gt_objects: dict[str, list[dict]] = {}
    for ann_path in annotation_files:
        if not ann_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        cats = [int(c["id"]) for c in ann.get("categories", [])] or [1]
        for cid in cats:
            if cid not in categories:
                categories.append(cid)
        # Image ids restart in each file, so annotations are grouped per file
        # and only the file name carries across.
        by_image: dict[int, dict[int, int]] = {}
        objects_of: dict[int, list[dict]] = {}
        for a in ann.get("annotations", []):
            cid = int(a.get("category_id", 1))
            slot = by_image.setdefault(int(a["image_id"]), {})
            slot[cid] = slot.get(cid, 0) + 1
            objects_of.setdefault(int(a["image_id"]), []).append(a)
        for im in ann.get("images", []):
            if not im["file_name"].startswith("real_"):
                continue
            per_class = {cid: 0 for cid in cats}
            per_class.update(by_image.get(int(im["id"]), {}))
            gt_counts[im["file_name"]] = per_class
            gt_objects[im["file_name"]] = objects_of.get(int(im["id"]), [])
    categories = categories or [1]
    if not gt_counts:
        log_fn(f"[instance] WARNING: no real validation images — the count "
               f"threshold is NOT calibrated and stays at the grid minimum "
               f"{_THRESHOLD_GRID[0]}. Every annotated image had a region "
               f"outside the single-object area band, or none reached the "
               f"validation split.\n")
        return _THRESHOLD_GRID[0], None, 0, []

    # Full-resolution real photos make this loop slow (each detection mask is
    # upsampled to the source resolution), so report progress as it runs —
    # a silent multi-minute phase reads as a hang in the run log.
    log_fn(f"[instance] [PHASE 2b] calibrating count threshold on "
           f"{len(gt_counts)} real validation images (slow on full-res photos)\n")
    model = model_cls(pretrain_weights=str(checkpoint))
    if patch_size:
        log_fn(f"[instance] calibrating over {patch_size}px tiles, as inference "
               f"will run\n")
    preds = {}
    labelled: dict[str, list[tuple[Any, int]]] = {}
    for i, fn in enumerate(gt_counts, start=1):
        img = Image.open(val_dir / fn)
        from .mask_view import as_views
        from .tiled import on_model_device, predict_tiled_masks, sdk_predict, sdk_tile_predict
        # Handed over as inference hands it over (instance_predict): on the
        # GPU once, where there is one.
        source = on_model_device(model, img)
        if patch_size:
            masks, confs, classes, _plan = predict_tiled_masks(
                source, sdk_tile_predict(model, _THRESHOLD_GRID[0]), int(patch_size),
                iou_threshold=_DEDUP_IOU, object_span_px=object_span_px,
                seam_test=seam_test)
        else:
            det = sdk_predict(model, source, _THRESHOLD_GRID[0])
            masks = list(det.mask) if det.mask is not None else []
            confs = [float(c) for c in det.confidence]
            classes = (list(det.class_id)
                       if getattr(det, "class_id", None) is not None
                       else [0] * len(masks))
        # SDK class ids are 0-based model indices; COCO categories start at
        # 1, and gt_counts below is keyed by category id.
        cids = [int(c) + 1 for c in classes]
        # Cut down to views once, here: every threshold of the sweep compares
        # these masks, and a mask held as a frame is cut down again each time.
        preds[fn] = (as_views(shrink_masks_for_iou(list(masks))), confs, cids)
        labelled[fn] = labelled_views(gt_objects.get(fn, []), img.size[1], img.size[0])
        if i % 10 == 0 or i == len(gt_counts):
            log_fn(f"[instance] calibration predict {i}/{len(gt_counts)}\n")

    best_thr, best_ok, curve = sweep_count_thresholds(
        preds, gt_counts, categories, labelled, log_fn)
    return best_thr, best_ok, len(gt_counts), curve


def early_stopping_patience_evaluations(patience_epochs: Any) -> int:
    """The patience to hand RF-DETR: evaluations in a row without a better score.

    The setting is in epochs. rfdetr validates every _EVAL_INTERVAL epochs and
    its early stopping looks once per validation, so one step of its patience
    is _EVAL_INTERVAL epochs of ours. Rounded up: a run asked to wait 12 epochs
    waits three evaluations, 15 epochs, and not two.

    That is rfdetr 1.13's arithmetic. Under 1.8 its validation loop ran on
    every epoch and the callback spent a step on each, evaluated or not, so
    the number went through in epochs. Hand 1.13 a number of epochs and it
    waits _EVAL_INTERVAL times as long as it was asked to: a patience of 15
    became 75 epochs, which an 80-epoch run never reaches.

    Zero, None and negatives all mean "never stop early".
    """
    try:
        epochs = int(patience_epochs)
    except (TypeError, ValueError):
        return 0
    return math.ceil(epochs / _EVAL_INTERVAL) if epochs > 0 else 0


def _write_split_map(run_dir: Path, stats: dict[str, Any]) -> int:
    """Record which split each source image landed in, for the results view.

    The semantic runs write this file from their finalize pass, and the API's
    /splits endpoint reads it without caring which trainer produced it. An
    instance run that skipped it left every row in the results list labelled
    as if no run had ever used the image -- the same images the run had just
    trained on, shown as unassigned.

    Only the split is written. There are no per-image scores here because the
    detector never scores a source image directly: it trains on composites cut
    from them. A key that is absent is honestly absent rather than zero.
    """
    splits: dict[str, dict[str, str]] = {}
    for key, split in (("train_source_ids", "train"), ("val_source_ids", "val")):
        for item_id in stats.get(key) or []:
            splits[str(item_id)] = {"split": split}
    if splits:
        _write_json_atomic(run_dir / "per_image_metrics.json", splits, indent=1)
    return len(splits)


#: What a run made now asks a view on a tile's edge with: the extent of its
#: own mask (tiled.SEAM_TEST_MASK, where the reason is). Calibration is handed
#: it and the contract records it, so the two cannot come apart.
_SEAM_TEST = "mask"


def write_run_contract(
    dataset_dir: Path,
    run_dir: Path,
    params: dict[str, Any],
    log_fn: Callable[[str], None],
    *,
    calibrate: bool = True,
) -> bool:
    """Write metrics.json + instance_inference.json for the run in *run_dir*.

    Split out of train_instance because a stopped run needs it too. rfdetr
    exposes no in-training stop hook, so stopping terminates the child inside
    model.train() and every line after it — including this one — never ran in
    that process. The checkpoints were on disk and the run still reported no
    model, because instance_inference.json is what _instance_model_ok() looks
    for. The parent calls this after the terminate so an early stop keeps the
    epochs the user already paid for.

    *calibrate* False ships the grid minimum instead of sweeping for it, for
    callers that cannot afford to load the model back onto the GPU.

    Returns False when there is no checkpoint to describe yet. That is a
    failure for a completed run and an ordinary early stop for a stopped one,
    so the caller decides which it was.
    """
    model_size = str(params.get("model_size", "small"))
    out_dir = run_dir / "rfdetr"
    metrics = _parse_metrics_csv(out_dir / "metrics.csv")
    # checkpoint_best_total is what rfdetr ships when fit ends (on_fit_end):
    # the EMA weights when their mAP was strictly higher, else the trained
    # ones. A stopped run never gets there, so the same rule picks from the
    # two it keeps while it trains -- the one the metrics above report.
    named = {p.name: p for p in out_dir.glob("checkpoint_best*.pth")}
    if not named:
        return False
    checkpoint = (named.get("checkpoint_best_total.pth")
                  or (named.get("checkpoint_best_ema.pth") if metrics.get("best_weights") == "ema" else None)
                  or named.get("checkpoint_best_regular.pth")
                  or named[sorted(named)[-1]])

    threshold, exact_ok = _THRESHOLD_GRID[0], None
    if calibrate:
        model_cls = _load_model_class(model_size)
        threshold, exact_ok, exact_n, count_curve = _calibrate_threshold(
            model_cls, checkpoint, dataset_dir, log_fn,
            patch_size=params.get("patch_size"),
            # Same number the contract records, so calibration stitches
            # fragments exactly where inference will.
            object_span_px=params.get("object_span_px"),
            seam_test=_SEAM_TEST)
        metrics["count_exact_val"] = exact_ok
        metrics["count_exact_val_n"] = exact_n
        if count_curve:
            metrics["count_curve"] = count_curve
            # The same function the semantic runs call, so there is one rule
            # for what "miss least" means and it is tested once. The unit only
            # reaches the basis strings: this sweep counted objects.
            metrics["operating_points"] = build_operating_points(
                count_curve, unit="count")
            # The shipped threshold under the name every reader of a
            # metrics.json already knows. Without it the results view has no
            # operating point to read its row at, and the presets have nothing
            # to show as currently selected.
            metrics["optimal_threshold"] = float(threshold)

    stats_file = dataset_dir / "stats.json"
    if stats_file.exists():
        metrics["dataset_stats"] = json.loads(stats_file.read_text(encoding="utf-8"))
        n_split = _write_split_map(run_dir, metrics["dataset_stats"])
        if n_split:
            log_fn(f"[instance] split recorded for {n_split} source images\n")
    metrics["training_mode"] = "instance"
    metrics["instance_model_size"] = model_size
    _write_json_atomic(run_dir / "metrics.json", metrics, indent=1, sort_keys=True)

    # Contract written last, atomically, and only after the checkpoint above
    # was verified to exist — its presence is what flags "model available".
    _write_json_atomic(run_dir / "instance_inference.json", {
        "checkpoint": checkpoint.name,
        "threshold": threshold,
        # False means the grid minimum was used rather than measured: either
        # there was nothing to calibrate against, or the run was stopped and
        # the caller chose not to pay for the sweep. Serving cannot tell any
        # of those apart from the number alone, and a project whose every
        # annotated image held a touching pair used to ship an unmeasured 0.3
        # looking exactly like a measured one.
        "threshold_calibrated": exact_ok is not None,
        "dedup_iou": _DEDUP_IOU,
        "model_size": model_size,
        # Set when the composites were patch-sized at native scale: inference
        # has to tile at this size, because the model never saw a whole frame
        # resized down. Absent means whole-plate composition and the single
        # resized pass. Getting this wrong is silent -- the model runs, and
        # every object is simply the wrong size -- so it travels with the
        # contract rather than being configured separately at inference.
        "patch_size": params.get("patch_size"),
        # Longest annotated object, in source pixels. Compared against the
        # tile overlap this is what says whether a count can be trusted; see
        # instance_training._warn_if_patch_too_small.
        "object_span_px": params.get("object_span_px"),
        # What a view on a tile's edge was asked with while the threshold above
        # was chosen (tiled.SEAM_TESTS). Inference asks the same. A contract
        # written before this key says nothing, and means the detector's box.
        "seam_test": _SEAM_TEST,
        # Multi-class bookkeeping: the model predicts contiguous COCO
        # category ids, so inference needs the mapping back to the project's
        # semantic class ids (and their names for display).
        "class_ids": [int(c) for c in params.get("class_ids", [1])],
        "class_names": dict(params.get("class_names", {})),
        "coco_category_of": dict(params.get("coco_category_of", {})),
    }, indent=1)
    _weights = {"ema": "EMA", "trained": "trained"}.get(str(metrics.get("best_weights")), "?")
    _epoch = metrics.get("best_epoch")
    log_fn(f"[instance] metrics written (best segm mAP "
           f"{metrics.get('segm_mAP_50_95_val')} from the {_weights} weights at epoch "
           f"{_epoch + 1 if isinstance(_epoch, int) else '?'}, thr={threshold})\n")
    return True


def train_instance(
    dataset_dir: Path,
    run_dir: Path,
    params: dict[str, Any],
    log_fn: Callable[[str], None],
    stop_flag: Callable[[], bool],
) -> None:
    model_size = str(params.get("model_size", "small"))
    model_cls = _load_model_class(model_size)
    out_dir = run_dir / "rfdetr"
    if stop_flag():
        return

    workers, worker_reasoning = plan_num_workers(
        steps_per_epoch=loader_steps_per_epoch(dataset_dir,
                                               int(params["batch_size"])))
    log_fn(f"[instance] fine-tuning RF-DETR-Seg {model_size} "
           f"(epochs={params['epochs']}, batch={params['batch_size']}, "
           f"workers={workers})\n")
    for _line in worker_reasoning:
        log_fn(f"[instance]   - {_line}\n")
    device = params.get("device")
    # Same line the semantic runs print, from the same policy: the two must
    # not disagree about precision, and until now nobody said which one this
    # was using.
    from segcore.training.amp_policy import amp_status_line

    log_fn(f"[instance] {amp_status_line(device)}\n")
    model = model_cls()
    train_kwargs = dict(
        dataset_dir=str(dataset_dir),
        epochs=int(params["epochs"]),
        batch_size=int(params["batch_size"]),
        grad_accum_steps=int(params.get("grad_accum_steps", 2)),
        lr=float(params.get("lr", 1e-4)),
        num_workers=workers,
        output_dir=str(out_dir),
        # Off: training runs at the model's own input size, the one
        # validation, predict() and the tiled inference path all use.
        # Composition sizes its canvas at twice that for the clean 2:1 this
        # mode exists to hold; a training size that is not the model's reaches
        # it with every object larger or smaller than inference will ever
        # show it. (On, rfdetr changes the input size from batch to batch.)
        multi_scale=False,
        eval_interval=_EVAL_INTERVAL,
        # Both sets of weights are validated, the trained and the EMA: a run
        # is ranked by the higher of the two and ships whichever that was
        # (_SEGM_MAP, _EMA_SEGM_MAP). Left to its default the SDK validates
        # the EMA weights alone and ships those.
        eval_base_model=True,
        # The evaluator this project installs. The SDK's default is one of
        # those its [train] extra brings, which is not installed here
        # (requirements.in); they all give the same numbers.
        eval_backend="faster_coco_eval",
        **amp_train_kwargs(device),
    )
    if workers > 0:
        # Spawned workers re-import torch (~10s each on Windows);
        # persistent workers pay that once instead of every epoch.
        train_kwargs["persistent_workers"] = True
    evaluations = early_stopping_patience_evaluations(
        params.get("early_stopping_patience"))
    if evaluations:
        train_kwargs["early_stopping"] = True
        train_kwargs["early_stopping_patience"] = evaluations
        log_fn(f"[instance] validation mAP every {_EVAL_INTERVAL} epochs; early stopping: "
               f"{evaluations} of them in a row ({evaluations * _EVAL_INTERVAL} epochs) without "
               f"a better segmentation mAP (the higher of the trained and EMA weights') ends "
               f"the run\n")
    if _keep_label_boxes(log_fn):
        log_fn("[instance] label boxes go through the training crop as they were drawn, "
               "checked against the picture first\n")
    with _fit_cpu_threads(log_fn):
        model.train(**train_kwargs)

    # Release the trainer's model before calibration loads its own copy from
    # the checkpoint — otherwise both live on the GPU at once.
    del model
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    if stop_flag():
        return

    if not write_run_contract(dataset_dir, run_dir, params, log_fn):
        # Without a checkpoint the run is unusable: fail loudly instead of
        # writing a contract whose inference can never run.
        raise RuntimeError(
            "rfdetr training finished without producing checkpoint_best*.pth "
            f"under {out_dir} — marking the run failed")
