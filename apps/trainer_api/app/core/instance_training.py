# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Instance-mode training phases (docs/design_instance_segmentation_v098.md).

Called from run_training_job inside its try block: composes the synthetic
COCO dataset from the project's semantic masks, then fine-tunes RF-DETR-Seg
in a child process. Failures raise — the shared handler marks the run
failed; success falls through to the shared completed-status update.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException

from segcore.image_io import imread as _imread
from segcore.instseg.compose import TILE_OBJECT_MARGIN, suggested_patch_for_span

from .annotate_index import load_annotate_index
from .paths import annotate_images_dir, annotate_masks_dir
from .training_supervision import supervise_training_child
from .training_workers import _TRAIN_EXIT_OK, _instance_train_subprocess_worker

# rfdetr/lightning has no in-training stop hook, so stopping means the stop
# file, then supervise_training_child's grace period, then terminate. The
# child does run DataLoader workers -- the older claim of num_workers=0 here
# was wrong -- but torch's Windows ManagerWatchdog reaps them within one
# MP_STATUS_CHECK_INTERVAL of the parent handle closing, so terminating the
# child does not strand them.
_MIN_SOURCE_IMAGES = 4

#: Overlap the warning below asks for, as a multiple of the object span.
#: suggested_patch_for_span lives in segcore now, beside the auto planning that
#: uses the same rule; both names stay importable from here.
_TILE_OBJECT_MARGIN = TILE_OBJECT_MARGIN


def _warn_if_patch_too_small(stats: dict, patch: int | None,
                             log_fn: Callable[[str], None]) -> bool:
    """Say so before training when no tile can hold a whole object.

    The fragments are stitched rather than dropped in this regime
    (instseg.tiled.merge_clipped_fragments), so the count is no longer lost --
    objects several times wider than the overlap went from a small fraction of
    the annotated count to about all of it. But an object stitched
    from seam fragments is a weaker reading than one seen whole in a single
    tile: it depends on the fragments overlapping in the band, and two objects
    that genuinely touch can be joined. A patch that clears the object avoids
    the question, so the run says which one that would be.

    The area band cannot catch this: it is a length problem, and a long thin
    bar has the area of a much smaller square. No stride can rescue an object
    wider than the patch either -- default_stride floors at half the patch and
    says so -- which is why this reports the patch rather than quietly
    re-planning the tiles.
    """
    span = int(stats.get("object_span_px") or 0)
    if not patch or span <= 0:
        return False
    from segcore.instseg.tiled import default_stride

    overlap = int(patch) - default_stride(int(patch))
    if span <= overlap:
        return False
    log_fn(f"[instance] NOTE: the largest annotated object spans {span}px, "
           f"but patch {patch} tiles overlap by only {overlap}px, so no tile "
           f"holds one whole. Counting falls back to stitching the seam "
           f"fragments, which works but joins objects that genuinely touch. "
           f"A patch of about {suggested_patch_for_span(span)}px would show "
           f"every object whole in one tile; whole-plate mode (patch off) "
           f"avoids tiling altogether.\n")
    return True

# Trainable model sizes. "nano" was dropped in v0.9.8: on the reference
# counting workload it reached only 0.92 segm mAP50 where small/medium reach
# 0.94/0.99, which is not enough for exact-count use. Existing nano
# checkpoints stay loadable for prediction (segcore keeps the class mapping).
#: Patch size composition and inference both use, unless a run overrides it.
#:
#: 768 = twice the 384 model input, so a patch is halved to reach the model on
#: a clean 2:1 rather than a fractional resize. Counted against their
#: annotation, large photos of many small objects came out closer at 768
#: than at 384.
#:
#: The larger patch is both more accurate and faster: fewer tiles
#: means fewer seams, and every seam costs a detection that has to be dropped
#: as clipped. It also leaves an overlap wider than the object without any
#: special stride, so the geometry works without tuning.
#:
#: A default this large turns tiling on only where there is something to tile.
#: Where every source is smaller than it, a planned run composes and infers
#: whole (segcore.instseg.compose.plan_patch_size); a run that asks for the
#: number gets it, and its smaller sources are counted as a single patch,
#: mirrored out to the size (and trained on as they are, beside the canvases
#: composed from them: segcore.instseg.compose.compose_dataset_split says why).
DEFAULT_PATCH_SIZE = 768

#: instance_patch_size value that has the run choose the patch from the
#: measured objects (segcore.instseg.compose.plan_patch_size). The default:
#: a fixed 768 cut a frame-filling object across tiles and shrank it to fit
#: the canvas, and said so only in a note after composing.
AUTO_PATCH = "auto"


def whole_image_side(config: dict[str, Any]) -> int:
    """The longest side a whole-plate image of this run is written at.

    Twice the model input, which is also the patch an auto run starts from: a
    whole image then costs the fine-tune what one tile costs it. See
    ComposeConfig.whole_max_side for what a larger one cost.
    """
    from segcore.instseg.train_rfdetr import model_resolution

    return model_resolution(str(config.get("instance_model_size", "small"))) * 2


def resolve_patch_setting(config: dict[str, Any]) -> tuple[int | None, bool]:
    """``(patch, auto)`` for a run config's instance_patch_size.

    ``0``/``""`` is tiling off and a number is that patch, both as given. Auto
    -- the default, and what a config that says nothing gets -- returns the
    floor the plan starts from, twice the model input (DEFAULT_PATCH_SIZE for
    small); the patch the run uses is settled once the objects are measured
    and comes back in the compose stats.
    """
    raw = config.get("instance_patch_size", AUTO_PATCH)
    if raw in ("", "0", 0):
        return None, False
    if raw is None or str(raw).lower() in (AUTO_PATCH, "true", "1"):
        from segcore.instseg.train_rfdetr import model_resolution

        return model_resolution(str(config.get("instance_model_size", "small"))) * 2, True
    return int(raw), False

INSTANCE_MODEL_SIZES = ("small", "medium", "large")

# Measured on RTX 3090 with 1-epoch probes; the numbers below are the
# measured peak plus headroom for the CUDA context + allocator fragmentation.
#   small  (2026-07-22): peak reserved 6.5 GiB @ b8, 3.6 @ b4, 2.2 @ b2
#   medium (2026-07-22): peak reserved 14.1 GiB @ b8 (alloc 12.7)
# "large" has no measurement yet — it is not auto-fitted (see below).
_VRAM_REQUIRED_GIB: dict[str, dict[int, float]] = {
    "small": {8: 8.0, 4: 5.5, 2: 3.5},
    "medium": {8: 16.0, 4: 9.5, 2: 6.0},
}
_VRAM_FITTED_SIZES = tuple(_VRAM_REQUIRED_GIB)


def _required_vram_gib(model_size: str, batch: int) -> float | None:
    """Measured peak VRAM plus headroom for *model_size* at *batch*.

    None when the size carries no measurements (see _VRAM_REQUIRED_GIB); the
    table is keyed by the batches that were profiled, and a batch between two
    keys takes the requirement of the largest key at or below it.
    """
    table = _VRAM_REQUIRED_GIB.get(model_size)
    if table is None:
        return None
    if batch >= 8:
        return table[8]
    if batch >= 4:
        return table[4]
    return table[2]


def _fit_batch_to_vram(batch: int, grad_accum: int, budget_gib: float,
                       model_size: str = "small") -> tuple[int, int]:
    """Halve the batch (doubling grad-accum) until it fits *budget_gib*.

    Keeps the effective batch (batch x accum) constant. Floor is batch 2 —
    below the b2 requirement training is not supported. Model sizes without
    a measured table are returned unchanged.

    *budget_gib* is what the GPU will actually lend us, not its nameplate
    size: see instance_vram_budget_gib. The two headrooms involved are
    different things and do stack -- the policy one is what the OS and driver
    hold back (2 GiB of a Windows card is simply not ours), the table's own is
    allocator fragmentation inside our process.
    """
    table = _VRAM_REQUIRED_GIB.get(model_size)
    if table is None:
        return batch, grad_accum

    if budget_gib <= 0:
        return batch, grad_accum

    while batch > 2:
        required = _required_vram_gib(model_size, batch)
        if required is None or required <= budget_gib:
            break
        batch = max(2, batch // 2)
        grad_accum *= 2
    return batch, grad_accum


def _vram_shortfall_gib(model_size: str, batch: int, budget_gib: float) -> float | None:
    """How much *model_size* at *batch* overruns *budget_gib*, or None if it fits.

    _fit_batch_to_vram stops at batch 2 because rfdetr handles batch 1 poorly,
    so its result is "the smallest supported configuration", not "a
    configuration that fits". On a card too small for even that, the two differ
    and only this tells them apart.
    """
    required = _required_vram_gib(model_size, batch)
    if required is None or budget_gib <= 0 or required <= budget_gib:
        return None
    return required - budget_gib


def instance_vram_budget_gib(gpu_total_gib: float, is_wddm: bool) -> float:
    """What of a GPU this size is actually available to a training run.

    Uses the same policy the semantic auto-config VRAM check applies
    (segcore.auto_select.vram_predictor.SafetyConfig): a fraction of the card
    plus a fixed headroom, larger on Windows because WDDM lets the OS and the
    compositor hold memory a CUDA process never sees.

    Instance mode used the card's nameplate total instead, so on the same
    Windows machine it would accept a batch the semantic path had already
    judged too large -- 24.0 GiB against 22.1 on a 24 GiB card. One policy,
    imported rather than restated, because two copies of a safety margin drift
    and the optimistic copy is the one that OOMs.
    """
    from segcore.auto_select.vram_predictor import SafetyConfig

    return SafetyConfig().budget_mb(gpu_total_gib * 1024.0, is_wddm) / 1024.0


def validate_instance_config(config: dict[str, Any]) -> None:
    """Request-time validation for instance mode. Raises HTTPException(400)."""
    size = str(config.get("instance_model_size", "small"))
    if size not in INSTANCE_MODEL_SIZES:
        raise HTTPException(
            status_code=400,
            detail="instance_model_size must be one of "
                   + ", ".join(repr(s) for s in INSTANCE_MODEL_SIZES))
    if int(config.get("instance_objects_min", 4)) > int(config.get("instance_objects_max", 8)):
        raise HTTPException(status_code=400,
                            detail="instance_objects_min must be <= instance_objects_max")
    band_min = config.get("instance_area_band_min")
    band_max = config.get("instance_area_band_max")
    if (band_min is None) != (band_max is None):
        raise HTTPException(status_code=400,
                            detail="instance_area_band_min and instance_area_band_max "
                                   "must be set together")
    if band_min is not None and int(band_min) > int(band_max):
        raise HTTPException(status_code=400,
                            detail="instance_area_band_min must be <= instance_area_band_max")
    if bool(config.get("iterative_mode")) or int(config.get("k_folds", 1) or 1) > 1:
        raise HTTPException(status_code=400,
                            detail="instance mode does not support iterative_mode or k_folds")


def load_class_table(classes_file: Path) -> list[dict]:
    """Parsed classes.json entries ([] when missing or corrupt)."""
    if not classes_file.exists():
        return []
    try:
        data = json.loads(classes_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return [c for c in data.get("classes", []) if isinstance(c, dict)]


def resolve_class_ids(run_path: Path, config: dict[str, Any]) -> list[int]:
    """Semantic classes this run counts.

    Every active class is counted (owner decision 2026-07-23) — one model
    reports each class separately. ``instance_class_id`` is still honoured
    when set, so older runs and API clients that pinned one class keep
    their previous behaviour.
    """
    cid = config.get("instance_class_id")
    if cid:
        return [int(cid)]
    ids = [int(c.get("id", 0)) for c in load_class_table(run_path / "classes.json")
           if int(c.get("id", 0)) != 0 and c.get("active", True)]
    return sorted(set(ids)) or [1]


def class_name_map(run_path: Path) -> dict[int, str]:
    """{class_id: display name} from the run's classes.json.

    Background (id 0) is excluded: it is never a counted instance class,
    and leaving it in makes a mislabelled detection read as "background"
    instead of standing out as wrong.
    """
    return {int(c["id"]): str(c.get("name") or f"class{int(c['id'])}")
            for c in load_class_table(run_path / "classes.json")
            if c.get("id") is not None and int(c["id"]) != 0}


def _resolve_class_id(run_path: Path, config: dict[str, Any]) -> int:
    """First counted class — the legacy single-class entry point."""
    return resolve_class_ids(run_path, config)[0]


def _load_sources(project_id: str, class_ids: int | list[int],
                  log_fn: Callable[[str], None]):
    """Sources as (item_id, image_bgr, label_mask).

    The label mask keeps the semantic class ids (restricted to
    ``class_ids``), so the composer can build a multi-class dataset; other
    classes and the 255 ignore value are cleared to background.
    """
    img_dir = annotate_images_dir(project_id)
    mask_dir = annotate_masks_dir(project_id)
    sources = []
    for item in load_annotate_index(project_id).get("items", []):
        item_id = item.get("id")
        if not item_id:
            continue
        mask_path = mask_dir / f"{item_id}.png"
        img_path = next(img_dir.glob(f"{item_id}.*"), None)
        if not mask_path.exists() or img_path is None:
            continue
        mask = _imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        wanted = [class_ids] if isinstance(class_ids, int) else list(class_ids)
        keep = np.isin(mask, wanted)
        if not keep.any():
            continue
        fg = np.where(keep, mask, 0).astype("uint8")
        img = _imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        sources.append((str(item_id), img, fg))
    wanted = [class_ids] if isinstance(class_ids, int) else list(class_ids)
    log_fn(f"[instance] annotated sources for classes {wanted}: {len(sources)}\n")
    return sources


def run_instance_phases(
    project_id: str,
    run_id: str,
    run_path: Path,
    logs_path: Path,
    config: dict[str, Any],
    stop_event,
    log_fn: Callable[[str], None],
) -> None:
    from segcore.instseg.compose import ComposeConfig, compose_dataset_split

    log_fn("[instance] [PHASE 1/3] 合成データセットの作成（composing synthetic dataset）\n")
    class_ids = resolve_class_ids(run_path, config)
    names = class_name_map(run_path)
    sources = _load_sources(project_id, class_ids, log_fn)
    held_out = set(config.get("instance_held_out_ids") or ())
    if held_out:
        # A reproducibility evaluation (instance_repro) trains on every
        # labelled photo but one group's, and counts that group afterwards
        # with the model: none of the group may reach the composition.
        sources = [s for s in sources if s[0] not in held_out]
        log_fn(f"[instance] held out for evaluation: {len(held_out)} photos, "
               f"training on {len(sources)}\n")
    if len(sources) < _MIN_SOURCE_IMAGES:
        raise RuntimeError(
            f"instance mode needs at least {_MIN_SOURCE_IMAGES} annotated images "
            f"containing one of classes {class_ids}, found {len(sources)}")

    band_min = config.get("instance_area_band_min")
    band_max = config.get("instance_area_band_max")
    # Patch mode: compose canvases at the model's own input size using cutouts
    # at native scale, the way the semantic side trains on patches cropped at
    # capture resolution. Whole-plate canvases are the source resolution and the
    # detector resizes its input, so a 2560x2048 photo arrives at 432 and a
    # 110px screw becomes 18px before the model sees it. A patch-sized canvas
    # is already the input, so nothing is resized away: the same object reaches
    # the model several times larger.
    #
    # It only pays when the source is much larger than the input; on a 512px
    # project the resize is 0.84x and there is nothing to recover. So this is
    # on by default, and inference tiles to match -- the patch travels in the
    # contract precisely so the two cannot disagree.
    #
    # By default the size is planned from the objects (resolve_patch_setting):
    # the floor above while the tile overlap holds the largest object whole,
    # larger when it does not, and whole-plate mode when that would be as big
    # as the photos -- the floor itself included, so a project of photos
    # smaller than it is not tiled at all. The objects per canvas are fitted
    # the same way.
    _patch, _patch_auto = resolve_patch_setting(config)
    cfg = ComposeConfig(
        n_train=int(config.get("instance_n_train", 500)),
        n_val=int(config.get("instance_n_val", 80)),
        objects_min=int(config.get("instance_objects_min", 4)),
        objects_max=int(config.get("instance_objects_max", 8)),
        stack_pair_prob=float(config.get("instance_stack_pair_prob", 0.55)),
        arrangement=str(config.get("instance_arrangement") or "scattered"),
        seed=int(config.get("instance_seed", 42)),
        area_band=(int(band_min), int(band_max)) if band_min and band_max else None,
        patch_size=_patch,
        auto_patch=_patch_auto,
        fit_objects=True,
        # Used only where the run composes whole, by request or by the plan
        # above: such images are written no larger than a tile would be.
        whole_max_side=whole_image_side(config),
    )
    if _patch_auto:
        log_fn(f"[instance] patch size: auto -- set from the measured objects once "
               f"the material is collected ({_patch} unless they need more)\n")
    elif _patch:
        log_fn(f"[instance] patch mode: composing {_patch}x{_patch} canvases at native "
               f"scale; inference must tile at the same size\n")
    dataset_dir = run_path / "instseg_dataset"
    # Leakage-safe path: sources are split train/val BEFORE material
    # extraction, so validation imagery never feeds the training composition.
    stats = compose_dataset_split(
        sources, dataset_dir, cfg,
        progress_fn=lambda m: log_fn(f"[instance] {m}\n"),
        class_names=names)
    (dataset_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    log_fn(f"[instance] dataset composed: {stats}\n")
    # The patch the composites were cut to -- the planned one on an auto run.
    # The contract below records it, so inference tiles the same way.
    _patch = stats.get("patch_size", _patch)
    _warn_if_patch_too_small(stats, _patch, log_fn)
    if stop_event.is_set():
        return

    log_fn("[instance] [PHASE 2/3] RF-DETR-Seg fine-tune (subprocess)\n")
    stop_file = run_path / ".stop"
    if stop_file.exists():
        stop_file.unlink()
    batch = int(config.get("batch_size", 8))
    grad_accum = int(config.get("instance_grad_accum", 2))
    model_size = str(config.get("instance_model_size", "small"))
    resolved_device = str(config.get("resolved_torch_device") or config.get("torch_device") or "")
    if resolved_device.startswith("cuda"):
        if model_size in _VRAM_FITTED_SIZES:
            try:
                import torch

                index = int(resolved_device.split(":", 1)[1]) if ":" in resolved_device else 0
                total_gib = torch.cuda.get_device_properties(index).total_memory / 2 ** 30
                is_wddm = os.name == "nt"
                budget_gib = instance_vram_budget_gib(total_gib, is_wddm)
                required = _required_vram_gib(model_size, batch)
                log_fn(f"[instance] VRAM: {total_gib:.1f} GiB GPU "
                       f"({'WDDM' if is_wddm else 'Linux'}); {model_size} at batch "
                       f"{batch} needs ~{required:.1f} GiB "
                       f"(budget {budget_gib:.1f} GiB)\n")
                fitted_batch, fitted_accum = _fit_batch_to_vram(
                    batch, grad_accum, budget_gib, model_size)
                if fitted_batch != batch:
                    log_fn(f"[instance] VRAM dry-run: batch {batch}->{fitted_batch}, "
                           f"grad_accum {grad_accum}->{fitted_accum} "
                           f"(effective batch kept)\n")
                    batch, grad_accum = fitted_batch, fitted_accum
                short_by = _vram_shortfall_gib(model_size, batch, budget_gib)
                if short_by is not None:
                    # Nothing left to reduce: batch is at the floor of 2 and the
                    # smallest size on offer still asks for more than the policy
                    # budget allows. Worth recording, because it is the state a
                    # later CUDA OOM will have come from. Not worth predicting
                    # failure over.
                    #
                    # The budget is deliberately pessimistic -- a flat 2 GiB
                    # WDDM headroom taken off a card that only has 4 -- so being
                    # over it is not the same as not fitting. Measured on the
                    # GTX 1650 Max-Q this check calls 1.8 GiB short: RF-DETR-Seg
                    # small at batch 2 trains at 5.0 min/epoch, SM utilisation
                    # around 55% through the epoch, PCIe under 50 MB/s the whole
                    # way. It fits, and it is not paging.
                    #
                    # An earlier version of this message asserted the opposite,
                    # that Windows silently pages the excess into system RAM and
                    # that this was why epochs took hours. The hours were real;
                    # the cause was fp16 autocast on a Turing card, which
                    # amp_policy now gates. Do not restore the paging claim
                    # without a PCIe measurement behind it.
                    log_fn(f"[instance] VRAM dry-run: {model_size} at batch {batch} is "
                           f"the smallest configuration on offer, and it is "
                           f"~{short_by:.1f} GiB over the {budget_gib:.1f} GiB this "
                           f"policy budgets for the card. The budget is conservative "
                           f"on small GPUs and training often still fits; if it does "
                           f"raise CUDA OOM, this is why.\n")
            except Exception as err:
                # Logged, not swallowed: an unfitted batch is exactly the case
                # that OOMs an hour in, and a silent skip leaves no trace of
                # why the fit never happened.
                log_fn(f"[instance] VRAM: fit skipped ({err}) — using batch "
                       f"{batch} as-is\n")
        else:
            # No measured table for this size, so nothing can be fitted and
            # the requested batch goes through unchecked (see
            # _VRAM_REQUIRED_GIB).
            log_fn(f"[instance] VRAM dry-run: WARNING - no measurements for "
                   f"{model_size}, using requested batch {batch} unchecked; "
                   f"this may OOM. Lower the batch by hand if it does.\n")
    params = {
        "model_size": model_size,
        # Recorded so inference can match how the model was trained. Set means
        # the composites were patch-sized at native scale, so inference has to
        # tile at this size; absent/None means whole-plate composition and the
        # usual single resized pass.
        "patch_size": _patch,
        # Travels with the contract so a reader of a finished run can check
        # the tiling against the objects without re-opening the dataset.
        "object_span_px": int(stats.get("object_span_px") or 0),
        "class_ids": [int(c) for c in stats.get("class_ids", class_ids)],
        "class_names": {str(k): v for k, v in names.items()},
        "coco_category_of": stats.get("coco_category_of", {}),
        "epochs": int(config.get("epochs", 80)),
        "batch_size": batch,
        "grad_accum_steps": grad_accum,
        "lr": float(config.get("instance_lr", 1e-4)),
        # Written in epochs here and converted to evaluations by
        # train_rfdetr.early_stopping_patience_evaluations. Shared with the semantic path,
        # which reads the same key: instance runs used to ignore it and always
        # spend the full epoch count, on a fine-tune that typically reaches
        # its plateau in single-digit epochs.
        "early_stopping_patience": config.get("early_stopping_patience", 15),
        # The scheduler's device claim must be the device rfdetr actually
        # uses; the child pins it via CUDA_VISIBLE_DEVICES before any CUDA init.
        "device": resolved_device,
    }
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_instance_train_subprocess_worker,
        args=(str(dataset_dir), str(run_path), params, str(logs_path), str(stop_file)),
    )
    proc.start()
    log_fn(f"[instance] training subprocess started (pid={proc.pid})\n")

    # Stream per-epoch progress into the run log, like semantic training.
    # The child's stdout (rich progress bars) is not forwarded; instead the
    # monitor tails lightning's metrics.csv and emits one line per epoch
    # whose validation pass has completed.
    from segcore.instseg.train_rfdetr import (
        read_epoch_val_metrics,
        write_run_contract,
    )

    metrics_csv = run_path / "rfdetr" / "metrics.csv"
    total_epochs = int(params["epochs"])
    # "Epoch N/M" (capital E) is load-bearing: training_status parses it from
    # the log tail to drive the UI progress bar, same as semantic runs.
    epoch_state: dict[str, float] = {"last": -1, "best": -1.0, "mtime": 0.0,
                                     "t_first": 0.0, "e_first": -1}

    def _fmt_dur(sec: float) -> str:
        h, m = int(sec // 3600), int(sec % 3600 // 60)
        return f"{h}h{m:02d}m" if h else f"{m}m"

    def _emit_new_epochs() -> None:
        try:
            mtime = metrics_csv.stat().st_mtime
        except OSError:
            return
        if mtime <= epoch_state["mtime"]:
            return
        epoch_state["mtime"] = mtime
        for r in read_epoch_val_metrics(metrics_csv, int(epoch_state["last"])):
            now = time.monotonic()
            if epoch_state["e_first"] < 0:
                epoch_state["t_first"], epoch_state["e_first"] = now, r["epoch"]
            # Marked by what rfdetr ranks epochs by and ships: the higher of
            # the trained and EMA weights' segm mAP. Marking the trained
            # weights alone put "*best" on an epoch the run did not keep, and
            # made early stopping look premature.
            star = ""
            score = r.get("best_of", r["segm_map"])
            if score is not None and score > epoch_state["best"]:
                epoch_state["best"] = score
                star = "  *best" + (" (EMA)" if r.get("best_weights") == "ema" else "")
            parts = []
            if r.get("train_loss") is not None:
                parts.append(f"loss={r['train_loss']:.2f}")
            parts.append(f"segm mAP50-95={r['segm_map']:.3f}")
            if r.get("ema_segm_map") is not None:
                parts.append(f"EMA={r['ema_segm_map']:.3f}")
            if r.get("segm_map50") is not None:
                parts.append(f"mAP50={r['segm_map50']:.3f}")
            if r.get("f1") is not None:
                parts.append(f"F1={r['f1']:.3f}")
            span = r["epoch"] - epoch_state["e_first"]
            if span >= 1:
                avg = (now - epoch_state["t_first"]) / span
                remaining = avg * max(0, total_epochs - (r["epoch"] + 1))
                parts.append(f"ETA {_fmt_dur(remaining)}")
            log_fn(f"[instance] Epoch {r['epoch'] + 1}/{total_epochs}: "
                   + " ".join(parts) + star + "\n")
            epoch_state["last"] = r["epoch"]

    # The return value (did the supervisor kill it) is not needed here: this
    # trainer has no OOM-retry ladder to protect, and the branch below already
    # keys the user-stop contract off stop_event, as it always has.
    supervise_training_child(
        proc,
        run_id=run_id,
        run_path=run_path,
        stop_event=stop_event,
        stop_file=stop_file,
        resolved_device=resolved_device,
        log_fn=log_fn,
        on_poll=_emit_new_epochs,
    )
    # Final epochs land in metrics.csv right before the child exits — flush
    # whatever the in-loop polling has not reported yet.
    _emit_new_epochs()

    if stop_event.is_set():
        log_fn("[instance] stopped by user\n")
        if held_out:
            # An evaluation's model is deleted once it has counted, and a
            # stopped one never counts: there is nothing to keep it for.
            return
        # The terminate above killed the child inside model.train(), so the
        # tail that marks the run usable never ran there. Write it from here:
        # the epochs the user already paid for are on disk as
        # checkpoint_best*.pth, and without the contract every one of them is
        # invisible to inference.
        try:
            kept = write_run_contract(dataset_dir, run_path, params, log_fn)
        except Exception as err:
            # Calibration loads the model back onto the GPU and can fail on
            # its own. A stop that cannot measure the threshold should still
            # keep the model rather than discard the run.
            log_fn(f"[instance] contract: calibration failed ({err}) — keeping "
                   f"the run with an uncalibrated threshold\n")
            try:
                kept = write_run_contract(dataset_dir, run_path, params, log_fn,
                                          calibrate=False)
            except Exception as err2:
                log_fn(f"[instance] contract: not written ({err2}) — this run "
                       f"keeps no usable model\n")
                kept = False
        log_fn("[instance] stopped run kept: the best checkpoint so far is "
               "usable for inference\n" if kept else
               "[instance] stopped before the first evaluation — no checkpoint "
               "to keep\n")
        return
    if proc.exitcode != _TRAIN_EXIT_OK:
        raise RuntimeError(f"instance training subprocess exited with code {proc.exitcode}")
    log_fn("[instance] [PHASE 3/3] 学習完了（metrics.json written）\n")
