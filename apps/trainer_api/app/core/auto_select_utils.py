# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Auto-config utilities — dataset stats, query profile, epoch budgeting.

Extracted from training_runner.py — pure refactoring, no behaviour change.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from segcore.dataset_layout import CANONICAL_IMAGE_EXTS

#: One list, shared with every other consumer. The private five-entry
#: version this replaces was missing .webp and .tiff, so a project stored
#: in either counted as having no images at all -- and the features the
#: combo predictor then read were zero-filled rather than absent.
_IMAGE_EXTS = frozenset(CANONICAL_IMAGE_EXTS)

#: Masks are a separate population and keep their own, narrower list:
#: a label map is only ever written as one of these.
_MASK_EXTS = frozenset((".png", ".bmp", ".tif"))

if TYPE_CHECKING:
    # Imported lazily at function scope at runtime; annotation-only here.
    from segcore.auto_select.schema import ProjectProfile


def compute_basic_stats_fallback(
    images_dir: Path,
    masks_dir: Path,
    report_path: Path | None = None,
) -> dict[str, float]:
    """Compute the basic dataset stats the ML combo predictor expects.

    Mirrors the fields the ablation library was built with: num_train/val/total,
    mean_width/height, fg_ratio, mean_fg_area_px, std_fg_area_px,
    mean_fg_ratio_per_image, fg_area_frac, num_active_classes,
    class_imbalance_ratio, log_num_train, log_img_pixels.

    Used when prepared_dir/dataset_stats.json is missing (which it currently
    is for seg-studio annotate flows).
    """
    import math as _math

    from PIL import Image as _Image

    if not (images_dir.exists() and masks_dir.exists()):
        return {}
    img_files = sorted(
        f for f in images_dir.iterdir()
        if f.suffix.lower() in _IMAGE_EXTS
    )
    mask_files = sorted(
        f for f in masks_dir.iterdir()
        if f.suffix.lower() in _MASK_EXTS
    )
    if not img_files or not mask_files:
        return {}

    # Split counts from report.json if available
    num_train = len(img_files)
    num_val = 0
    num_total = len(img_files)
    if report_path is not None and report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            num_train = int(rep.get("train_count", num_train))
            num_val = int(rep.get("val_count", num_val))
            num_total = int(rep.get("total_items", num_total))
        except Exception:
            pass

    widths, heights = [], []
    for p in img_files[:30]:
        try:
            with _Image.open(p) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
        except Exception:
            continue

    fg_areas: list[int] = []
    fg_ratios: list[float] = []
    class_pixel_counts: dict[int, int] = {}
    for mf in mask_files[:60]:
        try:
            arr = np.array(_Image.open(mf).convert("L"))
            total_px = int(arr.shape[0] * arr.shape[1])
            fg_mask = (arr > 0) & (arr != 255)
            fg_px = int(fg_mask.sum())
            if fg_px > 0:
                fg_areas.append(fg_px)
                fg_ratios.append(fg_px / total_px)
            for cls_id in np.unique(arr):
                if cls_id == 255:
                    continue
                class_pixel_counts[int(cls_id)] = class_pixel_counts.get(int(cls_id), 0) + int((arr == cls_id).sum())
        except Exception:
            continue

    mean_w = float(np.mean(widths)) if widths else 0.0
    mean_h = float(np.mean(heights)) if heights else 0.0
    img_px = mean_w * mean_h
    mean_fg_area = float(np.mean(fg_areas)) if fg_areas else 0.0
    std_fg_area = float(np.std(fg_areas, ddof=0)) if len(fg_areas) > 1 else 0.0
    fg_ratio = float(np.mean(fg_ratios)) if fg_ratios else 0.0

    all_counts = [c for c in class_pixel_counts.values() if c > 0]
    num_active_classes = float(len(class_pixel_counts))
    class_imbalance = 0.0
    if len(all_counts) >= 2:
        class_imbalance = max(all_counts) / max(1.0, min(all_counts))

    stats: dict[str, float] = {
        "num_train": float(num_train),
        "num_val": float(num_val),
        "num_total": float(num_total),
        "mean_width": mean_w,
        "mean_height": mean_h,
        "fg_ratio": fg_ratio,
        "mean_fg_area_px": mean_fg_area,
        "std_fg_area_px": std_fg_area,
        "mean_fg_ratio_per_image": fg_ratio,
        "num_active_classes": num_active_classes,
        "class_imbalance_ratio": class_imbalance,
    }
    if num_train > 0:
        stats["log_num_train"] = _math.log1p(num_train)
    if img_px > 0:
        stats["log_img_pixels"] = _math.log(img_px)
        if mean_fg_area > 0:
            stats["fg_area_frac"] = mean_fg_area / img_px
    return stats


def build_query_profile(
    project_id: str,
    images_dir: Path,
    masks_dir: Path,
    arch: str = "simpleunet",
    base_channels: int = 64,
    dataset_stats: dict | None = None,
) -> ProjectProfile:
    """Build a ProjectProfile query from images/masks directories.

    Used by the feature bundle the Auto path builds its recommendation from.
    """
    from segcore.auto_select.schema import ProjectProfile, features_to_handcrafted

    if dataset_stats is None:
        dataset_stats = {}

    # If dataset_stats is empty, compute basic stats from masks directly
    if not dataset_stats and masks_dir.exists() and images_dir.exists():
        try:
            from PIL import Image
            img_files = sorted(f for f in images_dir.iterdir() if f.suffix.lower() in _IMAGE_EXTS)
            mask_files = sorted(f for f in masks_dir.iterdir() if f.suffix.lower() in _MASK_EXTS)
            if img_files:
                sample_imgs = img_files[:30]
                widths, heights, fg_areas, fg_ratios = [], [], [], []
                for img_path in sample_imgs:
                    try:
                        im = Image.open(img_path)
                        w, h = im.size
                        widths.append(w)
                        heights.append(h)
                    except Exception:
                        continue
                n_with_fg = 0
                for mf in mask_files[:50]:
                    try:
                        marr = np.array(Image.open(mf).convert("L"))
                        fg_px = int(((marr > 0) & (marr != 255)).sum())
                        total_px = marr.shape[0] * marr.shape[1]
                        if fg_px > 0:
                            n_with_fg += 1
                            fg_areas.append(fg_px)
                            fg_ratios.append(fg_px / total_px)
                    except Exception:
                        continue
                dataset_stats = {
                    "num_train": len(img_files),
                    "num_total": len(img_files),
                    "mean_width": sum(widths) / len(widths) if widths else 0,
                    "mean_height": sum(heights) / len(heights) if heights else 0,
                    "fg_ratio": sum(fg_ratios) / len(fg_ratios) if fg_ratios else 0,
                    "mean_fg_area_px": sum(fg_areas) / len(fg_areas) if fg_areas else 0,
                    "num_active_classes": 2,
                }
        except Exception:
            pass

    try:
        from scripts.make_autoalgorithm.features import (
            compute_image_features,
            extract_basic_features,
        )
        basic = extract_basic_features(dataset_stats)
        if images_dir.exists() and masks_dir.exists():
            basic.update(compute_image_features(images_dir, masks_dir, max_samples=30))
        handcrafted = features_to_handcrafted(basic)
    except Exception:
        from segcore.auto_select.schema import HANDCRAFTED_KEYS
        handcrafted = np.zeros(len(HANDCRAFTED_KEYS), dtype=np.float32)
        basic = {}

    return ProjectProfile(
        project_id=project_id,
        run_id="query",
        arch=arch,
        base_channels=base_channels,
        handcrafted=handcrafted,
        meta={
            "num_train": basic.get("num_train", 0),
            "num_active_classes": basic.get("num_active_classes", 2),
            "mean_fg_area_px": basic.get("mean_fg_area_px", 0),
        },
    )


#: The request schema's default epoch count (``TrainRequest.epochs``). It is
#: both what the volume rule scales from and what it returns when the
#: training image count is unknown; tests/test_recommend_scratch_epochs.py
#: pins it to the schema so the two cannot drift apart.
_DEFAULT_SCRATCH_EPOCHS = 80

#: The request schema's default patches per image
#: (``TrainRequest.patches_per_image``), the other factor of the volume.
_DEFAULT_PATCHES_PER_IMAGE = 8

#: How many times the default training volume a small project trains for.
_VOLUME_MULTIPLIER = 4

#: Ceiling on the training volume, counted in patches drawn: training images
#: x epochs x patches per image.
_VOLUME_CAP_PATCHES = 640_000

#: Absolute epoch ceiling, the same 500 the in-run extension and the
#: iterative bump stop at.
_MAX_SCRATCH_EPOCHS = 500


def _recommend_scratch_epochs(
    num_train: float | int | None,
    patches_per_image: float | int | None = None,
) -> int:
    """Pick the from-scratch epoch budget from the training volume.

    The 2026-11 epoch study trained eight benchmark projects (58 to 244
    training images) at 1x, 2x, 4x and 10x the default volume, reached
    three ways: longer schedules, plain copies of the images, and
    synthesised images. At 4x the longer schedule was ahead of the
    default on six of seven projects, the copies on seven of eight and
    the synthesised images on six of eight; the fewer the labels, the
    larger the gain. How the
    volume was reached mattered less than how much there was: the three
    ways landed close together at 4x, none ahead on every project. The
    largest project had flattened by 4x.

    So the budget is four times the default volume, expressed in epochs:

        want = 4 x 80 epochs x (8 / patches_per_image)     -> 320 at the default 8

    capped so that images x epochs x patches stays at or below 640,000
    patches, about where the largest project flattened:

        N <= 250 -> 320,  N = 300 -> 260,  N = 400 -> 200,
        N = 500 -> 160,   N >= 1000 -> 80

    rounded down to a multiple of 10, never below the default 80 and never
    above 500. Returns the default when the training image count is missing
    or invalid, so the caller keeps its old behaviour.

    One project of the eight did best at the default volume and lost F1
    with more training. Its validation curve did not set it apart in
    advance; the slope-based early stop (train_phase_eval) only ends such a
    run once its plateau is clear.

    See ``docs/auto-config-rationale.md`` for the study, its scope and the
    limits of the rule.
    """
    try:
        n = float(num_train) if num_train is not None else 0.0
    except (TypeError, ValueError):
        return _DEFAULT_SCRATCH_EPOCHS
    if not math.isfinite(n) or n <= 0:
        return _DEFAULT_SCRATCH_EPOCHS
    try:
        ppi = float(patches_per_image) if patches_per_image is not None else 0.0
    except (TypeError, ValueError):
        ppi = 0.0
    if not math.isfinite(ppi) or ppi <= 0:
        ppi = float(_DEFAULT_PATCHES_PER_IMAGE)
    want = _VOLUME_MULTIPLIER * _DEFAULT_SCRATCH_EPOCHS * _DEFAULT_PATCHES_PER_IMAGE / ppi
    cap = _VOLUME_CAP_PATCHES / (n * ppi)
    epochs = int(min(want, cap) // 10) * 10
    return max(_DEFAULT_SCRATCH_EPOCHS, min(_MAX_SCRATCH_EPOCHS, epochs))
