# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The size filter a run ships with: the minimum area with the best defect F1 on
val among those that leave every NG image of val flagged.

Training has always calibrated the threshold the results tab opens at; the
size filter beside it opened at 0 on every run, so every speck a model left
was on screen until someone found the box and guessed a number. This picks
that number where the threshold is picked -- on the val split -- from the
predictions the per-image pass has just written at the run's own threshold.
Nothing is inferred again.

It answers a different question from the presets the results tab sweeps
(trainer_api's operating_sweep), and counts differently on purpose:

* A defect is found only by the components that SURVIVE the filter. The
  presets judge a defect by its covered pixels whatever happens to the blob
  covering them, so there a filter costs nothing, F1 can only rise with it,
  and the best F1 would always be the largest filter tried. Here a filter
  that deletes the blob on a defect turns the defect into a miss.
* There is no ceiling at the smallest blob on a defect. The presets refuse a
  filter that could lose a real find; this one is chosen for the best F1 and
  may spend small defects to clear more false alarms. The presets stay for a
  line that cannot spend any.
* It does not spend a whole image. A val image that has a defect and
  something predicted on it is an NG image the run flags, and a filter that
  leaves such an image with nothing predicted on it is not chosen, whatever
  its F1 (ng_images_flagged). Defect F1 counts a missed defect like a false
  alarm, so where defects are small and alone on their image the best F1
  used to be a filter that emptied those images. Measured on 148 runs over
  37 inspection projects (2026-12): choosing by F1 alone left 10 to 19 of
  275 NG test images with nothing on them where no filter left 2 to 6; with
  this limit it was 7 to 9, and the filter still removed 49 to 64 % of the
  false-alarm regions (62 to 74 % by F1 alone). The limit moved the choice
  in 23 of the 148 runs, always to a smaller filter.

Components are cut per class with scipy's default 4-connectivity, as the
results tab's filter (segcore.postprocess.apply_min_size_filter) cuts them,
and areas are in prediction pixels, the unit that filter compares against.
A defect is found when COVERAGE of its area is under kept components, and a
kept component is a false alarm when less than COVERAGE of it is on ground
truth of its class: the results tab's own rules (detection_verdict).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

#: The results tab's coverage (detection_verdict.DEFAULT_COVERAGE).
COVERAGE = 0.5

#: The presets' rungs (operating_sweep._LADDER_BASE), doubled past the last
#: one up to the largest predicted component, as there.
LADDER_BASE: tuple[int, ...] = (0, 5, 10, 20, 40, 80, 160, 320, 640)


def image_components(
    pred: np.ndarray,
    gt: np.ndarray,
    class_ids: Iterable[int],
    ignore_index: int = 255,
) -> dict[str, list]:
    """One image cut into what the sweep needs, so no mask is kept.

    ``pred`` is [area, pixels on ground truth] per predicted component, ``gt``
    the area of each defect, and ``links`` [component, defect, overlap] for
    every pair that touch: a defect's coverage under any filter is the sum
    of its links whose component survives.
    """
    from scipy.ndimage import label

    preds: list[list[int]] = []
    defects: list[int] = []
    links: list[list[int]] = []
    for cid in sorted({int(c) for c in class_ids} - {0, int(ignore_index)}):
        p_lab, n_p = label(pred == cid)
        g_lab, n_g = label(gt == cid)
        p0, g0 = len(preds), len(defects)
        if n_p:
            area = np.bincount(p_lab.ravel(), minlength=n_p + 1)[1:]
            on_gt = np.bincount(p_lab[g_lab > 0], minlength=n_p + 1)[1:]
            preds.extend([int(a), int(o)] for a, o in zip(area, on_gt))
        if n_g:
            defects.extend(int(a) for a in np.bincount(g_lab.ravel(), minlength=n_g + 1)[1:])
        if n_p and n_g:
            both = (p_lab > 0) & (g_lab > 0)
            key = p_lab[both].astype(np.int64) * (n_g + 1) + g_lab[both]
            pairs, counts = np.unique(key, return_counts=True)
            for k, c in zip(pairs.tolist(), counts.tolist()):
                links.append([p0 + k // (n_g + 1) - 1, g0 + k % (n_g + 1) - 1, int(c)])
    return {"pred": preds, "gt": defects, "links": links}


def _count_f1(detected: int, missed: int, over: int) -> float:
    """F1 over defects, as the presets count it: 2d / (2d + missed + over)."""
    denom = 2 * detected + missed + over
    return (2 * detected / denom) if denom else 0.0


def build_ladder(images: list[dict[str, list]]) -> tuple[int, ...]:
    """The presets' rungs up to the largest predicted component; past it
    every component is gone and nothing changes."""
    largest = max((area for im in images for area, _ in im["pred"]), default=0)
    ladder = [a for a in LADDER_BASE if a <= largest]
    step = LADDER_BASE[-1] * 2
    while step <= largest:
        ladder.append(step)
        step *= 2
    return tuple(ladder) or (0,)


def counts_at(
    images: list[dict[str, list]], min_area: int, coverage: float = COVERAGE,
) -> tuple[int, int, int]:
    """Defects found, defects missed and false alarms with the filter at ``min_area``."""
    detected = missed = over = 0
    for im in images:
        keep = [area >= min_area for area, _ in im["pred"]]
        over += sum(
            1 for kept, (area, on_gt) in zip(keep, im["pred"])
            if kept and on_gt < coverage * area
        )
        covered = [0] * len(im["gt"])
        for p, g, px in im["links"]:
            if keep[p]:
                covered[g] += px
        for area, px in zip(im["gt"], covered):
            if px >= coverage * area:
                detected += 1
            else:
                missed += 1
    return detected, missed, over


def ng_images_flagged(images: list[dict[str, list]], min_area: int) -> int:
    """Val images that have a defect and keep a predicted component under the
    filter at ``min_area``: the NG images the run still flags.

    Any surviving component counts, on the defect or beside it, because any
    of them flags the image. Whether the defect itself is still found is what
    counts_at measures.
    """
    return sum(
        1 for im in images
        if im["gt"] and any(area >= min_area for area, _ in im["pred"])
    )


def _best_rung(rungs: list[dict[str, Any]]) -> dict[str, Any]:
    """The best defect F1, the smaller filter on a tie."""
    return max(rungs, key=lambda r: (r["f1"], -r["min_area"]))


def choose_min_area(
    images: list[dict[str, list]], coverage: float = COVERAGE,
) -> dict[str, Any] | None:
    """The rung with the best defect F1 among those that keep every NG image
    flagged, the smaller one on a tie.

    A rung is passed over when it leaves fewer val images with a defect
    flagged than the unfiltered prediction does (ng_images_flagged); rung 0
    always qualifies. ``f1_only`` is the rung F1 alone picks, kept for the log
    and for anyone weighing the limit. A tie means the larger filter bought
    nothing, and the filter is what ignores small things on every future
    image. None when val has no defect to be right or wrong about.
    """
    if not any(im["gt"] for im in images):
        return None
    rungs = []
    for area in build_ladder(images):
        detected, missed, over = counts_at(images, area, coverage)
        rungs.append({
            "min_area": area, "detected": detected, "missed": missed, "over": over,
            "f1": _count_f1(detected, missed, over),
            "ng_images_flagged": ng_images_flagged(images, area),
        })
    flagged = rungs[0]["ng_images_flagged"]
    best = _best_rung([r for r in rungs if r["ng_images_flagged"] >= flagged])
    return {
        **best, "unfiltered": rungs[0], "f1_only": _best_rung(rungs), "rungs": rungs,
        "images": len(images), "coverage": coverage,
    }


def calibrate_min_area(
    pred_dir: Path,
    masks_dir: Path,
    val_ids: Iterable[str],
    class_ids: Iterable[int],
    ignore_index: int = 255,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Choose the run's minimum area from the val predictions on disk.

    ``pred_dir`` holds the class-id PNGs the per-image pass wrote at the
    run's threshold, ``masks_dir`` the prepared masks. A val image without a
    mask file is a clean one, as the per-image pass reads it. A prediction
    whose size differs from its mask is left out: it is not what the filter
    will be applied to.
    """
    import cv2

    from ..image_io import imread

    log = log_fn if log_fn is not None else (lambda _m: None)
    ids = list(class_ids)
    images = []
    for stem in val_ids:
        pred = imread(Path(pred_dir) / f"{stem}.png", cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue
        gt = None
        for ext in (".png", ".bmp", ".tiff"):
            gt = imread(Path(masks_dir) / f"{stem}{ext}", cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                break
        if gt is None:
            gt = np.zeros_like(pred)
        if gt.shape != pred.shape:
            continue
        images.append(image_components(pred, gt, ids, ignore_index))
    result = choose_min_area(images)
    if result is None:
        log("Min area not calibrated: no val image has a defect to measure it against\n")
        return None
    base = result["unfiltered"]
    free = result["f1_only"]
    passed_over = ""
    if free["min_area"] != result["min_area"]:
        emptied = base["ng_images_flagged"] - free["ng_images_flagged"]
        passed_over = (
            f"; {free['min_area']}px had the best F1 ({free['f1']:.3f}) and was passed over: "
            f"it left {emptied} of {base['ng_images_flagged']} NG val images with nothing on them"
        )
    log(
        f"Min area calibrated on {len(images)} val images: {result['min_area']}px "
        f"(defect F1 {base['f1']:.3f} -> {result['f1']:.3f}; found {base['detected']} -> "
        f"{result['detected']}, false alarms {base['over']} -> {result['over']}{passed_over})\n"
    )
    return result
