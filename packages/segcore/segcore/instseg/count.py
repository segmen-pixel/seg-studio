# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Instance counting with duplicate suppression.

Query-based detectors occasionally emit two masks for one object (same
region, different confidence). Genuinely adjacent objects have near-zero
mask IoU even when touching, so a greedy mask-IoU filter separates the two
cases cleanly.
"""
from __future__ import annotations

import numpy as np

from .mask_view import MaskView, as_views, shared_pixels


def dedup_masks(
    masks: list[np.ndarray | MaskView] | np.ndarray,
    confidences: list[float] | np.ndarray,
    iou_threshold: float = 0.7,
) -> list[int]:
    """Return indices of masks kept after greedy mask-IoU duplicate suppression.

    Masks are visited in descending confidence; a mask whose IoU with any
    already-kept mask exceeds ``iou_threshold`` is dropped as a duplicate.

    Masks may be whole-frame arrays or MaskViews, and the same masks give the
    same answer either way. Arrays are cut down to views first: the IoU of two
    whole frames reads both end to end, twice, for every pair, while two views
    are compared inside the rectangle they share -- and most pairs share none.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    order = np.argsort(-conf)
    views = as_views(masks)
    kept: list[int] = []
    for i in order:
        v = views[i]
        dup = False
        for k in kept:
            inter = shared_pixels(v, views[k])
            if inter == 0:
                continue
            # |A or B| = |A| + |B| - |A and B|: the union, without reading
            # either mask again.
            union = v.area + views[k].area - inter
            if union and inter / union > iou_threshold:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return sorted(kept)


def count_instances(
    masks: list[np.ndarray] | np.ndarray,
    confidences: list[float] | np.ndarray,
    conf_threshold: float = 0.3,
    iou_threshold: float = 0.7,
) -> int:
    """Count instances after confidence filtering and duplicate suppression."""
    conf = np.asarray(confidences, dtype=np.float64)
    idx = [i for i in range(len(conf)) if conf[i] >= conf_threshold]
    if not idx:
        return 0
    kept = dedup_masks([masks[i] for i in idx], conf[idx], iou_threshold)
    return len(kept)


def count_instances_by_class(
    masks: list[np.ndarray] | np.ndarray,
    confidences: list[float] | np.ndarray,
    class_ids: list[int] | np.ndarray,
    conf_threshold: float = 0.3,
    iou_threshold: float = 0.7,
) -> dict[int, int]:
    """Per-class instance counts after confidence filtering and dedup.

    Duplicate suppression runs **within** a class: two detections of the
    same region under different classes are a genuine class ambiguity, not
    the duplicate-mask artifact dedup exists to remove, so both survive and
    stay visible to the caller.
    """
    cids = np.asarray(class_ids)
    counts: dict[int, int] = {int(cid): 0 for cid in sorted({int(c) for c in cids})}
    for i in kept_instances_by_class(masks, confidences, class_ids,
                                     conf_threshold, iou_threshold):
        counts[int(cids[i])] += 1
    return counts


def kept_instances_by_class(
    masks: list[np.ndarray] | np.ndarray,
    confidences: list[float] | np.ndarray,
    class_ids: list[int] | np.ndarray,
    conf_threshold: float = 0.3,
    iou_threshold: float = 0.7,
) -> list[int]:
    """The detections count_instances_by_class counts, as indices (sorted).

    The same rule, kept in one place: at or above the confidence, duplicates
    removed within a class. What is counted can then be asked where it is.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    cids = np.asarray(class_ids)
    kept: list[int] = []
    for cid in sorted({int(c) for c in cids}):
        idx = [i for i in range(len(conf))
               if int(cids[i]) == cid and conf[i] >= conf_threshold]
        if not idx:
            continue
        local = dedup_masks([masks[i] for i in idx], conf[idx], iou_threshold)
        kept.extend(idx[i] for i in local)
    return sorted(kept)


def dedup_masks_by_class(
    masks: list[np.ndarray] | np.ndarray,
    confidences: list[float] | np.ndarray,
    class_ids: list[int] | np.ndarray,
    iou_threshold: float = 0.7,
) -> list[int]:
    """Indices kept after per-class duplicate suppression (sorted)."""
    conf = np.asarray(confidences, dtype=np.float64)
    cids = np.asarray(class_ids)
    kept: list[int] = []
    for cid in sorted({int(c) for c in cids}):
        idx = [i for i in range(len(conf)) if int(cids[i]) == cid]
        if not idx:
            continue
        local = dedup_masks([masks[i] for i in idx], conf[idx], iou_threshold)
        kept.extend(idx[i] for i in local)
    return sorted(kept)
