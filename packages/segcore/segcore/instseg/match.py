# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Which detection is which labelled object.

A count agrees with the labels when the numbers are equal, and the numbers can
be equal for the wrong reason: an object missed and a detection where there is
no object cancel, and the photo reads as counted exactly. Pairing detections
with labelled objects by where they are is what tells the two apart.
"""
from __future__ import annotations

from collections.abc import Sequence

from .mask_view import MaskView, as_views, shared_pixels

#: Mask IoU from which a detection and a labelled object of its class are the
#: same object. Where COCO's AP50 draws the line.
MATCH_IOU = 0.5


def match_to_labels(
    masks: Sequence,
    confidences: Sequence[float],
    class_ids: Sequence[int],
    labelled: Sequence,
    labelled_class_ids: Sequence[int],
    iou_threshold: float = MATCH_IOU,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pair detections with labelled objects, one to one.

    The most confident detection chooses first. It takes the labelled object
    of its own class that it overlaps most, when that overlap is at least
    *iou_threshold* and no detection has taken the object already. A second
    detection on an object already taken is not a match: it is the duplicate
    a count would have counted.

    Returns ``(pairs, unmatched_detections, unmatched_labelled)``, the pairs
    as ``(detection index, labelled index)``. Masks may be whole-frame arrays
    or MaskViews, as long as both sides are drawn at the same scale.
    """
    views: list[MaskView] = as_views(masks)
    truth: list[MaskView] = as_views(labelled)
    order = sorted(range(len(views)), key=lambda i: -float(confidences[i]))
    taken: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for i in order:
        v = views[i]
        if not v.area:
            continue
        best, best_iou = -1, 0.0
        for j, t in enumerate(truth):
            if j in taken or int(labelled_class_ids[j]) != int(class_ids[i]):
                continue
            inter = shared_pixels(v, t)
            if not inter:
                continue
            iou = inter / (v.area + t.area - inter)
            if iou >= iou_threshold and iou > best_iou:
                best, best_iou = j, iou
        if best >= 0:
            taken.add(best)
            pairs.append((i, best))
    paired = {i for i, _ in pairs}
    return (pairs,
            [i for i in range(len(views)) if i not in paired],
            [j for j in range(len(truth)) if j not in taken])
