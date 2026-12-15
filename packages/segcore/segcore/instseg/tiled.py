# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Sliding-window inference for the instance detector.

The detector takes a fixed square input, so a whole photo is resized to reach
it: a 2560x2048 frame arrives at 432 and a 110px screw becomes 18px. Running
the model on native-resolution tiles instead keeps the object the size the
camera gave it -- several times the size the resize leaves it -- and
gives each tile its own query budget rather than spending one budget on the
whole frame.

Tiles overlap so an object is not only ever seen cut in half. An object smaller
than the overlap is guaranteed to appear whole in at least one tile; anything
larger may only ever be seen in pieces, which is why `plan_tiles` reports the
overlap and the caller is expected to check it against the object size it
expects (`max_whole_object_px`).

This module is deliberately model-agnostic: it plans the geometry, maps
detections back to full-frame coordinates and merges them. The caller supplies
a `predict` callable, so it works with the torch SDK and with an ONNX session
alike.
"""
from __future__ import annotations

import logging
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..tiling_geometry import default_patch_stride
from .mask_view import MaskView, as_views, mask_view, shared_pixels, union_views

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TilePlan:
    """Where the patches sit, and what the geometry can and cannot see."""

    patch_size: int
    stride: int
    origins: list[tuple[int, int]]          # (x, y) top-left of each patch
    image_size: tuple[int, int]             # (width, height)

    @property
    def count(self) -> int:
        return len(self.origins)

    @property
    def overlap_px(self) -> int:
        return self.patch_size - self.stride

    @property
    def max_whole_object_px(self) -> int:
        """Largest object guaranteed to fall inside some tile complete.

        An object wider than the overlap can straddle a boundary with no tile
        containing all of it, so it may be counted twice or missed. Compare
        this against the object size you expect before trusting a tiled count.
        """
        return self.overlap_px


def patch_shape(image_size: tuple[int, int], patch_size: int) -> tuple[int, int]:
    """(width, height) the model is shown -- always the full patch.

    Every view is patch_size square, whatever the source measures. A source
    shorter than the patch is padded up to it (see :func:`pad_to_patch`) rather
    than sent at its own size, so the model's input geometry never varies.

    Kept as a function, and called by both composition and inference, because
    the whole scheme rests on the model seeing objects at the same size in both
    and two copies of the rule drift. They already did: an earlier version
    decided per plate rather than per axis, so a 900x700 source composed
    900x700 canvases while inference tiled it 784 wide.
    """
    return int(patch_size), int(patch_size)


def pad_to_patch(arr: np.ndarray, patch_size: int) -> np.ndarray:
    """Mirror-pad *arr* (HW or HWC) out to ``patch_size`` square.

    Mirrored, not black: a black border is a background no camera produces, and
    the detector would have to learn it as a feature. Mirroring extends the
    material that is already there.

    The same function pads composition canvases and inference tiles, so a
    padded frame looks the same to the model in training and in use. Padding is
    only safe because of that -- if only one side padded, the model would meet
    an input it had never seen and nothing would say so.
    """
    t = int(patch_size)
    h, w = arr.shape[:2]
    if h >= t and w >= t:
        return arr[:t, :t]
    out = np.empty((t, t) + arr.shape[2:], dtype=arr.dtype)
    # np.pad in reflect mode needs the pad width below the axis length; tile
    # the source instead so it works even when the pad exceeds the image.
    reps_y = -(-t // h)
    reps_x = -(-t // w)
    tiled = arr
    if reps_y > 1 or reps_x > 1:
        rows = [arr if i % 2 == 0 else arr[::-1] for i in range(reps_y)]
        tiled = np.concatenate(rows, axis=0)
        cols = [tiled if i % 2 == 0 else tiled[:, ::-1] for i in range(reps_x)]
        tiled = np.concatenate(cols, axis=1)
    out[:, :] = tiled[:t, :t]
    return out


def default_stride(patch_size: int, object_size: int | None = None) -> int:
    """Step between patches.

    default_patch_stride() by default, the same step the semantic sliding
    window takes.

    Given *object_size*, the step is tightened so the overlap clears the object
    with margin. That constraint is not cosmetic: predict_tiled discards views
    clipped by a tile edge, and when the overlap is narrower than the object
    almost every view is clipped by something. With the 3/4 rule at patch 384
    (96px overlap) and objects wider than that, most raw detections were
    discarded and the count came out low; widening the overlap past the object
    fixed it. Objects larger than the patch cannot be helped by any stride, so
    the step is floored rather than driven to zero.
    """
    base = default_patch_stride(patch_size)
    if not object_size or object_size <= 0:
        return base
    # A quarter of the object as margin, so a slightly larger-than-typical
    # instance still clears the seam.
    needed = patch_size - int(object_size * 1.25)
    # Never step less than half the patch. Tile count grows with the square of
    # the inverse step, so an object approaching the patch size would otherwise
    # ask for hundreds of tiles to buy an overlap it still cannot have: at
    # patch 384 on a 2560x2048 frame, a 300px object drives 456 tiles against
    # 63 for the plain rule, and it is still clipped. Past this point the patch
    # is simply too small for the object; max_whole_object_px reports that, and
    # a larger patch is the answer rather than more of a smaller one.
    floor = max(1, patch_size // 2)
    return max(floor, min(base, needed))


def plan_tiles(image_size: tuple[int, int], patch_size: int,
               stride: int | None = None, object_size: int | None = None) -> TilePlan:
    """Tile origins covering the image, clamped so no tile leaves the frame.

    The last row and column are pulled back to the edge rather than padded, so
    every tile is real image and the model never sees invented borders. That
    makes the final overlap larger than requested, never smaller.
    """
    w, h = image_size
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    stride = (default_stride(patch_size, object_size) if stride is None
              else max(1, int(stride)))

    def starts(extent: int) -> list[int]:
        if extent <= patch_size:
            return [0]
        pos = list(range(0, extent - patch_size + 1, stride))
        if pos[-1] != extent - patch_size:
            pos.append(extent - patch_size)
        return pos

    xs, ys = starts(w), starts(h)
    return TilePlan(patch_size=patch_size, stride=stride,
                    origins=[(x, y) for y in ys for x in xs],
                    image_size=(w, h))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two axis-aligned boxes given as (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


def touches_tile_edge(
    boxes: np.ndarray, x: int, y: int, size: int, W: int, H: int,
    eps: float = 1.0,
) -> np.ndarray:
    """Which of *boxes* (full-frame coords) are cut by a seam of this tile.

    The frame border is exempt: there is no neighbouring tile to hold that
    side, so a box against it is not a clipped view of anything.

    One rule, two readers. It decides which views to discard when the overlap
    can hold the object whole, and which views are fragments to be stitched
    when it cannot -- and those two must be the same set or a fragment gets
    dropped by one rule and joined by the other.
    """
    touches = np.zeros(len(boxes), dtype=bool)
    if x > 0:
        touches |= boxes[:, 0] <= x + eps
    if y > 0:
        touches |= boxes[:, 1] <= y + eps
    if x + size < W:
        touches |= boxes[:, 2] >= x + size - eps
    if y + size < H:
        touches |= boxes[:, 3] >= y + size - eps
    return touches


#: What a view is asked with, when the question is whether a seam of its tile
#: cuts it. A run records the one its threshold was calibrated with
#: (instance_inference.json, "seam_test") and is counted with that one from
#: then on; a run that records nothing was calibrated with the box.
#:
#: "box" is the detector's regressed box. "mask" is the extent of the pixels
#: the same detection drew.
#:
#: The box is the weaker witness. It is a regression, and next to a seam it
#: stops short of the mask: on the labelled photos of two projects, of the
#: views whose mask reached an inner tile edge the box said so for 68 of 105
#: and for 380 of 530, and the rest missed by a median of 2.5 px and by as much
#: as 171. Each of those is a part of an object kept as if it were the whole of
#: one: a second count of an object the neighbouring tile holds whole, or a
#: fragment nothing stitches because nothing knew it was cut.
SEAM_TEST_BOX = "box"
SEAM_TEST_MASK = "mask"
SEAM_TESTS = (SEAM_TEST_BOX, SEAM_TEST_MASK)


#: Share of the smaller fragment that must be shared for two clipped views to
#: be one object. Two views of one object always overlap by the whole tile
#: overlap band -- a 767px object across a 192px band shares half its shorter
#: fragment -- while two genuinely adjacent objects share no pixels at all, so
#: anything above noise separates them. This is not a tuned number.
FRAGMENT_SHARE = 0.10


def merge_clipped_fragments(
    masks: Sequence[np.ndarray | MaskView],
    class_ids: Sequence[int],
    clipped: Sequence[bool],
    min_share: float = FRAGMENT_SHARE,
) -> list[list[int]]:
    """Group views that are one object seen across a seam. Returns index groups.

    Needed only where no tile can hold the object whole. There, every view of
    it is clipped and dropping them loses the object outright: objects several
    times wider than the overlap came back as a small fraction of their number.

    The association is pixel overlap, not box IoU. Overlapping tiles mean two
    views of one object share the whole overlap band, while two objects lying
    side by side across a seam share nothing -- which is exactly the
    distinction box IoU cannot draw (0.19 to 0.70 for one screw, indexed to
    where the seam fell rather than to whether it was one object).

    Union-find, so an object crossing two seams joins into one group.

    *masks* may be whole-frame arrays or MaskViews; the groups are the same.
    """
    # Bounds first, pixels second. A mask held as the whole frame is 16 MB on
    # a 4608x3456 photo, and ANDing every pair of them outright is tens of
    # gigabytes of memory traffic for a question most pairs answer by not
    # overlapping at all. So each mask is taken at its own size (mask_view):
    # the box test settles the pairs that do not meet, and the ones that do
    # are intersected only inside the rectangle they share.
    views = as_views(masks)
    n = len(views)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if int(class_ids[i]) != int(class_ids[j]):
                continue
            if not (clipped[i] or clipped[j]):
                continue
            a, b = views[i], views[j]
            smaller = min(a.area, b.area)
            if smaller <= 0:
                continue
            if (min(a.x1, b.x1) <= max(a.x0, b.x0)
                    or min(a.y1, b.y1) <= max(a.y0, b.y0)):
                continue
            if shared_pixels(a, b) / smaller >= min_share:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def merge_tile_detections(
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float],
    class_ids: Sequence[int] | None = None,
    iou_threshold: float = 0.7,
) -> list[int]:
    """Greedy highest-confidence-first dedup of detections pooled from tiles.

    Returns the indices to keep. Duplicates arise because overlapping tiles
    see the same object more than once; suppression is per class, so two
    different classes on the same spot both survive.

    Plain IoU, deliberately. An earlier version added a containment test to
    catch views clipped by a tile edge, which scored low IoU against the whole
    view. It made counting several times worse:
    an object with no unclipped view anywhere is seen as two halves that
    neither contain nor overlap each other, so both survive either way, while
    the extra rule started folding genuinely adjacent objects together. Clipped
    views are dropped at the source instead -- see predict_tiled.
    """
    if not len(boxes):
        return []
    arr = np.asarray(boxes, dtype=np.float64)
    conf = np.asarray(confidences, dtype=np.float64)
    cls = (np.asarray(class_ids, dtype=np.int64)
           if class_ids is not None else np.zeros(len(arr), dtype=np.int64))

    keep: list[int] = []
    for i in np.argsort(-conf):
        if any(cls[i] == cls[k] and _iou(arr[i], arr[k]) > iou_threshold for k in keep):
            continue
        keep.append(int(i))
    return sorted(keep)


# Tiles go through the model ONE AT A TIME, and that was measured, not assumed.
#
# A 4608x3456 photo at patch 768 is forty-eight forward passes, and issuing
# them singly leaves the GPU idle between each -- so handing the SDK a list
# looks free. It is not. On that photo, medium weights, threshold 0.35:
#
#     batch 1 twice   confidence identical to 0.0, mask areas identical
#     batch 1 vs 8    confidence differs by 0.065, mask area by 4.8%
#
# The model is perfectly deterministic at a fixed batch; changing the batch
# changes the answer. 0.065 is larger than one step of the calibration grid
# (0.05), so a detection can cross the shipped threshold on batch size alone.
# Serving runs the ONNX graph one tile at a time as well, so batching only the
# trainer would hand serving a threshold measured on numbers it cannot
# reproduce -- the divergence this file exists to prevent.
#
# The saving was 3.42s -> 2.58s. Not worth it.


def _one_patch_size(patch_size: int) -> int:
    """The patch size as an int: one size per photo, the one the model was trained at."""
    try:
        return operator.index(patch_size)
    except TypeError:
        raise TypeError(
            f"patch_size must be one int, not {type(patch_size).__name__}") from None


def iter_tile_detections(
    image,
    predict: Callable[[object], tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    patch_size: int,
    stride: int | None = None,
    keep_clipped: bool = False,
):
    """Yield one tile's surviving detections at a time, in full-frame coords.

    Yields ``(origin, boxes, confidences, class_ids, extras)`` in full-frame
    coordinates. *predict* may return a fourth element -- any sequence with one
    entry per detection, such as masks -- and the matching entries come back in
    ``extras``, already filtered to the views that survived. That keeps a caller
    carrying its own per-detection data from having to re-derive which rows were
    kept, and from depending on when the callback happened to be invoked.

    This is the single description of the tiling geometry and of which views are
    discarded. Both the box-only path and the mask-carrying inference path go
    through it: they used to each implement it, and drifted -- the inference
    copy never dropped clipped views, so on a large photo of many small objects
    it counted nearly twice what this one did.
    """
    size = _one_patch_size(patch_size)
    W, H = image.size

    for x, y in plan_tiles((W, H), size, stride).origins:
        # Clamped to the frame. An image smaller than the patch yields one
        # tile, and cropping past the edge would hand the model a
        # black-padded border it has never seen -- 57% of the frame for a
        # 512px image at patch 784. Clamping makes that case the whole
        # image, resized by the model exactly as it always was, so a patch
        # larger than the source degrades to the single-pass behaviour
        # rather than to garbage.
        crop = image.crop((x, y, min(x + size, W), min(y + size, H)))
        if crop.size != (size, size):
            # Source shorter than the patch: pad exactly as composition
            # does, so the model meets the same frame in both.
            from PIL import Image as _Image
            crop = _Image.fromarray(pad_to_patch(np.asarray(crop), size))
        yield from _tile_rows(predict(crop), x, y, size, W, H, keep_clipped)


def _tile_rows(out, x, y, size, W, H, keep_clipped):
    """One tile's detections, offset into full-frame coords.

    Yields at most once. Split out of the tiling loop so batching the forward
    passes did not have to reindent the rule about which views survive.
    """
    boxes, conf, cls = out[0], out[1], out[2]
    extras = out[3] if len(out) > 3 else None
    if boxes is None or len(boxes) == 0:
        return
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    boxes[:, [0, 2]] += x
    boxes[:, [1, 3]] += y
    conf_arr = np.asarray(conf, dtype=np.float64).ravel()
    cls_arr = (np.asarray(cls).ravel().astype(np.int64)
               if cls is not None else np.zeros(len(boxes), dtype=np.int64))

    # Drop detections clipped by a tile edge.
    #
    # An object straddling a seam is seen whole by the tile containing it and
    # cut off by its neighbour. The two boxes describe different rectangles, so
    # their IoU is low, and varies with where the seam falls, and no IoU
    # threshold both folds them together and keeps adjacent objects apart. The
    # clipped view carries nothing the whole view lacks, so it goes. The frame
    # border is exempt: there is no neighbouring tile to hold that side.
    #
    # That reasoning rests on "seen whole by the tile containing it". An object
    # longer than the overlap has no unclipped view anywhere, and dropping then
    # loses the object rather than a redundant view of it -- so the caller that
    # knows the object size can ask for the fragments instead and stitch them
    # (merge_clipped_fragments).
    touches = touches_tile_edge(boxes, x, y, size, W, H)
    local = (np.arange(len(boxes)) if keep_clipped
             else np.nonzero(~touches)[0])
    if local.size == 0:
        return
    kept_extras = None if extras is None else [extras[int(k)] for k in local]
    yield (x, y), boxes[local], conf_arr[local], cls_arr[local], kept_extras


def predict_tiled(
    image,
    predict: Callable[[object], tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    patch_size: int,
    stride: int | None = None,
    iou_threshold: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, TilePlan]:
    """Run *predict* over tiles of *image* and merge the results.

    Args:
        image: a PIL image; cropped, never resized.
        predict: called with one tile, returns ``(boxes_xyxy, confidences,
            class_ids)`` in tile coordinates. ``class_ids`` may be None.
        patch_size: the side of each square crop, the one the model was
            trained at. One size: a crop of another size would show the
            objects at a scale the model was not trained on.
        stride: step between patches; defaults to patch_size * 3 // 4.
        iou_threshold: box IoU above which two detections are the same object.

    Returns:
        ``(boxes_xyxy, confidences, class_ids, plan)`` in full-frame
        coordinates, deduplicated.
    """
    size = _one_patch_size(patch_size)
    plan = plan_tiles(image.size, size, stride)
    all_boxes: list[list[float]] = []
    all_conf: list[float] = []
    all_cls: list[int] = []
    for _origin, boxes, conf, cls, _extras in iter_tile_detections(
            image, predict, size, stride):
        all_boxes.extend(boxes.tolist())
        all_conf.extend(float(c) for c in conf)
        all_cls.extend(int(c) for c in cls)

    keep = merge_tile_detections(all_boxes, all_conf, all_cls, iou_threshold)
    if not keep:
        return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64), plan)
    idx = np.asarray(keep, dtype=np.int64)
    return (np.asarray(all_boxes, dtype=np.float64)[idx],
            np.asarray(all_conf, dtype=np.float64)[idx],
            np.asarray(all_cls, dtype=np.int64)[idx],
            plan)


def predict_tiled_views(
    image,
    predict: Callable[[object], tuple],
    patch_size: int,
    stride: int | None = None,
    iou_threshold: float = 0.7,
    object_span_px: int | None = None,
    seam_test: str = SEAM_TEST_BOX,
) -> tuple[list[MaskView], list[float], list[int], TilePlan]:
    """Tiled prediction that keeps each detection's mask, at its own size.

    *predict* is called with one tile and returns
    ``(boxes_xyxy, confidences, class_ids, masks)`` in tile coordinates. Each
    mask comes back as a MaskView placed at its true position in the frame, so
    area, centroid and mask IoU are the whole frame's without a whole frame
    being held, and read, for every detection.

    Inference and the training-time threshold calibration both go through this.
    They must: the threshold is chosen by counting validation photos, and if
    calibration counted them a different way than inference will, the number it
    picks is right for a pipeline that never runs.

    *object_span_px* is the longest annotated object, in source pixels. Given
    it, and only when it exceeds what the tiling can hold whole, the clipped
    views are kept and stitched instead of dropped -- see
    merge_clipped_fragments. Left None the behaviour is exactly what it was.

    *seam_test* is what a view is asked with when the question is whether a
    seam cut it (SEAM_TESTS): the detector's box, or the extent of its own
    mask. It is the run's and not the caller's to choose -- the run's threshold
    was calibrated counting one way -- so it is read from the run's contract.
    The one answer serves both readers, as touches_tile_edge asks: the views to
    drop when the overlap holds the object, the fragments to stitch when it
    does not.
    """
    if seam_test not in SEAM_TESTS:
        raise ValueError(f"seam_test is one of {SEAM_TESTS}, not {seam_test!r}")
    by_mask = seam_test == SEAM_TEST_MASK
    W, H = image.size
    size = _one_patch_size(patch_size)
    views: list[MaskView] = []
    confs: list[float] = []
    classes: list[int] = []
    clipped: list[bool] = []
    plan = plan_tiles((W, H), size, stride)
    stitch = (object_span_px is not None
              and int(object_span_px) > plan.max_whole_object_px)
    # Asked of the mask, the question waits for the mask: every view comes back
    # from the tile, and the ones a seam cut are left out here instead.
    for (x, y), b, conf, cls, tile_masks in iter_tile_detections(
            image, predict, size, stride, keep_clipped=stitch or by_mask):
        cut = (None if by_mask else
               touches_tile_edge(np.asarray(b, dtype=np.float64).reshape(-1, 4),
                                 x, y, size, W, H))
        for j, tile_mask in enumerate(tile_masks or []):
            # A padded tile reaches past the frame, and what the model drew out
            # there is not in the photo.
            view = mask_view(tile_mask[: H - y, : W - x], x, y)
            if not view.area:
                continue
            if cut is None:
                # The view's box is the extent of its pixels, upper bounds
                # exclusive: the same rule and the same margin, asked of it.
                is_cut = bool(touches_tile_edge(
                    np.asarray([view.box], dtype=np.float64), x, y, size, W, H)[0])
                if is_cut and not stitch:
                    continue
            else:
                is_cut = bool(cut[j]) if j < len(cut) else False
            views.append(view)
            confs.append(float(conf[j]))
            classes.append(int(cls[j]))
            clipped.append(is_cut)
    if stitch and views:
        merged_views: list[MaskView] = []
        merged_confs: list[float] = []
        merged_classes: list[int] = []
        for group in merge_clipped_fragments(views, classes, clipped):
            best = max(group, key=lambda i: confs[i])
            merged_views.append(union_views([views[i] for i in group]))
            # The most confident view of the object speaks for it: a fragment
            # is a partial view, and averaging would penalise an object for
            # having been cut in more places.
            merged_confs.append(confs[best])
            merged_classes.append(classes[best])
        views, confs, classes = merged_views, merged_confs, merged_classes
    # A view's box is the extent of its pixels, which is what the box of the
    # whole-frame mask was.
    keep = merge_tile_detections([v.box for v in views], confs, classes, iou_threshold)
    return ([views[i] for i in keep], [confs[i] for i in keep],
            [classes[i] for i in keep], plan)


def predict_tiled_masks(
    image,
    predict: Callable[[object], tuple],
    patch_size: int,
    stride: int | None = None,
    iou_threshold: float = 0.7,
    object_span_px: int | None = None,
    seam_test: str = SEAM_TEST_BOX,
) -> tuple[list, list[float], list[int], TilePlan]:
    """predict_tiled_views, with each mask written out as a whole frame.

    For callers that index a mask as an ``(H, W)`` array. The detections, their
    order and every pixel are predict_tiled_views' own; this adds the frames
    and nothing else. A frame per detection is 16 MB each on a 4608x3456 photo,
    so a caller that goes on to compare masks should take the views instead.
    """
    views, confs, classes, plan = predict_tiled_views(
        image, predict, patch_size, stride, iou_threshold, object_span_px, seam_test)
    W, H = image.size
    return [v.paste(H, W) for v in views], confs, classes, plan


# The photo on the GPU, and its tiles cut there.
#
# The SDK takes a PIL tile, turns it into floats on the CPU and uploads those.
# On a 4608x3456 photo that is forty-eight conversions and uploads: a second of
# the 2.2 s a photo took once its masks were no longer whole frames. Uploading
# the photo's bytes once and cutting the tiles on the device leaves 1.2 s.
#
# The floats have to be the SDK's own, to the last bit. The detector turns one
# ulp of difference in its input into different detections (batching does the
# same, see above), and the obvious way to make them on the GPU -- divide by
# 255 there -- is not the CPU's division: of eight photos handed over that way
# none came back with the detections it had. So the 256 values are made once,
# by torchvision's own to_tensor on the CPU, and looked up on the device.
# Everything after that is the SDK's: it is handed the tensor in place of the
# PIL tile and resizes, normalises, runs and decodes it as it would have.
_UNIT_VALUES: dict[str, object] = {}


def _unit_values(device):
    """What torchvision's to_tensor makes of each of the 256 byte values, on *device*."""
    key = str(device)
    values = _UNIT_VALUES.get(key)
    if values is None:
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        ramp = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(1, 256))
        values = to_tensor(ramp).reshape(256).to(device)
        _UNIT_VALUES[key] = values
    return values


class DeviceCrop:
    """A rectangle of a DeviceImage: a view of its bytes, nothing copied."""

    def __init__(self, pixels) -> None:
        self.pixels = pixels                    # (h, w, channels) uint8, on the device
        self.size = (int(pixels.shape[1]), int(pixels.shape[0]))

    def __array__(self, dtype=None, copy=None):
        # A tile short of the patch is mirror-padded on the CPU, as it always
        # was (iter_tile_detections); this is how it gets there.
        arr = self.pixels.cpu().numpy()
        return arr if dtype is None else arr.astype(dtype)

    def unit_floats(self):
        """``(channels, h, w)`` floats in [0, 1]: the tensor to_tensor makes of this tile."""
        import torch

        values = _unit_values(self.pixels.device)
        h, w, channels = self.pixels.shape
        out = torch.empty((channels, h, w), dtype=values.dtype, device=self.pixels.device)
        for c in range(channels):
            # A channel at a time: the lookup wants 64-bit indices, eight bytes
            # a pixel, and a whole frame's worth of them at once is memory the
            # detector may not have to spare.
            out[c] = values[self.pixels[..., c].long()]
        return out


class DeviceImage:
    """A photo's bytes on the detector's device, cropped the way a PIL image is."""

    def __init__(self, image, device) -> None:
        import torch

        self.size = image.size
        self.pixels = torch.from_numpy(np.array(image)).to(device)   # (H, W, channels) uint8

    def crop(self, box) -> DeviceCrop:
        x0, y0, x1, y1 = (int(v) for v in box)
        return DeviceCrop(self.pixels[y0:y1, x0:x1])


def on_model_device(model, image):
    """*image* on the detector's GPU, or *image* itself where that does not apply.

    Only an RGB image and only a CUDA device: that is the combination measured.
    Everything else -- a CPU, a stub model in a test, a grey image the SDK
    refuses anyway -- takes the path it always took. So does a photo that
    cannot be put there for any reason, the GPU having no room for it among
    them: this is a faster way to the same detections, never the only way.
    """
    device = getattr(getattr(model, "model", None), "device", None)
    if device is None or getattr(image, "mode", None) != "RGB":
        return image
    try:
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            return image
        return DeviceImage(image, device)
    except Exception as exc:  # noqa: BLE001 -- whatever it was, the PIL path still works
        logger.warning("tiles stay on the CPU for this image: %s", exc)
        return image


def sdk_predict(model, image, threshold: float):
    """The SDK's detections for one image or tile, wherever it is held.

    One already on the device is handed over as the tensor the SDK's own
    to_tensor would have made of it. Resize, normalisation, the network and
    the decoding all stay the SDK's, in the SDK.

    The resize is asked to antialias. That is how a picture reaches the model
    everywhere else -- in training and validation, in the exported runtimes,
    in the contract a run writes for them (resize: bilinear_antialias) -- and
    predict() alone does not unless it is told to. Where a 12 megapixel photo
    is brought down to the model input the two are different pictures: over
    128 photos the same weights counted one or two objects more or fewer in
    about one photo in 25 without it, and in none with it.
    """
    if isinstance(image, DeviceImage):
        image = image.crop((0, 0, *image.size))
    if isinstance(image, DeviceCrop):
        try:
            floats = image.unit_floats()
        except Exception as exc:  # noqa: BLE001 -- the card out of room for the copy, most likely
            # The same detections the slower way, as on_model_device promises:
            # the tile comes back off the GPU and goes in as a picture.
            logger.warning("this tile goes through the CPU path: %s", exc)
            from PIL import Image

            return model.predict(Image.fromarray(np.asarray(image)), threshold=threshold, antialias=True)
        # include_source_image only decides whether the SDK attaches a copy of
        # its input to the result, which for a tensor means pulling the tile
        # back off the GPU. Nothing here reads it.
        return model.predict(floats, threshold=threshold,
                             include_source_image=False, antialias=True)
    return model.predict(image, threshold=threshold, antialias=True)


def sdk_tile_predict(model, threshold: float):
    """Adapt an RF-DETR-style model to the *predict* callback above."""
    def predict(crop):
        det = sdk_predict(model, crop, threshold)
        n = 0 if det.mask is None else len(det.mask)
        if not n:
            return np.zeros((0, 4)), np.zeros(0), None, []
        return (np.asarray(det.xyxy, dtype=np.float64).reshape(-1, 4),
                np.asarray(det.confidence, dtype=np.float64),
                np.asarray(det.class_id) if det.class_id is not None else None,
                [np.asarray(m).astype(bool) for m in det.mask])
    return predict
