# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Copy-paste synthetic composer for instance segmentation.

Turns ordinary semantic masks into a COCO instance dataset with exact
per-instance visible masks:

  * cutouts        = connected components inside the single-object area band
  * real full-GT   = source images where every blob is single-object sized
  * background     = source images with foreground inpainted away
  * composition    = painter's algorithm (later paste occludes earlier), so
                     every instance's visible mask is known exactly -- and so
                     is its AMODAL mask, the extent it had before the pastes
                     that came after it. That is a label nobody can annotate
                     on a real photograph, and it costs one array copy here
  * stack pairs    = two cutouts rotated onto a shared PCA axis and placed at
                     contact-to-slight-overlap along it — the configuration a
                     detector otherwise fuses into one instance

Inputs are in-memory ``(item_id, image_bgr, foreground_mask)`` triples; the
caller owns storage. All randomness flows from ``ComposeConfig.seed``.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..image_io import imwrite as _imwrite

_MIN_BLOB_AREA = 300
#: Manifest for real photos too large to be one inference tile. Beside the
#: detector's own COCO, never inside it -- see compose_dataset_split.
REAL_ANNOTATIONS_NAME = "_real_annotations.coco.json"

_MIN_VISIBLE_FRACTION = 0.55   # of a cutout's own area when pasted
#: Values for ComposeConfig.arrangement.
ARRANGEMENT_SCATTERED = "scattered"
ARRANGEMENT_ALIGNED = "aligned"

#: Slack around the shared axis in aligned mode, in degrees.
ARRANGEMENT_JITTER_DEG = 4.0

_KEEP_VISIBLE_FRACTION = 0.22  # after later pastes occlude it
_KEEP_VISIBLE_AREA = 400


@dataclass
class ComposeConfig:
    n_train: int = 500
    n_val: int = 80
    objects_min: int = 4
    objects_max: int = 8
    # P(2 stack pairs) = stack_pair_prob * pair2_share, P(1 pair) = the rest.
    stack_pair_prob: float = 0.55
    pair2_share: float = 0.36
    seed: int = 42
    area_band: tuple[int, int] | None = None  # None = estimate from blobs
    #: How the objects lie in the real frame. "scattered" is the original
    #: behaviour and the right one for parts tipped into a tray: every cutout
    #: is turned to a uniformly random angle, because a screw has no canonical
    #: orientation. "aligned" is for objects that are always placed the same
    #: way up -- boxes stacked in rows on a shelf, parts in a jig -- where a random
    #: angle trains the model on an arrangement it will never be shown. Where
    #: every annotated instance sits within a few degrees of horizontal and
    #: the composites turn them through the full circle, a run can score high
    #: on those composites while counting the real photo badly.
    arrangement: str = "scattered"
    scale_jitter: tuple[float, float] = (0.92, 1.08)
    brightness_jitter: tuple[float, float] = (0.92, 1.08)
    stack_overlap: tuple[float, float] = (0.80, 0.97)
    bg_plate_count: int = 48
    bg_plate_stride: int = 8
    # The fewest plates a run is composed on, where it has that many sources.
    # See collect_material: one plate in every bg_plate_stride sources is a
    # rule for projects with sources to spare.
    bg_plate_min: int = 8
    # Patch mode: build canvases by cropping the inpainted plate to this size
    # and pasting cutouts at their native scale, instead of using the whole
    # plate and normalising cutout size to it. Named to match the semantic
    # side, which trains on patches cropped at native resolution and evaluates
    # with a sliding window over the same size.
    #
    # It exists so training can match sliding-window inference. Whole-plate
    # canvases are the source resolution, and the detector resizes its input to
    # a fixed square, so a 2560x2048 photo arrives at 432 and a 110px screw
    # becomes 18px. Tiles are already the input size, so nothing is resized and
    # the object keeps the pixel size the camera gave it -- the same size the
    # tiled inference path will show the model.
    #
    # None keeps the whole-plate behaviour.
    patch_size: int | None = None
    #: Choose patch_size from the measured objects instead of taking it as
    #: given (see plan_patch_size). patch_size is then the floor: kept while the
    #: tile overlap holds the largest object whole, raised until it does, and
    #: replaced by whole-plate mode once that patch would be as large as the
    #: sources themselves. Settled before anything is composed, and the stats
    #: report the value chosen, because inference has to tile at that size.
    auto_patch: bool = False
    #: Lower objects_min/objects_max to what one canvas can hold (see
    #: plan_objects_per_canvas). Only ever lowers: a range that fits is used
    #: as asked.
    fit_objects: bool = False
    #: Whole-plate mode only: the longest side an image is written at (see
    #: whole_photo_size). The detector resizes whatever it is given to its own
    #: square input, so a 4608x3456 canvas trains at 432 however it is stored.
    #: What the stored size does decide is the validation pass, which scales
    #: every predicted mask back to it: 200 masks of 16 megapixels for each
    #: image of the batch. And the fine-tune's resize does not antialias where
    #: the one inference uses does, so a frame stored ten times the input size
    #: trains on a different image than the one it is counted from.
    #: None writes every image at the size it was composed at.
    whole_max_side: int | None = None


@dataclass
class Material:
    cutouts: list = field(default_factory=list)      # (rgb, alpha) patches
    real_full: list = field(default_factory=list)    # (item_id, image, [inst_mask...])
    bg_plates: list = field(default_factory=list)    # inpainted backgrounds
    area_band: tuple[int, int] = (0, 0)              # dominant-resolution band
    # {"WxH": [lo, hi]} — the band actually applied per source resolution
    area_bands_by_resolution: dict = field(default_factory=dict)
    # Parallel to cutouts / bg_plates: the source resolution each piece came
    # from, plus the single-object median area per (class, resolution). To put
    # a cutout on a plate from another resolution the composer compares that
    # cutout's OWN class median at both resolutions — a pure pixel-scale
    # conversion. Comparing medians across classes instead would rescale by
    # the class size ratio, which is not a scale difference at all.
    # Empty lists = uniform scale (legacy).
    cutout_res: list = field(default_factory=list)
    plate_res: list = field(default_factory=list)
    med_by_key: dict = field(default_factory=dict)
    # Semantic class id per cutout (parallel to cutouts) and the sorted set
    # of classes any source contributed — the composer and the COCO writer
    # carry these through so one model counts several classes at once.
    cutout_classes: list = field(default_factory=list)
    class_ids: list = field(default_factory=list)
    # Exclusion accounting — touching objects merge into one connected
    # component whose area falls outside the band; these counters make that
    # silent loss visible in the compose stats/log.
    n_blobs_excluded_band: int = 0    # blobs outside the area band
    n_blobs_excluded_border: int = 0  # in-band blobs clipped at the border
    # Longest side of the largest annotated object, in source pixels. The
    # area band cannot answer this -- a 767x100 bar and a 277x277 square have
    # the same area and only one of them fits inside a 768 tile. Tiled
    # inference discards every view an object straddles, so a span wider than
    # the tile overlap means the count reads low with nothing reporting why.
    object_span_px: int = 0
    n_real_excluded_band: int = 0     # images dropped from real_full
    # Sources whose regions agree with each other and not with the band of
    # their class: taken nearer or farther than the rest, and read with a band
    # of their own (own_scale_band).
    n_own_scale: int = 0
    n_blobs_split: int = 0            # merged blobs recovered by splitting
    n_objects_recovered: int = 0      # objects those splits added to the GT


def estimate_single_object_band(areas: list[int]) -> tuple[int, int]:
    """Estimate the single-object blob-area band from all foreground blobs.

    Assumes single objects are the most common blob population; merged blobs
    sit at rough integer multiples of the median. A relative band around the
    median separates them without any per-project tuning.
    """
    if not areas:
        raise ValueError("no foreground blobs to estimate the area band from")
    med = float(np.median(np.asarray(areas, dtype=np.float64)))
    return int(med * 0.5), int(med * 1.7)


def _blobs(mask: np.ndarray) -> tuple[np.ndarray, list]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= _MIN_BLOB_AREA:
            out.append((i, a, stats[i]))
    return lab, out


def class_ids_in(mask: np.ndarray) -> list[int]:
    """Class ids present in a label mask (0 = background, 255 = ignore)."""
    return sorted(int(v) for v in np.unique(mask) if v not in (0, 255))


def estimate_bands_by_class_resolution(
    sources: list[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[dict[tuple[int, tuple[int, int]], tuple[int, int]],
           dict[tuple[int, tuple[int, int]], int]]:
    """Estimate a single-object area band per (class, image resolution).

    Classes are sized independently for the same reason resolutions are:
    a nut and a screw in the same frame have different single-object areas,
    so one shared median would exclude both populations.

    Returns ({(class_id, (h, w)): (lo, hi)}, {key: n_blobs}).
    """
    areas: dict[tuple[int, tuple[int, int]], list[int]] = {}
    for _, _, label in sources:
        res = label.shape[:2]
        for cid in class_ids_in(label):
            _, bl = _blobs((label == cid).astype(np.uint8))
            if bl:
                areas.setdefault((cid, res), []).extend(a for _, a, _ in bl)
    bands = {k: estimate_single_object_band(v) for k, v in areas.items()}
    counts = {k: len(v) for k, v in areas.items()}
    return bands, counts


#: How far a blob's area may sit from an exact multiple of the single-object
#: median and still be read as that many merged objects. Merged pairs of
#: touching objects come in within a few hundredths of 2.
_MERGE_RATIO_TOL = 0.25


def split_merged_blob(mask: np.ndarray, n: int) -> list[np.ndarray] | None:
    """Split a blob of *n* touching objects, or return None if it cannot.

    Touching parts merge into one connected component whose area sits at a
    near-integer multiple of the single-object median, and until this existed
    the whole image was discarded as unusable ground truth -- on a project with
    few annotated images that could be most of them, which left the validation
    split with no real GT at all and the count threshold silently uncalibrated.

    A distance transform separates them: the centre of each object is far from
    the background, the join between two is not. Seeds are taken at the highest
    threshold that yields exactly *n* of them, so the split is only accepted
    when the shape actually argues for *n* -- a blob that is one misshapen
    object never produces two peaks and is refused rather than invented.
    """
    m = np.ascontiguousarray(mask.astype(np.uint8))
    if n < 2 or m.sum() == 0:
        return None
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    peak = float(dist.max())
    if peak <= 0:
        return None
    for frac in (0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3):
        _, sure = cv2.threshold(dist, frac * peak, 255, 0)
        sure = sure.astype(np.uint8)
        k, markers = cv2.connectedComponents(sure)
        if k - 1 != n:
            continue
        markers = markers + 1
        markers[cv2.subtract(m, sure // 255) > 0] = 0
        markers = cv2.watershed(cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR), markers)
        parts = [(markers == lbl).astype(np.uint8) for lbl in range(2, n + 2)]
        if all(p.sum() for p in parts):
            return parts
    return None


def split_into_singles(mask: np.ndarray, area: int, med: float,
                       lo: int, hi: int) -> list[np.ndarray] | None:
    """The single objects a region above the band comes apart into, or None.

    *med* is the single-object median the band (*lo*, *hi*) was drawn around.
    A region is taken for touching objects only when its area is close to a
    whole number of them, its shape argues for that number (split_merged_blob)
    and every piece is itself the size of a single object.
    """
    ratio = area / med if med > 0 else 0.0
    n = int(round(ratio))
    parts = (split_merged_blob(mask, n)
             if n >= 2 and abs(ratio - n) <= _MERGE_RATIO_TOL
             else None)
    # Only trust a split whose pieces look like single objects.
    if parts and all(lo <= int(pt.sum()) <= hi for pt in parts):
        return parts
    return None


#: Regions of a class a photo needs before they are let speak for the distance
#: it was taken from. Two that agree with each other could as well be two
#: pairs.
OWN_SCALE_MIN_REGIONS = 3


def own_scale_band(lab: np.ndarray, blobs: list, lo: int, hi: int,
                   med: float) -> tuple[int, int] | None:
    """The band of a photo taken nearer or farther than the rest, or None.

    *lab* and *blobs* are one class's regions in one photo, as _blobs returns
    them; (*lo*, *hi*) is the band of that class at that resolution and *med*
    the median it was drawn around.

    The band is a statement about pixels, and the pixels an object covers
    change with the distance it is photographed from: step back until it is 0.7
    of the width it had and its area has halved. A fixed camera never does
    that. A hand-held one does it between any two shots, and a photo taken
    nearer or farther than most then has regions outside the band of their
    class. It was read as a photo of touching objects, or of fragments: those
    regions gave no cutout, and the photo was never one a count was checked
    against. On a project of 15 hand-held photos that was 6 of the photos and
    28 of the 90 objects.

    What tells such a photo from one of touching objects is that its regions
    agree with each other. So where a photo has at least OWN_SCALE_MIN_REGIONS
    regions of a class, not all of them inside the class's band, none of them
    as large as two of the smallest, and every one of them inside the same
    band drawn around the photo's own median, that is the band the photo is
    read with.

    "As large as two of the smallest" is the tolerance a region is taken for
    two objects at anywhere else (_MERGE_RATIO_TOL): 1.75 of it. Without that,
    two single objects beside three pairs that do not come apart pass for five
    objects photographed from nearer, since the band reaches down to half its
    median. It also means a class whose single objects differ that much among
    themselves -- screws of two lengths -- gets nothing from this: in such a
    photo sizes cannot tell a large object from two small ones, and it is left
    to the class's band as before.

    One other reading the areas cannot rule out: a photo in which every region
    is the same number of touching objects. That is asked of the shapes, with
    the test a region above the band is always put to. Where any of them comes
    apart into single objects of the class's usual size (split_into_singles),
    the photo is not one taken nearer, and None leaves it to the class's band
    as before.
    """
    areas = [a for _i, a, _st in blobs]
    if len(areas) < OWN_SCALE_MIN_REGIONS or all(lo <= a <= hi for a in areas):
        return None
    if max(areas) >= (2.0 - _MERGE_RATIO_TOL) * min(areas):
        return None
    own_lo, own_hi = estimate_single_object_band(areas)
    if not all(own_lo <= a <= own_hi for a in areas):
        return None
    for i, a, _st in blobs:
        if a > hi and split_into_singles(lab == i, a, med, lo, hi) is not None:
            return None
    return own_lo, own_hi


def collect_material(
    sources: list[tuple[str, np.ndarray, np.ndarray]],
    cfg: ComposeConfig,
    exclude_ids: set[str] | None = None,
) -> Material:
    """Extract cutouts, real full-GT images and background plates.

    ``sources`` yields (item_id, image_bgr, label_mask). The label mask
    carries semantic class ids (0 = background, 255 = ignore); a plain 0/1
    binary mask is the single-class case. Items in ``exclude_ids`` (e.g. an
    evaluation holdout) contribute nothing.

    The single-object area band is estimated per (class, resolution) — see
    estimate_bands_by_class_resolution; a manual ``cfg.area_band`` overrides
    it for every class. ``Material.area_band`` reports the band of the
    (class, resolution) with the most blobs. A photo taken nearer or farther
    than the rest is read with a band of its own -- see own_scale_band.
    """
    exclude_ids = exclude_ids or set()
    manual_band = cfg.area_band
    bands: dict[tuple[int, tuple[int, int]], tuple[int, int]] = {}
    if manual_band is None:
        bands, blob_counts = estimate_bands_by_class_resolution(sources)
        if not bands:
            raise ValueError("no foreground blobs to estimate the area band from")
        dominant = max(bands, key=lambda k: blob_counts.get(k, 0))
        default_band = bands[dominant]
    else:
        default_band = manual_band

    # Single-object median per (class, resolution) key (band = med*0.5 ..
    # med*1.7, so med ~= lo*2) — drives the composer's cross-resolution
    # rescaling. A cutout whose key is absent is simply left unscaled, so
    # there is no default: a fallback median would silently reintroduce a
    # cross-class ratio, which is the bug this table replaced.
    med_by_key = {k: max(float(b[0]) * 2.0, 1.0) for k, b in bands.items()}

    mat = Material(area_band=default_band)
    mat.med_by_key = dict(med_by_key)
    mat.area_bands_by_resolution = {
        f"class{cid}@{res[1]}x{res[0]}": list(b)
        for (cid, res), b in sorted(bands.items())}
    seen_classes: set[int] = set()
    plate_of: set[int] = set()
    for idx, (item_id, img, label) in enumerate(sources):
        if item_id in exclude_ids:
            continue
        h, w = label.shape[:2]
        res = label.shape[:2]
        fg_any = ((label != 0) & (label != 255)).astype(np.uint8)
        image_ok = True  # every blob of every class within its band
        own_scale = False  # some class of it was read with the photo's own band
        real_instances: list[tuple[np.ndarray, int]] = []
        for cid in class_ids_in(label):
            seen_classes.add(cid)
            lo, hi = bands.get((cid, res), default_band)
            # Median single-object area for this key; the band is med*0.5..
            # med*1.7, so lo*2 recovers it. A manual band has no table.
            med = mat.med_by_key.get((cid, res), float(lo) * 2.0)
            lab, bl = _blobs((label == cid).astype(np.uint8))
            # A band set by hand is the user's word about every photo.
            own = own_scale_band(lab, bl, lo, hi, med) if manual_band is None else None
            if own is not None:
                # Every region of the class is inside it, so below each is
                # taken as the single object it is and nothing is split.
                lo, hi = own
                own_scale = True
            for i, a, st in bl:
                if a > hi:
                    # Above the band is normally several touching objects.
                    # Split them rather than discarding the image: the GT is
                    # recoverable, and dropping it is what left projects with
                    # no real validation images and an uncalibrated threshold.
                    parts = split_into_singles(lab == i, a, med, lo, hi)
                    if parts is not None:
                        mat.n_blobs_split += 1
                        mat.n_objects_recovered += len(parts) - 1
                        real_instances.extend((pt, cid) for pt in parts)
                        for pt in parts:
                            mat.object_span_px = max(mat.object_span_px,
                                                     _span_px(pt))
                        # Not offered as cutouts: a piece carries its
                        # neighbour's pixels along the join, and composition
                        # pastes the image content, not just the silhouette.
                        continue
                    mat.n_blobs_excluded_band += 1
                    image_ok = False
                    continue
                if a < lo:
                    mat.n_blobs_excluded_band += 1
                    image_ok = False
                    continue
                real_instances.append(((lab == i).astype(np.uint8), cid))
                x, y = st[cv2.CC_STAT_LEFT], st[cv2.CC_STAT_TOP]
                bw, bh = st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_HEIGHT]
                # Recorded before the border test below, which drops the blob
                # as a cutout but leaves it in the GT this run is measured on.
                mat.object_span_px = max(mat.object_span_px, int(max(bw, bh)))
                if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                    mat.n_blobs_excluded_border += 1
                    continue  # touches the border: probably clipped
                alpha = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
                mat.cutouts.append((img[y:y + bh, x:x + bw].copy(), alpha))
                mat.cutout_res.append(res)
                mat.cutout_classes.append(cid)
        if own_scale:
            mat.n_own_scale += 1
        if real_instances and image_ok:
            mat.real_full.append((item_id, img, real_instances))
        elif real_instances:
            # At least one out-of-band blob (typically touching objects merged
            # into one component): the whole image is unusable as real GT.
            mat.n_real_excluded_band += 1
        if (len(mat.bg_plates) < cfg.bg_plate_count
                and idx % cfg.bg_plate_stride == cfg.bg_plate_stride - 1):
            dil = cv2.dilate(fg_any, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            mat.bg_plates.append(cv2.inpaint(img, dil, 5, cv2.INPAINT_TELEA))
            # The plate's pixel scale is its resolution; which classes happen
            # to appear in this source is irrelevant to it.
            mat.plate_res.append(res)
            plate_of.add(idx)
    floor = min(cfg.bg_plate_count, cfg.bg_plate_min)
    if len(mat.bg_plates) < floor:
        # One source in every bg_plate_stride is a rule for projects with
        # sources to spare, and short of that it starves the run. With fewer
        # sources than the stride the loop above produced nothing, and stopping
        # at one plate meant all three hundred composites shared a single
        # background, inpainted from a single photo. That was mended for the
        # case of no plate at all, which left the next one standing: from
        # eight sources to fifteen the loop produces exactly one, so a project
        # of ten was composed on one background where a project of seven got
        # seven. So the floor is a number of plates, not "any". The sources
        # the stride passed over are taken, spread evenly through them, until
        # there are bg_plate_min plates or no source is left. They are already
        # decoded and in hand, so each costs one inpaint.
        rest = [idx for idx, (item_id, _img, _label) in enumerate(sources)
                if item_id not in exclude_ids and idx not in plate_of]
        need = floor - len(mat.bg_plates)
        if len(rest) > need:
            rest = [rest[int((k + 0.5) * len(rest) / need)] for k in range(need)]
        extra = set(rest)
        for idx, (_item_id, img, label) in enumerate(sources):
            if idx not in extra:
                continue
            fg_any = ((label != 0) & (label != 255)).astype(np.uint8)
            dil = cv2.dilate(fg_any, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            mat.bg_plates.append(cv2.inpaint(img, dil, 5, cv2.INPAINT_TELEA))
            mat.plate_res.append(label.shape[:2])
    mat.class_ids = sorted(seen_classes)
    return mat


# ── geometry ────────────────────────────────────────────────────

def _span_px(mask: np.ndarray) -> int:
    """Longest side of a mask's bounding box, or 0 when the mask is empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0
    return int(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))


def axis_angle(alpha: np.ndarray) -> float:
    """Principal-axis angle of a mask in pixel coords (atan2(dy, dx), degrees)."""
    ys, xs = np.nonzero(alpha)
    pts = np.stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    cov = pts @ pts.T / pts.shape[1]
    _, evecs = np.linalg.eigh(cov)
    v = evecs[:, -1]
    return float(np.degrees(np.arctan2(v[1], v[0])))


# ── settings chosen from the material ───────────────────────────

#: Overlap a patch has to give the largest object, as a multiple of its span.
#: The same 1.25 margin tiled.default_stride uses, so a slightly larger than
#: typical instance still clears the seam.
TILE_OBJECT_MARGIN = 1.25

#: Share of a canvas the objects of one composite may cover between them.
#: Pasting accepts a piece with 55% of it visible, so a crowded canvas does
#: take more -- but then the pieces hide each other, and a class that is told
#: apart by a detail on the object (a scratch, a chip) loses the detail while
#: keeping the label. Half the canvas keeps them mostly whole.
CANVAS_FILL = 0.5


def suggested_patch_for_span(span_px: int) -> int:
    """Smallest 256-aligned patch whose overlap clears *span_px* with margin.

    The overlap is a quarter of the patch (tiling_geometry.default_patch_stride),
    so clearing an object with the TILE_OBJECT_MARGIN default_stride uses needs
    patch >= 5 x span. Rounded up to 256 because the model resolutions and the
    existing defaults are all multiples of it.
    """
    need = span_px * 4 * TILE_OBJECT_MARGIN
    return int(-(-need // 256) * 256)


def tile_overlap_px(patch_size: int) -> int:
    """Overlap between neighbouring tiles at the default stride."""
    from .tiled import default_stride

    return int(patch_size) - default_stride(int(patch_size))


def plan_patch_size(span_px: int, floor: int, largest_side: int) -> int | None:
    """The patch an auto run composes and infers at.

    *floor* (twice the model input, the fixed default before this existed) is
    kept whenever its tile overlap already holds the largest object whole --
    the same test the trainer's patch-too-small note makes -- so a project of
    objects that fit tiles exactly as it did. A larger object raises the patch
    to the smallest one that shows it whole in a single tile.

    When that patch is no smaller than the largest source there is nothing
    left to tile, and None selects whole-plate mode: the image is composed and
    inferred whole, resized once to the model input. The case it exists for is
    a frame filled by one or two objects -- at the fixed 768 a 1280x960 photo
    of a 760px part had every part cut by a seam and shrunk to fit the canvas
    in composition, while inference showed it at full size across two tiles.

    The floor is held to the same test. A 512px photo under a 768 floor is one
    tile, and what the photo does not fill is filled with its mirror image
    (tiled.pad_to_patch): more than half of what the detector is shown is a
    reflection, it finds the reflected objects as readily as the real ones,
    and where a reflected object's mask runs a few pixels over the line into
    the photo, those pixels are counted as an object. On two projects of such
    photos that was 15 of the 22 detections that matched no label.
    """
    need = plan_patch_floor_or_larger(span_px, floor)
    if largest_side > 0 and need >= largest_side:
        return None
    return need


def plan_patch_floor_or_larger(span_px: int, floor: int) -> int:
    """The patch plan_patch_size settles on while there is something to tile."""
    floor = int(floor)
    if span_px <= 0 or span_px <= tile_overlap_px(floor):
        return floor
    return max(floor, suggested_patch_for_span(span_px))


def plan_objects_per_canvas(objects_min: int, objects_max: int,
                            canvas_hw: tuple[int, int],
                            object_area_px: float) -> tuple[int, int]:
    """The objects-per-canvas range, lowered to what a canvas holds.

    Capacity is CANVAS_FILL of the canvas over the median object area. A range
    that fits is returned unchanged; otherwise the maximum drops to the
    capacity and the minimum keeps its share of the maximum, so 4-8 on a
    canvas that holds two becomes 1-2 rather than a fixed two.
    """
    objects_min, objects_max = int(objects_min), int(objects_max)
    h, w = int(canvas_hw[0]), int(canvas_hw[1])
    if object_area_px <= 0 or h <= 0 or w <= 0:
        return objects_min, objects_max
    cap = max(1, int(CANVAS_FILL * h * w // float(object_area_px)))
    if cap >= objects_max:
        return objects_min, objects_max
    new_min = max(1, cap * objects_min // max(objects_max, 1))
    return min(new_min, cap), cap


def _canvas_hw(mat: Material, patch_size: int | None) -> tuple[int, int]:
    """(h, w) of the canvases _synth_once composes for this material."""
    if patch_size:
        # pad_to_patch: every canvas is the full patch, whatever the plate.
        return int(patch_size), int(patch_size)
    sizes = [tuple(r) for r in mat.plate_res] or [p.shape[:2] for p in mat.bg_plates]
    if not sizes:
        return 0, 0
    # The most common plate, which is what most composites are built on.
    best = max(set(sizes), key=sizes.count)
    return int(best[0]), int(best[1])


def resolve_auto_settings(
    cfg: ComposeConfig,
    materials: list[Material],
    largest_side: int,
    report: Callable[[str], None] | None = None,
) -> tuple[ComposeConfig, dict]:
    """Turn auto_patch / fit_objects into concrete values for this material.

    Returns the config to compose with (both flags cleared, so composing it
    again cannot re-plan) and a record of what was chosen and why, for the
    stats. *materials* is every Material the run collected -- the largest
    object of any of them has to fit -- with the training one first, whose
    plates and cutouts decide the canvas and the object size.
    """
    def _say(msg: str) -> None:
        if report is not None:
            report(msg)

    plan: dict = {}
    if cfg.auto_patch:
        floor = int(cfg.patch_size or 0)
        if floor <= 0:
            raise ValueError("auto_patch needs patch_size set to the floor")
        span = max((m.object_span_px for m in materials), default=0)
        patch = plan_patch_size(span, floor, largest_side)
        overlap = tile_overlap_px(floor)
        plan.update(patch_auto=True, patch_floor=floor, object_span_px=span,
                    largest_source_px=int(largest_side), patch_size=patch)
        if patch == floor:
            _say(f"patch size (auto): {patch} -- the largest object spans "
                 f"{span}px, which the {overlap}px tile overlap holds whole")
        elif patch is None and plan_patch_floor_or_larger(span, floor) == floor:
            _say(f"patch size (auto): off -- a {floor}px patch is no smaller "
                 f"than the {largest_side}px sources, so there is nothing to "
                 f"tile: every image is composed and inferred whole")
        elif patch is None:
            _say(f"patch size (auto): off -- the largest object spans {span}px; "
                 f"showing it whole in one tile takes a "
                 f"{suggested_patch_for_span(span)}px patch, no smaller than the "
                 f"{largest_side}px sources, so every image is composed and "
                 f"inferred whole")
        else:
            _say(f"patch size (auto): {patch} -- the largest object spans "
                 f"{span}px, wider than the {overlap}px overlap of a {floor} "
                 f"patch; {patch} shows it whole in one tile")
        cfg = replace(cfg, patch_size=patch, auto_patch=False)
    if cfg.fit_objects:
        mat = materials[0]
        canvas = _canvas_hw(mat, cfg.patch_size)
        areas = sorted(int(a.sum()) for _rgb, a in mat.cutouts)
        area = float(areas[len(areas) // 2]) if areas else 0.0
        lo, hi = plan_objects_per_canvas(cfg.objects_min, cfg.objects_max, canvas, area)
        plan.update(objects_fitted=(lo, hi) != (cfg.objects_min, cfg.objects_max),
                    objects_asked=[cfg.objects_min, cfg.objects_max],
                    objects_min=lo, objects_max=hi,
                    canvas_hw=list(canvas), median_object_area_px=int(area))
        if (lo, hi) != (cfg.objects_min, cfg.objects_max):
            _say(f"objects per canvas (auto): {lo}-{hi} instead of "
                 f"{cfg.objects_min}-{cfg.objects_max} -- a {canvas[1]}x{canvas[0]} "
                 f"canvas holds about {hi} objects of the median {int(area)}px^2 "
                 f"without them covering each other")
        cfg = replace(cfg, objects_min=lo, objects_max=hi, fit_objects=False)
    return cfg, plan


class _Composer:
    def __init__(self, mat: Material, cfg: ComposeConfig):
        self.mat = mat
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)

    def _warp(self, rgb: np.ndarray, alpha: np.ndarray, ang: float, sc: float):
        h, w = alpha.shape
        diag = int(np.hypot(h, w) * sc) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[0, 2] += (diag - w) / 2
        M[1, 2] += (diag - h) / 2
        rgb2 = cv2.warpAffine(rgb, M, (diag, diag), flags=cv2.INTER_LINEAR)
        a2 = cv2.warpAffine(alpha, M, (diag, diag), flags=cv2.INTER_NEAREST)
        lo, hi = self.cfg.brightness_jitter
        rgb2 = np.clip(rgb2.astype(np.float32) * self.rng.uniform(lo, hi), 0, 255).astype(np.uint8)
        return rgb2, a2

    def _jitter_deg(self) -> float:
        """A few degrees of slack around the shared axis, for aligned scenes.

        Not zero: real placement is hand-done and never perfectly square, and
        a model trained on exactly one angle has no slack for the day the
        camera is nudged.
        """
        return self.rng.uniform(-ARRANGEMENT_JITTER_DEG, ARRANGEMENT_JITTER_DEG)

    def _rot_random(self, rgb, alpha, base_scale: float = 1.0):
        if self.cfg.arrangement == ARRANGEMENT_ALIGNED:
            # Land the cutout's own axis back on horizontal rather than
            # turning it somewhere new. For a source that was already
            # horizontal this is close to a no-op, which is the point.
            return self._rot_to(rgb, alpha, self._jitter_deg(), base_scale)
        rgb2, a2 = self._warp(rgb, alpha, self.rng.uniform(0, 360),
                              base_scale * self.rng.uniform(*self.cfg.scale_jitter))
        if self.rng.random() < 0.5:
            rgb2, a2 = cv2.flip(rgb2, 1), cv2.flip(a2, 1)
        return rgb2, a2

    def _rot_to(self, rgb, alpha, target_deg, base_scale: float = 1.0):
        # cv2.getRotationMatrix2D(angle=a) maps a pixel-space direction phi to
        # phi - a, so a = intrinsic - target lands the axis on target. The
        # random extra 180 flips which end leads (head-head / head-tip / tip-tip).
        ang = axis_angle(alpha) - target_deg
        if self.rng.random() < 0.5:
            ang += 180.0
        return self._warp(rgb, alpha, ang,
                          base_scale * self.rng.uniform(*self.cfg.scale_jitter))

    def _fit_to_canvas(self, rgb, a, H, W):
        """Hard cap: a piece must fit the canvas (85% of each side).

        Cross-resolution rescaling normally keeps pieces canvas-sized, but a
        piece that still overflows (manual band override, extreme aspect)
        would make the placement randint range empty — shrink it instead.
        """
        ph, pw = a.shape
        f = min(0.85 * W / pw, 0.85 * H / ph, 1.0)
        if f < 1.0:
            nw, nh = max(1, int(pw * f)), max(1, int(ph * f))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_NEAREST)
        return rgb, a

    def _paste(self, canvas, inst_masks, rgb, a, px, py, class_id: int = 1) -> bool:
        H, W = canvas.shape[:2]
        ph, pw = a.shape
        x0, y0 = max(px, 0), max(py, 0)
        x1, y1 = min(px + pw, W), min(py + ph, H)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return False
        sub_a = a[y0 - py:y1 - py, x0 - px:x1 - px]
        sub_rgb = rgb[y0 - py:y1 - py, x0 - px:x1 - px]
        if int(sub_a.sum()) / max(int(a.sum()), 1) < _MIN_VISIBLE_FRACTION:
            return False
        sh = cv2.GaussianBlur(sub_a.astype(np.float32), (9, 9), 0) * 0.25
        sy, sx = min(y0 + 4, H - 1), min(x0 + 3, W - 1)
        h_s, w_s = min(H - sy, sub_a.shape[0]), min(W - sx, sub_a.shape[1])
        region = canvas[sy:sy + h_s, sx:sx + w_s].astype(np.float32)
        canvas[sy:sy + h_s, sx:sx + w_s] = (region * (1 - sh[:h_s, :w_s, None])).astype(np.uint8)
        m3 = sub_a[:, :, None].astype(bool)
        canvas[y0:y1, x0:x1] = np.where(m3, sub_rgb, canvas[y0:y1, x0:x1])
        full = np.zeros((H, W), np.uint8)
        full[y0:y1, x0:x1] = sub_a
        for im in inst_masks:
            im["vis"][full > 0] = 0
        # "vis" is eroded by every later paste; "amodal" is the same mask left
        # alone. The complete extent of an instance exists only here, at the
        # moment it is pasted -- a human annotating a real photograph would
        # have to guess it. Clipped to the canvas by construction, because
        # sub_a is: an extent that runs off the frame is not predictable and
        # not wanted.
        inst_masks.append({"vis": full.copy(), "amodal": full.copy(),
                           "orig_area": int(a.sum()), "class_id": int(class_id)})
        return True

    def _pick(self, canvas_res=None):
        """Random cutout plus the base scale that matches it to the canvas.

        The cutout and the canvas plate may come from sources of different
        resolution. Comparing this cutout's own class median area at the two
        resolutions gives the pixel-scale ratio; areas scale with the square
        of length, so the linear scale is its square root. Same resolution —
        or an unknown one — leaves the cutout untouched.
        """
        i = self.rng.randrange(len(self.mat.cutouts))
        rgb, a = self.mat.cutouts[i]
        class_id = (int(self.mat.cutout_classes[i])
                    if len(self.mat.cutout_classes) == len(self.mat.cutouts) else 1)
        scale = 1.0
        if (canvas_res is not None and self.mat.med_by_key
                and len(self.mat.cutout_res) == len(self.mat.cutouts)):
            src_res = self.mat.cutout_res[i]
            src = self.mat.med_by_key.get((class_id, tuple(src_res)))
            dst = self.mat.med_by_key.get((class_id, tuple(canvas_res)))
            if src and dst and src > 0:
                scale = (float(dst) / float(src)) ** 0.5
        return rgb, a, scale, class_id

    def place_stack_pair(self, canvas, inst_masks, canvas_res=None) -> bool:
        """Two cutouts on one axis, touching or slightly overlapping along it.

        Transactional: if either paste fails, the canvas and every earlier
        instance mask are restored so a half-placed pair never leaks into
        the sample (a lone paste would silently miscount as 2 objects).
        """
        H, W = canvas.shape[:2]
        # Aligned scenes touch along the shared axis they already lie on; a
        # random axis would put two boxes end to end diagonally across the
        # frame, which is not a thing that happens on a shelf.
        t = (self._jitter_deg() if self.cfg.arrangement == ARRANGEMENT_ALIGNED
             else self.rng.uniform(0, 360))
        u = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
        # Both cutouts are drawn independently, so a pair may mix classes —
        # touching unlike objects is the realistic case and teaches the model
        # to split them (owner decision 2026-07-23).
        rgbA0, aA0, sA, cidA = self._pick(canvas_res)
        rgbB0, aB0, sB, cidB = self._pick(canvas_res)
        rgbA, aA = self._rot_to(rgbA0, aA0, t, sA)
        rgbB, aB = self._rot_to(rgbB0, aB0, t, sB)
        rgbA, aA = self._fit_to_canvas(rgbA, aA, H, W)
        rgbB, aB = self._fit_to_canvas(rgbB, aB, H, W)

        def half_extents(a):
            ys, xs = np.nonzero(a)
            c = np.array([a.shape[1] / 2.0, a.shape[0] / 2.0])
            proj = (np.stack([xs, ys], 1) - c) @ u
            return -float(proj.min()), float(proj.max())  # (backward, forward)

        _, fwdA = half_extents(aA)
        backB, _ = half_extents(aB)
        cA = np.array([self.rng.uniform(0.27 * W, 0.73 * W),
                       self.rng.uniform(0.27 * H, 0.73 * H)])
        f = self.rng.uniform(*self.cfg.stack_overlap)
        perp = np.array([-u[1], u[0]]) * self.rng.uniform(-4, 4)
        cB = cA + u * (fwdA + backB) * f + perp
        snapshot_canvas = canvas.copy()
        snapshot_masks = [{"vis": im["vis"].copy(), "amodal": im["amodal"].copy(),
                           "orig_area": im["orig_area"], "class_id": im["class_id"]}
                          for im in inst_masks]
        okA = self._paste(canvas, inst_masks, rgbA, aA,
                          int(cA[0] - aA.shape[1] / 2), int(cA[1] - aA.shape[0] / 2), cidA)
        okB = okA and self._paste(canvas, inst_masks, rgbB, aB,
                                  int(cB[0] - aB.shape[1] / 2), int(cB[1] - aB.shape[0] / 2),
                                  cidB)
        if not (okA and okB):
            canvas[:] = snapshot_canvas
            inst_masks[:] = snapshot_masks
            return False
        return True

    def _crop_patch(self, plate):
        """A random patch_size square from *plate*, mirrored out to it if smaller.

        Inference shows the model a source smaller than the patch the same way:
        cropped to the frame, then mirrored out to the patch (tiled.pad_to_patch).
        That is the only thing that keeps the two at one scale -- a smaller
        plate used as itself would be resized to the model input at a scale
        inference never uses, and nothing would report the mismatch.
        """
        from .tiled import pad_to_patch

        h, w = plate.shape[:2]
        # Both the shape and the padding come from the shared helpers inference
        # uses. Training and inference must show the model the same frame, and
        # a mismatch is silent -- the model runs and the count is simply wrong.
        # Do not reimplement either rule here.
        t = int(self.cfg.patch_size)
        ch, cw = min(h, t), min(w, t)
        y = self.rng.randrange(0, h - ch + 1)
        x = self.rng.randrange(0, w - cw + 1)
        return pad_to_patch(plate[y:y + ch, x:x + cw].copy(), t)

    def _synth_once(self):
        pi = self.rng.randrange(len(self.mat.bg_plates))
        if self.cfg.patch_size:
            canvas = self._crop_patch(self.mat.bg_plates[pi])
            # No canvas_res: cutouts must keep their native size, which is the
            # whole point of patch mode.
            canvas_res = None
        else:
            canvas = self.mat.bg_plates[pi].copy()
            canvas_res = None
            if len(self.mat.plate_res) == len(self.mat.bg_plates):
                canvas_res = self.mat.plate_res[pi]
        H, W = canvas.shape[:2]
        inst_masks: list[dict] = []
        n_objects = self.rng.randint(self.cfg.objects_min, self.cfg.objects_max)
        r = self.rng.random()
        p2 = self.cfg.stack_pair_prob * self.cfg.pair2_share
        n_pairs = 2 if r < p2 else (1 if r < self.cfg.stack_pair_prob else 0)
        placed = 0
        for _ in range(n_pairs):
            if placed + 2 > n_objects:
                break
            if self.place_stack_pair(canvas, inst_masks, canvas_res):
                placed += 2
        centers = [(self.rng.uniform(0.27 * W, 0.73 * W), self.rng.uniform(0.27 * H, 0.73 * H))
                   for _ in range(self.rng.randint(1, 2))]
        # Failed pastes don't consume the object budget; the attempt cap
        # bounds the loop when the material simply doesn't fit anywhere.
        single_attempts = 0
        while placed < n_objects and single_attempts < n_objects * 4:
            single_attempts += 1
            rgb0, a0, s, cid = self._pick(canvas_res)
            rgb, a = self._rot_random(rgb0, a0, s)
            rgb, a = self._fit_to_canvas(rgb, a, H, W)
            ph, pw = a.shape
            if self.rng.random() < 0.65:
                cx, cy = centers[self.rng.randrange(len(centers))]
                px = int(self.np_rng.normal(cx, 34)) - pw // 2
                py = int(self.np_rng.normal(cy, 34)) - ph // 2
            else:
                px = self.rng.randint(-20, W - pw + 20)
                py = self.rng.randint(-20, H - ph + 20)
            if self._paste(canvas, inst_masks, rgb, a, px, py, cid):
                placed += 1
        keep = [(im["vis"], im["class_id"], im["amodal"]) for im in inst_masks
                if int(im["vis"].sum()) >= _KEEP_VISIBLE_AREA
                and int(im["vis"].sum()) / im["orig_area"] >= _KEEP_VISIBLE_FRACTION]
        return canvas, keep

    def synth_image(self, max_tries: int = 5):
        """Compose one sample, retrying until >= objects_min instances survive.

        Placement failures and the occlusion filter can drop the final
        instance count below objects_min; retry (bounded) and fall back to
        the attempt with the most surviving instances.
        """
        best = None
        for _ in range(max_tries):
            canvas, keep = self._synth_once()
            if len(keep) >= self.cfg.objects_min:
                return canvas, keep
            if best is None or len(keep) > len(best[1]):
                best = (canvas, keep)
        return best


# ── train/val source split (leakage guard) ──────────────────────

def split_source_ids(item_ids: list[str], seed: int) -> tuple[list[str], list[str]]:
    """Deterministic train/validation split of SOURCE image ids.

    Validation cutouts, backgrounds and real full-GT images must never feed
    the training composition — otherwise val mAP and the count-threshold
    calibration overstate real-world performance. Split at the original
    image id level, before any material extraction.
    """
    ids = sorted(set(item_ids))
    rng = random.Random(seed ^ 0x5EED)  # decoupled from the composition stream
    rng.shuffle(ids)
    n_val = max(1, len(ids) // 8) if len(ids) < 16 else max(2, len(ids) // 8)
    return sorted(ids[n_val:]), sorted(ids[:n_val])


# ── COCO output ─────────────────────────────────────────────────

def _polygons(mask: np.ndarray) -> list:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 60:
            continue
        c = cv2.approxPolyDP(c, 1.0, True)
        if len(c) >= 3:
            polys.append([float(v) for v in c.reshape(-1)])
    return polys


def _new_coco(class_ids: list[int] | None = None,
              class_names: dict[int, str] | None = None) -> dict:
    """Fresh COCO skeleton.

    COCO category ids are 1..N and must be contiguous for the detector, so
    they are NOT the semantic class ids: ``coco_category_of`` maps between
    them and the mapping is persisted in the dataset stats so inference can
    translate predictions back to semantic classes.
    """
    ids = sorted(class_ids) if class_ids else [1]
    names = class_names or {}
    return {"images": [], "annotations": [],
            "categories": [{"id": n + 1, "name": names.get(cid, f"class{cid}"),
                            "supercategory": "none"}
                           for n, cid in enumerate(ids)]}


def coco_category_of(class_ids: list[int]) -> dict[int, int]:
    """Semantic class id -> contiguous COCO category id (1-based)."""
    return {cid: n + 1 for n, cid in enumerate(sorted(class_ids))}


def whole_photo_size(height: int, width: int, max_side: int | None) -> tuple[int, int] | None:
    """``(height, width)`` a whole-plate image is written at, or None to leave it.

    The longest side becomes *max_side* and the other keeps the aspect. An
    image that already fits is left alone, so nothing is ever enlarged.
    """
    longest = max(int(height), int(width))
    if not max_side or longest <= int(max_side):
        return None
    scale = int(max_side) / longest
    return max(1, round(int(height) * scale)), max(1, round(int(width) * scale))


def _shrunk_mask(mask, size: tuple[int, int]):
    """*mask* at *size*: set where at least half of what a pixel covers was set."""
    m = np.asarray(mask)
    small = cv2.resize((m > 0).astype(np.uint8) * 255, (size[1], size[0]),
                       interpolation=cv2.INTER_AREA)
    return (small >= 128).astype(m.dtype)


def shrink_whole(img: np.ndarray, inst_masks, max_side: int | None):
    """A whole-plate image and its instances at whole_photo_size.

    The image goes through an area filter, the one that averages everything a
    pixel covers. Measured on 4608x3456 photos against the image inference
    feeds a 432 model: written whole, the image the fine-tune makes of the
    file differs from it by 7 grey levels on average (29 at the 95th
    percentile); written at 864 first, by 2 (7).
    """
    size = whole_photo_size(img.shape[0], img.shape[1], max_side)
    if size is None:
        return img, inst_masks
    shrunk = []
    for entry in inst_masks:
        if isinstance(entry, tuple):
            shrunk.append((_shrunk_mask(entry[0], size), entry[1],
                           *(None if a is None else _shrunk_mask(a, size) for a in entry[2:])))
        else:
            shrunk.append(_shrunk_mask(entry, size))
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA), shrunk


def _add_sample(coco: dict, split_dir: Path, name: str, img: np.ndarray, inst_masks,
                cat_of: dict[int, int] | None = None, *, max_side: int | None = None) -> None:
    """Write one image + its instances.

    *max_side* is for whole-plate images (ComposeConfig.whole_max_side): the
    image and its masks are shrunk to it together, before anything is measured,
    so the annotations describe the file that was written. An instance too
    small to keep a pixel at that size is left out, as one with no outline
    always was.

    ``inst_masks`` is a list of ``(mask, class_id)`` pairs, optionally with a
    third element holding the instance's amodal mask -- its extent before
    later pastes occluded it. A bare mask is treated as class 1.

    The amodal mask is written as ``amodal_segmentation`` / ``amodal_area`` /
    ``amodal_bbox`` beside the ordinary fields, never in place of them: the
    visible ``segmentation`` is what every existing reader consumes, and it
    does not move. The extra fields are absent for instances taken from real
    photographs, where nothing knows what the occluder hides -- so a reader
    can tell "not occluded" from "not known" instead of guessing.
    """
    img, inst_masks = shrink_whole(img, inst_masks, max_side)
    iid = len(coco["images"]) + 1
    # cv2.imwrite mangles a non-ASCII file name on Windows (a Japanese image
    # name came out as mojibake and the calibration step could not find it).
    if not _imwrite(split_dir / name, img):
        raise OSError(f"could not write {name}")
    h, w = img.shape[:2]
    coco["images"].append({"id": iid, "file_name": name, "width": w, "height": h})
    cat_of = cat_of or {}
    for entry in inst_masks:
        if isinstance(entry, tuple):
            m, class_id = entry[0], entry[1]
            amodal = entry[2] if len(entry) > 2 else None
        else:
            m, class_id, amodal = entry, 1, None
        polys = _polygons(m)
        if not polys:
            continue
        ys, xs = np.nonzero(m)
        ann = {
            "id": len(coco["annotations"]) + 1, "image_id": iid,
            "category_id": cat_of.get(int(class_id), 1),
            "segmentation": polys, "area": int(m.sum()),
            "bbox": [int(xs.min()), int(ys.min()),
                     int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
            "iscrowd": 0,
        }
        if amodal is not None:
            a_polys = _polygons(amodal)
            if a_polys:
                a_ys, a_xs = np.nonzero(amodal)
                ann["amodal_segmentation"] = a_polys
                ann["amodal_area"] = int(amodal.sum())
                ann["amodal_bbox"] = [
                    int(a_xs.min()), int(a_ys.min()),
                    int(a_xs.max() - a_xs.min() + 1), int(a_ys.max() - a_ys.min() + 1),
                ]
        coco["annotations"].append(ann)


def compose_dataset_split(
    sources: list[tuple[str, np.ndarray, np.ndarray]],
    out_dir: Path | str,
    cfg: ComposeConfig,
    progress_fn: Callable[[str], None] | None = None,
    class_names: dict[int, str] | None = None,
) -> dict:
    """Leakage-safe dataset composition: split sources first, then compose.

    Source images are partitioned train/validation up front
    (``split_source_ids``); each side collects its own Material, so no
    validation cutout, background plate or real full-GT image ever reaches
    the training composition, and the count-threshold calibration runs on a
    true holdout. This is the production path — ``compose_dataset`` below
    composes both splits from one shared pool and remains only for
    PoC-parity experiments.
    """
    def _report(msg: str) -> None:
        if progress_fn is not None:
            progress_fn(msg)

    train_ids, val_ids = split_source_ids([s[0] for s in sources], cfg.seed)
    src_train = [s for s in sources if s[0] in set(train_ids)]
    src_val = [s for s in sources if s[0] in set(val_ids)]
    _report(f"collecting material from {len(src_train)}+{len(src_val)} sources")
    mat_train = collect_material(src_train, cfg)
    mat_val = collect_material(src_val, cfg)
    _report(f"material: {len(mat_train.cutouts)} cutouts, "
            f"{len(mat_train.real_full) + len(mat_val.real_full)} real-GT images, "
            f"{len(mat_train.bg_plates)} bg plates")
    n_own_scale = mat_train.n_own_scale + mat_val.n_own_scale
    if n_own_scale:
        _report(f"{n_own_scale} source image(s) show their objects larger or smaller "
                f"than the rest do -- taken nearer or farther -- and are read at "
                f"their own scale")
    if not mat_train.cutouts:
        raise ValueError("training split has no cutouts in the single-object area band; "
                         "check masks or override area_band")
    if not mat_train.bg_plates or not mat_val.bg_plates:
        raise ValueError("no background plates could be built from the sources")
    if not mat_val.cutouts and not mat_val.real_full:
        raise ValueError("validation split has no usable objects; "
                         "add more annotated images")
    # Settled here, between measuring the material and composing anything:
    # both the canvas size and what fits on it depend on the objects.
    largest_side = max((max(s[1].shape[:2]) for s in sources), default=0)
    cfg, plan = resolve_auto_settings(cfg, [mat_train, mat_val], largest_side, _report)
    # Only an image composed whole is shrunk: a tile is already the size
    # inference shows the model.
    whole_side = None if cfg.patch_size else cfg.whole_max_side
    if whole_side and largest_side > int(whole_side):
        _report(f"whole images are written {int(whole_side)}px on the longest side, "
                f"not {largest_side}px: the detector resizes each to its own input "
                f"either way, and validation scales every mask back to the size on disk")

    out = Path(out_dir)
    train_dir, val_dir = out / "train", out / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    # One category list for both splits: the detector's head is sized from
    # it, so a class seen only in validation must still have a slot.
    all_class_ids = sorted(set(mat_train.class_ids) | set(mat_val.class_ids)) or [1]
    cat_of = coco_category_of(all_class_ids)
    coco_tr = _new_coco(all_class_ids, class_names)
    coco_va = _new_coco(all_class_ids, class_names)

    comp_tr = _Composer(mat_train, cfg)
    for n in range(cfg.n_train):
        img, masks = comp_tr.synth_image()
        _add_sample(coco_tr, train_dir, f"syn_{n:04d}.jpg", img, masks, cat_of,
                    max_side=whole_side)
        if (n + 1) % 100 == 0 or n + 1 == cfg.n_train:
            _report(f"composing train {n + 1}/{cfg.n_train}")
    if mat_val.cutouts:
        comp_va = _Composer(mat_val, replace(cfg, seed=cfg.seed + 1))
        for n in range(cfg.n_val):
            img, masks = comp_va.synth_image()
            _add_sample(coco_va, val_dir, f"synv_{n:04d}.jpg", img, masks, cat_of,
                        max_side=whole_side)
            if (n + 1) % 100 == 0 or n + 1 == cfg.n_val:
                _report(f"composing valid {n + 1}/{cfg.n_val}")

    # A real photo the same size as a composed canvas is one inference tile,
    # so it belongs in the split the detector trains and evaluates on. A photo
    # much LARGER than the patch does not: the fine-tune resizes whatever it is
    # given to the model's own resolution, so a 4608x3456 frame arrives squashed
    # to 432 -- a geometry the shipped pipeline never uses, because inference
    # tiles it at patch_size instead. Two things go wrong at once. The score is
    # measured on objects roughly ten times smaller than production shows the
    # model, and every predicted mask is upsampled back to the source
    # resolution: a handful of such photos among hundreds of canvases doubled
    # peak VRAM, pushing a 24 GiB card into shared memory and the epoch time
    # with it.
    #
    # So the oversized ones travel in their own manifest. They stay on disk with
    # their annotations -- the count calibration reads the validation split's
    # from there and evaluates them the way inference does, through the tiled
    # path -- and the detector's own COCO holds only images no larger than one
    # tile.
    #
    # A photo SMALLER than the patch still goes in as it is, although inference
    # mirrors it out to the patch first and so shows it smaller (a 640px photo
    # under a 768 patch: 0.5 of its size in counting, 0.6 here). Kept beside the
    # COCO instead, so that its objects reach the detector only on the composed
    # canvases, such photos counted worse: on a project of 17 photos of 640x640
    # under a 768 patch, 10 exactly against 14, each counted by a model that had
    # not seen it.
    oversized_tr = _new_coco(all_class_ids, class_names)
    oversized_va = _new_coco(all_class_ids, class_names)

    def _place_real(coco, oversized, out_dir, item_id, img, inst):
        h, w = img.shape[:2]
        too_big = bool(cfg.patch_size) and max(h, w) > int(cfg.patch_size)
        _add_sample(oversized if too_big else coco, out_dir,
                    f"real_{item_id}.jpg", img, inst, cat_of, max_side=whole_side)

    for item_id, img, inst in mat_train.real_full:
        _place_real(coco_tr, oversized_tr, train_dir, item_id, img, inst)
    for item_id, img, inst in mat_val.real_full:
        _place_real(coco_va, oversized_va, val_dir, item_id, img, inst)
    if not coco_va["images"]:
        raise ValueError("validation split produced no images; "
                         "add more annotated images")

    for coco, d in ((coco_tr, train_dir), (coco_va, val_dir)):
        with open(d / "_annotations.coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
    # Written only when there is something in it, so a reader can tell a
    # dataset with no oversized photos from one made before this existed.
    for coco, d in ((oversized_tr, train_dir), (oversized_va, val_dir)):
        if coco["images"]:
            with open(d / REAL_ANNOTATIONS_NAME, "w", encoding="utf-8") as f:
                json.dump(coco, f)

    return {
        "n_train_images": len(coco_tr["images"]),
        "n_val_images": len(coco_va["images"]),
        "n_train_oversized": len(oversized_tr["images"]),
        "n_val_oversized": len(oversized_va["images"]),
        "n_train_annotations": len(coco_tr["annotations"]),
        "n_val_annotations": len(coco_va["annotations"]),
        "n_cutouts": len(mat_train.cutouts),
        "n_real_full": len(mat_train.real_full) + len(mat_val.real_full),
        "n_bg_plates": len(mat_train.bg_plates),
        "area_band": list(mat_train.area_band),
        "area_bands_by_resolution": mat_train.area_bands_by_resolution,
        # Semantic class ids counted by this dataset, their contiguous COCO
        # category ids (inference maps predictions back through this), and
        # how much material each class contributed.
        "class_ids": all_class_ids,
        "coco_category_of": {str(k): v for k, v in cat_of.items()},
        "cutouts_by_class": {
            str(cid): int(sum(1 for c in mat_train.cutout_classes if c == cid))
            for cid in all_class_ids},
        "seed": cfg.seed,
        "arrangement": cfg.arrangement,
        # What was composed, after any auto planning: the trainer records
        # patch_size in the inference contract from here, so the tiles at
        # inference are the ones the composites were cut to.
        "patch_size": cfg.patch_size,
        # The longest side whole-plate images were written at; None in patch
        # mode and wherever nothing was asked for.
        "whole_max_side": whole_side,
        "objects_min": cfg.objects_min,
        "objects_max": cfg.objects_max,
        "auto_plan": plan,
        "n_train_sources": len(src_train),
        "n_val_sources": len(src_val),
        # Both sides, not just val: the results view labels every row with the
        # split the run actually used, and it can only do that for ids it was
        # told about. Reporting one side would leave the training images
        # indistinguishable from images this run never saw.
        "train_source_ids": train_ids,
        "val_source_ids": val_ids,
        # Exclusion accounting — non-zero band numbers usually mean touching
        # objects were annotated as one region (split them with a thin
        # background gap to recover the material). Merged regions whose area
        # is a clean multiple of the single-object median are split
        # automatically instead; n_blobs_split reports how often that saved an
        # image the old rule would have thrown away.
        # The longest annotated object either side saw, in source pixels.
        # Compared against the tile overlap before the run starts, because a
        # patch too small for the object costs the count silently.
        "object_span_px": max(mat_train.object_span_px, mat_val.object_span_px),
        "n_blobs_split": mat_train.n_blobs_split + mat_val.n_blobs_split,
        "n_objects_recovered":
            mat_train.n_objects_recovered + mat_val.n_objects_recovered,
        "n_blobs_excluded_band":
            mat_train.n_blobs_excluded_band + mat_val.n_blobs_excluded_band,
        "n_blobs_excluded_border":
            mat_train.n_blobs_excluded_border + mat_val.n_blobs_excluded_border,
        "n_real_excluded_band":
            mat_train.n_real_excluded_band + mat_val.n_real_excluded_band,
        # Sources read with a band of their own, because their objects agree
        # with each other and not with the rest: taken nearer or farther.
        "n_sources_own_scale": n_own_scale,
    }


def compose_dataset(mat: Material, out_dir: Path | str, cfg: ComposeConfig) -> dict:
    """Compose the synthetic dataset and write COCO train/valid splits.

    Real full-GT images are split ~1/8 to valid (min 4) and the rest to train,
    mirroring the composition the model will be evaluated against. Returns a
    stats dict for metrics.json / the UI.

    NOTE: both splits draw from ONE shared material pool, so validation
    metrics are optimistic. Production uses ``compose_dataset_split``.
    """
    if not mat.cutouts:
        raise ValueError("no cutouts in the single-object area band; "
                         "check masks or override area_band")
    if not mat.bg_plates:
        raise ValueError("no background plates could be built from the sources")
    largest_side = max([max(r) for r in mat.plate_res]
                       + [max(img.shape[:2]) for _i, img, _m in mat.real_full], default=0)
    cfg, plan = resolve_auto_settings(cfg, [mat], largest_side)
    whole_side = None if cfg.patch_size else cfg.whole_max_side
    out = Path(out_dir)
    comp = _Composer(mat, cfg)
    train_dir, val_dir = out / "train", out / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    class_ids = mat.class_ids or [1]
    cat_of = coco_category_of(class_ids)
    coco_tr, coco_va = _new_coco(class_ids), _new_coco(class_ids)

    for n in range(cfg.n_train):
        img, masks = comp.synth_image()
        _add_sample(coco_tr, train_dir, f"syn_{n:04d}.jpg", img, masks, cat_of,
                    max_side=whole_side)
    for n in range(cfg.n_val):
        img, masks = comp.synth_image()
        _add_sample(coco_va, val_dir, f"synv_{n:04d}.jpg", img, masks, cat_of,
                    max_side=whole_side)

    real = list(mat.real_full)
    comp.rng.shuffle(real)
    n_val_real = max(4, len(real) // 8) if real else 0
    oversized_tr, oversized_va = _new_coco(class_ids), _new_coco(class_ids)
    # Whole-plate composition has no source-level split to inherit -- the
    # cutouts come from one pooled Material -- so the only split this mode can
    # name honestly is the one it just made over the real photos. Ids it does
    # not list stay unassigned in the results view, which is what they are.
    train_ids: list[str] = []
    val_ids: list[str] = []
    for k, (item_id, img, inst) in enumerate(real):
        to_val = k < n_val_real
        (val_ids if to_val else train_ids).append(item_id)
        d = val_dir if to_val else train_dir
        h, w = img.shape[:2]
        # Same rule as the split path: a photo larger than one inference tile
        # goes beside the detector's COCO rather than into it.
        if bool(cfg.patch_size) and max(h, w) > int(cfg.patch_size):
            target = oversized_va if to_val else oversized_tr
        else:
            target = coco_va if to_val else coco_tr
        _add_sample(target, d, f"real_{item_id}.jpg", img, inst, cat_of,
                    max_side=whole_side)

    for coco, d in ((coco_tr, train_dir), (coco_va, val_dir)):
        with open(d / "_annotations.coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
    for coco, d in ((oversized_tr, train_dir), (oversized_va, val_dir)):
        if coco["images"]:
            with open(d / REAL_ANNOTATIONS_NAME, "w", encoding="utf-8") as f:
                json.dump(coco, f)

    return {
        "n_train_images": len(coco_tr["images"]),
        "n_val_images": len(coco_va["images"]),
        "n_train_annotations": len(coco_tr["annotations"]),
        "n_val_annotations": len(coco_va["annotations"]),
        "n_train_oversized": len(oversized_tr["images"]),
        "n_val_oversized": len(oversized_va["images"]),
        "n_cutouts": len(mat.cutouts),
        "n_real_full": len(mat.real_full),
        "n_bg_plates": len(mat.bg_plates),
        "area_band": list(mat.area_band),
        "object_span_px": mat.object_span_px,
        "seed": cfg.seed,
        "arrangement": cfg.arrangement,
        "patch_size": cfg.patch_size,
        "whole_max_side": whole_side,
        "objects_min": cfg.objects_min,
        "objects_max": cfg.objects_max,
        "auto_plan": plan,
        "train_source_ids": train_ids,
        "val_source_ids": val_ids,
    }
