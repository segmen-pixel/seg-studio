# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Masks kept at their own size must decide everything as whole frames did.

Tiled counting held every detection as a mask the size of the photo and
answered each question about it -- where, how large, how much shared -- by
reading all of it. The views in segcore.instseg.mask_view answer from the
object's own rectangle, and the photo's tiles are now cut on the GPU.

Both are only speed-ups if nothing downstream can tell. So the whole-frame
rules are written out here the long way, as definitions, and the code is held
to them: the same groups, the same duplicates, the same detections, the same
pixels. And the tensor a tile becomes on the device is held to torchvision's
own, bit for bit, because the detector turns a last-bit difference in its
input into a different count.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from segcore.instseg import tiled
from segcore.instseg.count import dedup_masks, dedup_masks_by_class
from segcore.instseg.mask_view import MaskView, as_views, mask_view, shared_pixels, union_views
from segcore.instseg.tiled import (
    FRAGMENT_SHARE,
    iter_tile_detections,
    merge_clipped_fragments,
    merge_tile_detections,
    plan_tiles,
    predict_tiled_masks,
    predict_tiled_views,
    touches_tile_edge,
)

# ------------------------------------------------------------ the definitions


def _frames_dedup(masks, confidences, iou_threshold):
    """Greedy mask-IoU duplicate removal, over whole frames."""
    kept: list[int] = []
    for i in np.argsort(-np.asarray(confidences, dtype=np.float64)):
        m = np.asarray(masks[i]).astype(bool)
        dup = False
        for k in kept:
            o = np.asarray(masks[k]).astype(bool)
            inter = int(np.logical_and(m, o).sum())
            if inter and inter / int(np.logical_or(m, o).sum()) > iou_threshold:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return sorted(kept)


def _frames_dedup_by_class(masks, confidences, class_ids, iou_threshold):
    kept: list[int] = []
    for cid in sorted({int(c) for c in class_ids}):
        idx = [i for i in range(len(masks)) if int(class_ids[i]) == cid]
        local = _frames_dedup([masks[i] for i in idx], [confidences[i] for i in idx], iou_threshold)
        kept.extend(idx[i] for i in local)
    return sorted(kept)


def _frames_groups(masks, class_ids, clipped, min_share=FRAGMENT_SHARE):
    """Views that are one object across a seam, over whole frames."""
    n = len(masks)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if int(class_ids[i]) != int(class_ids[j]) or not (clipped[i] or clipped[j]):
                continue
            smaller = min(int(np.count_nonzero(masks[i])), int(np.count_nonzero(masks[j])))
            shared = int(np.count_nonzero(masks[i] & masks[j]))
            if smaller > 0 and shared > 0 and shared / smaller >= min_share:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def _frames_tiled(image, predict, patch_size, iou_threshold, object_span_px):
    """Tiled prediction with every mask a whole frame from the start."""
    W, H = image.size
    masks, boxes, confs, classes, clipped = [], [], [], [], []
    plan = plan_tiles((W, H), patch_size, None)
    stitch = object_span_px is not None and int(object_span_px) > plan.max_whole_object_px
    for (x, y), b, conf, cls, tile_masks in iter_tile_detections(
            image, predict, patch_size, None, keep_clipped=stitch):
        cut = touches_tile_edge(np.asarray(b, dtype=np.float64).reshape(-1, 4), x, y, patch_size, W, H)
        for j, tile_mask in enumerate(tile_masks or []):
            full = np.zeros((H, W), dtype=bool)
            th, tw = tile_mask.shape
            full[y:y + th, x:x + tw] = tile_mask[: H - y, : W - x]
            ys, xs = np.nonzero(full)
            if ys.size == 0:
                continue
            masks.append(full)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            confs.append(float(conf[j]))
            classes.append(int(cls[j]))
            clipped.append(bool(cut[j]))
    if stitch and masks:
        merged = []
        for group in _frames_groups(masks, classes, clipped):
            union = np.zeros((H, W), dtype=bool)
            for i in group:
                union |= masks[i]
            ys, xs = np.nonzero(union)
            best = max(group, key=lambda i: confs[i])
            merged.append((union, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                           confs[best], classes[best]))
        masks, boxes, confs, classes = (list(col) for col in zip(*merged))
    keep = merge_tile_detections(boxes, confs, classes, iou_threshold)
    return [masks[i] for i in keep], [confs[i] for i in keep], [classes[i] for i in keep]


# ------------------------------------------------------------------ the views


def _blobs(rng, n, h=90, w=120):
    """Rectangles with a corner bitten off, some of them near-copies of the one before."""
    masks = []
    for k in range(n):
        if k % 3 == 2:
            m = np.roll(masks[-1], int(rng.integers(0, 3)), axis=1)
        else:
            m = np.zeros((h, w), dtype=bool)
            y, x = int(rng.integers(0, h - 12)), int(rng.integers(0, w - 12))
            bh, bw = int(rng.integers(6, 40)), int(rng.integers(6, 50))
            m[y:y + bh, x:x + bw] = True
            m[y:y + 3, x:x + 3] = False
        masks.append(m)
    return masks


@pytest.mark.parametrize("seed", range(4))
def test_a_view_is_the_mask_and_knows_where_it_was(seed):
    rng = np.random.default_rng(seed)
    for m in _blobs(rng, 9):
        v = mask_view(m)
        ys, xs = np.nonzero(m)
        assert v.box == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        assert v.area == int(m.sum()) and v.bits.dtype == bool
        assert v.bits.shape == (v.y1 - v.y0, v.x1 - v.x0)
        assert np.array_equal(v.paste(*m.shape), m)
        assert np.array_equal(v.paste(*m.shape, np.uint8), m.astype(np.uint8))
        # A tile's mask, placed where the tile sits.
        frame = np.zeros((m.shape[0] + 40, m.shape[1] + 70), dtype=bool)
        frame[25:25 + m.shape[0], 60:60 + m.shape[1]] = m
        assert np.array_equal(mask_view(m, 60, 25).paste(*frame.shape), frame)


def test_anything_nonzero_is_set():
    m = np.zeros((20, 30), dtype=np.uint8)
    m[4:9, 7:19] = 255
    m[5, 8] = 1
    assert np.array_equal(mask_view(m).paste(20, 30), m.astype(bool))


def test_an_empty_mask_is_a_view_of_nothing():
    v = mask_view(np.zeros((20, 30), dtype=bool), 5, 6)
    assert v.area == 0 and v.bits.size == 0
    assert not v.paste(40, 50).any()
    assert shared_pixels(v, mask_view(np.ones((20, 30), dtype=bool))) == 0
    assert union_views([v]).area == 0


def test_a_view_passes_through_untouched():
    v = mask_view(np.ones((3, 4), dtype=bool))
    assert as_views([v])[0] is v
    assert isinstance(as_views([np.ones((3, 4), dtype=bool)])[0], MaskView)


@pytest.mark.parametrize("seed", range(4))
def test_what_two_views_share_is_what_the_frames_share(seed):
    rng = np.random.default_rng(seed)
    masks = _blobs(rng, 12)
    views = as_views(masks)
    met = 0
    for i, a in enumerate(masks):
        for j, b in enumerate(masks):
            want = int(np.count_nonzero(a & b))
            assert shared_pixels(views[i], views[j]) == want
            met += bool(want) and i != j
    assert met, "no two blobs overlapped; the comparison never looked at a pixel"
    whole = union_views(views)
    assert np.array_equal(whole.paste(*masks[0].shape), np.logical_or.reduce(masks))
    assert whole.area == int(np.logical_or.reduce(masks).sum())


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7, 0.9])
def test_duplicates_are_the_ones_whole_frames_found(seed, threshold):
    rng = np.random.default_rng(seed)
    masks = _blobs(rng, 15)
    confs = [float(c) for c in rng.permutation(np.linspace(0.31, 0.99, len(masks)))]
    labels = [int(v) for v in rng.integers(1, 3, len(masks))]
    want = _frames_dedup(masks, confs, threshold)
    assert dedup_masks(masks, confs, threshold) == want
    assert dedup_masks(as_views(masks), confs, threshold) == want
    assert dedup_masks(np.stack(masks), confs, threshold) == want
    assert len(want) < len(masks) or threshold == 0.9, "nothing was ever a duplicate"
    want = _frames_dedup_by_class(masks, confs, labels, threshold)
    assert dedup_masks_by_class(masks, confs, labels, threshold) == want
    assert dedup_masks_by_class(as_views(masks), confs, labels, threshold) == want


@pytest.mark.parametrize("seed", range(6))
def test_fragments_group_as_whole_frames_grouped_them(seed):
    rng = np.random.default_rng(seed)
    masks = _blobs(rng, 14)
    labels = [int(v) for v in rng.integers(0, 2, len(masks))]
    clipped = [bool(v) for v in rng.integers(0, 2, len(masks))]
    for k in range(2, len(masks), 3):           # the near-copies: one object seen twice, cut
        labels[k], clipped[k] = labels[k - 1], True
    want = _frames_groups(masks, labels, clipped)
    assert merge_clipped_fragments(masks, labels, clipped) == want
    assert merge_clipped_fragments(as_views(masks), labels, clipped) == want
    assert any(len(g) > 1 for g in want), "nothing was ever joined"


# ------------------------------------------------------------ tiled, end to end


class _Tile:
    """What a scene hands back for a crop: the box, and pixels that carry it through padding."""

    def __init__(self, box):
        self.box = tuple(int(v) for v in box)
        self.size = (self.box[2] - self.box[0], self.box[3] - self.box[1])

    def __array__(self, dtype=None, copy=None):
        arr = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        arr[0, 0] = (self.box[0] // 256, self.box[0] % 256, 0)
        arr[0, 1] = (self.box[1] // 256, self.box[1] % 256, 0)
        return arr


class _Scene:
    """A frame of objects and a 'detector' that reports the part of each a tile shows."""

    def __init__(self, seed, W, H, patch, n, longest):
        rng = np.random.default_rng(seed)
        self.size, self.patch = (W, H), patch
        self.objects = []
        for _ in range(n):
            w, h = int(rng.integers(10, longest)), int(rng.integers(8, 36))
            x, y = int(rng.integers(0, max(1, W - w))), int(rng.integers(0, max(1, H - h)))
            m = np.zeros((H, W), dtype=bool)
            m[y:y + h, x:x + w] = True
            m[y:y + 3, x:x + 4] = False
            self.objects.append((m, int(rng.integers(0, 2)), 0.35 + 0.6 * float(rng.random())))

    def crop(self, box):
        return _Tile(box)

    def predict(self, crop):
        if isinstance(crop, _Tile):
            x, y = crop.box[:2]
        else:                                   # padded: a PIL image, the origin in its first pixels
            px = np.asarray(crop)
            x = int(px[0, 0, 0]) * 256 + int(px[0, 0, 1])
            y = int(px[0, 1, 0]) * 256 + int(px[0, 1, 1])
        P = self.patch
        boxes, confs, labels, masks = [], [], [], []
        for k, (m, label, conf) in enumerate(self.objects):
            part = m[y:y + P, x:x + P]
            if not part.any():
                continue
            # Mirrored out to the patch, as a padded tile shows the object: the
            # mask reaches past the frame and that part must not come back.
            masks.append(tiled.pad_to_patch(part, P))
            ys, xs = np.nonzero(part)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            confs.append(conf - 0.004 * ((x // 7 + y // 5 + k) % 9))
            labels.append(label)
        if not boxes:
            return np.zeros((0, 4)), np.zeros(0), None, []
        return np.asarray(boxes, dtype=np.float64), np.asarray(confs), np.asarray(labels), masks


@pytest.mark.parametrize("W,H,patch,span,longest", [
    (1000, 700, 256, None, 50),     # the overlap holds every object: clipped views are dropped
    (1000, 700, 256, 200, 200),     # it does not: they are kept and stitched
    (900, 300, 256, 300, 300),      # longer than a tile: across two seams
    (300, 200, 256, None, 50),      # shorter than the patch one way: padded tiles
    (300, 200, 256, 150, 150),      # padded and stitched
    (200, 150, 256, None, 60),      # shorter both ways: one padded tile
])
@pytest.mark.parametrize("seed", range(3))
def test_tiled_detections_are_the_ones_whole_frames_gave(W, H, patch, span, longest, seed):
    scene = _Scene(seed, W, H, patch, 14, longest)
    want_masks, want_confs, want_classes = _frames_tiled(scene, scene.predict, patch, 0.5, span)
    assert want_masks, "the scene produced nothing to compare"

    views, confs, classes, plan = predict_tiled_views(
        scene, scene.predict, patch, iou_threshold=0.5, object_span_px=span)
    assert confs == want_confs and classes == want_classes
    assert len(views) == len(want_masks)
    for v, m in zip(views, want_masks):
        assert np.array_equal(v.paste(H, W), m)
        ys, xs = np.nonzero(m)
        assert v.box == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] and v.area == int(m.sum())

    masks, confs2, classes2, plan2 = predict_tiled_masks(
        scene, scene.predict, patch, iou_threshold=0.5, object_span_px=span)
    assert confs2 == want_confs and classes2 == want_classes and plan2 == plan
    assert len(masks) == len(want_masks)
    assert all(m.dtype == bool and np.array_equal(m, w) for m, w in zip(masks, want_masks))

    # And the step after it: the duplicates among them, by class.
    cats = [c + 1 for c in classes]
    assert (dedup_masks_by_class(views, confs, cats, 0.5)
            == _frames_dedup_by_class(want_masks, want_confs, cats, 0.5))


def test_the_stitching_case_really_stitches():
    scene = _Scene(0, 1000, 700, 256, 14, 200)
    plain = predict_tiled_views(scene, scene.predict, 256, iou_threshold=0.5)[0]
    stitched = predict_tiled_views(scene, scene.predict, 256, iou_threshold=0.5, object_span_px=200)[0]
    assert max(v.x1 - v.x0 for v in stitched) > max(v.x1 - v.x0 for v in plain)


# ------------------------------------------------------------ tiles on the device


def _devices():
    torch = pytest.importorskip("torch")
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _photo(seed=5, h=37, w=53):
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    arr.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)      # every byte value, at least once
    return Image.fromarray(arr)


def test_a_tile_cut_on_the_device_is_the_tensor_to_tensor_makes():
    torch = pytest.importorskip("torch")
    tvF = pytest.importorskip("torchvision.transforms.functional")
    pil = _photo()
    for device in _devices():
        image = tiled.DeviceImage(pil, torch.device(device))
        assert image.size == pil.size
        for box in [(0, 0, 53, 37), (5, 3, 40, 30), (52, 36, 53, 37)]:
            crop = image.crop(box)
            want = tvF.to_tensor(pil.crop(box))
            got = crop.unit_floats()
            assert crop.size == pil.crop(box).size
            assert got.dtype == want.dtype and got.shape == want.shape
            assert torch.equal(got.cpu(), want), f"{device} {box}: not to_tensor's values"
            assert np.array_equal(np.asarray(crop), np.asarray(pil.crop(box)))


def test_dividing_on_the_gpu_is_not_what_this_does():
    """The reason for the lookup, kept where it can be re-measured."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    ramp = torch.arange(256, dtype=torch.uint8)
    on_cpu = ramp.to(torch.float32).div(255)
    assert torch.equal(tiled._unit_values(torch.device("cuda")).cpu(), on_cpu)
    # What dividing on this card would give instead: on the cards measured it
    # was not the CPU's in the last bit for some values, which is why the
    # lookup above exists. Reported, not asserted -- a card that divides as
    # the CPU does is no failure of this code.
    divided = ramp.cuda().to(torch.float32).div(255).cpu()
    if not torch.equal(divided, on_cpu):
        differing = int((divided != on_cpu).sum())
        print(f"dividing on this GPU differs from the CPU for {differing} of 256 values")


class _Recorder:
    """Stands in for the SDK: remembers what predict was handed."""

    def __init__(self, device=None):
        self.calls = []
        if device is not None:
            self.model = type("Context", (), {"device": device})()

    def predict(self, image, threshold=0.5, **kwargs):
        self.calls.append((image, threshold, kwargs))
        return "detections"


def test_only_an_rgb_image_and_a_cuda_model_go_to_the_device():
    pil = _photo()
    assert tiled.on_model_device(_Recorder(), pil) is pil               # no device to ask
    assert tiled.on_model_device(_Recorder("cpu"), pil) is pil
    grey = pil.convert("L")
    assert tiled.on_model_device(_Recorder("cuda"), grey) is grey
    assert tiled.on_model_device(_Recorder(object()), pil) is pil       # not a device at all
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        moved = tiled.on_model_device(_Recorder("cuda"), pil)
        assert isinstance(moved, tiled.DeviceImage) and moved.pixels.is_cuda
        assert np.array_equal(moved.pixels.cpu().numpy(), np.asarray(pil))


def test_the_sdk_is_handed_its_own_tensor_or_the_image_as_before():
    torch = pytest.importorskip("torch")
    tvF = pytest.importorskip("torchvision.transforms.functional")
    pil = _photo()
    model = _Recorder()
    # Either way the SDK is asked for the antialiased resize: the one training,
    # the exported runtimes and the run's contract all use.
    assert tiled.sdk_predict(model, pil, 0.4) == "detections"
    assert model.calls[-1][0] is pil and model.calls[-1][1:] == (0.4, {"antialias": True})

    image = tiled.DeviceImage(pil, torch.device("cpu"))
    tiled.sdk_predict(model, image.crop((5, 3, 40, 30)), 0.4)
    got, threshold, kwargs = model.calls[-1]
    assert torch.equal(got, tvF.to_tensor(pil.crop((5, 3, 40, 30))))
    assert threshold == 0.4 and kwargs == {"include_source_image": False, "antialias": True}

    tiled.sdk_predict(model, image, 0.4)                                 # the whole frame at once
    assert torch.equal(model.calls[-1][0], tvF.to_tensor(pil))


class _Bright:
    """A 'detector' that answers from the floats it is handed, PIL or tensor alike:
    each bright patch is an object."""

    def predict(self, image, threshold=0.5, **kwargs):
        import cv2
        import torch
        import torchvision.transforms.functional as tvF

        t = (image if isinstance(image, torch.Tensor) else tvF.to_tensor(image)).cpu()
        score = t.mean(dim=0).numpy()
        n, labels = cv2.connectedComponents((score > 0.62).astype(np.uint8))

        class Det:
            pass

        det = Det()
        if n <= 1:
            det.mask = None
            return det
        masks = [labels == k for k in range(1, n)]
        boxes = []
        for m in masks:
            ys, xs = np.nonzero(m)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        det.xyxy = np.asarray(boxes, dtype=np.float32)
        det.confidence = np.asarray([score[m].mean() for m in masks], dtype=np.float32)
        det.class_id = np.zeros(len(masks), dtype=np.int64)
        det.mask = np.stack(masks)
        return det


def _spots(size, boxes):
    rng = np.random.default_rng(11)
    arr = rng.integers(0, 80, (size[1], size[0], 3), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        arr[y0:y1, x0:x1] = rng.integers(210, 256, (y1 - y0, x1 - x0, 3), dtype=np.uint8)
    return Image.fromarray(arr)


_WIDE = [(10, 10, 20, 18), (52, 20, 60, 28), (120, 80, 132, 90), (40, 50, 110, 58)]


@pytest.mark.parametrize("size,patch,span,boxes", [
    ((150, 110), 64, None, _WIDE),                                # some seen whole, some by two tiles
    ((150, 110), 64, 60, _WIDE),                                  # the long one stitched from its pieces
    ((50, 40), 64, None, [(10, 10, 20, 18), (30, 25, 44, 33)]),   # one tile, mirror-padded on the CPU
])
def test_tiles_from_the_device_give_what_pil_tiles_gave(size, patch, span, boxes):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    pil = _spots(size, boxes)
    predict = tiled.sdk_tile_predict(_Bright(), 0.0)
    want = predict_tiled_masks(pil, predict, patch, iou_threshold=0.5, object_span_px=span)
    assert len(want[0]) >= 2, "too little detected to compare"
    for device in _devices():
        got = predict_tiled_masks(tiled.DeviceImage(pil, torch.device(device)), predict, patch,
                                  iou_threshold=0.5, object_span_px=span)
        assert got[1] == want[1] and got[2] == want[2] and len(got[0]) == len(want[0])
        assert all(np.array_equal(a, b) for a, b in zip(got[0], want[0]))


def test_a_device_tile_the_card_cannot_copy_goes_in_as_a_picture(monkeypatch):
    """The copy for the network can fail where the photo fit: the tile then takes the picture path."""
    torch = pytest.importorskip("torch")
    pixels = torch.arange(4 * 5 * 3, dtype=torch.uint8).reshape(4, 5, 3)
    crop = tiled.DeviceCrop(pixels)

    def no_room():
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(crop, "unit_floats", no_room)
    seen = []

    class Model:
        def predict(self, image, **kwargs):
            seen.append((image, kwargs))
            return "detections"
    assert tiled.sdk_predict(Model(), crop, 0.5) == "detections"
    (image, kwargs), = seen
    assert isinstance(image, Image.Image) and image.size == (5, 4)
    assert np.array_equal(np.asarray(image), pixels.numpy())
    assert kwargs == {"threshold": 0.5, "antialias": True}
