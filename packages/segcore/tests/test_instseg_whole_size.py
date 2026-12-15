# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Images composed whole are written no larger than the run asks.

In whole-plate mode a canvas is the size of the source photos, and the
detector resizes it to its own square input: a 4608x3456 canvas trains at 432
however it is stored. The stored size still decided two things. Validation
scales every predicted mask back to it -- 200 masks of 16 megapixels for each
image of the batch, which filled a 24 GiB card and 44 GiB of commit before the
first epoch of a run on such photos. And the fine-tune's resize does not
antialias, where the one inference uses does, so the image trained on differed
from the image counted from by 7 grey levels on average; written at 864 first,
through an area filter, by 2.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from segcore.instseg.compose import (
    ComposeConfig,
    collect_material,
    compose_dataset,
    compose_dataset_split,
    shrink_whole,
    whole_photo_size,
)

# -- the size ---------------------------------------------------------------


def test_the_longest_side_becomes_the_limit_and_the_aspect_is_kept():
    assert whole_photo_size(3456, 4608, 864) == (648, 864)
    assert whole_photo_size(4608, 3456, 864) == (864, 648)
    assert whole_photo_size(960, 1280, 768) == (576, 768)


def test_an_image_that_fits_is_left_alone():
    assert whole_photo_size(648, 864, 864) is None
    assert whole_photo_size(100, 200, 864) is None  # never enlarged


def test_no_limit_means_no_change():
    assert whole_photo_size(3456, 4608, None) is None
    assert whole_photo_size(3456, 4608, 0) is None


def test_a_sliver_keeps_one_pixel():
    assert whole_photo_size(4, 4000, 100) == (1, 100)


# -- the image and its masks together ----------------------------------------


def _picture(h=200, w=400):
    img = np.full((h, w, 3), 200, np.uint8)
    a = np.zeros((h, w), bool)
    a[20:120, 40:240] = True          # 100 x 200
    b = np.zeros((h, w), np.uint8)
    b[152:192, 300:380] = 1           # 40 x 80, held as 0/1 bytes
    img[a] = (60, 90, 180)
    img[b > 0] = (180, 90, 60)
    return img, a, b


def test_image_and_masks_shrink_by_the_same_amount():
    img, a, b = _picture()
    small, masks = shrink_whole(img, [(a, 1), (b, 2, a)], 100)
    assert small.shape == (50, 100, 3)
    (sa, ca), (sb, cb, amodal) = masks
    assert (ca, cb) == (1, 2)
    assert sa.shape == sb.shape == amodal.shape == (50, 100)
    assert sa.dtype == a.dtype and sb.dtype == b.dtype
    assert set(np.unique(sb)) <= {0, 1}
    # A quarter of the side is a sixteenth of the area, and the box moves with it.
    assert int(sa.sum()) == 25 * 50 and int(sb.sum()) == 10 * 20
    ys, xs = np.nonzero(sa)
    assert (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) == (5, 30, 10, 60)
    # The object's colour is under its mask in the shrunk image too.
    assert tuple(small[15, 30]) == (60, 90, 180)
    assert np.array_equal(amodal, sa)


def test_bare_masks_and_missing_amodals_pass_through_the_same_way():
    img, a, _b = _picture()
    _small, masks = shrink_whole(img, [a, (a, 3, None)], 100)
    assert masks[0].shape == (50, 100)
    assert masks[1][1] == 3 and masks[1][2] is None


def test_nothing_is_copied_when_the_image_already_fits():
    img, a, b = _picture()
    entries = [(a, 1), (b, 2)]
    small, masks = shrink_whole(img, entries, 400)
    assert small is img and masks is entries
    small, masks = shrink_whole(img, entries, None)
    assert small is img and masks is entries


# -- through composition -----------------------------------------------------


def _screw_like(w=24, h=90, angle_deg=0.0):
    pad = max(w, h) + 40
    rgb = np.zeros((pad, pad, 3), np.uint8)
    alpha = np.zeros((pad, pad), np.uint8)
    cx, cy = pad // 2, pad // 2
    alpha[cy - h // 2:cy + h // 2, cx - w // 4:cx + w // 4] = 1
    alpha[cy + h // 2 - 14:cy + h // 2, cx - w // 2:cx + w // 2] = 1
    rgb[alpha > 0] = (90, 110, 200)
    if angle_deg:
        M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        rgb = cv2.warpAffine(rgb, M, (pad, pad))
        alpha = cv2.warpAffine(alpha, M, (pad, pad), flags=cv2.INTER_NEAREST)
    return rgb, alpha


def _sources(n=8, size=256):
    rng = np.random.default_rng(7)
    out = []
    for k in range(n):
        img = np.full((size, size, 3), 235, np.uint8)
        fg = np.zeros((size, size), np.uint8)
        for (ox, oy) in [(40, 30), (150, 40), (60, 150)]:
            rgb, a = _screw_like(angle_deg=float(rng.uniform(0, 180)))
            ys, xs = np.nonzero(a)
            crop_a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            crop_rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            hh, ww = crop_a.shape
            if oy + hh >= size or ox + ww >= size:
                continue
            img[oy:oy + hh, ox:ox + ww][crop_a > 0] = crop_rgb[crop_a > 0]
            fg[oy:oy + hh, ox:ox + ww][crop_a > 0] = 1
        out.append((f"item{k:03d}", img, fg))
    return out


def _cfg(**kw):
    return ComposeConfig(n_train=4, n_val=2, seed=11, bg_plate_stride=2, **kw)


def _split(root, split):
    coco = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
    return coco["images"], coco["annotations"]


def _check_written_at(root, side):
    """Every image of the dataset is *side* on disk, and its annotations fit it."""
    n_real = 0
    for split in ("train", "valid"):
        images, annotations = _split(root, split)
        assert images
        by_id = {im["id"]: im for im in images}
        for im in images:
            assert (im["height"], im["width"]) == (side, side), im
            on_disk = cv2.imdecode(np.fromfile(root / split / im["file_name"], np.uint8),
                                   cv2.IMREAD_COLOR)
            assert on_disk.shape[:2] == (side, side), im["file_name"]
            n_real += im["file_name"].startswith("real_")
        assert annotations
        for a in annotations:
            im = by_id[a["image_id"]]
            x, y, w, h = a["bbox"]
            assert 0 <= x and 0 <= y and x + w <= im["width"] and y + h <= im["height"], a
            assert 0 < a["area"] <= w * h
    return n_real


def test_whole_images_are_written_at_the_limit(tmp_path):
    cfg = _cfg(patch_size=None, whole_max_side=128)
    stats = compose_dataset(collect_material(_sources(), cfg), tmp_path / "d", cfg)
    assert stats["patch_size"] is None and stats["whole_max_side"] == 128
    assert _check_written_at(tmp_path / "d", 128) > 0, "the real photos are shrunk too"


def test_the_same_objects_are_there_at_a_quarter_of_the_area(tmp_path):
    """Same seed, so the same composites: only the size they are written at differs."""
    full_cfg, small_cfg = _cfg(patch_size=None), _cfg(patch_size=None, whole_max_side=128)
    compose_dataset(collect_material(_sources(), full_cfg), tmp_path / "full", full_cfg)
    compose_dataset(collect_material(_sources(), small_cfg), tmp_path / "small", small_cfg)
    for split in ("train", "valid"):
        full_images, full_ann = _split(tmp_path / "full", split)
        small_images, small_ann = _split(tmp_path / "small", split)
        assert [im["file_name"] for im in full_images] == [im["file_name"] for im in small_images]
        # An instance is dropped only if no pixel of it survives, which a
        # sliver left by an occluder can do; none of the others may go.
        assert 0.9 * len(full_ann) <= len(small_ann) <= len(full_ann)
        ratio = sum(a["area"] for a in small_ann) / sum(a["area"] for a in full_ann)
        assert 0.22 < ratio < 0.28, ratio


def test_without_a_limit_the_dataset_is_what_it_was(tmp_path):
    cfg = _cfg(patch_size=None)
    stats = compose_dataset(collect_material(_sources(), cfg), tmp_path / "d", cfg)
    assert stats["whole_max_side"] is None
    _check_written_at(tmp_path / "d", 256)


def test_tiles_are_not_shrunk(tmp_path):
    """A tile is already the size inference shows the model."""
    cfg = _cfg(patch_size=256, whole_max_side=128)
    stats = compose_dataset(collect_material(_sources(), cfg), tmp_path / "d", cfg)
    assert stats["patch_size"] == 256 and stats["whole_max_side"] is None
    _check_written_at(tmp_path / "d", 256)


def _box_sources(n, size_hw, box_hw):
    """n photos, one box-shaped part each, clear of the borders."""
    (h, w), (bh, bw) = size_hw, box_hw
    out = []
    for k in range(n):
        img = np.full((h, w, 3), 230 - k, np.uint8)
        label = np.zeros((h, w), np.uint8)
        oy, ox = 10 + (k % 3), 12 + (k % 4)
        img[oy:oy + bh, ox:ox + bw] = (70, 120 + k, 190)
        label[oy:oy + bh, ox:ox + bw] = 1
        out.append((f"item{k:03d}", img, label))
    return out


def _sizes(root):
    return {(im["height"], im["width"])
            for split in ("train", "valid") for im in _split(root, split)[0]}


def test_the_split_path_shrinks_whole_images_and_says_so(tmp_path):
    said = []
    cfg = ComposeConfig(n_train=4, n_val=2, patch_size=None, whole_max_side=160)
    stats = compose_dataset_split(_box_sources(8, (240, 320), (60, 80)), tmp_path / "d", cfg,
                                  progress_fn=said.append)
    assert stats["patch_size"] is None and stats["whole_max_side"] == 160
    assert _sizes(tmp_path / "d") == {(120, 160)}
    assert any("160px on the longest side" in line and "320px" in line for line in said), said


def test_images_that_already_fit_are_not_announced(tmp_path):
    said = []
    cfg = ComposeConfig(n_train=4, n_val=2, patch_size=None, whole_max_side=640)
    stats = compose_dataset_split(_box_sources(8, (240, 320), (60, 80)), tmp_path / "d", cfg,
                                  progress_fn=said.append)
    assert stats["whole_max_side"] == 640
    assert _sizes(tmp_path / "d") == {(240, 320)}
    assert not any("longest side" in line for line in said), said


def test_a_run_planned_into_whole_mode_is_shrunk(tmp_path):
    """The auto plan decides the mode after the config is made; the limit follows it."""
    cfg = ComposeConfig(n_train=4, n_val=2, patch_size=256, auto_patch=True,
                        fit_objects=True, whole_max_side=160)
    stats = compose_dataset_split(_box_sources(8, (240, 320), (150, 200)), tmp_path / "d", cfg)
    assert stats["patch_size"] is None and stats["whole_max_side"] == 160
    assert _sizes(tmp_path / "d") == {(120, 160)}


def test_a_run_planned_onto_tiles_is_not(tmp_path):
    cfg = ComposeConfig(n_train=4, n_val=2, objects_min=2, objects_max=3, patch_size=256,
                        auto_patch=True, fit_objects=True, whole_max_side=128)
    # 40px against a 64px overlap: the floor holds it, so the run stays on tiles.
    stats = compose_dataset_split(_box_sources(8, (512, 512), (12, 40)), tmp_path / "d", cfg)
    assert stats["patch_size"] == 256 and stats["whole_max_side"] is None
    assert _sizes(tmp_path / "d") == {(256, 256)}
