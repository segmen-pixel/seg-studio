# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The patch and the objects per canvas, chosen from the objects themselves.

A fixed 768 patch is right for photos of many small parts and wrong for a frame
filled by one. On 1280x960 photos of a part up to 766px across, composition
shrank every large part to fit a 768 canvas while inference showed it at full
size, cut by a seam -- and the run said so only in a note after composing. Four
to eight objects per canvas likewise asked for more of those parts than one
frame holds, so the composites piled them on each other.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from segcore.instseg.compose import (
    ComposeConfig,
    collect_material,
    compose_dataset_split,
    plan_objects_per_canvas,
    plan_patch_size,
    resolve_auto_settings,
    suggested_patch_for_span,
    tile_overlap_px,
)

# -- the patch -------------------------------------------------------------

def test_objects_the_overlap_already_holds_keep_the_floor():
    # Projects of small parts must tile exactly as they did.
    assert tile_overlap_px(768) == 192
    assert plan_patch_size(110, 768, 4000) == 768
    assert plan_patch_size(192, 768, 4000) == 768


def test_a_wider_object_raises_the_patch_until_one_tile_holds_it():
    patch = plan_patch_size(300, 768, 4000)
    assert patch == suggested_patch_for_span(300) == 1536
    assert tile_overlap_px(patch) >= 300


def test_a_patch_as_large_as_the_photos_means_whole_plate_mode():
    # The case this exists for: a 766px part in 1280x960 photos.
    assert plan_patch_size(766, 768, 1280) is None


def test_nothing_measured_keeps_the_floor():
    assert plan_patch_size(0, 768, 1280) == 768


def test_a_floor_as_large_as_the_photos_means_whole_plate_mode_too():
    # Nothing to tile. A 512px photo under a 768 floor was one tile, more than
    # half of it the photo's own mirror image.
    assert plan_patch_size(110, 768, 512) is None
    assert plan_patch_size(110, 768, 768) is None
    assert plan_patch_size(0, 768, 512) is None
    # One pixel more and there is a second tile to cut.
    assert plan_patch_size(110, 768, 769) == 768


def test_photos_of_unknown_size_keep_the_floor():
    assert plan_patch_size(110, 768, 0) == 768


# -- the objects per canvas ------------------------------------------------

def test_a_range_that_fits_is_used_as_asked():
    assert plan_objects_per_canvas(4, 8, (768, 768), 110 * 30) == (4, 8)


def test_a_canvas_that_holds_two_composes_one_or_two():
    # A 1280x960 plate and parts of about 260k px^2: half the canvas is two.
    assert plan_objects_per_canvas(4, 8, (960, 1280), 260_000) == (1, 2)


def test_the_minimum_keeps_its_share_of_the_maximum():
    # 6-8 asked, room for 7: the minimum scales with the maximum.
    assert plan_objects_per_canvas(6, 8, (100, 100), 700) == (5, 7)


def test_never_below_one_object():
    assert plan_objects_per_canvas(4, 8, (100, 100), 1_000_000) == (1, 1)


# -- through composition ---------------------------------------------------

def _sources(n, size_hw, box_hw):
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


def test_a_frame_filling_part_composes_whole_and_one_at_a_time(tmp_path):
    cfg = ComposeConfig(n_train=4, n_val=2, patch_size=256, auto_patch=True,
                        fit_objects=True)
    stats = compose_dataset_split(_sources(8, (240, 320), (150, 200)),
                                  tmp_path / "ds", cfg)
    # 200px against a 64px overlap: no tile of any size up to the photo holds it.
    assert stats["patch_size"] is None
    assert (stats["objects_min"], stats["objects_max"]) == (1, 1)
    plan = stats["auto_plan"]
    assert plan["patch_auto"] is True and plan["patch_floor"] == 256
    assert plan["object_span_px"] == 200 and plan["objects_fitted"] is True
    assert stats["n_train_oversized"] == 0  # whole-plate mode tiles nothing


def test_small_parts_compose_as_they_always_did(tmp_path):
    cfg = ComposeConfig(n_train=4, n_val=2, objects_min=2, objects_max=3,
                        patch_size=768, auto_patch=True, fit_objects=True,
                        bg_plate_stride=2)
    stats = compose_dataset_split(_sources(8, (1024, 1024), (20, 100)),
                                  tmp_path / "ds", cfg)
    assert stats["patch_size"] == 768
    assert (stats["objects_min"], stats["objects_max"]) == (2, 3)
    assert stats["auto_plan"]["objects_fitted"] is False


def test_photos_the_floor_already_covers_compose_whole(tmp_path):
    """Small parts in photos smaller than the floor: one image, not one padded tile."""
    said = []
    cfg = ComposeConfig(n_train=4, n_val=2, objects_min=2, objects_max=3,
                        patch_size=768, auto_patch=True, fit_objects=True,
                        bg_plate_stride=2)
    stats = compose_dataset_split(_sources(8, (512, 512), (20, 100)),
                                  tmp_path / "ds", cfg, progress_fn=said.append)
    assert stats["patch_size"] is None
    plan = stats["auto_plan"]
    assert plan["patch_size"] is None and plan["patch_floor"] == 768
    assert plan["largest_source_px"] == 512 and plan["object_span_px"] == 100
    assert (stats["objects_min"], stats["objects_max"]) == (2, 3)
    assert stats["n_train_oversized"] == 0
    line = next(line for line in said if "patch size (auto)" in line)
    assert "768px patch is no smaller than the 512px sources" in line
    assert "nothing to tile" in line and "spans" not in line
    # The images are the photos' own size: nothing was mirrored out to 768.
    for split in ("train", "valid"):
        coco = json.loads((tmp_path / "ds" / split / "_annotations.coco.json")
                          .read_text(encoding="utf-8"))
        assert {(im["height"], im["width"]) for im in coco["images"]} == {(512, 512)}


def test_one_photo_larger_than_the_floor_keeps_the_tiles(tmp_path):
    sources = _sources(7, (512, 512), (20, 100)) + [
        (f"big{k}", img, label) for k, (_id, img, label) in enumerate(_sources(1, (1024, 1024), (20, 100)))]
    cfg = ComposeConfig(n_train=4, n_val=2, objects_min=2, objects_max=3,
                        patch_size=768, auto_patch=True, fit_objects=True,
                        bg_plate_stride=2)
    stats = compose_dataset_split(sources, tmp_path / "ds", cfg)
    assert stats["patch_size"] == 768
    assert stats["auto_plan"]["largest_source_px"] == 1024


def test_without_the_flags_nothing_is_planned(tmp_path):
    cfg = ComposeConfig(n_train=4, n_val=2, patch_size=256)
    stats = compose_dataset_split(_sources(8, (240, 320), (150, 200)),
                                  tmp_path / "ds", cfg)
    assert stats["patch_size"] == 256
    assert (stats["objects_min"], stats["objects_max"]) == (4, 8)
    assert stats["auto_plan"] == {}


def test_the_returned_config_cannot_plan_twice():
    cfg = ComposeConfig(patch_size=256, auto_patch=True, fit_objects=True)
    mat = collect_material(_sources(6, (240, 320), (150, 200)), cfg)
    out, _plan = resolve_auto_settings(cfg, [mat], 320)
    assert out.auto_patch is False and out.fit_objects is False
    assert out.patch_size is None


def test_auto_without_a_floor_is_refused():
    cfg = ComposeConfig(patch_size=None, auto_patch=True)
    mat = collect_material(_sources(6, (240, 320), (150, 200)), cfg)
    with pytest.raises(ValueError):
        resolve_auto_settings(cfg, [mat], 320)
