# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A photo taken nearer or farther than the rest is still a photo of single objects.

The single-object band of a class is drawn around the median area of its
regions, over every photo of one resolution. A hand-held camera moves between
shots, and an object photographed from 0.7 of the distance covers twice the
pixels: every region of that photo is then above the band, where touching
objects are. These tests hold collect_material to telling the two apart -- by
whether the regions of the photo agree with each other, and by whether they
come apart -- and to leaving every other photo read exactly as it was.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from segcore.instseg import compose
from segcore.instseg.compose import (
    OWN_SCALE_MIN_REGIONS,
    ComposeConfig,
    collect_material,
    compose_dataset_split,
    estimate_single_object_band,
    own_scale_band,
    split_source_ids,
)

SIZE = 400
R = 30                                   # the radius most photos show an object at
FIVE = [(80, 80), (200, 80), (320, 80), (120, 260), (280, 260)]
CFG = ComposeConfig(bg_plate_stride=2, bg_plate_count=3)


def _photo(discs):
    """A grey photo with one filled disc per (cx, cy, r), all of class 1."""
    img = np.full((SIZE, SIZE, 3), 235, np.uint8)
    fg = np.zeros((SIZE, SIZE), np.uint8)
    for cx, cy, r in discs:
        cv2.circle(fg, (cx, cy), r, 1, -1)
        cv2.circle(img, (cx, cy), r, (90, 110, 200), -1)
    return img, fg


def _at(radius, centres=FIVE):
    return _photo([(cx, cy, radius) for cx, cy in centres])


def _usual(n=4):
    return [(f"usual{k}", *_at(R)) for k in range(n)]


def _pairs():
    """Three pairs of touching discs: each region is two objects, and looks it."""
    discs = []
    for cx, cy in [(70, 80), (240, 80), (150, 260)]:
        discs += [(cx, cy, R), (cx + 2 * R - 6, cy, R)]
    return _photo(discs)


def _area(radius):
    return int(_at(radius, FIVE[:1])[1].sum())


def test_the_photos_here_are_what_the_tests_take_them_for():
    lo, hi = estimate_single_object_band([_area(R)] * 20)
    assert _area(42) > hi and _area(19) < lo                    # nearer, farther: outside
    assert lo < _area(37) < hi < _area(41)                      # a little nearer: astride
    pair = int(_pairs()[1].sum()) / 3
    assert abs(pair / _area(R) - 2) < 0.25                      # two objects' worth
    # 41 beside 30: above the band, yet inside the band around a median of 41.
    own_lo, own_hi = estimate_single_object_band([_area(41)])
    assert _area(41) > hi and own_lo < _area(R) < own_hi
    assert _area(41) / _area(R) > 1.75 > _area(41) / _area(37)


@pytest.mark.parametrize("radius", [42, 19])
def test_a_photo_taken_nearer_or_farther_is_read_at_its_own_scale(radius, monkeypatch):
    sources = _usual() + [("moved", *_at(radius))]
    mat = collect_material(sources, CFG)
    assert mat.n_own_scale == 1
    assert mat.n_blobs_excluded_band == 0 and mat.n_real_excluded_band == 0
    assert [iid for iid, _img, _inst in mat.real_full] == [s[0] for s in sources]
    assert len(mat.real_full[-1][2]) == 5
    assert len(mat.cutouts) == 25
    assert sorted({int(a.sum()) for _rgb, a in mat.cutouts}) == sorted({_area(R), _area(radius)})
    assert mat.object_span_px == 2 * max(R, radius) + 1

    # What it was: the five regions set aside, and the photo gone with them.
    monkeypatch.setattr(compose, "own_scale_band", lambda *args: None)
    before = collect_material(sources, CFG)
    assert before.n_own_scale == 0 and before.n_blobs_excluded_band == 5
    assert len(before.real_full) == 4 and len(before.cutouts) == 20


def test_a_photo_only_some_of_whose_regions_leave_the_band_is_one_photo():
    # Two regions inside the class's band and three above it: one distance.
    moved = _photo([(cx, cy, r) for (cx, cy), r in zip(FIVE, [37, 37, 41, 41, 41])])
    mat = collect_material(_usual() + [("moved", *moved)], CFG)
    assert mat.n_own_scale == 1 and mat.n_blobs_excluded_band == 0
    assert len(mat.real_full) == 5 and len(mat.cutouts) == 25


def test_touching_pairs_are_still_split_into_the_objects_they_are():
    mat = collect_material(_usual() + [("pairs", *_pairs())], CFG)
    assert mat.n_own_scale == 0
    assert mat.n_blobs_split == 3 and mat.n_objects_recovered == 3
    pairs = next(inst for iid, _img, inst in mat.real_full if iid == "pairs")
    assert len(pairs) == 6
    # A piece of a split is not offered as a cutout, as before.
    assert len(mat.cutouts) == 20


def test_two_regions_are_too_few_to_speak_for_a_photo():
    assert OWN_SCALE_MIN_REGIONS == 3
    mat = collect_material(_usual() + [("two", *_at(42, FIVE[:2]))], CFG)
    assert mat.n_own_scale == 0
    assert mat.n_blobs_excluded_band == 2 and len(mat.real_full) == 4
    three = collect_material(_usual() + [("three", *_at(42, FIVE[:3]))], CFG)
    assert three.n_own_scale == 1 and three.n_blobs_excluded_band == 0


def test_a_photo_whose_regions_do_not_agree_is_read_as_before():
    odd = _photo([(cx, cy, r) for (cx, cy), r in zip(FIVE, [R, R, R, R, 42])])
    mat = collect_material(_usual() + [("odd", *odd)], CFG)
    assert mat.n_own_scale == 0
    assert mat.n_blobs_excluded_band == 1 and mat.n_real_excluded_band == 1
    assert len(mat.real_full) == 4 and len(mat.cutouts) == 24


def test_a_region_as_large_as_two_of_the_smallest_is_not_a_matter_of_distance():
    # Two single objects and three regions near twice their size that do not
    # come apart. The band around their median reaches down to the two, and
    # nothing in the areas says the three are not pairs.
    mixed = _photo([(cx, cy, r) for (cx, cy), r in zip(FIVE, [R, R, 41, 41, 41])])
    mat = collect_material(_usual() + [("mixed", *mixed)], CFG)
    assert mat.n_own_scale == 0
    assert mat.n_blobs_excluded_band == 3 and len(mat.real_full) == 4
    assert len(mat.cutouts) == 22


def test_a_band_set_by_hand_is_kept_for_every_photo():
    lo, hi = estimate_single_object_band([_area(R)])
    cfg = ComposeConfig(bg_plate_stride=2, bg_plate_count=3, area_band=(lo, hi))
    mat = collect_material(_usual() + [("moved", *_at(42))], cfg)
    assert mat.n_own_scale == 0
    assert mat.n_blobs_excluded_band == 5 and len(mat.real_full) == 4


def test_photos_that_all_fit_the_band_are_not_looked_at_twice(monkeypatch):
    def never(*args):
        raise AssertionError("no region here should be tried for a split")

    monkeypatch.setattr(compose, "split_into_singles", never)
    mat = collect_material(_usual(), CFG)
    assert mat.n_own_scale == 0 and len(mat.real_full) == 4 and len(mat.cutouts) == 20


def test_the_band_of_a_photo_is_drawn_around_its_own_median():
    lab, blobs = compose._blobs(_at(42)[1])
    lo, hi = estimate_single_object_band([_area(R)])
    med = float(_area(R))
    assert own_scale_band(lab, blobs, lo, hi, med) == estimate_single_object_band([_area(42)] * 5)
    # Inside the class's band already: nothing to decide.
    lab, blobs = compose._blobs(_at(R)[1])
    assert own_scale_band(lab, blobs, lo, hi, med) is None
    # Every region a pair that comes apart: touching objects, not a nearer photo.
    lab, blobs = compose._blobs(_pairs()[1])
    assert len(blobs) == 3 and own_scale_band(lab, blobs, lo, hi, med) is None


def test_the_run_says_how_many_photos_it_read_at_their_own_scale(tmp_path):
    cfg = ComposeConfig(n_train=3, n_val=2, objects_min=2, objects_max=3, seed=5,
                        bg_plate_stride=2)
    sources = _usual(12)
    train_ids, _val_ids = split_source_ids([s[0] for s in sources], cfg.seed)
    sources = [(iid, *_at(42)) if iid == train_ids[0] else (iid, img, fg)
               for iid, img, fg in sources]
    said: list[str] = []
    stats = compose_dataset_split(sources, tmp_path, cfg, progress_fn=said.append)
    assert stats["n_sources_own_scale"] == 1
    assert stats["n_real_excluded_band"] == 0 and stats["n_blobs_excluded_band"] == 0
    assert stats["n_real_full"] == 12
    assert sum("their own scale" in line for line in said) == 1

    said.clear()
    stats = compose_dataset_split(_usual(12), tmp_path / "usual", cfg, progress_fn=said.append)
    assert stats["n_sources_own_scale"] == 0
    assert not any("their own scale" in line for line in said)
