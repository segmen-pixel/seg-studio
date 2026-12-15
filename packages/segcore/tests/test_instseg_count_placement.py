# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A count that agrees is not yet a count that is right.

Calibration compared numbers: so many objects labelled in a validation photo,
so many detected. One object missed and one detection where there is no object
cancel in that comparison, and a photo whose curve read "21 of 21 found" had
five of the 21 undetected and five detections elsewhere. The same sweep now
also pairs what it counted with the labelled objects by where they are, and
says how many it could pair.

The threshold is still the one that counts the most photos exactly. Where
several tie on that -- most of them do, on a handful of photos -- the lowest
used to win whatever it detected; now the one whose objects are in place does.
"""
from __future__ import annotations

import inspect

import numpy as np

from segcore.instseg import train_rfdetr
from segcore.instseg.count import count_instances_by_class, kept_instances_by_class
from segcore.instseg.mask_view import mask_view
from segcore.instseg.match import MATCH_IOU, match_to_labels
from segcore.instseg.train_rfdetr import (
    labelled_views,
    placement_point,
    sweep_count_thresholds,
)

SIZE = 96


def _box(x0, y0, x1, y1):
    m = np.zeros((SIZE, SIZE), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


A = _box(4, 4, 24, 24)          # three objects, well apart
B = _box(40, 4, 60, 24)
C = _box(4, 40, 24, 60)
NOWHERE = _box(60, 60, 80, 80)  # and a place where nothing is labelled


# ── pairing ──────────────────────────────────────────────────────

def test_a_detection_on_an_object_is_that_object():
    pairs, extra, missed = match_to_labels([B, A], [0.9, 0.8], [1, 1], [A, B], [1, 1])
    assert sorted(pairs) == [(0, 1), (1, 0)]
    assert extra == [] and missed == []


def test_a_detection_where_nothing_is_labelled_is_an_extra_and_the_object_is_missed():
    # One labelled, one detected: the count agrees. Nothing else does.
    pairs, extra, missed = match_to_labels([NOWHERE], [0.9], [1], [A], [1])
    assert pairs == [] and extra == [0] and missed == [0]


def test_a_second_detection_on_one_object_is_not_a_second_object():
    again = _box(5, 5, 24, 24)
    pairs, extra, missed = match_to_labels([again, A], [0.6, 0.9], [1, 1], [A], [1])
    assert pairs == [(1, 0)]            # the more confident one has it
    assert extra == [0] and missed == []


def test_the_overlap_has_to_be_half():
    assert MATCH_IOU == 0.5
    half = _box(4, 4, 24, 14)           # exactly half of A, all of it inside
    assert match_to_labels([half], [0.9], [1], [A], [1])[0] == [(0, 0)]
    less = _box(4, 4, 24, 13)
    assert match_to_labels([less], [0.9], [1], [A], [1])[0] == []


def test_an_object_of_another_class_is_not_a_match():
    pairs, extra, missed = match_to_labels([A], [0.9], [2], [A], [1])
    assert pairs == [] and extra == [0] and missed == [0]


def test_each_detection_takes_the_object_it_overlaps_most():
    # Two labelled objects side by side and a detection lying across both,
    # more on the second.
    left, right = _box(10, 10, 30, 30), _box(30, 10, 50, 30)
    across = _box(22, 10, 50, 30)
    pairs, extra, missed = match_to_labels([across], [0.9], [1], [left, right], [1, 1])
    assert pairs == [(0, 1)] and missed == [0]


def test_views_and_whole_frames_pair_alike():
    masks, truth = [B, NOWHERE, A], [A, B, C]
    want = match_to_labels(masks, [0.9, 0.8, 0.7], [1, 1, 1], truth, [1, 1, 1])
    got = match_to_labels([mask_view(m) for m in masks], [0.9, 0.8, 0.7], [1, 1, 1],
                          [mask_view(m) for m in truth], [1, 1, 1])
    assert got == want == ([(0, 1), (2, 0)], [1], [2])


def test_an_empty_mask_pairs_with_nothing():
    empty = np.zeros((SIZE, SIZE), dtype=bool)
    assert match_to_labels([empty], [0.9], [1], [A], [1]) == ([], [0], [0])
    assert match_to_labels([], [], [], [A], [1]) == ([], [], [0])


# ── what is counted, as indices ─────────────────────────────────

def test_the_indices_kept_are_the_ones_counted():
    rng = np.random.default_rng(7)
    for _ in range(40):
        masks, confs, cids = [], [], []
        for _k in range(int(rng.integers(0, 9))):
            x, y = (int(v) for v in rng.integers(0, 60, size=2))
            masks.append(_box(x, y, x + int(rng.integers(8, 30)), y + int(rng.integers(8, 30))))
            confs.append(float(rng.uniform(0.2, 1.0)))
            cids.append(int(rng.integers(1, 3)))
        for thr in (0.3, 0.5, 0.7):
            kept = kept_instances_by_class(masks, confs, cids, thr, 0.7)
            counts = count_instances_by_class(masks, confs, cids, thr, 0.7)
            assert kept == sorted(kept)
            assert all(confs[i] >= thr for i in kept)
            assert counts == {cid: sum(1 for i in kept if cids[i] == cid) for cid in set(cids)}


# ── the sweep ─────────────────────────────────────────────────────

def _labelled(*masks):
    return [(mask_view(m), 1) for m in masks]


def test_a_miss_and_an_extra_that_cancel_are_reported_as_what_they_are():
    # Two labelled, two detected: an exact count at every threshold up to 0.6.
    preds = {"real_a.png": ([A, NOWHERE], [0.9, 0.62], [1, 1])}
    truth = {"real_a.png": {1: 2}}
    lines: list[str] = []
    thr, exact, curve = sweep_count_thresholds(
        preds, truth, [1], {"real_a.png": _labelled(A, B)}, lines.append)
    first = curve[0]
    assert (first["exact_images"], first["objects_found"], first["objects_total"]) == (1, 2, 2)
    assert (first["objects_matched"], first["objects_missed"], first["detections_unmatched"]) == (1, 1, 1)
    assert first["precision_matched"] == first["recall_matched"] == 0.5
    # The exact count still chooses, and the log says what it is worth.
    assert (thr, exact) == (0.3, 1)
    note = [line for line in lines if "NOTE" in line]
    assert len(note) == 1 and "agree on 2 of 2 objects" in note[0]
    assert "1 of 2 have a detection on them" in note[0]
    assert "on no labelled object: 1 of 2 detections" in note[0]
    assert "in place 1/2, 1 on no labelled object" in lines[0]


def test_between_counts_that_are_equally_good_the_objects_in_place_decide():
    # Four labelled; two found, and a third detection on nothing until 0.45.
    # No threshold counts the photo exactly, so they all tie on that.
    preds = {"real_a.png": ([A, B, NOWHERE], [0.9, 0.8, 0.45], [1, 1, 1])}
    truth = {"real_a.png": {1: 4}}
    labelled = {"real_a.png": _labelled(A, B, C, _box(40, 40, 60, 60))}
    thr, exact, curve = sweep_count_thresholds(preds, truth, [1], labelled)
    assert exact == 0
    assert thr == 0.5, "the lowest threshold without the detection on nothing"
    by_thr = {p["threshold"]: p for p in curve}
    assert by_thr[0.3]["detections_unmatched"] == 1 and by_thr[0.5]["detections_unmatched"] == 0
    assert by_thr[0.5]["f1_matched"] > by_thr[0.3]["f1_matched"]
    # Without the labelled objects there is nothing to tell them apart by, and
    # the choice is the one it always was.
    assert sweep_count_thresholds(preds, truth, [1])[0] == 0.3


def test_an_exact_count_is_not_traded_for_placement():
    # Counted exactly at 0.3 only; better placed, by precision, further up.
    preds = {"real_a.png": ([A, NOWHERE], [0.9, 0.32], [1, 1])}
    truth = {"real_a.png": {1: 2}}
    thr, exact, _curve = sweep_count_thresholds(
        preds, truth, [1], {"real_a.png": _labelled(A, B)})
    assert (thr, exact) == (0.3, 1)


def test_a_count_that_is_right_object_for_object_raises_no_note():
    preds = {"real_a.png": ([A, B], [0.9, 0.8], [1, 1])}
    lines: list[str] = []
    thr, exact, curve = sweep_count_thresholds(
        preds, {"real_a.png": {1: 2}}, [1], {"real_a.png": _labelled(A, B)}, lines.append)
    assert (thr, exact) == (0.3, 1)
    assert not [line for line in lines if "NOTE" in line]
    assert curve[0]["f1_matched"] == 1.0


def test_a_sweep_without_labelled_objects_reports_counts_alone():
    preds = {"real_a.png": ([A, B], [0.9, 0.8], [1, 1])}
    _thr, _exact, curve = sweep_count_thresholds(preds, {"real_a.png": {1: 2}}, [1])
    assert "objects_matched" not in curve[0]
    assert curve[0]["exact_images"] == 1


def test_placement_of_nothing_is_zero_rather_than_a_division_error():
    assert placement_point(0, 0, 0)["f1_matched"] == 0.0
    assert placement_point(0, 3, 0)["recall_matched"] == 0.0


# ── the labelled objects ────────────────────────────────────────

def test_a_labelled_object_is_drawn_at_the_scale_the_detections_are_compared_at():
    # A 2048x1024 photo is compared at 1024x512; so is what is labelled in it.
    ann = [{"category_id": 2, "segmentation": [[200.0, 100.0, 600.0, 100.0, 600.0, 300.0, 200.0, 300.0]]},
           {"category_id": 1, "segmentation": []},
           {"category_id": 1, "segmentation": {"counts": "rle"}}]
    out = labelled_views(ann, 1024, 2048)
    assert len(out) == 1
    view, category = out[0]
    assert category == 2
    assert view.box == [100, 50, 301, 151]
    detection = np.zeros((1024, 2048), dtype=bool)
    detection[100:301, 200:601] = True
    small = train_rfdetr.shrink_masks_for_iou([detection])[0]
    assert match_to_labels([small], [0.9], [2], [view], [2])[0] == [(0, 0)]


def test_calibration_pairs_what_it_counted_with_what_is_labelled():
    src = inspect.getsource(train_rfdetr._calibrate_threshold)
    assert "sweep_count_thresholds(" in src and "labelled_views(" in src, (
        "calibration must hand the sweep the labelled objects, not only their number"
    )
