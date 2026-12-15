# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Whether a seam cut a view is asked of the view's own mask, for a run that says so.

A view on a tile's edge is a part of an object. Where the overlap holds the
object whole it is dropped, and where it does not it is stitched to the other
parts -- and both rest on knowing that the view was cut. That used to be asked
of the detector's box, which is a regression and stops a few pixels short of
the pixels the same detection drew. A box that stops short says "whole" of a
part: the part is then counted beside the whole view its neighbouring tile
has, or is left as a fragment nothing stitches.

A run records what its threshold was calibrated with ("seam_test" in
instance_inference.json) and is counted that way from then on. One that
records nothing was calibrated with the box and keeps it.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from segcore.instseg import tiled, train_rfdetr
from segcore.instseg.tiled import SEAM_TESTS, predict_tiled_masks, predict_tiled_views

PATCH = 256          # stride 192, so tiles overlap by 64 px


class _Tile:
    def __init__(self, box):
        self.box = tuple(int(v) for v in box)
        self.size = (self.box[2] - self.box[0], self.box[3] - self.box[1])

    def __array__(self, dtype=None, copy=None):
        arr = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        arr[0, 0] = (self.box[0] // 256, self.box[0] % 256, 0)
        arr[0, 1] = (self.box[1] // 256, self.box[1] % 256, 0)
        return arr


class _Scene:
    """Rectangles in a frame, and a detector that draws the part of each a tile shows.

    Its box is that part's extent pulled in by *shy* pixels on every side: the
    mask reaches the tile's edge and the box does not.
    """

    def __init__(self, W, H, rects, shy=0):
        self.size, self.shy = (W, H), shy
        self.objects = []
        for k, (x0, y0, x1, y1) in enumerate(rects):
            m = np.zeros((H, W), dtype=bool)
            m[y0:y1, x0:x1] = True
            self.objects.append((m, 0.9 - 0.01 * k))

    def crop(self, box):
        return _Tile(box)

    def predict(self, crop):
        if isinstance(crop, _Tile):
            x, y = crop.box[:2]
        else:                                   # padded: the origin rides in the first pixels
            px = np.asarray(crop)
            x = int(px[0, 0, 0]) * 256 + int(px[0, 0, 1])
            y = int(px[0, 1, 0]) * 256 + int(px[0, 1, 1])
        boxes, confs, masks = [], [], []
        for m, conf in self.objects:
            part = m[y:y + PATCH, x:x + PATCH]
            if not part.any():
                continue
            masks.append(tiled.pad_to_patch(part, PATCH))
            ys, xs = np.nonzero(part)
            s = self.shy
            boxes.append([xs.min() + s, ys.min() + s, xs.max() + 1 - s, ys.max() + 1 - s])
            confs.append(conf)
        if not boxes:
            return np.zeros((0, 4)), np.zeros(0), None, []
        return np.asarray(boxes, dtype=np.float64), np.asarray(confs), np.zeros(len(boxes), dtype=int), masks


def _boxes(scene, seam_test, span=None):
    views, confs, classes, _plan = predict_tiled_views(
        scene, scene.predict, PATCH, iou_threshold=0.5, object_span_px=span, seam_test=seam_test)
    return sorted(tuple(v.box) for v in views)


# Tiles of a 600 px wide frame start at 0, 192 and 344.
SHORT = [(240, 80, 290, 110)]       # 50 px: whole in the second tile, its first 16 px in the first
LONG = [(150, 80, 300, 110)]        # 150 px, over the 64 px overlap: cut by both tiles that see it
EDGES = [(0, 20, 40, 60), (560, 100, 600, 140), (300, 0, 340, 30), (100, 170, 140, 200)]


def test_the_two_tests_are_one_where_the_box_is_the_masks_extent():
    rng = np.random.default_rng(4)
    for span in (None, 150):
        rects = []
        for _ in range(14):
            w, h = int(rng.integers(10, 150 if span else 50)), int(rng.integers(8, 36))
            x, y = int(rng.integers(0, 1000 - w)), int(rng.integers(0, 700 - h))
            rects.append((x, y, x + w, y + h))
        scene = _Scene(1000, 700, rects)
        assert _boxes(scene, "box", span) == _boxes(scene, "mask", span) != []


def test_a_box_that_stops_short_of_the_seam_keeps_a_part_as_if_it_were_whole():
    exact, shy = _Scene(600, 200, SHORT), _Scene(600, 200, SHORT, shy=3)
    assert _boxes(exact, "box") == [(240, 80, 290, 110)]
    # The first tile's 16 px of it, counted beside the object.
    assert _boxes(shy, "box") == [(240, 80, 256, 110), (240, 80, 290, 110)]


def test_asked_of_the_mask_the_part_is_dropped_whatever_the_box_says():
    for shy in (0, 3, 12):
        assert _boxes(_Scene(600, 200, SHORT, shy=shy), "mask") == [(240, 80, 290, 110)]


def test_a_fragment_whose_box_stops_short_is_not_stitched_by_the_box():
    exact, shy = _Scene(600, 200, LONG), _Scene(600, 200, LONG, shy=3)
    assert _boxes(exact, "box", span=150) == [(150, 80, 300, 110)]
    # Neither part knows it was cut, so nothing joins them.
    assert _boxes(shy, "box", span=150) == [(150, 80, 256, 110), (192, 80, 300, 110)]


def test_asked_of_the_mask_the_fragments_are_stitched_whatever_the_box_says():
    for shy in (0, 3, 12):
        assert _boxes(_Scene(600, 200, LONG, shy=shy), "mask", span=150) == [(150, 80, 300, 110)]


def test_the_frames_border_is_no_seam_for_the_mask_either():
    for span in (None, 150):
        assert _boxes(_Scene(600, 200, EDGES, shy=3), "mask", span) == sorted(EDGES)


def test_the_frames_are_the_views_written_out():
    scene = _Scene(600, 200, SHORT + LONG[:0] + EDGES, shy=3)
    views = predict_tiled_views(scene, scene.predict, PATCH, iou_threshold=0.5, seam_test="mask")
    masks = predict_tiled_masks(scene, scene.predict, PATCH, iou_threshold=0.5, seam_test="mask")
    assert masks[1:] == views[1:] and len(masks[0]) == len(views[0]) == 5
    assert all(np.array_equal(m, v.paste(200, 600)) for m, v in zip(masks[0], views[0]))


def test_the_box_is_what_a_caller_that_names_nothing_gets():
    scene = _Scene(600, 200, SHORT, shy=3)
    views = predict_tiled_views(scene, scene.predict, PATCH, iou_threshold=0.5)[0]
    assert sorted(tuple(v.box) for v in views) == _boxes(scene, "box")
    assert SEAM_TESTS == ("box", "mask")


def test_a_test_nobody_knows_is_refused():
    scene = _Scene(600, 200, SHORT)
    with pytest.raises(ValueError, match="seam_test"):
        predict_tiled_views(scene, scene.predict, PATCH, seam_test="centre")


# ------------------------------------------------------------------ the run


def _a_run(tmp_path):
    dataset_dir, run_dir = tmp_path / "ds", tmp_path / "run"
    dataset_dir.mkdir()
    (run_dir / "rfdetr").mkdir(parents=True)
    (run_dir / "rfdetr" / "checkpoint_best_total.pth").write_bytes(b"")
    return dataset_dir, run_dir


def test_calibration_is_handed_the_test_the_contract_records(tmp_path, monkeypatch):
    seen = {}

    def calibrate(model_cls, checkpoint, dataset_dir, log_fn, **kwargs):
        seen.update(kwargs)
        return 0.45, 1, 1, []

    monkeypatch.setattr(train_rfdetr, "_calibrate_threshold", calibrate)
    monkeypatch.setattr(train_rfdetr, "_load_model_class", lambda size: object)
    dataset_dir, run_dir = _a_run(tmp_path)
    assert train_rfdetr.write_run_contract(
        dataset_dir, run_dir,
        {"model_size": "small", "class_ids": [1], "patch_size": 768, "object_span_px": 700},
        lambda _line: None)
    contract = json.loads((run_dir / "instance_inference.json").read_text(encoding="utf-8"))
    assert seen["seam_test"] == contract["seam_test"] == "mask"
    assert contract["seam_test"] in SEAM_TESTS


def test_a_run_stopped_before_calibration_records_it_too(tmp_path):
    dataset_dir, run_dir = _a_run(tmp_path)
    assert train_rfdetr.write_run_contract(
        dataset_dir, run_dir, {"model_size": "small", "class_ids": [1], "patch_size": 768},
        lambda _line: None, calibrate=False)
    contract = json.loads((run_dir / "instance_inference.json").read_text(encoding="utf-8"))
    assert contract["seam_test"] == "mask"


def test_calibration_counts_the_way_it_is_told(monkeypatch):
    """_calibrate_threshold passes the test on to the tiled prediction it counts with."""
    import inspect

    src = inspect.getsource(train_rfdetr._calibrate_threshold)
    assert "seam_test=seam_test" in src
    assert inspect.signature(train_rfdetr._calibrate_threshold).parameters["seam_test"].default == "box"
