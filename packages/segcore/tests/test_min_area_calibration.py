# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The size filter a run ships with is the best defect F1 on val, counted by
the blobs that survive it, among the filters that empty no NG image.

The results tab's presets judge a defect by its covered pixels whatever
happens to the blob covering them, so a filter is free there and the largest
one would always win. These pin the other count: a filter that deletes the
blob on a defect loses the defect, the best F1 may spend a small defect for
fewer false alarms but not the last blob on an image that has a defect, ties
go to the smaller filter, and train() writes the answer where the results tab
reads it.
"""
from __future__ import annotations

import ast
import inspect

import cv2
import numpy as np

from segcore.training import train as train_module
from segcore.training.min_area_calibration import (
    calibrate_min_area,
    choose_min_area,
    counts_at,
    image_components,
    ng_images_flagged,
)


def _image(pred_squares, gt_squares, shape=(200, 200)):
    """Squares (top, left, side) of class 1 on each side."""
    pred = np.zeros(shape, np.uint8)
    gt = np.zeros(shape, np.uint8)
    for y, x, side in pred_squares:
        pred[y:y + side, x:x + side] = 1
    for y, x, side in gt_squares:
        gt[y:y + side, x:x + side] = 1
    return image_components(pred, gt, [0, 1])


def _write(path, img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())


def test_specks_on_nothing_go_and_the_smallest_filter_that_clears_them_wins():
    # A 20x20 defect found by a 20x20 blob, and four 3x3 specks on nothing.
    im = _image([(10, 10, 20)] + [(100, 10 + 20 * i, 3) for i in range(4)], [(10, 10, 20)])
    r = choose_min_area([im])
    assert r["unfiltered"]["over"] == 4
    assert r["min_area"] == 10  # the first rung past 9 px; 20 to 320 score the same
    assert (r["detected"], r["missed"], r["over"]) == (1, 0, 0)


def test_a_filter_that_deletes_the_blob_on_a_defect_loses_the_defect():
    im = _image([(10, 10, 20), (100, 100, 5)], [(10, 10, 20), (100, 100, 5)])
    assert counts_at([im], 0) == (2, 0, 0)
    assert counts_at([im], 40) == (1, 1, 0)  # the 25 px blob goes, and its defect with it


def test_the_best_f1_may_spend_a_small_defect_for_fewer_false_alarms():
    # A 20x20 and a 5x5 defect, both found, and three 7x7 specks on nothing.
    im = _image(
        [(10, 10, 20), (100, 100, 5)] + [(150, 10 + 20 * i, 7) for i in range(3)],
        [(10, 10, 20), (100, 100, 5)],
    )
    r = choose_min_area([im])
    assert r["unfiltered"]["f1"] == 4 / 7
    assert r["min_area"] == 80  # the specks (49 px) go, and the 25 px defect with them
    assert (r["detected"], r["missed"], r["over"]) == (1, 1, 0)


def test_the_filter_does_not_empty_an_image_that_has_a_defect():
    # A 5x5 defect alone on its image and found by a 5x5 blob, a 20x20 defect
    # found on another, and a clean image with four 3x3 and three 7x7 specks.
    small = _image([(10, 10, 5)], [(10, 10, 5)])
    large = _image([(10, 10, 20)], [(10, 10, 20)])
    clean = _image(
        [(10, 10 + 20 * i, 3) for i in range(4)] + [(100, 10 + 20 * i, 7) for i in range(3)], [],
    )
    r = choose_min_area([small, large, clean])
    # F1 alone takes 80 px: all seven specks go, and the 25 px blob with them.
    free = r["f1_only"]
    assert free["min_area"] == 80
    assert (free["detected"], free["missed"], free["over"]) == (1, 1, 0)
    assert free["ng_images_flagged"] == 1
    # That empties the image with the small defect, so the choice stops under
    # it: 10 px clears the 9 px specks and both NG images stay flagged.
    assert r["min_area"] == 10
    assert (r["detected"], r["missed"], r["over"]) == (2, 0, 3)
    assert r["ng_images_flagged"] == r["unfiltered"]["ng_images_flagged"] == 2


def test_an_image_stays_flagged_by_whatever_survives_on_it():
    # The 5x5 defect's own blob goes at 80 px, and the 30x30 blob beside it on
    # the same image stays: the image is still flagged, the defect is a miss.
    im = _image([(10, 10, 5), (100, 100, 30)], [(10, 10, 5)])
    assert ng_images_flagged([im], 0) == 1
    assert ng_images_flagged([im], 80) == 1
    assert counts_at([im], 80) == (0, 1, 1)
    assert ng_images_flagged([im], 1280) == 0
    # A clean image is never one of them, whatever is predicted on it.
    assert ng_images_flagged([_image([(10, 10, 30)], [])], 0) == 0


def test_a_defect_stays_found_while_what_survives_still_covers_half_of_it():
    pred = np.zeros((40, 40), np.uint8)
    gt = np.zeros_like(pred)
    gt[10:20, 10:30] = 1    # 200 px defect
    pred[10:20, 10:22] = 1  # 120 px blob over 60% of it
    pred[10:20, 23:29] = 1  # 60 px blob over 30%, apart from the first
    im = image_components(pred, gt, [0, 1])
    assert counts_at([im], 0) == (1, 0, 0)
    assert counts_at([im], 80) == (1, 0, 0)   # 60% still covered
    assert counts_at([im], 160) == (0, 1, 0)  # nothing left on it


def test_classes_are_cut_apart():
    # A class-2 blob on a class-1 defect is a false alarm, and the defect a miss.
    pred = np.zeros((50, 50), np.uint8)
    gt = np.zeros_like(pred)
    pred[10:20, 10:20] = 2
    gt[10:20, 10:20] = 1
    assert counts_at([image_components(pred, gt, [0, 1, 2])], 0) == (0, 1, 1)


def test_no_defect_on_val_leaves_the_filter_uncalibrated():
    assert choose_min_area([_image([(10, 10, 3)], [])]) is None
    assert choose_min_area([]) is None


def test_calibration_reads_the_val_predictions_the_per_image_pass_wrote(tmp_path):
    pred_dir = tmp_path / "pred"
    masks = tmp_path / "masks"
    pred_dir.mkdir()
    masks.mkdir()
    pred = np.zeros((60, 60), np.uint8)
    gt = np.zeros_like(pred)
    pred[5:25, 5:25] = 1
    gt[5:25, 5:25] = 1
    pred[40:43, 40:43] = 1
    _write(pred_dir / "a.png", pred)
    _write(masks / "a.png", gt)
    # A clean val image has no mask file; its speck is a false alarm. The
    # name is not ASCII, as images from a Japanese line are not.
    clean = np.zeros((60, 60), np.uint8)
    clean[30:33, 30:33] = 1
    _write(pred_dir / "画像_b.png", clean)
    # A prediction at another size is not what the filter is applied to.
    _write(pred_dir / "c.png", np.ones((30, 30), np.uint8))
    _write(masks / "c.png", np.zeros((60, 60), np.uint8))
    logs: list[str] = []
    r = calibrate_min_area(
        pred_dir, masks, ["a", "画像_b", "c", "never_predicted"], [0, 1], 255, logs.append,
    )
    assert r["images"] == 2
    assert r["unfiltered"]["over"] == 2
    assert r["min_area"] == 10
    assert any(line.startswith("Min area calibrated on 2 val images: 10px") for line in logs), logs


def test_the_log_names_the_filter_that_was_passed_over(tmp_path):
    pred_dir = tmp_path / "pred"
    masks = tmp_path / "masks"
    pred_dir.mkdir()
    masks.mkdir()

    def square(y, x, side):
        img = np.zeros((200, 200), np.uint8)
        img[y:y + side, x:x + side] = 1
        return img

    # A 5x5 defect alone on its image, a 20x20 defect on another, both found,
    # and three 7x7 specks on a clean image.
    _write(pred_dir / "small.png", square(10, 10, 5))
    _write(masks / "small.png", square(10, 10, 5))
    _write(pred_dir / "large.png", square(10, 10, 20))
    _write(masks / "large.png", square(10, 10, 20))
    clean = np.zeros((200, 200), np.uint8)
    for i in range(3):
        clean[100:107, 10 + 20 * i:17 + 20 * i] = 1
    _write(pred_dir / "clean.png", clean)
    logs: list[str] = []
    r = calibrate_min_area(pred_dir, masks, ["small", "large", "clean"], [0, 1], 255, logs.append)
    # 80 px would clear the specks and the small defect's image with them;
    # nothing under it clears a speck, so the filter stays off.
    assert r["f1_only"]["min_area"] == 80
    assert r["min_area"] == 0
    assert any(
        "80px had the best F1 (0.667) and was passed over" in line
        and "it left 1 of 2 NG val images with nothing on them" in line
        for line in logs
    ), logs


def test_train_writes_the_answer_beside_the_threshold():
    """train() must calibrate and store inference_min_area, which the results
    tab reads. Checked off the syntax tree, as the stride hand-over is."""
    tree = ast.parse(inspect.getsource(train_module))
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "calibrate_min_area"
        for node in ast.walk(tree)
    ), "train() no longer calibrates the size filter"
    assert any(
        isinstance(node, ast.Constant) and node.value == "inference_min_area"
        for node in ast.walk(tree)
    ), "train() no longer stores inference_min_area"
