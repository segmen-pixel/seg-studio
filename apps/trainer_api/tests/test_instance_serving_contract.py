# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""What decides a count has to travel with the model to the serving registry.

/count is a separate program. It reads its instance_inference.json, and a key
that was left behind in the trainer is not an error there: it is a default.
The longest labelled object was left behind that way, so serving, which
stitches the views a seam cut exactly when that number says the overlap
cannot hold the object, never stitched anything.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.core.instance_predict import serving_contract

RUN = {
    "checkpoint": "checkpoint_best_total.pth", "threshold": 0.45, "threshold_calibrated": True,
    "dedup_iou": 0.7, "model_size": "small", "patch_size": 768, "object_span_px": 766, "seam_test": "mask",
    "class_ids": [4, 5], "class_names": {"4": "screw", "5": "nut"}, "coco_category_of": {"4": 1, "5": 2},
}


def test_what_the_count_was_calibrated_with_travels():
    out = serving_contract(RUN, 4)
    for key in ("threshold", "threshold_calibrated", "dedup_iou", "patch_size", "object_span_px", "seam_test",
                "class_ids", "class_names", "coco_category_of"):
        assert out[key] == RUN[key], key
    assert out["class_id"] == 4 and out["task"] == "instance_segmentation"


def test_serving_is_handed_every_key_it_reads():
    main = Path(__file__).resolve().parents[2] / "serving_api" / "app" / "main.py"
    read = set(re.findall(r'INSTANCE_CONTRACT\.get\(\s*"([a-z_]+)"', main.read_text(encoding="utf-8")))
    assert {"threshold", "patch_size", "object_span_px"} <= read, "the pattern no longer finds what serving reads"
    assert read <= set(serving_contract(RUN, 4)), sorted(read - set(serving_contract(RUN, 4)))


def test_a_run_that_names_no_seam_test_was_calibrated_with_the_box():
    old = {k: v for k, v in RUN.items() if k != "seam_test"}
    assert serving_contract(old, 4)["seam_test"] == "box"


def test_a_run_that_sees_the_whole_frame_says_so():
    out = serving_contract({"threshold": 0.3, "class_ids": [1]}, 1)
    assert out["patch_size"] == 0 and out["object_span_px"] is None and out["threshold_calibrated"] is False
