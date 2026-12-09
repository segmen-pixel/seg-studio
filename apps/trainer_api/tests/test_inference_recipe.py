# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The inference recipe holds what the prediction engine applies, and the results tab's settings."""
from __future__ import annotations

import json

import pytest

from app.core.inference_recipe import RECIPE_SCHEMA, RECIPE_VERSION, RecipeUnsupported, build_inference_recipe


def _run(tmp_path, **cfg):
    base = {"patch_size": 256, "sw_stride": 64, "output_stride": 2, "num_classes": 3,
            "active_class_ids": [0, 1], "inference_threshold": 0.84, "inference_min_area": 320}
    base.update(cfg)
    (tmp_path / "train_config.json").write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "残置物", "color": [213, 94, 0]},
        {"id": 2, "name": "dent", "color": [240, 228, 66]},
    ]}), encoding="utf-8")
    return tmp_path


def test_the_run_own_numbers(tmp_path):
    r = build_inference_recipe("p", _run(tmp_path))
    assert r["schema"] == RECIPE_SCHEMA and r["version"] == 1
    assert r["sliding_window"] == {"patch_size": 256, "stride": 64, "margin": 128, "pad": "reflect",
                                   "blend": "gaussian", "blend_sigma": 32.0}
    assert r["model"]["num_classes"] == 3 and r["model"]["output_stride"] == 2
    assert r["decision"]["inactive_classes"] == [2]
    assert r["decision"]["threshold"] == 0.84
    assert r["postprocess"] == {"min_area": 320, "max_area": 0, "connectivity": 4}
    assert r["preprocess"]["resize"] is None
    assert [c["name"] for c in r["classes"]] == ["background", "残置物", "dent"]


def test_the_results_tabs_settings(tmp_path):
    run = _run(tmp_path)
    r = build_inference_recipe("p", run, threshold=0.9, min_area=50, max_area=4000)
    assert r["decision"]["threshold"] == 0.9
    assert r["postprocess"]["min_area"] == 50 and r["postprocess"]["max_area"] == 4000
    # The saved masks hold the run's own threshold, so a lower one is not offered.
    assert build_inference_recipe("p", run, threshold=0.5)["decision"]["threshold"] == 0.84


def test_a_resized_project_says_so(tmp_path):
    r = build_inference_recipe("p", _run(tmp_path, train_size=[1152, 768]))
    assert r["preprocess"]["resize"] == {"width": 1152, "height": 768, "filter": "lanczos"}


def test_a_run_without_patches_has_no_recipe(tmp_path):
    with pytest.raises(RecipeUnsupported):
        build_inference_recipe("p", _run(tmp_path, patch_size=0))


@pytest.mark.parametrize("fmt,precision,file", [("onnx", "fp32", "model.onnx"), ("openvino", "fp16", "model.xml"),
                                                ("openvino", "int8", "model.xml"), ("coreml", "fp32", "model.mlmodel")])
def test_the_package_names_its_network(tmp_path, fmt, precision, file):
    r = build_inference_recipe("p", _run(tmp_path), model_format=fmt, precision=precision)
    assert (r["model"]["format"], r["model"]["precision"], r["model"]["file"]) == (fmt, precision, file)
    # Every format is the same network: the numbers around it do not change.
    onnx = build_inference_recipe("p", _run(tmp_path))
    for key in ("preprocess", "sliding_window", "decision", "postprocess", "classes"):
        assert r[key] == onnx[key]


@pytest.mark.parametrize("fmt,precision", [("onnx", "fp16"), ("coreml", "int8"), ("tflite", "fp32")])
def test_a_precision_a_format_is_not_exported_at(tmp_path, fmt, precision):
    with pytest.raises(ValueError):
        build_inference_recipe("p", _run(tmp_path), model_format=fmt, precision=precision)


def test_a_run_from_before_the_second_rule_keeps_a_version_1_recipe(tmp_path):
    # 0.02 is what such a run stores when every threshold under the argmax
    # point tied. A runtime that could read this recipe yesterday reads the
    # same bytes today.
    for cfg in ({"inference_threshold": 0.02}, {"inference_threshold": 0.02, "threshold_rule": "argmax_cut"}):
        r = build_inference_recipe("p", _run(tmp_path, **cfg))
        assert r["version"] == 1
        assert r["decision"] == {"inactive_classes": [2], "inactive_logit": r["decision"]["inactive_logit"],
                                 "background_class": 0, "threshold": 0.02}


def test_a_run_that_decides_under_fg_prob_says_so_at_version_2(tmp_path):
    run = _run(tmp_path, inference_threshold=0.26, threshold_rule="fg_prob")
    r = build_inference_recipe("p", run)
    assert r["version"] == RECIPE_VERSION == 2
    assert r["decision"]["threshold_rule"] == "fg_prob"
    assert r["decision"]["threshold"] == 0.26
    # The results tab shows a lower threshold under this rule, so the recipe carries one.
    assert build_inference_recipe("p", run, threshold=0.22)["decision"]["threshold"] == 0.22
    assert build_inference_recipe("p", run, threshold=0.9)["decision"]["threshold"] == 0.9
    assert build_inference_recipe("p", run, threshold=0.0)["decision"]["threshold"] == 0.26


def test_a_rule_this_version_does_not_know_has_no_recipe(tmp_path):
    with pytest.raises(ValueError, match="unknown threshold rule"):
        build_inference_recipe("p", _run(tmp_path, threshold_rule="margin"))
