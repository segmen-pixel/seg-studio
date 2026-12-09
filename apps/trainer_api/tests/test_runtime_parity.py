# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The exported runtime draws the results tab's mask.

seg_sdk.runtime rebuilds, from the recipe alone, what the prediction engine
does around the ONNX graph. These run both on one graph and one image -- a
small random network, sides that are no multiple of the stride, a suppressed
class, a threshold that bites and a size filter that removes something -- and
require the same probabilities and the same mask, to the pixel. The pieces
are also held to the functions the app uses: OpenCV's nearest neighbour,
segcore's threshold rule and its size filter.

The OpenVINO and Core ML packages carry the same network converted, which
another engine runs to about 1e-6 rather than to the bit. They are held to the
ONNX Runtime package's probabilities, and to its mask at a threshold that no
pixel lies within that distance of.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages" / "seg-sdk"))

from seg_sdk.runtime import RecipeError, Segmenter, nearest_resize, size_filter  # noqa: E402

from app.core.config import NORMALIZE  # noqa: E402
from app.core.inference_math import _ort_run_logits  # noqa: E402
from app.core.inference_recipe import build_inference_recipe  # noqa: E402
from app.core.ort_infra import _export_onnx_model  # noqa: E402
from segcore.postprocess import apply_min_size_filter  # noqa: E402
from segcore.training.model import build_model  # noqa: E402
from segcore.training.prediction_rules import prediction_from_probs  # noqa: E402
from segcore.training.sliding_window import (  # noqa: E402
    _estimate_tile_batch,
    sliding_window_predict_infer_fn,
)

PATCH, STRIDE, OS, C = 32, 16, 2, 3
ACTIVE = [0, 1]  # class 2 is suppressed


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    run = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    model = build_model("simpleunet", num_classes=C, output_stride=OS, base_channels=8)
    torch.save(model.state_dict(), run / "model.pt")
    (run / "train_config.json").write_text(json.dumps({
        "patch_size": PATCH, "sw_stride": STRIDE, "output_stride": OS, "num_classes": C,
        "arch": "simpleunet", "base_channels": 8, "input_size": [64, 64],
        "active_class_ids": ACTIVE, "inference_threshold": 0.05,
    }), encoding="utf-8")
    (run / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "scratch", "color": [213, 94, 0]},
        {"id": 2, "name": "dent", "color": [240, 228, 66]},
    ]}), encoding="utf-8")
    _export_onnx_model(run, run / "model.pt", run / "model.onnx", num_classes=C, run_output_stride=OS,
                       run_base_channels=8, run_arch="simpleunet", infer_w=64, infer_h=64)
    return run


@pytest.fixture()
def fg_run(run, tmp_path):
    """The same run, calibrated under ``fg_prob``: its recipe is version 2."""
    dst = tmp_path / "fg_run"
    shutil.copytree(run, dst)
    cfg = json.loads((dst / "train_config.json").read_text(encoding="utf-8"))
    cfg.update({"inference_threshold": 0.3, "threshold_rule": "fg_prob"})
    (dst / "train_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return dst


def _results_tab(onnx_path, image, threshold, min_area, rule=None):
    """The prediction engine's ONNX path, then the results tab's size filter."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    _, probs = sliding_window_predict_infer_fn(
        lambda batch: _ort_run_logits(session, "input", "logits", batch, C),
        image, PATCH, STRIDE, C, OS, NORMALIZE, active_class_ids=ACTIVE,
    )
    small = prediction_from_probs(probs, fg_threshold=threshold, rule=rule).astype("uint8")
    full = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return probs, full, apply_min_size_filter(full, min_area, 0)


def test_the_runtime_draws_the_results_tabs_mask(run):
    rng = np.random.default_rng(7)
    image = cv2.GaussianBlur((rng.random((90, 130, 3)) * 255).astype(np.uint8), (0, 0), 3)
    probs, _, _ = _results_tab(run / "model.onnx", image, None, 0)
    threshold = float(np.quantile(probs.sum(axis=0) - probs[0], 0.6))
    _, unfiltered, _ = _results_tab(run / "model.onnx", image, threshold, 0)
    n, _, stats, _ = cv2.connectedComponentsWithStats((unfiltered == 1).astype(np.uint8), connectivity=4)
    min_area = int(np.median(stats[1:, cv2.CC_STAT_AREA])) + 1
    probs, unfiltered, expected = _results_tab(run / "model.onnx", image, threshold, min_area)
    assert {0, 1} <= set(np.unique(expected).tolist()), "the case does not exercise the threshold"
    assert (expected != unfiltered).any(), "the case does not exercise the size filter"
    assert not (expected == 2).any(), "a suppressed class was drawn"

    recipe = build_inference_recipe("unused", run, threshold=threshold, min_area=min_area)
    (run / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    seg = Segmenter(run, providers=["CPUExecutionProvider"], batch_size=_estimate_tile_batch(PATCH, C))
    got = seg.predict(image)
    np.testing.assert_array_equal(got.probs, probs)
    np.testing.assert_array_equal(got.mask, expected)


def test_the_runtime_draws_the_results_tabs_mask_under_fg_prob(fg_run):
    rng = np.random.default_rng(7)
    image = cv2.GaussianBlur((rng.random((90, 130, 3)) * 255).astype(np.uint8), (0, 0), 3)
    onnx = fg_run / "model.onnx"
    probs, argmax, _ = _results_tab(onnx, image, None, 0)
    fg = probs.sum(axis=0) - probs[0]
    under = fg[(fg < 0.5) & (probs.argmax(axis=0) == 0)]
    assert under.size, "no pixel sits under the argmax point"
    threshold = float(np.median(under))        # below the argmax point, with pixels on both sides of it
    _, unfiltered, _ = _results_tab(onnx, image, threshold, 0, rule="fg_prob")
    assert (unfiltered != argmax).any(), "the case does not exercise the rule"
    np.testing.assert_array_equal(_results_tab(onnx, image, threshold, 0)[1], argmax)   # argmax_cut: nothing to cut
    n, _, stats, _ = cv2.connectedComponentsWithStats((unfiltered == 1).astype(np.uint8), connectivity=4)
    min_area = int(np.median(stats[1:, cv2.CC_STAT_AREA])) + 1
    probs, unfiltered, expected = _results_tab(onnx, image, threshold, min_area, rule="fg_prob")
    assert not (expected == 2).any(), "a suppressed class was drawn"

    recipe = build_inference_recipe("unused", fg_run, threshold=threshold, min_area=min_area)
    assert recipe["version"] == 2 and recipe["decision"]["threshold_rule"] == "fg_prob"
    assert recipe["decision"]["threshold"] == threshold
    (fg_run / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    seg = Segmenter(fg_run, providers=["CPUExecutionProvider"], batch_size=_estimate_tile_batch(PATCH, C))
    got = seg.predict(image)
    np.testing.assert_array_equal(got.probs, probs)
    np.testing.assert_array_equal(got.mask, expected)


def test_the_batch_size_changes_nothing(run):
    image = cv2.GaussianBlur((np.random.default_rng(3).random((70, 50, 3)) * 255).astype(np.uint8), (0, 0), 2)
    (run / "inference_recipe.json").write_text(json.dumps(build_inference_recipe("unused", run)), encoding="utf-8")
    a = Segmenter(run, providers=["CPUExecutionProvider"], batch_size=1).predict(image)
    b = Segmenter(run, providers=["CPUExecutionProvider"], batch_size=64).predict(image)
    np.testing.assert_array_equal(a.mask, b.mask)


@pytest.mark.parametrize("src,dst", [((45, 65), (90, 130)), ((45, 65), (91, 131)), ((7, 5), (23, 17)),
                                     ((40, 40), (13, 29)), ((768, 1152), (1536, 2304))])
def test_nearest_is_opencvs(src, dst):
    mask = np.random.default_rng(1).integers(0, 4, size=src, dtype=np.uint8)
    expected = cv2.resize(mask, (dst[1], dst[0]), interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(nearest_resize(mask, dst[1], dst[0]), expected)


def test_the_size_filter_is_segcores():
    mask = (np.random.default_rng(2).random((60, 80)) * 3).astype(np.uint8)
    for lo, hi in ((3, 0), (0, 5), (2, 40)):
        np.testing.assert_array_equal(size_filter(mask, lo, hi), apply_min_size_filter(mask, lo, hi))


def test_the_threshold_rule_is_segcores(run):
    probs = np.random.default_rng(4).dirichlet([1, 1, 1], size=(20, 30)).transpose(2, 0, 1).astype("float32")
    (run / "inference_recipe.json").write_text(json.dumps(build_inference_recipe("unused", run)), encoding="utf-8")
    seg = Segmenter(run, providers=["CPUExecutionProvider"])
    for t in (0.3, 0.5, 0.8):
        np.testing.assert_array_equal(seg.decide(probs, t), prediction_from_probs(probs, fg_threshold=t).astype("uint8"))


def test_the_threshold_rule_is_segcores_under_fg_prob(fg_run):
    # three classes, so a lifted pixel has a foreground class to choose
    probs = np.random.default_rng(4).dirichlet([1, 1, 1], size=(20, 30)).transpose(2, 0, 1).astype("float32")
    (fg_run / "inference_recipe.json").write_text(json.dumps(build_inference_recipe("unused", fg_run)), encoding="utf-8")
    seg = Segmenter(fg_run, providers=["CPUExecutionProvider"])
    assert seg.threshold_rule == "fg_prob"
    lifted = 0
    for t in (0.2, 0.3, 0.5, 0.8):
        expected = prediction_from_probs(probs, fg_threshold=t, rule="fg_prob").astype("uint8")
        np.testing.assert_array_equal(seg.decide(probs, t), expected)
        lifted += int((expected != prediction_from_probs(probs, fg_threshold=t).astype("uint8")).sum())
    assert lifted, "no threshold moved a pixel the other rule leaves alone"


def test_a_recipe_this_runtime_cannot_follow_is_refused(fg_run):
    recipe = build_inference_recipe("unused", fg_run)
    for change, message in (({"version": 3}, "newer than this runtime"),
                            ({"decision": {**recipe["decision"], "threshold_rule": "margin"}}, "threshold rule")):
        (fg_run / "inference_recipe.json").write_text(json.dumps({**recipe, **change}), encoding="utf-8")
        with pytest.raises(RecipeError, match=message):
            Segmenter(fg_run, providers=["CPUExecutionProvider"])


def test_an_option_of_another_engine_is_refused(run):
    (run / "inference_recipe.json").write_text(json.dumps(build_inference_recipe("unused", run)), encoding="utf-8")
    with pytest.raises(ValueError, match="device"):
        Segmenter(run, device="CPU")


def _gap_threshold(fg, q=0.6):
    """The middle of the widest gap between foreground probabilities near the q quantile, and its width."""
    v = np.sort(fg.ravel())
    lo, hi = int(len(v) * (q - 0.05)), int(len(v) * (q + 0.05))
    gaps = np.diff(v[lo:hi])
    k = int(np.argmax(gaps))
    return float((v[lo + k] + v[lo + k + 1]) / 2), float(gaps[k])


def _package(run, root, fmt, precision, files, threshold, min_area):
    pkg = root / f"{fmt}_{precision}"
    pkg.mkdir()
    for src, name in files:
        shutil.copy2(src, pkg / name)
    recipe = build_inference_recipe("unused", run, threshold=threshold, min_area=min_area,
                                    model_format=fmt, precision=precision)
    (pkg / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return pkg


@pytest.fixture(scope="module")
def reference(run, tmp_path_factory):
    """The ONNX Runtime package's result, at a threshold with room on both sides and a size filter that bites."""
    image = cv2.GaussianBlur((np.random.default_rng(11).random((90, 130, 3)) * 255).astype(np.uint8), (0, 0), 3)
    probe = _package(run, tmp_path_factory.mktemp("probe"), "onnx", "fp32", [(run / "model.onnx", "model.onnx")], None, 0)
    probs = Segmenter(probe, providers=["CPUExecutionProvider"]).predict(image).probs
    threshold, gap = _gap_threshold(probs.sum(axis=0) - probs[0])
    assert gap > 1e-4, "no threshold with room on both sides"
    seg = Segmenter(probe, providers=["CPUExecutionProvider"])
    seg.recipe["decision"]["threshold"] = threshold
    unfiltered = seg.predict(image).mask
    _, _, stats, _ = cv2.connectedComponentsWithStats((unfiltered == 1).astype(np.uint8), connectivity=4)
    min_area = int(np.median(stats[1:, cv2.CC_STAT_AREA])) + 1
    pkg = _package(run, tmp_path_factory.mktemp("onnx"), "onnx", "fp32", [(run / "model.onnx", "model.onnx")],
                   threshold, min_area)
    result = Segmenter(pkg, providers=["CPUExecutionProvider"]).predict(image)
    assert (result.mask != unfiltered).any() and (result.mask == 1).any()
    return SimpleNamespace(image=image, threshold=threshold, min_area=min_area, probs=result.probs, mask=result.mask)


@pytest.mark.parametrize("batch_size", [5, 16])
def test_openvino_draws_the_onnx_runtime_mask(run, reference, tmp_path, batch_size):
    pytest.importorskip("openvino")
    from app.core.openvino_backend import export_openvino_model

    xml = export_openvino_model(run, run / "model.pt", "fp32")
    pkg = _package(run, tmp_path, "openvino", "fp32", [(xml, "model.xml"), (xml.with_suffix(".bin"), "model.bin")],
                   reference.threshold, reference.min_area)
    # A batch of 5 leaves the last one short, which the compiled (static) batch pads.
    got = Segmenter(pkg, batch_size=batch_size).predict(reference.image)
    np.testing.assert_allclose(got.probs, reference.probs, atol=1e-5)
    np.testing.assert_array_equal(got.mask, reference.mask)


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_the_coreml_model_takes_one_patch(run, precision):
    ct = pytest.importorskip("coremltools")
    from app.core.coreml_backend import export_coreml_patch_model

    spec = ct.utils.load_spec(str(export_coreml_patch_model(run, run / "model.pt", precision)))
    inp, out = spec.description.input[0], spec.description.output[0]
    assert inp.name == "input" and list(inp.type.multiArrayType.shape) == [1, 3, PATCH, PATCH]
    assert out.name == "logits"


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML predicts on macOS only")
def test_coreml_draws_the_onnx_runtime_mask(run, reference, tmp_path):
    pytest.importorskip("coremltools")
    from app.core.coreml_backend import export_coreml_patch_model

    model = export_coreml_patch_model(run, run / "model.pt", "fp32")
    pkg = _package(run, tmp_path, "coreml", "fp32", [(model, "model.mlmodel")], reference.threshold, reference.min_area)
    got = Segmenter(pkg).predict(reference.image)
    np.testing.assert_allclose(got.probs, reference.probs, atol=1e-5)
    np.testing.assert_array_equal(got.mask, reference.mask)
