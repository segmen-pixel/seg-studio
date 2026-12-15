# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""seg_sdk.runtime.InstanceSegmenter against the results tab's own code, step by step and end to end.

The results tab counts with rfdetr's predict (torchvision's resize, rfdetr's
PostProcess), segcore.instseg.tiled and segcore.instseg.count. The runtime
re-implements each step without torch, as the C# and Swift runtimes do, so
each step is held here to the code it stands for. The end-to-end test runs a
small deterministic network through both and asks for the same objects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
tvF = pytest.importorskip("torchvision.transforms.functional")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages" / "seg-sdk"))

from seg_sdk.instance_runtime import (  # noqa: E402
    InstanceSegmenter,
    dedup_by_mask,
    merge_by_box,
    merge_fragments,
    mirror_pad_to,
    resize_bilinear_aa,
    tile_starts,
    upsample_mask_logits,
)

from segcore.instseg import tiled  # noqa: E402
from segcore.instseg.count import dedup_masks_by_class  # noqa: E402
from segcore.tiling_geometry import default_patch_stride  # noqa: E402


@pytest.mark.parametrize("in_hw,out", [((96, 128), 64), ((50, 30), 64), ((384, 384), 384),
                                       ((960, 1280), 384), ((768, 768), 432)])
def test_the_resize_is_torchvisions_antialiased_bilinear(in_hw, out):
    img = np.random.default_rng(0).random((3, *in_hw))
    ours = resize_bilinear_aa(img, out, out)
    theirs = tvF.resize(torch.from_numpy(img.astype(np.float32)), [out, out]).numpy()
    assert ours.shape == theirs.shape
    # Only the order and precision of the additions differ: a few ulp.
    assert np.abs(ours - theirs).max() < 1e-6


@pytest.mark.parametrize("hw,out", [((96, 96), (384, 384)), ((24, 24), (768, 768)), ((96, 96), (960, 1280))])
def test_a_mask_is_the_bilinear_logits_above_zero(hw, out):
    logits = (np.random.default_rng(1).normal(size=hw) * 4).astype(np.float32)
    ours = upsample_mask_logits(logits, *out)
    theirs = F.interpolate(torch.from_numpy(logits)[None, None], size=out, mode="bilinear",
                           align_corners=False)[0, 0].numpy()
    assert np.array_equal(ours, theirs > 0)


@pytest.mark.parametrize("extent,patch", [(1280, 768), (960, 768), (500, 768), (2560, 384), (768, 768)])
def test_the_tiles_are_segcores(extent, patch):
    stride = default_patch_stride(patch)
    plan = tiled.plan_tiles((extent, 10), patch, None)
    assert sorted({x for x, _ in plan.origins}) == tile_starts(extent, patch, stride)


@pytest.mark.parametrize("shape,size", [((100, 60, 3), 256), ((300, 40, 3), 256), ((256, 256, 3), 256),
                                        ((7, 5, 3), 64), ((400, 300, 3), 256)])
def test_the_mirror_padding_is_segcores(shape, size):
    arr = np.random.default_rng(2).integers(0, 255, size=shape, dtype=np.uint8)
    assert np.array_equal(mirror_pad_to(arr, size), tiled.pad_to_patch(arr, size))


def _blobs(rng, n, h=80, w=90):
    masks = []
    for _ in range(n):
        m = np.zeros((h, w), dtype=bool)
        y, x = rng.integers(0, h - 10), rng.integers(0, w - 10)
        m[y:y + rng.integers(5, 30), x:x + rng.integers(5, 30)] = True
        masks.append(m)
    return masks


@pytest.mark.parametrize("seed", range(5))
def test_merging_and_duplicates_are_segcores(seed):
    rng = np.random.default_rng(seed)
    masks = _blobs(rng, 14)
    confs = list(rng.permutation(np.linspace(0.31, 0.99, len(masks))))
    labels = [int(v) for v in rng.integers(0, 2, len(masks))]
    clipped = [bool(v) for v in rng.integers(0, 2, len(masks))]
    assert merge_fragments(masks, labels, clipped, tiled.FRAGMENT_SHARE) == \
        tiled.merge_clipped_fragments(masks, labels, clipped)
    boxes = []
    for m in masks:
        ys, xs = np.nonzero(m)
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])
    assert merge_by_box(boxes, confs, labels, 0.3) == tiled.merge_tile_detections(boxes, confs, labels, 0.3)
    assert dedup_by_mask(masks, confs, labels, 0.3) == dedup_masks_by_class(masks, confs, labels, 0.3)


# ---------------------------------------------------------------- end to end

S, Q, C, HM = 64, 8, 3, 16
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _network(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fixed small 'detector': (1, 3, S, S) float32 in; boxes (Q, 4), logits (Q, C), mask logits (Q, HM, HM)."""
    rng = np.random.default_rng(7)
    w = rng.normal(size=(Q, 3)).astype(np.float32)
    b = rng.normal(size=(Q,)).astype(np.float32)
    a = rng.normal(size=(Q, C)).astype(np.float32)
    pooled = x[0].reshape(3, HM, S // HM, HM, S // HM).mean(axis=(2, 4))
    masks = (np.einsum("qc,chw->qhw", w, pooled) + b[:, None, None]) * 2
    # Scores well inside (0, 1): saturated ones tie in single precision, and the
    # results tab's ordering of ties is not one a test can hold.
    logits = 2.5 * np.tanh(masks.mean(axis=(1, 2))[:, None] * a) + np.linspace(-0.5, 0.5, C)[None, :].astype(np.float32)
    pos = 1 / (1 + np.exp(-masks))
    total = pos.sum(axis=(1, 2)) + 1e-6
    gy, gx = np.meshgrid((np.arange(HM) + 0.5) / HM, (np.arange(HM) + 0.5) / HM, indexing="ij")
    cx, cy = (pos * gx).sum(axis=(1, 2)) / total, (pos * gy).sum(axis=(1, 2)) / total
    side = np.sqrt(total / HM / HM)
    boxes = np.stack([cx, cy, side, side], axis=1)
    return boxes.astype(np.float32), logits.astype(np.float32), masks.astype(np.float32)


class _Engine:
    def __call__(self, x):
        return list(_network(x))


def _sdk_predict(threshold: float, num_select: int):
    """rfdetr's predict for one view, on the network above: torchvision's resize and
    normalisation, then rfdetr's own PostProcess."""
    from rfdetr.models.postprocess import PostProcess

    post = PostProcess(num_select=num_select)

    def predict(crop):
        img = tvF.to_tensor(crop)
        h, w = img.shape[1:]
        x = tvF.normalize(tvF.resize(img, [S, S])[None], MEAN, STD)
        boxes, logits, masks = (torch.from_numpy(v)[None] for v in _network(x.numpy()))
        res = post({"pred_logits": logits, "pred_boxes": boxes, "pred_masks": masks},
                   target_sizes=torch.tensor([[h, w]]))[0]
        keep = res["scores"] > threshold
        m = res["masks"][keep].squeeze(1).numpy()
        return (res["boxes"][keep].numpy().astype(np.float64), res["scores"][keep].numpy().astype(np.float64),
                res["labels"][keep].numpy(), [mm.astype(bool) for mm in m])
    return predict


def _package(tmp_path, patch: int, span: int | None, threshold: float, num_select: int, seam_test: str | None = None):
    recipe = {
        "schema": "seg-studio/inference-recipe", "version": 4 if seam_test == "mask" else 3,
        "task": "instance_segmentation",
        "model": {"file": "model.onnx", "format": "onnx", "precision": "fp32", "input": "input",
                  "outputs": {"boxes": "dets", "logits": "labels", "masks": "masks"}, "layout": "NCHW",
                  "channels": 3, "input_size": S, "num_queries": Q, "num_label_columns": C, "mask_size": HM},
        "preprocess": {"color_order": "RGB", "divisor": 255.0, "resize": "bilinear_antialias", "mean": MEAN, "std": STD},
        "tiling": {"patch_size": patch, "stride": default_patch_stride(patch) if patch else 0, "pad": "mirror",
                   "seam_margin": 1.0, "object_span_px": span, "fragment_share": tiled.FRAGMENT_SHARE, "merge_iou": 0.5},
        "decision": {"threshold": threshold, "num_select": num_select, "mask_logit_threshold": 0.0},
        "dedup": {"iou": 0.5},
        "category_to_class": {"1": 4, "2": 5},
        "default_class": 4,
        "classes": [{"id": 4, "name": "screw", "color": [213, 94, 0]}, {"id": 5, "name": "nut", "color": [0, 114, 178]}],
    }
    if seam_test:
        recipe["tiling"]["seam_test"] = seam_test
    (tmp_path / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return recipe


# A recipe that names no seam test asks the network's box, as a run that names none was calibrated.
@pytest.mark.parametrize("patch,span,seam_test", [(0, None, None), (64, None, None), (64, 60, None),
                                                  (64, None, "box"), (64, None, "mask"), (64, 60, "mask")])
def test_the_runtime_finds_what_the_results_tab_finds(tmp_path, monkeypatch, patch, span, seam_test):
    pytest.importorskip("rfdetr")
    from PIL import Image

    threshold, num_select = 0.4, 20
    recipe = _package(tmp_path, patch, span, threshold, num_select, seam_test)
    monkeypatch.setattr("seg_sdk.instance_runtime._InstanceOnnx", lambda *a, **k: _Engine())
    seg = InstanceSegmenter(tmp_path)
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:110, 0:150]
    img = np.stack([(xx * 1.7) % 255, (yy * 2.3) % 255, (xx + yy) % 255], axis=2)
    img = np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    pil = Image.fromarray(img)

    ours = seg.predict(pil)

    # The results tab (instance_predict.ensure_instance_artifacts).
    predict = _sdk_predict(threshold, num_select)
    if patch:
        masks, confs, labels, _ = tiled.predict_tiled_masks(pil, predict, patch, iou_threshold=0.5, object_span_px=span,
                                                            seam_test=seam_test or "box")
    else:
        _, confs, labels, masks = predict(pil)
        confs = [float(c) for c in confs]
    cats = [recipe["category_to_class"].get(str(int(c) + 1)) or recipe["default_class"] for c in labels]
    kept = dedup_masks_by_class(list(masks), confs, cats, 0.5) if len(masks) else []
    kept = sorted(kept, key=lambda i: -confs[i])
    theirs = [(cats[i], confs[i], np.asarray(masks[i]).astype(bool)) for i in kept if np.asarray(masks[i]).any()]

    # The network's input differs in the last bits (the runtime resizes in
    # double precision, torchvision in single), so the scores and the mask
    # pixels right at zero may too; the objects are the same.
    assert ours.count == len(theirs) > 0
    for inst, (cid, conf, mask) in zip(ours.instances, theirs):
        assert inst.class_id == cid
        assert inst.confidence == pytest.approx(conf, abs=1e-5)
        assert int((inst.mask != mask).sum()) <= 2 + mask.sum() // 1000

    # The tab's confidence, as the tab applies it: to the objects once they are made, at four decimals.
    # The objects left are the same, masks and all; a detection threshold there would cut views before
    # they were stitched.
    cut = round(sorted(i.confidence for i in ours.instances)[ours.count // 2], 4)
    seg.min_confidence = cut
    kept = seg.predict(pil)
    want = [i for i in ours.instances if round(i.confidence, 4) >= cut]
    assert 0 < kept.count == len(want) < ours.count
    for a, b in zip(kept.instances, want):
        assert a.class_id == b.class_id and a.confidence == b.confidence and np.array_equal(a.mask, b.mask)


def _objects(tmp_path, monkeypatch, patch, span, seam_test):
    from PIL import Image

    _package(tmp_path, patch, span, 0.4, 20, seam_test)
    monkeypatch.setattr("seg_sdk.instance_runtime._InstanceOnnx", lambda *a, **k: _Engine())
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:110, 0:150]
    img = np.stack([(xx * 1.7) % 255, (yy * 2.3) % 255, (xx + yy) % 255], axis=2)
    img = np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    return [(i.class_id, i.area, i.bbox) for i in InstanceSegmenter(tmp_path).predict(Image.fromarray(img)).instances]


@pytest.mark.parametrize("span", [None, 60])
def test_the_two_seam_tests_are_told_apart_by_the_picture_above(tmp_path, monkeypatch, span):
    """Else the mask cases of the test above would pass with the box test in their place."""
    assert _objects(tmp_path, monkeypatch, 64, span, "box") != _objects(tmp_path, monkeypatch, 64, span, "mask")


@pytest.mark.parametrize("seam_test", ["centre", "", False, 0])
def test_a_seam_test_the_runtime_does_not_know_is_refused(tmp_path, monkeypatch, seam_test):
    """As the Swift and C# runtimes do: only a missing (or null) seam test is the box."""
    from seg_sdk.runtime import RecipeError

    recipe = _package(tmp_path, 64, None, 0.4, 20)
    recipe["tiling"]["seam_test"] = seam_test
    (tmp_path / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    monkeypatch.setattr("seg_sdk.instance_runtime._InstanceOnnx", lambda *a, **k: _Engine())
    with pytest.raises(RecipeError, match="seam test"):
        InstanceSegmenter(tmp_path)


def test_a_recipe_newer_than_the_runtime_is_refused(tmp_path, monkeypatch):
    from seg_sdk.instance_runtime import SUPPORTED_INSTANCE_VERSION
    from seg_sdk.runtime import RecipeError

    recipe = _package(tmp_path, 64, None, 0.4, 20, "mask")
    assert recipe["version"] == SUPPORTED_INSTANCE_VERSION == 4
    recipe["version"] = SUPPORTED_INSTANCE_VERSION + 1
    (tmp_path / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    monkeypatch.setattr("seg_sdk.instance_runtime._InstanceOnnx", lambda *a, **k: _Engine())
    with pytest.raises(RecipeError, match="newer"):
        InstanceSegmenter(tmp_path)


def test_a_segmentation_runtime_refuses_a_counting_recipe(tmp_path):
    from seg_sdk.runtime import RecipeError, Segmenter

    _package(tmp_path, 0, None, 0.4, 20)
    with pytest.raises(RecipeError, match="InstanceSegmenter"):
        Segmenter(tmp_path)


def test_a_counting_runtime_refuses_a_segmentation_recipe(tmp_path):
    from seg_sdk.runtime import RecipeError

    (tmp_path / "inference_recipe.json").write_text(json.dumps({
        "schema": "seg-studio/inference-recipe", "version": 1, "model": {"format": "onnx"}}), encoding="utf-8")
    with pytest.raises(RecipeError, match="Segmenter"):
        InstanceSegmenter(tmp_path)
