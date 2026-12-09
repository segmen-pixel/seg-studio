# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A counting run's runtime package: what the recipe says, and what the export endpoint sends."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from app.core.paths import run_dir


def _counting_run(project_id: str, *, patch_size=768, span=766) -> Path:
    """A counting run as training leaves it, with the network already read (network.json),
    so nothing here loads rfdetr."""
    run = run_dir(project_id, "ct1")
    (run / "rfdetr").mkdir(parents=True, exist_ok=True)
    ckpt = run / "rfdetr" / "checkpoint_best_total.pth"
    ckpt.write_bytes(b"not a real checkpoint")
    (run / "instance_inference.json").write_text(json.dumps({
        "checkpoint": "checkpoint_best_total.pth", "threshold": 0.35, "threshold_calibrated": True,
        "dedup_iou": 0.7, "model_size": "small", "patch_size": patch_size, "object_span_px": span,
        "class_ids": [1, 2], "class_names": {"1": "OK", "2": "NG"}, "coco_category_of": {"1": 1, "2": 2},
    }), encoding="utf-8")
    (run / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "OK", "color": [0, 114, 178]},
        {"id": 2, "name": "NG", "color": [213, 94, 0]},
    ]}), encoding="utf-8")
    (run / "train_config.json").write_text(json.dumps({}), encoding="utf-8")
    cache = run / "instance_runtime"
    cache.mkdir(exist_ok=True)
    (cache / "network.json").write_text(json.dumps({
        "checkpoint": f"{ckpt.name}:{ckpt.stat().st_mtime_ns}", "input_size": 384, "num_queries": 100,
        "num_label_columns": 3, "mask_size": 96, "num_select": 100,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    }), encoding="utf-8")
    return run


def test_the_recipe_holds_what_the_results_tab_does(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id)
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract),
                                   model_format="openvino", precision="fp16")
    assert recipe["schema"] == "seg-studio/inference-recipe"
    assert recipe["version"] == 3 and recipe["task"] == "instance_segmentation"
    assert {k: recipe["model"][k] for k in ("file", "format", "precision", "input_size", "num_queries",
                                             "num_label_columns", "mask_size")} == {
        "file": "model.xml", "format": "openvino", "precision": "fp16", "input_size": 384,
        "num_queries": 100, "num_label_columns": 3, "mask_size": 96}
    assert recipe["model"]["outputs"] == {"boxes": "dets", "logits": "labels", "masks": "masks"}
    assert (recipe["tiling"]["patch_size"], recipe["tiling"]["stride"], recipe["tiling"]["object_span_px"]) == (768, 576, 766)
    assert recipe["decision"] == {"threshold": 0.35, "min_confidence": 0.0, "num_select": 100,
                                  "mask_logit_threshold": 0.0}
    assert recipe["dedup"] == {"iou": 0.7} and recipe["tiling"]["merge_iou"] == 0.7
    assert recipe["category_to_class"] == {"1": 1, "2": 2}
    assert [(c["id"], c["name"], c["color"]) for c in recipe["classes"]] == [(1, "OK", [0, 114, 178]), (2, "NG", [213, 94, 0])]


def test_a_whole_frame_run_has_no_tiles_and_takes_the_tabs_confidence_beside_its_threshold(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id, patch_size=None, span=None)
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract), threshold=0.6)
    assert (recipe["tiling"]["patch_size"], recipe["tiling"]["stride"], recipe["tiling"]["object_span_px"]) == (0, 0, None)
    assert (recipe["decision"]["threshold"], recipe["decision"]["min_confidence"]) == (0.35, 0.6), \
        "detected at the run's own threshold, the tab's confidence applied to the objects"


def test_a_new_checkpoint_drops_the_networks_built_from_the_old_one(project_id, monkeypatch):
    import os

    from app.core import instance_runtime_export as ire
    from app.core.instance_predict import instance_contract

    run = _counting_run(project_id)
    stale = run / "instance_runtime" / "coreml" / "fp32" / "model.mlmodel"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    ckpt = run / "rfdetr" / "checkpoint_best_total.pth"
    ckpt.write_bytes(b"retrained")
    os.utime(ckpt, ns=(ckpt.stat().st_atime_ns, ckpt.stat().st_mtime_ns + 10_000_000))

    # Reading the new checkpoint would load rfdetr; what matters is that the old networks went first.
    def stop(run_path, contract):
        raise RuntimeError("stop here")
    monkeypatch.setattr(ire, "_cpu_model", stop)
    with pytest.raises(RuntimeError, match="stop here"):
        ire.network_info(run, instance_contract(run))
    assert not stale.exists()


def _export(client, project_id, **params):
    return client.post(f"/api/v1/projects/{project_id}/train/runs/ct1/export/runtime", params=params)


@pytest.mark.parametrize("fmt,precision,files", [
    ("onnx", "fp32", {"model.onnx"}),
    ("openvino", "fp16", {"model.xml", "model.bin"}),
    ("coreml", "fp32", {"model.mlmodel"}),
])
def test_the_endpoint_sends_the_network_and_an_instance_recipe(client, project_id, monkeypatch, tmp_path, fmt, precision, files):
    _counting_run(project_id)
    built = []

    def fake_files(run_path, contract, model_format, prec):
        built.append((model_format, prec))
        out = []
        for name in sorted(files):
            p = tmp_path / name
            p.write_bytes(b"network")
            out.append((p, name))
        return out
    monkeypatch.setattr("app.core.instance_runtime_export.instance_network_files", fake_files)
    resp = _export(client, project_id, format=fmt, precision=precision, threshold=0.5, min_area=99)
    assert resp.status_code == 200, resp.text
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        folder = zf.namelist()[0].split("/", 1)[0]
        names = {n.split("/", 1)[1] for n in zf.namelist()}
        recipe = json.loads(zf.read(f"{folder}/inference_recipe.json"))
        readme = zf.read(f"{folder}/README.txt").decode("utf-8")
    assert names == files | {"inference_recipe.json", "README.txt"}
    assert built == [(fmt, precision)]
    assert recipe["task"] == "instance_segmentation" and recipe["model"]["format"] == fmt
    assert (recipe["decision"]["threshold"], recipe["decision"]["min_confidence"]) == (0.35, 0.5)
    assert "postprocess" not in recipe, "the size filter is a segmentation step"
    assert "InstanceSegmenter" in readme


def test_a_counting_model_has_no_int8_package(client, project_id):
    _counting_run(project_id)
    resp = _export(client, project_id, format="openvino", precision="int8")
    assert resp.status_code == 400
    assert "fp32, fp16" in resp.json()["detail"]
