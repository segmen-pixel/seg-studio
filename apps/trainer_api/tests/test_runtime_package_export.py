# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The runtime package export: the network in the format asked for, and a recipe that names it."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from app.core.paths import run_dir  # noqa: E402
from segcore.training.model import build_model  # noqa: E402


def _run(project_id: str) -> Path:
    run = run_dir(project_id, "rt1")
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = build_model("simpleunet", num_classes=2, output_stride=2, base_channels=8)
    torch.save(model.state_dict(), run / "model.pt")
    (run / "train_config.json").write_text(json.dumps({
        "patch_size": 32, "sw_stride": 16, "output_stride": 2, "num_classes": 2, "arch": "simpleunet",
        "base_channels": 8, "input_size": [64, 64], "inference_threshold": 0.5,
    }), encoding="utf-8")
    (run / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "scratch", "color": [213, 94, 0]},
    ]}), encoding="utf-8")
    return run


def _export(client, project_id, **params):
    return client.post(f"/api/v1/projects/{project_id}/train/runs/rt1/export/runtime", params=params)


@pytest.mark.parametrize("fmt,precision,files,engine", [
    ("onnx", "fp32", {"model.onnx"}, None),
    ("openvino", "fp32", {"model.xml", "model.bin"}, "openvino"),
    ("openvino", "fp16", {"model.xml", "model.bin"}, "openvino"),
    ("coreml", "fp32", {"model.mlmodel"}, "coremltools"),
    ("coreml", "fp16", {"model.mlmodel"}, "coremltools"),
])
def test_the_zip_holds_the_network_and_a_recipe_naming_it(client, project_id, fmt, precision, files, engine):
    if engine:
        pytest.importorskip(engine)
    _run(project_id)
    resp = _export(client, project_id, format=fmt, precision=precision, min_area=12)
    assert resp.status_code == 200, resp.text
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        folders = {n.split("/", 1)[0] for n in zf.namelist()}
        names = {n.split("/", 1)[1] for n in zf.namelist()}
        folder = folders.pop()
        recipe = json.loads(zf.read(f"{folder}/inference_recipe.json"))
        readme = zf.read(f"{folder}/README.txt").decode("utf-8")
    assert not folders, "the zip holds one folder"
    assert names == files | {"inference_recipe.json", "README.txt"}
    assert (recipe["model"]["format"], recipe["model"]["precision"]) == (fmt, precision)
    assert recipe["model"]["file"] in files
    assert recipe["postprocess"]["min_area"] == 12
    assert "{" not in readme
    if fmt != "onnx":
        assert precision.upper() in readme


@pytest.mark.parametrize("fmt,precision", [("onnx", "fp16"), ("coreml", "int8")])
def test_a_precision_the_format_is_not_exported_at_is_refused(client, project_id, fmt, precision):
    _run(project_id)
    assert _export(client, project_id, format=fmt, precision=precision).status_code == 400


@pytest.mark.parametrize("params", [{"selfcheck": 2}, {"format": "coreml", "coreml_kind": "mlprogram"}])
def test_what_is_a_counting_packages_alone_is_refused_for_a_segmentation_run(client, project_id, params):
    _run(project_id)
    resp = _export(client, project_id, **params)
    assert resp.status_code == 400 and "counting models" in resp.json()["detail"]
