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


def _counting_run(project_id: str, *, patch_size=768, span=766, seam_test=None, records: dict | None = None,
                  image_size=None) -> Path:
    """A counting run as training leaves it, with the network already read (network.json),
    so nothing here loads rfdetr. *records* is its metrics.json, when it has one."""
    run = run_dir(project_id, "ct1")
    (run / "rfdetr").mkdir(parents=True, exist_ok=True)
    ckpt = run / "rfdetr" / "checkpoint_best_total.pth"
    ckpt.write_bytes(b"not a real checkpoint")
    (run / "instance_inference.json").write_text(json.dumps({
        "checkpoint": "checkpoint_best_total.pth", "threshold": 0.35, "threshold_calibrated": True,
        "dedup_iou": 0.7, "model_size": "small", "patch_size": patch_size, "object_span_px": span,
        "class_ids": [1, 2], "class_names": {"1": "OK", "2": "NG"}, "coco_category_of": {"1": 1, "2": 2},
        **({"seam_test": seam_test} if seam_test else {}),
    }), encoding="utf-8")
    (run / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "OK", "color": [0, 114, 178]},
        {"id": 2, "name": "NG", "color": [213, 94, 0]},
    ]}), encoding="utf-8")
    (run / "train_config.json").write_text(json.dumps({"image_size": image_size} if image_size else {}),
                                           encoding="utf-8")
    if records is not None:
        (run / "metrics.json").write_text(json.dumps(records), encoding="utf-8")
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


@pytest.mark.parametrize("patch_size,seam_test,version,says", [
    (768, None, 3, "box"),          # a run made before the key: calibrated with the box
    (768, "box", 3, "box"),
    (768, "mask", 4, "mask"),       # a runtime that would ask the box refuses this one
    (None, "mask", 3, "mask"),      # no tiles, no seam: nothing an older runtime gets wrong
])
def test_a_tiled_recipe_that_asks_the_mask_is_one_an_older_runtime_refuses(project_id, patch_size, seam_test,
                                                                             version, says):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id, patch_size=patch_size, span=766 if patch_size else None, seam_test=seam_test)
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract))
    assert (recipe["version"], recipe["tiling"]["seam_test"]) == (version, says)
    assert recipe["tiling"]["seam_margin"] == 1.0


def test_a_seam_test_the_exporter_does_not_know_is_not_exported(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id, seam_test="centre")
    contract = instance_contract(run)
    with pytest.raises(ValueError, match="seam test"):
        build_instance_recipe(project_id, run, contract, network_info(run, contract))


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


def _coreml_model(folder: Path, kind: str) -> Path:
    """A Core ML model as coremltools saves one, with nothing in it: the file of a neural network
    (specification version 5), or the folder of an ML program (version 9)."""
    from coremltools.proto import Model_pb2

    spec = Model_pb2.Model()
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "mlprogram":
        spec.specificationVersion = 9
        spec.mlProgram.SetInParent()
        data = folder / "model.mlpackage" / "Data" / "com.apple.CoreML"
        (data / "weights").mkdir(parents=True)
        (data / "model.mlmodel").write_bytes(spec.SerializeToString())
        (data / "weights" / "weight.bin").write_bytes(b"weights")
        (folder / "model.mlpackage" / "Manifest.json").write_text("{}", encoding="utf-8")
        return folder / "model.mlpackage"
    spec.specificationVersion = 5
    spec.neuralNetwork.SetInParent()
    (folder / "model.mlmodel").write_bytes(spec.SerializeToString())
    return folder / "model.mlmodel"


def _fake_networks(monkeypatch, tmp_path) -> list:
    """Every engine's network built as a stand-in file; returns the list each build is noted in."""
    from app.core import instance_runtime_export as ire

    built: list = []

    def onnx(run_path, contract):
        built.append(("onnx", "fp32"))
        (tmp_path / "model.onnx").write_bytes(b"network")
        return tmp_path / "model.onnx"

    def openvino(run_path, contract, precision):
        built.append(("openvino", precision))
        (tmp_path / "model.xml").write_bytes(b"network")
        (tmp_path / "model.bin").write_bytes(b"weights")
        return tmp_path / "model.xml", tmp_path / "model.bin"

    def coreml(run_path, contract, precision, kind="neuralnetwork"):
        built.append(("coreml", precision, kind))
        return _coreml_model(tmp_path / f"{kind}-{precision}", kind)
    monkeypatch.setattr(ire, "_onnx", onnx)
    monkeypatch.setattr(ire, "_openvino", openvino)
    monkeypatch.setattr(ire, "_coreml", coreml)
    return built


def _unzip(resp) -> tuple[set, dict, str, zipfile.ZipFile]:
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    folder = zf.namelist()[0].split("/", 1)[0]
    assert {n.split("/", 1)[0] for n in zf.namelist()} == {folder}, "the zip holds one folder"
    names = {n.split("/", 1)[1] for n in zf.namelist()}
    recipe = json.loads(zf.read(f"{folder}/inference_recipe.json"))
    readme = zf.read(f"{folder}/README.txt").decode("utf-8")
    return names, recipe, readme, zf


@pytest.mark.parametrize("fmt,precision,files", [
    ("onnx", "fp32", {"model.onnx"}),
    ("openvino", "fp16", {"model.xml", "model.bin"}),
    ("coreml", "fp32", {"model.mlmodel"}),
])
def test_the_endpoint_sends_the_network_and_an_instance_recipe(client, project_id, monkeypatch, tmp_path, fmt, precision, files):
    if fmt == "coreml":
        pytest.importorskip("coremltools")
    _counting_run(project_id)
    built = _fake_networks(monkeypatch, tmp_path)
    resp = _export(client, project_id, format=fmt, precision=precision, threshold=0.5, min_area=99)
    assert resp.status_code == 200, resp.text
    names, recipe, readme, _zf = _unzip(resp)
    assert names == files | {"inference_recipe.json", "README.txt"}
    assert [b[:2] for b in built] == [(fmt, precision)]
    assert recipe["task"] == "instance_segmentation" and recipe["model"]["format"] == fmt
    assert recipe["model"]["file"] in files
    assert (recipe["decision"]["threshold"], recipe["decision"]["min_confidence"]) == (0.35, 0.5)
    assert "postprocess" not in recipe, "the size filter is a segmentation step"
    assert "InstanceSegmenter" in readme and "{" not in readme
    assert "selfcheck" not in recipe and not any(n.startswith("selfcheck") for n in names), \
        "the project's pictures leave with a package only when asked for"


@pytest.mark.parametrize("kind,precision,file,units,ios", [
    ("neuralnetwork", "fp32", "model.mlmodel", "cpu_only", "14.0"),
    ("neuralnetwork", "fp16", "model.mlmodel", "cpu_only", "14.0"),     # half precision off the CPU all the same
    ("mlprogram", "fp32", "model.mlpackage", "cpu_and_gpu", "18.0"),
    ("mlprogram", "fp16", "model.mlpackage", "all", "18.0"),
])
def test_a_core_ml_recipe_says_what_its_model_is_and_where_it_computes(project_id, tmp_path, kind, precision,
                                                                       file, units, ios):
    pytest.importorskip("coremltools")
    import hashlib

    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id)
    contract = instance_contract(run)
    model = _coreml_model(tmp_path, kind)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract), model_format="coreml",
                                   precision=precision, coreml_model=model)
    weights = model / "Data" / "com.apple.CoreML" / "weights" / "weight.bin" if kind == "mlprogram" else model
    assert {k: recipe["model"][k] for k in ("file", "format", "precision", "kind", "minimum_os", "weights_sha256")} == {
        "file": file, "format": "coreml", "precision": precision, "kind": kind,
        "minimum_os": {"ios": ios, "macos": {"14.0": "11.0", "18.0": "15.0"}[ios]},
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    assert recipe["compute"] == {"units": units}
    assert recipe["version"] == 3, "nothing a runtime follows changed"


def test_another_engines_recipe_says_nothing_of_core_ml(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id)
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract), model_format="onnx")
    assert "compute" not in recipe and not {"kind", "minimum_os", "weights_sha256"} & set(recipe["model"])


_RECORDS = {
    "count_exact_val": 6, "count_exact_val_n": 7,
    "dataset_stats": {
        "area_bands_by_resolution": {"class1@1280x960": [1, 2], "class2@1280x960": [1, 2]},
        "auto_plan": {"canvas_hw": [960, 1280], "median_object_area_px": 244776},
        "val_source_ids": ["ng_001", "ng_002", "ng_015", "ng_026", "ok_020", "ok_021", "ok_025"],
    },
}


def test_the_recipe_says_what_pictures_the_run_was_trained_on_and_how_it_counted(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info

    run = _counting_run(project_id, patch_size=None, records=_RECORDS, image_size=[1280, 960])
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract))
    assert recipe["capture"] == {"width": 1280, "height": 960, "object_span_px": 766, "object_area_px": 244776}
    assert recipe["quality"] == {"threshold_calibrated": True, "count_exact": 6, "count_photos": 7}


def test_what_a_run_did_not_record_is_left_out(project_id):
    from app.core.instance_predict import instance_contract
    from app.core.instance_runtime_export import build_instance_recipe, network_info, run_capture, run_quality

    run = _counting_run(project_id, span=None)
    contract = instance_contract(run)
    recipe = build_instance_recipe(project_id, run, contract, network_info(run, contract))
    assert "capture" not in recipe, "no picture size, no span, no area"
    assert recipe["quality"] == {"threshold_calibrated": True}, "no validation count was kept"
    assert run_capture(run, {}) is None and run_quality(run, {}) is None
    (run / "metrics.json").write_text("not json", encoding="utf-8")
    assert run_quality(run, {"threshold_calibrated": False}) == {"threshold_calibrated": False}


def test_pictures_of_several_sizes_name_no_frame_to_match(project_id):
    from app.core.instance_runtime_export import run_capture

    records = {"dataset_stats": {"area_bands_by_resolution": {"class1@1280x960": [1, 2], "class1@4608x3456": [1, 2]}}}
    run = _counting_run(project_id, records=records, image_size=[1280, 960])
    assert run_capture(run, {"object_span_px": 300}) == {"object_span_px": 300}, \
        "the first picture's size is not every picture's"


def test_an_ml_program_package_carries_the_models_folder(client, project_id, monkeypatch, tmp_path):
    pytest.importorskip("coremltools")
    _counting_run(project_id)
    built = _fake_networks(monkeypatch, tmp_path)
    resp = _export(client, project_id, format="coreml", precision="fp32", coreml_kind="mlprogram")
    assert resp.status_code == 200, resp.text
    names, recipe, readme, _zf = _unzip(resp)
    assert names == {"model.mlpackage/Manifest.json", "model.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                     "model.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "inference_recipe.json", "README.txt"}
    assert built == [("coreml", "fp32", "mlprogram")]
    assert (recipe["model"]["file"], recipe["model"]["kind"]) == ("model.mlpackage", "mlprogram")
    assert recipe["compute"] == {"units": "cpu_and_gpu"}
    assert "coreml_mlprogram_fp32.zip" in resp.headers["content-disposition"]
    assert "model.mlpackage" in readme and "model.mlmodel" not in readme and "{" not in readme


@pytest.mark.parametrize("read_before", [True, False])
def test_an_ml_program_is_refused_where_it_cannot_be_written(client, project_id, monkeypatch, read_before):
    pytest.importorskip("coremltools")
    from app.core import instance_runtime_export as ire

    run = _counting_run(project_id)
    if not read_before:
        # The run's first export: nothing has read the network yet.
        (run / "instance_runtime" / "network.json").unlink()
    monkeypatch.setattr("segcore.instseg.coreml_export.mlprogram_available", lambda: False)

    def not_read(run_path, contract):
        raise AssertionError("the checkpoint is not read for a model that cannot be saved")
    monkeypatch.setattr(ire, "_cpu_model", not_read)
    resp = _export(client, project_id, format="coreml", coreml_kind="mlprogram")
    assert resp.status_code == 501
    assert "scripts/counting_mlprogram.py" in resp.json()["detail"]


def test_the_ml_program_format_is_core_mls(client, project_id, monkeypatch, tmp_path):
    _counting_run(project_id)
    _fake_networks(monkeypatch, tmp_path)
    assert _export(client, project_id, format="openvino", coreml_kind="mlprogram").status_code == 400
    assert _export(client, project_id, format="coreml", coreml_kind="flatbuffer").status_code == 422


def _selfcheck_project(monkeypatch, tmp_path, missing=()) -> None:
    """Each validation picture a small JPEG, and the results tab's answer for each: three objects,
    scored 0.9 (class 1), 0.45 (class 2) and 0.31 (class 1)."""
    import numpy as np
    from PIL import Image

    from app.core import annotate_index, instance_predict

    pictures = tmp_path / "pictures"
    pictures.mkdir()

    def find(project_id, item_id):
        if item_id in missing:
            return None
        path = pictures / f"{item_id}.jpg"
        if not path.exists():
            rng = np.random.default_rng(len(item_id) + sum(map(ord, item_id)))
            Image.fromarray(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)).save(path, quality=80)
        return path

    def artifacts(project_id, run_path, item_id, **_kw):
        out = tmp_path / f"{item_id}.json"
        out.write_text(json.dumps({"count": 3, "instances": [
            {"id": 1, "class_id": 1, "class_name": "OK", "conf": 0.9, "bbox": [1, 2, 3, 4], "centroid": [2.0, 3.0],
             "area": 12, "rle": {"size": [24, 32], "counts": [0]}},
            {"id": 2, "class_id": 2, "class_name": "NG", "conf": 0.45, "bbox": [5, 6, 7, 8], "centroid": [8.0, 9.0],
             "area": 56, "rle": {"size": [24, 32], "counts": [0]}},
            {"id": 3, "class_id": 1, "class_name": "OK", "conf": 0.31, "bbox": [9, 9, 2, 2], "centroid": [9.5, 9.5],
             "area": 4, "rle": {"size": [24, 32], "counts": [0]}},
        ]}), encoding="utf-8")
        return out, None, None, None, {}
    monkeypatch.setattr(annotate_index, "find_annotate_image", find)
    monkeypatch.setattr(instance_predict, "ensure_instance_artifacts", artifacts)


def test_the_selfcheck_is_the_results_tabs_answer_at_the_recipes_confidence(client, project_id, monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image

    _counting_run(project_id, records=_RECORDS)
    _fake_networks(monkeypatch, tmp_path)
    _selfcheck_project(monkeypatch, tmp_path)
    resp = _export(client, project_id, format="onnx", threshold=0.4, selfcheck=3)
    assert resp.status_code == 200, resp.text
    names, recipe, readme, zf = _unzip(resp)
    folder = zf.namelist()[0].split("/", 1)[0]
    # Spread over the seven the run recorded, first and last included -- and
    # numbered, so the project's own file names do not leave with the model.
    files = ["selfcheck/01.png", "selfcheck/02.png", "selfcheck/03.png"]
    sources = ["ng_001", "ng_026", "ok_025"]
    assert names == {"model.onnx", "inference_recipe.json", "README.txt", "selfcheck.json", *files}
    assert recipe["selfcheck"] == {"file": "selfcheck.json"} and recipe["decision"]["min_confidence"] == 0.4
    check = json.loads(zf.read(f"{folder}/selfcheck.json"))
    assert [p["file"] for p in check["images"]] == files
    for picture, stem in zip(check["images"], sources):
        assert (picture["count"], picture["counts_by_class"]) == (2, {"1": 1, "2": 1}), "what reaches 0.4"
        assert (picture["width"], picture["height"]) == (32, 24)
        assert [sorted(inst) for inst in picture["instances"]] == [["area", "bbox", "class_id", "class_name", "conf"]] * 2
        # The pixels the detector read, which a JPEG decoder on a device need not give.
        sent = np.asarray(Image.open(io.BytesIO(zf.read(f"{folder}/{picture['file']}"))).convert("RGB"))
        source = tmp_path / "pictures" / (stem + ".jpg")
        assert np.array_equal(sent, np.asarray(Image.open(source).convert("RGB")))
    assert "3 of the run's validation pictures" in readme and "{" not in readme


def test_the_selfcheck_without_a_confidence_is_every_object_the_tab_found(client, project_id, monkeypatch, tmp_path):
    _counting_run(project_id, records=_RECORDS)
    _fake_networks(monkeypatch, tmp_path)
    _selfcheck_project(monkeypatch, tmp_path, missing={"ng_001"})
    resp = _export(client, project_id, format="onnx", selfcheck=8)
    assert resp.status_code == 200, resp.text
    names, _recipe, readme, zf = _unzip(resp)
    check = json.loads(zf.read(zf.namelist()[0].split("/", 1)[0] + "/selfcheck.json"))
    assert len(check["images"]) == 6, "seven recorded, one no longer in the project"
    assert {p["count"] for p in check["images"]} == {3}
    assert check["images"][0]["counts_by_class"] == {"1": 2, "2": 1}
    assert "6 of the run's validation pictures" in readme


@pytest.mark.parametrize("records,missing,says", [
    (None, (), "recorded no validation pictures"),
    ({"dataset_stats": {"val_source_ids": ["a", "b"]}}, ("a", "b"), "in the project any more"),
])
def test_a_selfcheck_with_no_picture_to_carry_is_refused(client, project_id, monkeypatch, tmp_path, records, missing, says):
    _counting_run(project_id, records=records)
    _fake_networks(monkeypatch, tmp_path)
    _selfcheck_project(monkeypatch, tmp_path, missing=missing)
    resp = _export(client, project_id, format="onnx", selfcheck=2)
    assert resp.status_code == 400 and says in resp.json()["detail"]
    assert _export(client, project_id, format="onnx", selfcheck=9).status_code == 422, "eight at most"


def test_a_counting_model_has_no_int8_package(client, project_id):
    _counting_run(project_id)
    resp = _export(client, project_id, format="openvino", precision="int8")
    assert resp.status_code == 400
    assert "fp32, fp16" in resp.json()["detail"]
