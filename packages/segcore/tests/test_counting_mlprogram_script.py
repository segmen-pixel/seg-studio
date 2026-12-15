# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""scripts/counting_mlprogram.py: a Core ML package rewritten around an ML program.

The conversion itself runs where coremltools writes an ML program (macOS, Linux); a stand-in takes
its place here, and what is under test is the package the script leaves around it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("coremltools")

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "counting_mlprogram.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("counting_mlprogram", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _package(tmp_path: Path, *, selfcheck: bool = True, **model) -> Path:
    package = tmp_path / "beer_ct1"
    package.mkdir()
    recipe = {
        "schema": "seg-studio/inference-recipe", "version": 3, "task": "instance_segmentation",
        "model": {"file": "model.mlmodel", "format": "coreml", "precision": "fp32", "kind": "neuralnetwork",
                  "minimum_os": {"ios": "14.0", "macos": "11.0"}, "weights_sha256": "0" * 64,
                  "input_size": 384, "num_queries": 100, "num_label_columns": 3, "mask_size": 96,
                  "architecture": "rf-detr-seg-small", **model},
        "tiling": {"patch_size": 0, "stride": 0, "seam_test": "mask"},
        "decision": {"threshold": 0.3, "min_confidence": 0.5},
        "compute": {"units": "cpu_only"},
        "capture": {"width": 1280, "height": 960},
    }
    (package / "model.mlmodel").write_bytes(b"the neural network")
    (package / "README.txt").write_text("the neural network's README", encoding="utf-8")
    if selfcheck:
        recipe["selfcheck"] = {"file": "selfcheck.json"}
        (package / "selfcheck").mkdir()
        (package / "selfcheck" / "ok_001.png").write_bytes(b"a picture")
        (package / "selfcheck.json").write_text(json.dumps({"images": [
            {"file": "selfcheck/ok_001.png", "count": 1, "counts_by_class": {"1": 1}}]}), encoding="utf-8")
    (package / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return package


def _stand_ins(calls: list, **network):
    """build and convert as the script calls them, writing an ML program's folder with nothing in it."""
    from coremltools.proto import Model_pb2

    def build(model_size, checkpoint):
        calls.append(("build", model_size, checkpoint.name))
        return "the model"

    def convert(rf, path, *, precision, kind, metadata):
        calls.append(("convert", rf, path.name, precision, kind))
        spec = Model_pb2.Model()
        spec.specificationVersion = 9
        spec.mlProgram.SetInParent()
        data = path / "Data" / "com.apple.CoreML"
        (data / "weights").mkdir(parents=True)
        (data / "model.mlmodel").write_bytes(spec.SerializeToString())
        (data / "weights" / "weight.bin").write_bytes(b"weights at " + precision.encode())
        return {"input_size": 384, "num_queries": 100, "num_label_columns": 3, "mask_size": 96,
                "check_max_diff": [0.0, 0.0, 0.0], "kind": kind, **network}
    return build, convert


@pytest.mark.parametrize("precision,units", [("fp32", "cpu_and_gpu"), ("fp16", "all")])
def test_the_package_is_the_same_package_around_an_ml_program(script, tmp_path, precision, units):
    package = _package(tmp_path)
    checkpoint = tmp_path / "checkpoint_best_total.pth"
    checkpoint.write_bytes(b"weights")
    before = json.loads((package / "inference_recipe.json").read_text(encoding="utf-8"))
    calls: list = []
    build, convert = _stand_ins(calls)
    out = tmp_path / "out"
    recipe = script.convert_package(package, checkpoint, out, precision, build=build, convert=convert)
    assert calls == [("build", "small", "checkpoint_best_total.pth"),
                     ("convert", "the model", "model.mlpackage", precision, "mlprogram")]
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "README.txt", "inference_recipe.json", "model.mlpackage/Data/com.apple.CoreML/model.mlmodel",
        "model.mlpackage/Data/com.apple.CoreML/weights/weight.bin", "selfcheck.json", "selfcheck/ok_001.png"]
    assert recipe == json.loads((out / "inference_recipe.json").read_text(encoding="utf-8"))
    assert {k: recipe["model"][k] for k in ("file", "precision", "kind", "minimum_os", "weights_sha256")} == {
        "file": "model.mlpackage", "precision": precision, "kind": "mlprogram",
        "minimum_os": {"ios": "18.0", "macos": "15.0"},
        "weights_sha256": hashlib.sha256(b"weights at " + precision.encode()).hexdigest()}
    assert recipe["compute"] == {"units": units}
    # Nothing a runtime follows moved.
    for section in ("schema", "version", "task", "tiling", "decision", "capture", "selfcheck"):
        assert recipe[section] == before[section]
    assert {k: v for k, v in recipe["model"].items() if k not in ("file", "precision", "kind", "minimum_os",
                                                                    "weights_sha256")} == {
        k: v for k, v in before["model"].items() if k not in ("file", "precision", "kind", "minimum_os",
                                                              "weights_sha256")}
    readme = (out / "README.txt").read_text(encoding="utf-8")
    assert "model.mlpackage" in readme and "selfcheck.json" in readme and precision.upper() in readme
    assert "{" not in readme
    assert (package / "model.mlmodel").exists(), "the package it was made from is left as it was"


def test_the_precision_is_the_packages_own_unless_another_is_named(script, tmp_path):
    package = _package(tmp_path, selfcheck=False, precision="fp16")
    checkpoint = tmp_path / "c.pth"
    checkpoint.write_bytes(b"w")
    calls: list = []
    build, convert = _stand_ins(calls)
    recipe = script.convert_package(package, checkpoint, tmp_path / "out", build=build, convert=convert)
    assert calls[1][3] == "fp16" and recipe["model"]["precision"] == "fp16"
    assert "selfcheck.json" not in (tmp_path / "out" / "README.txt").read_text(encoding="utf-8")


def test_another_models_checkpoint_leaves_nothing_behind(script, tmp_path):
    package = _package(tmp_path)
    checkpoint = tmp_path / "c.pth"
    checkpoint.write_bytes(b"w")
    build, convert = _stand_ins([], num_label_columns=2, input_size=432)
    with pytest.raises(script.PackageError, match="not this package's model.*input_size.*num_label_columns"):
        script.convert_package(package, checkpoint, tmp_path / "out", build=build, convert=convert)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change,says", [
    ({"task": "segmentation"}, "not a counting model's package"),
    ({"format": "onnx"}, "CoreML \\(Runtime\\) package"),
    ({"architecture": "simpleunet"}, "not an RF-DETR-Seg size"),
])
def test_a_package_it_does_not_convert_is_refused_before_anything_is_built(script, tmp_path, change, says):
    package = _package(tmp_path)
    recipe = json.loads((package / "inference_recipe.json").read_text(encoding="utf-8"))
    recipe.update({k: v for k, v in change.items() if k == "task"})
    recipe["model"].update({k: v for k, v in change.items() if k != "task"})
    (package / "inference_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    checkpoint = tmp_path / "c.pth"
    checkpoint.write_bytes(b"w")

    def not_built(*_a, **_kw):
        raise AssertionError("nothing is built for a package that is refused")
    with pytest.raises(script.PackageError, match=says):
        script.convert_package(package, checkpoint, tmp_path / "out", build=not_built, convert=not_built)


def test_a_folder_already_there_and_a_missing_checkpoint_are_refused(script, tmp_path, capsys):
    package = _package(tmp_path)
    checkpoint = tmp_path / "c.pth"
    assert script.main([str(package), "--checkpoint", str(checkpoint)]) == 2
    assert "no checkpoint" in capsys.readouterr().err
    checkpoint.write_bytes(b"w")
    (tmp_path / "beer_ct1_mlprogram_fp32").mkdir()
    assert script.main([str(package), "--checkpoint", str(checkpoint)]) == 2
    assert "already there" in capsys.readouterr().err
    assert script.main([str(tmp_path / "nowhere"), "--checkpoint", str(checkpoint)]) == 2


@pytest.mark.parametrize("where", ["top", "inside"])
def test_a_package_holding_a_link_is_refused_before_anything_is_copied(script, tmp_path, where):
    """A copy follows a link: whatever it points at would leave in the new package."""
    package = _package(tmp_path)
    secret = tmp_path / "outside.txt"
    secret.write_text("not part of the package", encoding="utf-8")
    folder = package if where == "top" else package / "selfcheck"
    folder.mkdir(exist_ok=True)
    try:
        (folder / "notes.txt").symlink_to(secret)
    except OSError:
        pytest.skip("this account cannot make symbolic links")
    checkpoint = tmp_path / "c.pth"
    checkpoint.write_bytes(b"w")

    def not_built(*_a, **_kw):
        raise AssertionError("nothing is built for a package that is refused")
    with pytest.raises(script.PackageError, match="is a link"):
        script.convert_package(package, checkpoint, tmp_path / "out", build=not_built, convert=not_built)
    assert not (tmp_path / "out").exists()
