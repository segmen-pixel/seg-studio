# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Runtime packages for counting runs (instance segmentation, RF-DETR-Seg).

A counting run's package is the network for one engine and an inference
recipe, as a segmentation run's is (inference_recipe.py). The network is the
ONNX graph rfdetr exports, OpenVINO IR converted from it, or a Core ML model
converted from the checkpoint (segcore.instseg.coreml_export). The recipe
says ``"task": "instance_segmentation"`` and holds what the results tab does
around the network (instance_predict.ensure_instance_artifacts with rfdetr's
predict and segcore.instseg.tiled): the tiles, the resize, the threshold,
how masks are cut, how views of one object are merged and how duplicates are
removed. seg_sdk.runtime.InstanceSegmenter and the C# and Swift runtimes
follow it; docs/onnx_runtime.md describes each step.

Beside what a runtime follows, the recipe says what an app on a device asks
before it runs the model (docs/onnx_runtime.md lists the keys): of a Core ML
model its kind, the oldest systems that load it, a hash of its weights and
where it computes at its own precision (``model``, ``compute``); the pictures
the run was trained on (``capture``); and how it counted its validation
pictures (``quality``). On request the package also carries some of those
pictures with the results tab's answers for them (``selfcheck``), for a device
to run once and see that it counts what the tab counted.

Everything a run's packages need is built once and kept under
``<run>/instance_runtime/``, and rebuilt when the checkpoint changes.
"""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import instance_predict
from .config import TRAINER_BUILD_ID
from .inference_recipe import RECIPE_SCHEMA, _classes

logger = logging.getLogger(__name__)
#: One OpenVINO conversion at a time: two first exports of a format and
#: precision would write the same files.
_build_lock = threading.Lock()

#: The recipe version that introduced counting models. A runtime written for
#: segmentation recipes (versions 1 and 2) refuses it as too new.
INSTANCE_RECIPE_VERSION = 3
#: The version of a tiled recipe whose views are asked whether a seam cut them
#: with their own mask (tiling.seam_test "mask"). A runtime written before the
#: key reads past it, asks the detector's box instead and counts another
#: number without a word, so such a recipe carries a version that runtime
#: refuses. Every other recipe stays at 3 and runs wherever it ran.
INSTANCE_RECIPE_VERSION_MASK_SEAM = 4
INSTANCE_TASK = "instance_segmentation"
#: The network's file in a counting package, by format.
INSTANCE_MODEL_FILES = {"onnx": "model.onnx", "openvino": "model.xml", "coreml": "model.mlmodel"}
#: The weight precisions each format is exported at. No INT8: RF-DETR's
#: transformer does not survive 8-bit post-training quantization (rfdetr's own
#: TFLite converter refuses static INT8 for the same reason).
INSTANCE_PRECISIONS = {"onnx": ("fp32",), "openvino": ("fp32", "fp16"), "coreml": ("fp32", "fp16")}
#: The names of the network's outputs, which rfdetr's ONNX exporter gives them.
OUTPUTS = {"boxes": "dets", "logits": "labels", "masks": "masks"}
#: The seam margin of segcore.instseg.tiled.touches_tile_edge, in pixels.
SEAM_MARGIN = 1.0
#: The Core ML formats (segcore.instseg.coreml_export.MODEL_FILES). The neural
#: network is the one every system writes.
COREML_KINDS = ("neuralnetwork", "mlprogram")
#: The most validation pictures a package carries for its self-check, and the
#: name of the file that lists them.
SELFCHECK_MAX = 8
SELFCHECK_FILE = "selfcheck.json"
SELFCHECK_WHAT = ("The results tab's answer for these pictures (PyTorch, float32 weights; on an NVIDIA card "
                  "since Ampere its convolutions may compute in TF32), at the recipe's confidence. On a device "
                  "the count and the classes are to come out the same; confidences and boxes move a little "
                  "with the arithmetic, and a picture with an object scored right at the threshold can differ.")


def _cache_dir(run_path: Path) -> Path:
    return run_path / "instance_runtime"


def _cpu_model(run_path: Path, contract: dict):
    """The run's rfdetr model, for reading it and converting it (the callers take it to the CPU)."""
    from segcore.instseg.train_rfdetr import build_model

    checkpoint = instance_predict._resolve_checkpoint(run_path, contract)
    return build_model(str(contract.get("model_size", "nano")), pretrain_weights=str(checkpoint))


def network_info(run_path: Path, contract: dict) -> dict[str, Any]:
    """Input size, query count, label columns, mask size, the number of pairs the
    postprocess ranks and the normalisation, read from the run's model once."""
    cache = _cache_dir(run_path)
    info_path = cache / "network.json"
    checkpoint = instance_predict._resolve_checkpoint(run_path, contract)
    stamp = f"{checkpoint.name}:{checkpoint.stat().st_mtime_ns}"
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("checkpoint") == stamp:
                return info
        except (OSError, json.JSONDecodeError):
            pass
        # Another checkpoint: every network built from the old one goes too.
        shutil.rmtree(cache, ignore_errors=True)
    import torch

    rf = _cpu_model(run_path, contract)
    resolution = int(rf.model.resolution)
    net = rf.model.model.cpu().eval()
    with instance_predict._trace_lock, torch.no_grad():
        out = net(torch.zeros(1, 3, resolution, resolution))
    if isinstance(out, dict):
        logits, masks = out["pred_logits"], out["pred_masks"]
    else:
        logits, masks = out[1], out[2]
    info = {
        "checkpoint": stamp,
        "input_size": resolution,
        "num_queries": int(logits.shape[1]),
        "num_label_columns": int(logits.shape[2]),
        "mask_size": int(masks.shape[-1]),
        "num_select": int(getattr(rf.model.postprocess, "num_select", 300)),
        "mean": [float(v) for v in rf.means],
        "std": [float(v) for v in rf.stds],
    }
    cache.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _json_object(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value > 0 else None


def run_capture(run_path: Path, contract: dict) -> dict[str, int] | None:
    """The pictures the run was trained on and its threshold was set on, for a
    camera to match: their size, the longest object and the median object's
    area, in their pixels. A run that sees the whole picture stretches it to
    the network's square, so a frame of another shape is stretched another
    way; a tiled run finds objects at the size they had in these pictures.
    What the run did not record is left out; None when it recorded none of it.
    """
    out: dict[str, int] = {}
    stats = _json_object(run_path / "metrics.json").get("dataset_stats")
    stats = stats if isinstance(stats, dict) else {}
    # "<class>@<width>x<height>" for each size the run's pictures came in.
    bands = stats.get("area_bands_by_resolution")
    sizes = {str(key).rsplit("@", 1)[-1] for key in bands} if isinstance(bands, dict) else set()
    size = _json_object(run_path / "train_config.json").get("image_size")
    if len(sizes) <= 1 and isinstance(size, (list, tuple)) and len(size) == 2:
        width, height = _positive_int(size[0]), _positive_int(size[1])
        # Pictures of several sizes have no one frame to match.
        if width and height and sizes <= {f"{width}x{height}"}:
            out["width"], out["height"] = width, height
    span = _positive_int(contract.get("object_span_px"))
    if span:
        out["object_span_px"] = span
    plan = stats.get("auto_plan")
    area = _positive_int(plan.get("median_object_area_px")) if isinstance(plan, dict) else None
    if area:
        out["object_area_px"] = area
    return out or None


def run_quality(run_path: Path, contract: dict) -> dict[str, Any] | None:
    """How the run counted its validation pictures, for a screen to show:
    whether its threshold was set on them, and on how many of them its count
    was the labelled one. None when the run recorded neither."""
    out: dict[str, Any] = {}
    if isinstance(contract.get("threshold_calibrated"), bool):
        out["threshold_calibrated"] = contract["threshold_calibrated"]
    metrics = _json_object(run_path / "metrics.json")
    exact, photos = metrics.get("count_exact_val"), metrics.get("count_exact_val_n")
    if (isinstance(exact, int) and isinstance(photos, int) and not isinstance(exact, bool)
            and not isinstance(photos, bool) and 0 <= exact <= photos and photos > 0):
        out["count_exact"], out["count_photos"] = exact, photos
    return out or None


def build_instance_recipe(
    project_id: str,
    run_path: Path,
    contract: dict,
    info: dict[str, Any],
    *,
    threshold: float | None = None,
    model_format: str = "onnx",
    precision: str = "fp32",
    coreml_model: Path | None = None,
    selfcheck: bool = False,
) -> dict[str, Any]:
    """The recipe for a counting run: detection at the run's own threshold, and the results tab's
    confidence (threshold; none when left out) applied to the objects at the end, as the tab applies it.

    *coreml_model* is a Core ML package's model as it was built: the recipe names its file and says
    what it is and where it computes. *selfcheck* says the package carries SELFCHECK_FILE."""
    if precision not in INSTANCE_PRECISIONS.get(model_format, ()):
        raise ValueError(f"no {precision} export of a counting model for format {model_format!r}")
    from segcore.instseg.tiled import FRAGMENT_SHARE, SEAM_TEST_BOX, SEAM_TEST_MASK, SEAM_TESTS
    from segcore.tiling_geometry import default_patch_stride

    try:
        patch = int(contract.get("patch_size") or 0)
    except (TypeError, ValueError):
        patch = 0
    # What the run's threshold was calibrated asking a view on a tile's edge
    # with; a run that names nothing, the detector's box.
    seam_test = str(contract.get("seam_test") or SEAM_TEST_BOX)
    if seam_test not in SEAM_TESTS:
        raise ValueError(f"the run's seam test {seam_test!r} is not one this exporter knows")
    by_mask = patch > 0 and seam_test == SEAM_TEST_MASK
    span = contract.get("object_span_px")
    dedup_iou = float(contract.get("dedup_iou", 0.7))
    names = instance_predict._class_names(contract, run_path)
    colors = {int(c.get("id", 0)): [int(v) for v in c.get("color", [0, 0, 0])]
              for c in _classes(project_id, run_path).get("classes", [])}
    classes = sorted(set(names) | set(instance_predict._semantic_class_of(contract, run_path).values()))
    recipe = {
        "schema": RECIPE_SCHEMA,
        "version": INSTANCE_RECIPE_VERSION_MASK_SEAM if by_mask else INSTANCE_RECIPE_VERSION,
        "task": INSTANCE_TASK,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": {"id": run_path.name, "project_id": project_id},
        "model": {
            "file": INSTANCE_MODEL_FILES[model_format],
            "format": model_format,
            "precision": precision,
            "input": "input",
            "outputs": dict(OUTPUTS),
            "layout": "NCHW",
            "channels": 3,
            "input_size": int(info["input_size"]),
            "num_queries": int(info["num_queries"]),
            "num_label_columns": int(info["num_label_columns"]),
            "mask_size": int(info["mask_size"]),
            "architecture": f"rf-detr-seg-{contract.get('model_size', 'nano')}",
        },
        "preprocess": {
            "color_order": "RGB",
            "divisor": 255.0,
            "resize": "bilinear_antialias",
            "mean": [float(v) for v in info["mean"]],
            "std": [float(v) for v in info["std"]],
        },
        "tiling": {
            "patch_size": patch,
            "stride": default_patch_stride(patch) if patch > 0 else 0,
            "pad": "mirror",
            "seam_margin": SEAM_MARGIN,
            "seam_test": seam_test,
            "object_span_px": int(span) if isinstance(span, (int, float)) and span > 0 else None,
            "fragment_share": float(FRAGMENT_SHARE),
            "merge_iou": dedup_iou,
        },
        "decision": {
            # Detection at the run's own threshold, as the results tab predicts; the tab's confidence
            # is applied to the objects it made (stitched, merged, without duplicates).
            "threshold": float(contract.get("threshold", 0.3)),
            "min_confidence": float(threshold) if threshold is not None else 0.0,
            "num_select": int(info["num_select"]),
            "mask_logit_threshold": 0.0,
        },
        "dedup": {"iou": dedup_iou},
        "category_to_class": {str(cat): int(cls) for cat, cls
                              in sorted(instance_predict._semantic_class_of(contract, run_path).items())},
        "default_class": int(instance_predict._resolve_class_id(run_path)),
        "classes": [{"id": cid, "name": names.get(cid, f"class{cid}"), "color": colors.get(cid, [0, 0, 0])}
                    for cid in classes],
    }
    # What an app asks before it runs the model. Nothing a runtime follows is
    # below, so a runtime written before these keys counts what it counted.
    if model_format == "coreml" and coreml_model is not None:
        from segcore.instseg.coreml_export import COMPUTE_UNITS, model_facts

        facts = model_facts(coreml_model)
        recipe["model"].update(file=coreml_model.name, **facts)
        recipe["compute"] = {"units": COMPUTE_UNITS[facts["kind"], precision]}
    capture = run_capture(run_path, contract)
    if capture:
        recipe["capture"] = capture
    quality = run_quality(run_path, contract)
    if quality:
        recipe["quality"] = quality
    if selfcheck:
        recipe["selfcheck"] = {"file": SELFCHECK_FILE}
    return recipe


def selfcheck_members(project_id: str, run_path: Path, contract: dict, count: int,
                      min_confidence: float | None) -> list[tuple[str, bytes]]:
    """Up to *count* of the run's validation pictures and the results tab's
    answers for them, as a package's members: SELFCHECK_FILE and the pictures.

    The pictures are spread over the run's validation set in the order it
    recorded them, written as PNG from the RGB the results tab's detector
    read, so a device decodes those very pixels. The answers are the tab's
    (instance_predict.ensure_instance_artifacts, made now if the tab has not
    shown the picture yet) at *min_confidence*, the recipe's.
    """
    from PIL import Image

    from .annotate_index import find_annotate_image

    stats = _json_object(run_path / "metrics.json").get("dataset_stats")
    ids = stats.get("val_source_ids") if isinstance(stats, dict) else None
    ids = [str(i) for i in ids] if isinstance(ids, list) else []
    if not ids:
        raise HTTPException(status_code=400, detail="the run recorded no validation pictures to put in the package")
    count = max(1, min(int(count), SELFCHECK_MAX, len(ids)))
    # Evenly over the list, its first and last included: ids sort by name, and
    # a run's classes are often named apart.
    picked = [ids[round(k * (len(ids) - 1) / (count - 1))] for k in range(count)] if count > 1 else ids[:1]
    floor = float(min_confidence or 0.0)
    members: list[tuple[str, bytes]] = []
    pictures = []
    for item_id in dict.fromkeys(picked):
        image_path = find_annotate_image(project_id, item_id)
        if image_path is None:
            continue
        json_path, *_ = instance_predict.ensure_instance_artifacts(project_id, run_path, item_id)
        found = json.loads(json_path.read_text(encoding="utf-8")).get("instances", [])
        # The tab stores a score at four decimals and keeps what reaches its confidence.
        found = [inst for inst in found if float(inst.get("conf", 0.0)) >= floor]
        by_class: dict[int, int] = {}
        for inst in found:
            by_class[int(inst["class_id"])] = by_class.get(int(inst["class_id"]), 0) + 1
        with Image.open(image_path) as opened:
            rgb = opened.convert("RGB")
        buffer = io.BytesIO()
        rgb.save(buffer, format="PNG")
        # Numbered, not named after the photo: a project's file names can carry
        # lot numbers or names, and the package leaves with the model.
        name = f"selfcheck/{len(pictures) + 1:02d}.png"
        members.append((name, buffer.getvalue()))
        pictures.append({
            "file": name, "width": rgb.width, "height": rgb.height, "count": len(found),
            "counts_by_class": {str(cid): n for cid, n in sorted(by_class.items())},
            "instances": [{key: inst[key] for key in ("class_id", "class_name", "conf", "bbox", "area") if key in inst}
                          for inst in found],
        })
    if not pictures:
        raise HTTPException(status_code=400,
                            detail="none of the run's validation pictures is in the project any more")
    listing = json.dumps({"what": SELFCHECK_WHAT, "images": pictures}, ensure_ascii=False, indent=1)
    return [(SELFCHECK_FILE, listing.encode("utf-8")), *members]


def _onnx(run_path: Path, contract: dict) -> Path:
    return instance_predict.export_instance_onnx(run_path, contract)


def _openvino(run_path: Path, contract: dict, precision: str) -> tuple[Path, Path]:
    xml = _cache_dir(run_path) / "openvino" / precision / "model.xml"
    if xml.exists() and xml.with_suffix(".bin").exists():
        return xml, xml.with_suffix(".bin")
    try:
        import openvino as ov
    except ImportError:
        raise HTTPException(status_code=501, detail="OpenVINO export needs the openvino package, "
                                                    "which is not installed (requirements-openvino.txt)")
    with _build_lock:
        if xml.exists() and xml.with_suffix(".bin").exists():
            return xml, xml.with_suffix(".bin")        # built by another request meanwhile
        onnx_path = _onnx(run_path, contract)
        model = ov.convert_model(str(onnx_path))
        xml.parent.mkdir(parents=True, exist_ok=True)
        partial = xml.with_name("model.partial.xml")
        ov.save_model(model, str(partial), compress_to_fp16=(precision == "fp16"))
        # The weights first: the network counts as built once model.xml stands beside them.
        os.replace(partial.with_suffix(".bin"), xml.with_suffix(".bin"))
        os.replace(partial, xml)
    return xml, xml.with_suffix(".bin")


def _coreml(run_path: Path, contract: dict, precision: str, kind: str = "neuralnetwork") -> Path:
    """The run's Core ML model of *kind*: a ``model.mlmodel`` file or a ``model.mlpackage`` folder."""
    try:
        import coremltools  # noqa: F401
    except ImportError:
        raise HTTPException(status_code=501, detail="coremltools is required for Core ML export but is not installed")
    from segcore.instseg.coreml_export import (
        KIND_ML_PROGRAM,
        MODEL_FILES,
        ConversionMismatch,
        convert_rfdetr_to_coreml,
        mlprogram_available,
    )

    if kind not in MODEL_FILES:
        raise ValueError(f"a Core ML model is one of {tuple(MODEL_FILES)}, not {kind!r}")
    path = _cache_dir(run_path) / "coreml" / precision / MODEL_FILES[kind]
    if path.exists():
        return path
    if kind == KIND_ML_PROGRAM and not mlprogram_available():
        # Before the checkpoint is read: nothing is traced for a model that cannot be saved.
        raise HTTPException(status_code=501, detail=(
            "A Core ML ML program is written on macOS and Linux, and this server runs on neither. "
            "Export the Core ML package here and convert it there with scripts/counting_mlprogram.py "
            "(WSL counts as Linux), or run Seg-Studio there."))
    # The conversion rewrites rfdetr's classes while it traces; nothing else
    # runs the detector in this process meanwhile.
    with instance_predict._predict_lock, instance_predict._trace_lock:
        if path.exists():
            return path                                  # built by another request meanwhile
        rf = _cpu_model(run_path, contract)
        # Written beside it and moved into place whole: a conversion cut short
        # leaves no model to be packed from then on.
        partial = path.with_name("model.partial" + path.suffix)
        shutil.rmtree(partial, ignore_errors=True)       # an ML program left by a conversion cut short
        try:
            result = convert_rfdetr_to_coreml(rf, partial, precision=precision, kind=kind, metadata={
                "task": INSTANCE_TASK, "built_by": TRAINER_BUILD_ID})
        except ConversionMismatch as exc:
            raise HTTPException(status_code=500, detail=f"Core ML conversion stopped: {exc}")
        os.replace(partial, path)
    logger.info("Core ML (%s, %s) counting model for run %s: rewrite check max diff %s",
                kind, precision, run_path.name, result["check_max_diff"])
    return path


def _members(path: Path) -> list[tuple[Path, str]]:
    """A model's files and their names in the package: itself, or everything in its folder."""
    if path.is_dir():
        return [(p, f"{path.name}/{p.relative_to(path).as_posix()}") for p in sorted(path.rglob("*")) if p.is_file()]
    return [(path, path.name)]


def instance_network_files(run_path: Path, contract: dict, model_format: str,
                           precision: str, coreml_kind: str = "neuralnetwork") -> list[tuple[Path, str]]:
    """The network's files and their names in the package."""
    if model_format == "openvino":
        xml, bin_ = _openvino(run_path, contract, precision)
        return [(xml, "model.xml"), (bin_, "model.bin")]
    if model_format == "coreml":
        return _members(_coreml(run_path, contract, precision, coreml_kind))
    return [(_onnx(run_path, contract), "model.onnx")]


def instance_package(
    project_id: str,
    run_path: Path,
    contract: dict,
    *,
    threshold: float | None = None,
    model_format: str = "onnx",
    precision: str = "fp32",
    coreml_kind: str = "neuralnetwork",
    selfcheck: int = 0,
) -> tuple[list[tuple[Path, str]], dict[str, Any], list[tuple[str, bytes]], str]:
    """Everything a counting run's package holds: the network's files, the
    recipe, the self-check's members (none unless *selfcheck* pictures are
    asked for) and the README."""
    # The Core ML model first: one this system cannot write is refused before
    # network_info reads the checkpoint, the first time a run is exported.
    coreml_model = _coreml(run_path, contract, precision, coreml_kind) if model_format == "coreml" else None
    info = network_info(run_path, contract)
    network = (_members(coreml_model) if coreml_model is not None
               else instance_network_files(run_path, contract, model_format, precision))
    extra = selfcheck_members(project_id, run_path, contract, selfcheck, threshold) if selfcheck > 0 else []
    recipe = build_instance_recipe(project_id, run_path, contract, info, threshold=threshold,
                                   model_format=model_format, precision=precision,
                                   coreml_model=coreml_model, selfcheck=bool(extra))
    readme = instance_readme(model_format, precision, kind=recipe["model"].get("kind"),
                             pictures=max(0, len(extra) - 1))
    return network, recipe, extra, readme


_LINES = """inference_recipe.json  everything applied around it: the tiles, the resize,
                       the threshold, the mask cut, merging and duplicate removal"""

INSTANCE_README = {
    "onnx": f"""Seg-Studio counting model for ONNX Runtime

model.onnx             the network: one NCHW float32 view in; boxes, class logits
                       and mask logits out
{_LINES}

Python:  pip install "./packages/seg-sdk[runtime]"   (in a Seg-Studio checkout)
         from seg_sdk.runtime import InstanceSegmenter
         result = InstanceSegmenter("<this folder>").predict("image.png")
         result.count, result.instances
C#:      packages/seg-runtime-dotnet (InstanceSegmenter)

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
    "openvino": f"""Seg-Studio counting model for OpenVINO ({{precision}} weights)

model.xml, model.bin   the network, OpenVINO IR: one NCHW float32 view in; boxes,
                       class logits and mask logits out
{_LINES}

Python:  pip install "./packages/seg-sdk[openvino]"   (in a Seg-Studio checkout)
         from seg_sdk.runtime import InstanceSegmenter
         result = InstanceSegmenter("<this folder>").predict("image.png")
C#:      packages/seg-runtime-dotnet (SegStudio.Runtime.OpenVino, OpenVinoInstanceSegmenter)

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
    "coreml": f"""Seg-Studio counting model for Core ML ({{precision}} weights)

model.mlmodel          the network: one NCHW float32 view in; boxes, class logits
                       and mask logits out
{_LINES}

Swift:   packages/seg-runtime-swift (InstanceSegmenter; iOS, iPadOS, macOS)
Python:  pip install "./packages/seg-sdk[coreml]"   (macOS)   (in a Seg-Studio checkout)
         from seg_sdk.runtime import InstanceSegmenter
         result = InstanceSegmenter("<this folder>").predict("image.png")

The steps, for writing a runtime of your own: docs/onnx_runtime.md
""",
}

_ML_PROGRAM_HEAD = (
    """Seg-Studio counting model for Core ML ({precision} weights)

model.mlmodel          the network: one NCHW float32 view in; boxes, class logits
                       and mask logits out
""",
    """Seg-Studio counting model for Core ML (ML program, computing in {precision})

model.mlpackage        the network, an ML program for iOS 18 and macOS 15 on: one
                       NCHW float32 view in; boxes, class logits and mask logits out
""")

_SELFCHECK_LINES = """selfcheck.json         {pictures} of the run's validation pictures (selfcheck/) and the results
                       tab's answers for them: a device runs them once to see that
                       it counts what the tab counted
"""


def instance_readme(model_format: str, precision: str, *, kind: str | None = None, pictures: int = 0) -> str:
    """The package's README: INSTANCE_README's, naming an ML program as one and
    the self-check pictures when the package carries them."""
    text = INSTANCE_README[model_format]
    if kind == "mlprogram":
        if _ML_PROGRAM_HEAD[0] not in text:
            raise ValueError("the Core ML README no longer opens as _ML_PROGRAM_HEAD expects")
        text = text.replace(_ML_PROGRAM_HEAD[0], _ML_PROGRAM_HEAD[1])
    if pictures > 0:
        text = text.replace(_LINES + "\n", _LINES + "\n" + _SELFCHECK_LINES.format(pictures=pictures), 1)
    return text.format(precision=precision.upper())
