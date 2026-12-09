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

Everything a run's packages need is built once and kept under
``<run>/instance_runtime/``, and rebuilt when the checkpoint changes.
"""
from __future__ import annotations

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


def _cache_dir(run_path: Path) -> Path:
    return run_path / "instance_runtime"


def _cpu_model(run_path: Path, contract: dict):
    """The run's rfdetr model on the CPU, for reading it and converting it."""
    from segcore.instseg.train_rfdetr import build_model

    checkpoint = instance_predict._resolve_checkpoint(run_path, contract)
    return build_model(str(contract.get("model_size", "nano")), device="cpu", pretrain_weights=str(checkpoint))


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


def build_instance_recipe(
    project_id: str,
    run_path: Path,
    contract: dict,
    info: dict[str, Any],
    *,
    threshold: float | None = None,
    model_format: str = "onnx",
    precision: str = "fp32",
) -> dict[str, Any]:
    """The recipe for a counting run: detection at the run's own threshold, and the results tab's
    confidence (threshold; none when left out) applied to the objects at the end, as the tab applies it."""
    if precision not in INSTANCE_PRECISIONS.get(model_format, ()):
        raise ValueError(f"no {precision} export of a counting model for format {model_format!r}")
    from segcore.instseg.tiled import FRAGMENT_SHARE
    from segcore.tiling_geometry import default_patch_stride

    try:
        patch = int(contract.get("patch_size") or 0)
    except (TypeError, ValueError):
        patch = 0
    span = contract.get("object_span_px")
    dedup_iou = float(contract.get("dedup_iou", 0.7))
    names = instance_predict._class_names(contract, run_path)
    colors = {int(c.get("id", 0)): [int(v) for v in c.get("color", [0, 0, 0])]
              for c in _classes(project_id, run_path).get("classes", [])}
    classes = sorted(set(names) | set(instance_predict._semantic_class_of(contract, run_path).values()))
    return {
        "schema": RECIPE_SCHEMA,
        "version": INSTANCE_RECIPE_VERSION,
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


def _coreml(run_path: Path, contract: dict, precision: str) -> Path:
    path = _cache_dir(run_path) / "coreml" / precision / "model.mlmodel"
    if path.exists():
        return path
    try:
        import coremltools  # noqa: F401
    except ImportError:
        raise HTTPException(status_code=501, detail="coremltools is required for Core ML export but is not installed")
    from segcore.instseg.coreml_export import ConversionMismatch, convert_rfdetr_to_coreml

    # The conversion rewrites rfdetr's classes while it traces; nothing else
    # runs the detector in this process meanwhile.
    with instance_predict._predict_lock, instance_predict._trace_lock:
        if path.exists():
            return path                                  # built by another request meanwhile
        rf = _cpu_model(run_path, contract)
        # Written beside it and moved into place whole: a conversion cut short
        # leaves no model.mlmodel to be packed from then on.
        partial = path.with_name("model.partial.mlmodel")
        try:
            result = convert_rfdetr_to_coreml(rf, partial, precision=precision, metadata={
                "task": INSTANCE_TASK, "built_by": TRAINER_BUILD_ID})
        except ConversionMismatch as exc:
            raise HTTPException(status_code=500, detail=f"Core ML conversion stopped: {exc}")
        os.replace(partial, path)
    logger.info("Core ML (%s) counting model for run %s: rewrite check max diff %s",
                precision, run_path.name, result["check_max_diff"])
    return path


def instance_network_files(run_path: Path, contract: dict, model_format: str,
                           precision: str) -> list[tuple[Path, str]]:
    """The network's files and their names in the package."""
    if model_format == "openvino":
        xml, bin_ = _openvino(run_path, contract, precision)
        return [(xml, "model.xml"), (bin_, "model.bin")]
    if model_format == "coreml":
        return [(_coreml(run_path, contract, precision), "model.mlmodel")]
    return [(_onnx(run_path, contract), "model.onnx")]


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
