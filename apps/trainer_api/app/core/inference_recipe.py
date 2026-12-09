# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The inference recipe: every number an outside runtime needs to reproduce the results tab.

The exported network -- an ONNX graph, OpenVINO IR or a Core ML model -- is
the network and nothing else. What the results tab does around it -- the reflect margin, the patch grid and its stride, the Gaussian
blend, which classes are suppressed, the threshold and the resolution it is
applied at, the nearest-neighbour upsample, the size filter -- lives in this
app's code and the run's train_config.json. An integrator who re-derives any
of it from a description gets a different mask and no error. The recipe
writes it down, read from the same loaders the prediction engine reads, so
the two cannot drift. docs/onnx_runtime.md is its reference, and the runtimes
in packages/seg-sdk (seg_sdk.runtime), packages/seg-runtime-dotnet and
packages/seg-runtime-swift read it.

Only sliding-window runs have a recipe. A run that predicts by resizing the
whole image to input_size goes through a PIL bilinear resize there and back,
which no other library reproduces to the pixel.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from segcore.training.prediction_rules import THRESHOLD_RULE_FG_PROB, normalize_threshold_rule

from .classes import resolve_active_class_ids
from .config import NORMALIZE
from .inference_math import _SUPPRESS_LOGIT, _should_use_sliding_window
from .paths import classes_path
from .run_config import (
    _load_run_inference_threshold,
    _load_run_num_classes,
    _load_run_output_stride,
    _load_run_patch_size,
    _load_run_sw_stride,
    _load_run_threshold_rule,
    _load_run_train_size,
)

RECIPE_SCHEMA = "seg-studio/inference-recipe"
#: The newest recipe version this app writes. A recipe is written at the lowest
#: version that can describe its run. Version 1 for a run that decides under
#: ``argmax_cut`` (segcore prediction_rules.THRESHOLD_RULES): that is all
#: version 1 can say, so a runtime that could read a run's recipe before can
#: read it now. Version 2 for a run that decides under ``fg_prob``, named in
#: ``decision.threshold_rule``: a runtime from before the second rule refuses
#: a version it does not know, which is the point -- it would otherwise apply
#: the old rule to the new run's threshold and draw a mask nobody chose.
RECIPE_VERSION = 2

#: The network's file in a runtime package, by format.
MODEL_FILES = {"onnx": "model.onnx", "openvino": "model.xml", "coreml": "model.mlmodel"}
#: The weight precisions each format is exported at.
PRECISIONS = {"onnx": ("fp32",), "openvino": ("fp32", "fp16", "int8"), "coreml": ("fp32", "fp16")}


class RecipeUnsupported(ValueError):
    """The run cannot be described by a recipe (see the module docstring)."""


def _train_config(run_path: Path) -> dict[str, Any]:
    try:
        return json.loads((run_path / "train_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _classes(project_id: str, run_path: Path) -> dict[str, Any]:
    own = run_path / "classes.json"
    return json.loads((own if own.exists() else classes_path(project_id)).read_text(encoding="utf-8"))


def effective_threshold(threshold: float | None, shipped: float | None, rule: str | None = None) -> float | None:
    """The threshold the results tab shows: the run's own, or another one asked for.

    Under ``argmax_cut`` (*rule* left out) only a higher one: the saved masks
    hold the run's own threshold, so the results tab cannot show a lower one,
    and the recipe does not promise one either. Under ``fg_prob`` the results
    tab shows a lower one as well (mask_threshold), so the recipe carries it.
    """
    if threshold is not None and threshold > 0.0:
        if threshold > (shipped or 0.0) or normalize_threshold_rule(rule) == THRESHOLD_RULE_FG_PROB:
            return float(threshold)
    return shipped


def build_inference_recipe(
    project_id: str,
    run_path: Path,
    *,
    threshold: float | None = None,
    min_area: int | None = None,
    max_area: int = 0,
    model_format: str = "onnx",
    precision: str = "fp32",
) -> dict[str, Any]:
    """The recipe for ``run_path``, with the results tab's threshold and size filter.

    ``threshold``, ``min_area`` and ``max_area`` are the results tab's
    settings; left out, the run's own: its calibrated threshold and the size
    filter training chose (``inference_min_area``), with no upper bound.
    ``model_format`` and ``precision`` name the network the package carries
    (MODEL_FILES, PRECISIONS); every other number is the same for all of them.
    """
    if precision not in PRECISIONS.get(model_format, ()):
        raise ValueError(f"no {precision} export for format {model_format!r}")
    num_classes = _load_run_num_classes(run_path)
    output_stride = _load_run_output_stride(run_path)
    patch_size = _load_run_patch_size(run_path)
    stride = _load_run_sw_stride(run_path)
    if not _should_use_sliding_window(patch_size, stride, output_stride):
        raise RecipeUnsupported(
            "this run predicts by resizing the whole image, which only this app reproduces; "
            "a recipe needs a run trained on patches"
        )
    cfg = _train_config(run_path)
    classes = _classes(project_id, run_path)
    active = cfg.get("active_class_ids")
    if isinstance(active, list) and active:
        active_ids = [int(x) for x in active]
    else:
        active_ids = resolve_active_class_ids(classes)
    if min_area is None:
        raw = cfg.get("inference_min_area")
        min_area = int(raw) if isinstance(raw, (int, float)) and raw >= 0 else 0
    train_size = _load_run_train_size(run_path)
    shipped = _load_run_inference_threshold(run_path)
    rule = _load_run_threshold_rule(run_path)
    decision: dict[str, Any] = {
        "inactive_classes": [c for c in range(num_classes) if c not in active_ids],
        "inactive_logit": float(_SUPPRESS_LOGIT),
        "background_class": 0,
        "threshold": effective_threshold(threshold, shipped, rule),
    }
    version = 1
    if rule == THRESHOLD_RULE_FG_PROB:
        decision["threshold_rule"] = rule
        version = RECIPE_VERSION
    return {
        "schema": RECIPE_SCHEMA,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": {"id": run_path.name, "project_id": project_id},
        "model": {
            "file": MODEL_FILES[model_format],
            "format": model_format,
            "precision": precision,
            "input": "input",
            "output": "logits",
            "layout": "NCHW",
            "channels": 3,
            "num_classes": num_classes,
            "output_stride": output_stride,
        },
        "preprocess": {
            "color_order": "RGB",
            "scale": 1.0 / 255.0,
            "mean": [float(v) for v in NORMALIZE["mean"]],
            "std": [float(v) for v in NORMALIZE["std"]],
            "resize": ({"width": int(train_size[0]), "height": int(train_size[1]), "filter": "lanczos"}
                       if train_size else None),
        },
        "sliding_window": {
            "patch_size": patch_size,
            "stride": stride,
            "margin": patch_size // 2,
            "pad": "reflect",
            "blend": "gaussian",
            "blend_sigma": (patch_size // output_stride) / 4.0,
        },
        "decision": decision,
        "upsample": "nearest",
        "postprocess": {"min_area": max(0, int(min_area)), "max_area": max(0, int(max_area)), "connectivity": 4},
        "classes": [
            {"id": int(c.get("id", 0)), "name": str(c.get("name", "")), "color": [int(v) for v in c.get("color", [0, 0, 0])]}
            for c in classes.get("classes", [])
        ],
    }
