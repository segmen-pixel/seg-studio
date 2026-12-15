# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Run an exported Seg-Studio model and get the results tab's mask.

Seg-Studio exports a runtime package (Export model > ONNX Runtime, OpenVINO
or CoreML (Runtime)): the network and ``inference_recipe.json``, which holds
every number the results tab applies around it. This module follows the
recipe step for step, so the mask is the one the results tab draws for the
same image and settings; only the engine that runs the network differs.
docs/onnx_runtime.md describes each step; read it before porting this.

    from seg_sdk.runtime import Segmenter

    seg = Segmenter("my_model")            # the unzipped package folder
    result = seg.predict("part_001.png")   # path, PIL image or HxWx3 RGB array
    result.mask                            # (H, W) uint8 class ids

A counting model's package (instance segmentation) goes to
:class:`InstanceSegmenter` instead, which returns the objects found.

Needs numpy, scipy, pillow and the package's engine:
``pip install "./packages/seg-sdk[runtime]"`` in a Seg-Studio checkout
(ONNX Runtime), ``[openvino]`` or ``[coreml]`` (macOS). For a GPU with ONNX Runtime, install
``onnxruntime-gpu`` and pass
``providers=["CUDAExecutionProvider", "CPUExecutionProvider"]``.
"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "seg-studio/inference-recipe"
#: The newest recipe version this runtime follows. Version 2 added
#: ``decision.threshold_rule``; a version 1 recipe names no rule and is decided
#: under ``argmax_cut``, as it always was.
SUPPORTED_VERSION = 2
#: The threshold rules a recipe may name; :meth:`Segmenter.decide` says what each does.
THRESHOLD_RULES = ("argmax_cut", "fg_prob")

#: Smallest blend weight sum treated as covered; a divide-by-zero guard only.
MIN_BLEND_WEIGHT = 1e-6


class RecipeError(ValueError):
    """The recipe is not one this runtime can follow."""


@dataclass
class Prediction:
    """One image's result."""

    #: (H, W) uint8 class ids at the size of the image passed in.
    mask: np.ndarray
    #: (C, H // output_stride, W // output_stride) float32 blended probabilities.
    probs: np.ndarray

    @property
    def confidence(self) -> np.ndarray:
        """Summed foreground probability at the model's output resolution."""
        return self.probs[1:].sum(axis=0)


def _padded_size(dim: int, patch: int, stride: int) -> int:
    """The smallest size >= dim that a patch grid of this stride covers exactly."""
    if dim <= patch:
        return patch
    return math.ceil((dim - patch) / stride) * stride + patch


def gaussian_weight(patch_out: int, sigma: float) -> np.ndarray:
    """The blend weight of one output patch, float32."""
    ax = np.arange(patch_out, dtype="float32") - patch_out / 2.0 + 0.5
    xx, yy = np.meshgrid(ax, ax)
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)).astype("float32")


def nearest_resize(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize with OpenCV's INTER_NEAREST rule.

    Destination pixel x takes source pixel floor(x * (1 / (width / src_width))),
    computed in double precision and held to the last column; the same for rows.
    """
    sh, sw = mask.shape[:2]
    xs = np.minimum(np.floor(np.arange(width) * (1.0 / (width / sw))).astype(np.int64), sw - 1)
    ys = np.minimum(np.floor(np.arange(height) * (1.0 / (height / sh))).astype(np.int64), sh - 1)
    return mask[ys[:, None], xs[None, :]]


def size_filter(mask: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    """Clear each class's 4-connected components smaller than min_area or larger than max_area (0 = off)."""
    if min_area <= 0 and max_area <= 0:
        return mask
    from scipy import ndimage

    out = mask.copy()
    for cls in np.unique(out):
        if cls == 0:
            continue
        binary = out == cls
        labeled, n = ndimage.label(binary)
        if n == 0:
            continue
        sizes = ndimage.sum(binary, labeled, range(1, n + 1))
        drop = np.zeros(n + 1, dtype=bool)
        for comp, size in enumerate(sizes, start=1):
            drop[comp] = (min_area > 0 and size < min_area) or (max_area > 0 and size > max_area)
        out[drop[labeled]] = 0
    return out


# ---------------------------------------------------------------- engines
#
# Each runs the network on a float32 NCHW batch of patches and returns float32
# (batch, C, p / os, p / os) logits. Everything around that is the recipe's.


class _OnnxRuntime:
    def __init__(self, path: Path, model: Mapping[str, Any], *, providers: Sequence[str] | None = None,
                 session_options: Any = None) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), sess_options=session_options,
                                            providers=list(providers) if providers else None)
        inp = self.session.get_inputs()[0]
        self._input = inp.name
        self._fp16 = "float16" in inp.type
        self._output = model.get("output") or self.session.get_outputs()[0].name

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        feed = batch.astype("float16") if self._fp16 else batch
        return np.asarray(self.session.run([self._output], {self._input: feed})[0], dtype="float32")


#: OpenVINO devices asked for single-precision arithmetic, the results tab's,
#: unless ``config`` says otherwise. An NPU computes in half precision only.
_F32_DEVICES = ("CPU", "GPU")


class _OpenVino:
    """OpenVINO IR, compiled for a fixed batch (an NPU takes static shapes only); a short batch is padded."""

    def __init__(self, path: Path, model: Mapping[str, Any], patch: int, batch: int, *,
                 device: str | None = None, config: Mapping[str, Any] | None = None) -> None:
        import openvino as ov

        core = ov.Core()
        net = core.read_model(str(path))
        self.batch = batch
        net.reshape({net.input(0): [batch, 3, patch, patch]})
        device = device or "CPU"
        if config is None:
            config = {"INFERENCE_PRECISION_HINT": "f32"} if device.split(".")[0] in _F32_DEVICES else {}
        self.compiled = core.compile_model(net, device, dict(config))
        names = {name for out in self.compiled.outputs for name in out.get_names()}
        self._output = self.compiled.output(model["output"]) if model.get("output") in names else self.compiled.output(0)
        self._request = self.compiled.create_infer_request()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(batch), self.batch):
            chunk = batch[i:i + self.batch]
            n = len(chunk)
            if n < self.batch:
                chunk = np.concatenate([chunk, np.zeros((self.batch - n, *chunk.shape[1:]), dtype=chunk.dtype)])
            result = self._request.infer({0: chunk})[self._output]
            # A copy: the request reuses its output buffer on the next call.
            out.append(np.array(result[:n], dtype="float32"))
        return np.concatenate(out)


_COMPUTE_UNITS = ("cpu_only", "cpu_and_gpu", "cpu_and_ne", "all")


class _CoreML:
    """A Core ML model of one patch; the patches go to Core ML as a batch of single predictions."""

    def __init__(self, path: Path, model: Mapping[str, Any], *, compute_units: str | None = None) -> None:
        if sys.platform != "darwin":
            raise RecipeError("a Core ML package runs on macOS (and iOS) only")
        import coremltools as ct

        units = (compute_units or "cpu_only").lower()
        if units not in _COMPUTE_UNITS:
            raise ValueError(f"compute_units must be one of {_COMPUTE_UNITS}, got {compute_units!r}")
        self.model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units.upper()))
        self._input = model.get("input") or "input"
        self._output = model.get("output") or "logits"

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        outs = self.model.predict([{self._input: batch[i:i + 1]} for i in range(len(batch))])
        return np.concatenate([np.asarray(o[self._output], dtype="float32") for o in outs])


#: The keyword arguments each engine takes, by the recipe's model format.
_ENGINE_OPTIONS = {
    "onnx": ("providers", "session_options"),
    "openvino": ("device", "config"),
    "coreml": ("compute_units",),
}


class Segmenter:
    """An exported model and its recipe, ready to predict.

    Args:
        package: The package folder, or the path of its ``inference_recipe.json``.
        batch_size: Patches per call to the engine. It changes speed and memory, not the mask.
        providers: ONNX Runtime execution providers; ONNX Runtime's default when left out.
        session_options: An ``onnxruntime.SessionOptions``, if you need one.
        device: The OpenVINO device, ``"CPU"`` when left out (``"GPU"``, ``"NPU"``, ``"AUTO"``...).
        config: OpenVINO compile properties. Left out, a CPU or GPU is asked for
            single-precision arithmetic (``INFERENCE_PRECISION_HINT=f32``), which the
            results tab uses; pass ``{}`` for the device's own default.
        compute_units: Core ML compute units: ``"cpu_only"`` when left out, which matches
            the results tab; ``"all"`` adds the GPU and the Neural Engine, faster and
            in half precision.

    Only the options of the package's engine may be given.
    """

    def __init__(
        self,
        package: str | Path,
        *,
        batch_size: int = 16,
        providers: Sequence[str] | None = None,
        session_options: Any = None,
        device: str | None = None,
        config: Mapping[str, Any] | None = None,
        compute_units: str | None = None,
    ) -> None:
        path = Path(package)
        recipe_path = path / "inference_recipe.json" if path.is_dir() else path
        self.recipe: dict[str, Any] = json.loads(recipe_path.read_text(encoding="utf-8"))
        if self.recipe.get("schema") != SCHEMA:
            raise RecipeError(f"{recipe_path} is not a Seg-Studio inference recipe")
        if self.recipe.get("task") == "instance_segmentation":
            raise RecipeError(f"{recipe_path} is a counting model's recipe; use InstanceSegmenter")
        if int(self.recipe.get("version", 0)) > SUPPORTED_VERSION:
            raise RecipeError(f"recipe version {self.recipe.get('version')} is newer than this runtime "
                              f"({SUPPORTED_VERSION}); update seg-inference-sdk")
        self.threshold_rule = str((self.recipe.get("decision") or {}).get("threshold_rule") or "argmax_cut")
        if self.threshold_rule not in THRESHOLD_RULES:
            raise RecipeError(f"threshold rule {self.threshold_rule!r} is not one this runtime knows "
                              f"({', '.join(THRESHOLD_RULES)}); update seg-inference-sdk")
        model = self.recipe["model"]
        if int(model.get("channels", 3)) != 3:
            raise RecipeError("only 3-channel (RGB) models are supported")
        self.format = str(model.get("format", "onnx"))
        if self.format not in _ENGINE_OPTIONS:
            raise RecipeError(f"model format {self.format!r} is not one this runtime knows")
        given = {"providers": providers, "session_options": session_options, "device": device,
                 "config": config, "compute_units": compute_units}
        wrong = [k for k, v in given.items() if v is not None and k not in _ENGINE_OPTIONS[self.format]]
        if wrong:
            raise ValueError(f"{', '.join(wrong)} do not apply to a {self.format} package; "
                             f"its options are {', '.join(_ENGINE_OPTIONS[self.format])}")
        self.batch_size = max(1, int(batch_size))

        self.num_classes = int(model["num_classes"])
        self.output_stride = int(model["output_stride"])
        sw = self.recipe["sliding_window"]
        self.patch = int(sw["patch_size"])
        self.stride = int(sw["stride"])
        self.margin = int(sw["margin"])
        self.patch_out = self.patch // self.output_stride
        self.weight = gaussian_weight(self.patch_out, float(sw["blend_sigma"]))
        pre = self.recipe["preprocess"]
        self.scale = float(pre["scale"])
        self.mean = np.array(pre["mean"], dtype="float32").reshape(1, 3, 1, 1)
        self.std = np.array(pre["std"], dtype="float32").reshape(1, 3, 1, 1)
        dec = self.recipe["decision"]
        inactive = [c for c in dec.get("inactive_classes", []) if 0 <= int(c) < self.num_classes]
        self.suppress = np.zeros(self.num_classes, dtype=bool)
        self.suppress[inactive] = True
        self.inactive_logit = float(dec.get("inactive_logit", -1e9))

        file = recipe_path.parent / model["file"]
        if self.format == "openvino":
            self.engine: Any = _OpenVino(file, model, self.patch, self.batch_size, device=device, config=config)
        elif self.format == "coreml":
            self.engine = _CoreML(file, model, compute_units=compute_units)
        else:
            self.engine = _OnnxRuntime(file, model, providers=providers, session_options=session_options)

    # ------------------------------------------------------------------ steps

    def _rgb(self, image: str | Path | np.ndarray | Any) -> tuple[np.ndarray, tuple[int, int]]:
        """HxWx3 uint8 RGB, resized to the training size if the recipe says so, and the
        (width, height) it came in at, which the mask is returned at."""
        from PIL import Image

        if isinstance(image, (str, Path)):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            arr = image if image.ndim == 3 else np.repeat(image[..., None], 3, axis=2)
            pil = Image.fromarray(np.ascontiguousarray(arr[..., :3], dtype=np.uint8), mode="RGB")
        else:
            pil = image.convert("RGB")
        size = pil.size
        resize = self.recipe["preprocess"].get("resize")
        if resize:
            pil = pil.resize((int(resize["width"]), int(resize["height"])), Image.LANCZOS)
        return np.asarray(pil), size

    def _logits(self, batch: np.ndarray) -> np.ndarray:
        out = self.engine(batch)
        if out.ndim != 4 or out.shape[1] != self.num_classes:
            raise RecipeError(f"the model returned {out.shape}, not (batch, {self.num_classes}, h, w)")
        return out

    def probabilities(self, rgb: np.ndarray) -> np.ndarray:
        """Sliding-window probabilities, (C, H // os, W // os) float32."""
        H, W = rgb.shape[:2]
        p, s, m, os_ = self.patch, self.stride, self.margin, self.output_stride
        padded = np.pad(rgb, ((m, m), (m, m), (0, 0)), mode="reflect")
        h_eff, w_eff = padded.shape[:2]
        h_pad, w_pad = _padded_size(h_eff, p, s), _padded_size(w_eff, p, s)
        if h_pad > h_eff or w_pad > w_eff:
            padded = np.pad(padded, ((0, h_pad - h_eff), (0, w_pad - w_eff), (0, 0)), mode="reflect")
        positions = [(y, x) for y in range(0, h_pad - p + 1, s) for x in range(0, w_pad - p + 1, s)]
        po = self.patch_out
        accum = np.zeros((self.num_classes, h_pad // os_, w_pad // os_), dtype="float32")
        count = np.zeros((1, h_pad // os_, w_pad // os_), dtype="float32")
        for i in range(0, len(positions), self.batch_size):
            chunk = positions[i:i + self.batch_size]
            batch = np.empty((len(chunk), 3, p, p), dtype="float32")
            for j, (y, x) in enumerate(chunk):
                batch[j] = padded[y:y + p, x:x + p].transpose(2, 0, 1)
            batch *= self.scale
            batch -= self.mean
            batch /= self.std
            logits = self._logits(batch)
            if self.suppress.any():
                logits[:, self.suppress, :, :] = self.inactive_logit
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp = np.exp(shifted)
            denom = np.sum(exp, axis=1, keepdims=True)
            denom = np.where(denom == 0, 1.0, denom)
            probs = exp / denom
            weighted = probs * self.weight
            for j, (y, x) in enumerate(chunk):
                oy, ox = y // os_, x // os_
                accum[:, oy:oy + po, ox:ox + po] += weighted[j]
                count[:, oy:oy + po, ox:ox + po] += self.weight
        blended = (accum / np.maximum(count, MIN_BLEND_WEIGHT)).astype("float32")
        mo = m // os_
        return blended[:, mo:mo + H // os_, mo:mo + W // os_]

    def decide(self, probs: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Class ids at the model's output resolution, under the recipe's threshold rule.

        The foreground probability is the sum over every class less the
        background's, compared in single precision.

        ``argmax_cut`` (a recipe that names no rule): the argmax, then the
        background where the foreground probability is below the threshold.
        Where the background is not the most probable class the foreground
        already outweighs it, so the threshold can only take detections away.

        ``fg_prob``: the same, and a pixel the argmax gave to the background
        whose foreground probability reaches the threshold takes its most
        probable foreground class (the lowest id on a tie). The threshold
        moves the decision both ways.
        """
        dec = self.recipe["decision"]
        bg = int(dec.get("background_class", 0))
        thr = dec.get("threshold") if threshold is None else threshold
        pred = np.argmax(probs, axis=0)
        if thr is not None and float(thr) > 0.0 and probs.shape[0] > 1:
            fg = probs.sum(axis=0) - probs[bg]
            below = fg < np.float32(min(float(thr), 1.0))
            pred[below] = bg
            if self.threshold_rule == "fg_prob":
                lifted = ~below & (pred == bg)
                if lifted.any():
                    fg_only = probs[:, lifted].astype("float32", copy=True)
                    fg_only[bg] = -np.inf
                    pred[lifted] = np.argmax(fg_only, axis=0)
        return pred.astype(np.uint8)

    def predict(self, image: str | Path | np.ndarray | Any) -> Prediction:
        """The results tab's mask for one image."""
        rgb, (width, height) = self._rgb(image)
        probs = self.probabilities(rgb)
        small = self.decide(probs)
        mask = nearest_resize(small, width, height)
        post = self.recipe.get("postprocess") or {}
        mask = size_filter(mask, int(post.get("min_area", 0)), int(post.get("max_area", 0)))
        return Prediction(mask=mask, probs=probs)


# Counting models (instance segmentation) live in instance_runtime.py, which
# imports this module; their names are handed out from here on first use.
_INSTANCE_NAMES = ("Instance", "InstancePrediction", "InstanceSegmenter")


def __getattr__(name: str) -> Any:
    if name in _INSTANCE_NAMES:
        from . import instance_runtime

        return getattr(instance_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
