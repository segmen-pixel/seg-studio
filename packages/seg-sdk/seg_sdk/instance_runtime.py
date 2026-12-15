# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Run an exported Seg-Studio counting model and get the results tab's instances.

A counting run (instance segmentation, RF-DETR-Seg) exports the same kind of
runtime package as a segmentation run: the network for one engine and
``inference_recipe.json``. Its recipe says ``"task": "instance_segmentation"``
and holds everything the results tab does around the network: the tiles, the
resize, the threshold, how masks are cut, how views of one object seen by two
tiles are merged and how duplicates are removed. This module follows it step
for step; docs/onnx_runtime.md describes each step.

    from seg_sdk.runtime import InstanceSegmenter

    seg = InstanceSegmenter("my_counting_model")     # the unzipped package folder
    result = seg.predict("tray_001.png")             # path, PIL image or HxWx3 RGB array
    result.count                                     # number of objects
    result.instances[0].mask                         # (H, W) bool, the image's size

The resize computes its filter in single precision and adds in double; the
masks are cut in single precision; both follow PyTorch's arithmetic, and the
C# and Swift runtimes do exactly the same, so they give the same instances.
Scores are computed in double precision. Against the results tab on a CPU
(PyTorch, adding in its own order) a mask pixel can differ only where the
model's mask logit is within float rounding of zero. On an NVIDIA GPU of the
Ampere generation or later the tab computes the network's convolutions in TF32
(ten bits of mantissa): there a score right at a threshold, and the pixels at a
mask's edge, can differ more.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .runtime import SCHEMA, RecipeError

TASK = "instance_segmentation"
#: The recipe version that introduced counting models.
INSTANCE_VERSION = 3
#: The newest version this runtime follows.
SUPPORTED_INSTANCE_VERSION = 4
#: What a view is asked with, when the question is whether a seam of its tile cut it (``tiling.seam_test``):
#: the network's box, or the extent of its own mask. A recipe that names neither asks the box.
SEAM_TESTS = ("box", "mask")


@dataclass
class Instance:
    """One object found in the image."""

    #: The project's class id.
    class_id: int
    class_name: str
    #: The detector's score for this object, between 0 and 1.
    confidence: float
    #: (H, W) bool, at the size of the image passed in.
    mask: np.ndarray

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(x, y, width, height) of the mask's pixels."""
        ys, xs = np.nonzero(self.mask)
        return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

    @property
    def centroid(self) -> tuple[float, float]:
        """(x, y) mean of the mask's pixels -- the area centroid, not the box centre."""
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean()), float(ys.mean())


@dataclass
class InstancePrediction:
    """One image's result: the objects, most confident first."""

    instances: list[Instance]

    @property
    def count(self) -> int:
        return len(self.instances)

    def counts_by_class(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for inst in self.instances:
            counts[inst.class_id] = counts.get(inst.class_id, 0) + 1
        return counts


# ------------------------------------------------------------------ geometry


def tile_starts(extent: int, patch: int, stride: int) -> list[int]:
    """Tile origins along one axis: every ``stride``, the last pulled back to the edge."""
    if extent <= patch:
        return [0]
    pos = list(range(0, extent - patch + 1, stride))
    if pos[-1] != extent - patch:
        pos.append(extent - patch)
    return pos


def mirror_pad_to(arr: np.ndarray, size: int) -> np.ndarray:
    """``arr`` (H, W, 3) mirrored out to ``size`` x ``size``: the image, then its mirror
    image, repeated, edge pixel included (``a b c | c b a | a b c``)."""
    h, w = arr.shape[:2]
    if h >= size and w >= size:
        return arr[:size, :size]
    reps_y = -(-size // h)
    reps_x = -(-size // w)
    rows = np.concatenate([arr if i % 2 == 0 else arr[::-1] for i in range(reps_y)], axis=0)
    full = np.concatenate([rows if i % 2 == 0 else rows[:, ::-1] for i in range(reps_x)], axis=1)
    return np.ascontiguousarray(full[:size, :size])


def _aa_taps(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Antialiased bilinear (triangle) filter taps: first source index and the
    normalised weights of each output position, (out,) int64 and (out, taps) float64.

    The positions and weights are computed in single precision, step for step as
    PyTorch computes them (its CPU and CUDA kernels alike); at a source
    coordinate in the thousands single precision moves a filter's centre by
    1e-4, which shows in the weights. The weights of an output position beyond
    its own taps are zero."""
    f32 = np.float32
    scale = f32(in_size) / f32(out_size)
    support = scale if scale >= 1.0 else f32(1.0)
    inv = f32(1.0 / float(scale)) if scale >= 1.0 else f32(1.0)
    starts = np.empty(out_size, dtype=np.int64)
    rows: list[list[float]] = []
    for i in range(out_size):
        center = f32(float(scale) * (i + 0.5))
        lo = max(int(float(f32(center - support)) + 0.5), 0)
        hi = min(int(float(f32(center + support)) + 0.5), in_size)
        ws: list[np.float32] = []
        total = f32(0.0)
        for j in range(lo, hi):
            x = f32((float(f32(f32(j) - center)) + 0.5) * float(inv))
            x = abs(x)
            w = f32(1.0) - x if x < f32(1.0) else f32(0.0)
            ws.append(w)
            total = f32(total + w)
        if total != f32(0.0):
            ws = [f32(w / total) for w in ws]
        starts[i] = lo
        rows.append([float(w) for w in ws])
    taps = max(len(r) for r in rows)
    weights = np.zeros((out_size, taps), dtype=np.float64)
    for i, r in enumerate(rows):
        weights[i, :len(r)] = r
    return starts, weights


def _resample_axis(img: np.ndarray, out_size: int, axis: int) -> np.ndarray:
    """One separable pass along ``axis`` of a (C, H, W) float64 image, taps added in order."""
    in_size = img.shape[axis]
    starts, weights = _aa_taps(in_size, out_size)
    moved = np.moveaxis(img, axis, -1)
    out = np.zeros(moved.shape[:-1] + (out_size,), dtype=np.float64)
    for k in range(weights.shape[1]):
        idx = np.minimum(starts + k, in_size - 1)
        out += moved[..., idx] * weights[:, k]
    return np.moveaxis(out, -1, axis)


def resize_bilinear_aa(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """(C, H, W) float64 to (C, out_h, out_w) float64: torchvision's antialiased
    bilinear resize, the width first. Each output value adds its taps in order in
    double precision and is held in single precision, as torchvision holds it."""
    tmp = _resample_axis(img, out_w, axis=2).astype(np.float32).astype(np.float64)
    return _resample_axis(tmp, out_h, axis=1).astype(np.float32).astype(np.float64)


def _linear_index(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source indices and weight of bilinear interpolation without antialiasing,
    ``align_corners=False``: (i0, i1, lambda1) per output position, computed in
    single precision as PyTorch computes them."""
    f32 = np.float32
    scale = f32(in_size) / f32(out_size)
    src = scale * (np.arange(out_size, dtype=np.float32) + f32(0.5)) - f32(0.5)
    src = np.where(src < f32(0.0), f32(0.0), src).astype(np.float32)
    i0 = np.minimum(np.floor(src).astype(np.int64), in_size - 1)
    lam = np.minimum(np.maximum(src - i0.astype(np.float32), f32(0.0)), f32(1.0)).astype(np.float32)
    i1 = np.where(i0 < in_size - 1, i0 + 1, i0)
    return i0, i1, lam


def upsample_mask_logits(logits: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """(h, w) mask logits to (out_h, out_w) bool: bilinear interpolation, then above zero.

    Single precision throughout, in PyTorch's order:
    ``h0 * (w0 * a + w1 * b) + h1 * (w0 * c + w1 * d)``."""
    y0, y1, ly = _linear_index(logits.shape[0], out_h)
    x0, x1, lx = _linear_index(logits.shape[1], out_w)
    v = logits.astype(np.float32)
    one = np.float32(1.0)
    w0, w1 = one - lx, lx
    h0, h1 = (one - ly)[:, None], ly[:, None]
    top = w0 * v[y0][:, x0] + w1 * v[y0][:, x1]
    bottom = w0 * v[y1][:, x0] + w1 * v[y1][:, x1]
    return (h0 * top + h1 * bottom) > np.float32(0.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def _stable_desc(values: Sequence[float]) -> list[int]:
    """Indices by value, largest first; equal values keep their order."""
    return sorted(range(len(values)), key=lambda i: -values[i])


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _mask_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1), half-open, of a mask's pixels; None when empty."""
    rows = np.any(mask, axis=1)
    if not rows.any():
        return None
    cols = np.any(mask, axis=0)
    y0 = int(np.argmax(rows))
    y1 = len(rows) - int(np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = len(cols) - int(np.argmax(cols[::-1]))
    return x0, y0, x1, y1


def merge_fragments(masks: Sequence[np.ndarray], labels: Sequence[int], clipped: Sequence[bool],
                    min_share: float) -> list[list[int]]:
    """Groups of views that are one object cut by tile seams (union-find on shared pixels)."""
    n = len(masks)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    boxes = [_mask_box(m) for m in masks]
    areas = [0 if b is None else int(np.count_nonzero(m[b[1]:b[3], b[0]:b[2]])) for m, b in zip(masks, boxes)]
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j] or not (clipped[i] or clipped[j]):
                continue
            smaller = min(areas[i], areas[j])
            if smaller <= 0:
                continue
            bi, bj = boxes[i], boxes[j]
            x0, y0 = max(bi[0], bj[0]), max(bi[1], bj[1])
            x1, y1 = min(bi[2], bj[2]), min(bi[3], bj[3])
            if x0 >= x1 or y0 >= y1:
                continue
            shared = int(np.count_nonzero(masks[i][y0:y1, x0:x1] & masks[j][y0:y1, x0:x1]))
            if shared / smaller >= min_share:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


def merge_by_box(boxes: Sequence[Sequence[float]], confidences: Sequence[float],
                 labels: Sequence[int], iou: float) -> list[int]:
    """Indices kept, ascending: most confident first, a box overlapping a kept box
    of the same label by more than ``iou`` is dropped."""
    keep: list[int] = []
    for i in _stable_desc(confidences):
        if any(labels[i] == labels[k] and _box_iou(boxes[i], boxes[k]) > iou for k in keep):
            continue
        keep.append(i)
    return sorted(keep)


def dedup_by_mask(masks: Sequence[np.ndarray], confidences: Sequence[float],
                  classes: Sequence[int], iou: float) -> list[int]:
    """Indices kept, ascending: per class, most confident first, a mask overlapping a
    kept mask by more than ``iou`` (intersection over union of pixels) is dropped."""
    kept: list[int] = []
    for cid in sorted(set(classes)):
        idx = [i for i in range(len(masks)) if classes[i] == cid]
        mine: list[int] = []
        for local in _stable_desc([confidences[i] for i in idx]):
            i = idx[local]
            dup = False
            for k in mine:
                inter = int(np.count_nonzero(masks[i] & masks[k]))
                if inter == 0:
                    continue
                union = int(np.count_nonzero(masks[i] | masks[k]))
                if union and inter / union > iou:
                    dup = True
                    break
            if not dup:
                mine.append(i)
        kept.extend(mine)
    return sorted(kept)


# ------------------------------------------------------------------ engines
#
# Each takes a (1, 3, S, S) float32 input and returns float32
# (boxes (Q, 4), logits (Q, C), masks (Q, h, w)): one image per call, as the
# results tab runs them -- the detector's scores move with the batch size.


class _InstanceOnnx:
    def __init__(self, path: Path, outputs: Sequence[str], *, providers: Sequence[str] | None = None,
                 session_options: Any = None) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), sess_options=session_options,
                                            providers=list(providers) if providers else None)
        self._input = self.session.get_inputs()[0].name
        self._outputs = list(outputs)

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        return [np.asarray(o, dtype=np.float32)[0] for o in self.session.run(self._outputs, {self._input: x})]


class _InstanceOpenVino:
    def __init__(self, path: Path, outputs: Sequence[str], *, device: str | None = None,
                 config: Mapping[str, Any] | None = None) -> None:
        import openvino as ov

        core = ov.Core()
        device = device or "CPU"
        if config is None:
            config = {"INFERENCE_PRECISION_HINT": "f32"} if device.split(".")[0] in ("CPU", "GPU") else {}
        self.compiled = core.compile_model(core.read_model(str(path)), device, dict(config))
        self._outputs = [self.compiled.output(name) for name in outputs]
        self._request = self.compiled.create_infer_request()

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        result = self._request.infer({0: x})
        return [np.array(result[o], dtype=np.float32)[0] for o in self._outputs]


class _InstanceCoreML:
    def __init__(self, path: Path, input_name: str, outputs: Sequence[str], *,
                 compute_units: str | None = None) -> None:
        if sys.platform != "darwin":
            raise RecipeError("a Core ML package runs on macOS (and iOS) only")
        import coremltools as ct

        units = (compute_units or "cpu_only").lower()
        if units not in ("cpu_only", "cpu_and_gpu", "cpu_and_ne", "all"):
            raise ValueError(f"compute_units must be cpu_only, cpu_and_gpu, cpu_and_ne or all, got {compute_units!r}")
        self.model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units.upper()))
        self._input = input_name
        self._outputs = list(outputs)

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        out = self.model.predict({self._input: x})
        return [np.asarray(out[name], dtype=np.float32)[0] for name in self._outputs]


_ENGINE_OPTIONS = {
    "onnx": ("providers", "session_options"),
    "openvino": ("device", "config"),
    "coreml": ("compute_units",),
}


def read_recipe(package: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(package)
    recipe_path = path / "inference_recipe.json" if path.is_dir() else path
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe.get("schema") != SCHEMA:
        raise RecipeError(f"{recipe_path} is not a Seg-Studio inference recipe")
    return recipe, recipe_path


class InstanceSegmenter:
    """An exported counting model and its recipe, ready to predict.

    Args:
        package: The package folder, or the path of its ``inference_recipe.json``.
        threshold: The score a detection needs, between 0 and 1; the recipe's (the run's own) when left out.
        min_confidence: The results tab's confidence: once the objects are made (stitched, merged, without
            duplicates), any whose score, rounded to four decimals, is below it is left out, as the tab leaves
            it out. The recipe's when left out; 0 keeps every object.
        providers, session_options: ONNX Runtime's, as for :class:`Segmenter`.
        device, config: OpenVINO's. Left out, the CPU in single precision.
        compute_units: Core ML's, ``"cpu_only"`` when left out.

    Only the options of the package's engine may be given.
    """

    def __init__(
        self,
        package: str | Path,
        *,
        threshold: float | None = None,
        min_confidence: float | None = None,
        providers: Sequence[str] | None = None,
        session_options: Any = None,
        device: str | None = None,
        config: Mapping[str, Any] | None = None,
        compute_units: str | None = None,
    ) -> None:
        self.recipe, recipe_path = read_recipe(package)
        if self.recipe.get("task") != TASK:
            raise RecipeError(f"{recipe_path} is a segmentation recipe; use Segmenter")
        if int(self.recipe.get("version", 0)) > SUPPORTED_INSTANCE_VERSION:
            raise RecipeError(f"recipe version {self.recipe.get('version')} is newer than this runtime "
                              f"({SUPPORTED_INSTANCE_VERSION}); update seg-inference-sdk")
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
        pre = self.recipe["preprocess"]
        if pre.get("resize") != "bilinear_antialias":
            raise RecipeError(f"resize {pre.get('resize')!r} is not one this runtime knows")
        if (self.recipe["tiling"].get("pad", "mirror") != "mirror"
                or float(self.recipe["decision"].get("mask_logit_threshold", 0.0)) != 0.0):
            raise RecipeError("the recipe asks for a padding or mask cut this runtime does not know")
        self.input_size = int(model["input_size"])
        self.divisor = float(pre["divisor"])
        self.mean = np.asarray(pre["mean"], dtype=np.float64).reshape(3, 1, 1)
        self.std = np.asarray(pre["std"], dtype=np.float64).reshape(3, 1, 1)
        tiling = self.recipe["tiling"]
        self.patch = int(tiling.get("patch_size") or 0)
        self.stride = int(tiling.get("stride") or 0)
        self.seam = float(tiling.get("seam_margin", 1.0))
        # Left out (or null) by an older export: those were calibrated on the
        # box. Anything else has to name a test, as the Swift and C# runtimes ask.
        seam_test = tiling.get("seam_test")
        self.seam_test = "box" if seam_test is None else seam_test
        if not isinstance(self.seam_test, str) or self.seam_test not in SEAM_TESTS:
            raise RecipeError(f"seam test {self.seam_test!r} is not one this runtime knows")
        span = tiling.get("object_span_px")
        self.stitch = bool(self.patch and span is not None and int(span) > self.patch - self.stride)
        self.fragment_share = float(tiling.get("fragment_share", 0.10))
        self.merge_iou = float(tiling.get("merge_iou", 0.7))
        dec = self.recipe["decision"]
        self.threshold = float(dec["threshold"] if threshold is None else threshold)
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.min_confidence = float(dec.get("min_confidence") or 0.0) if min_confidence is None else float(min_confidence)
        if not 0.0 <= self.min_confidence < 1.0:
            raise ValueError("min_confidence must be at least 0 and below 1")
        self.num_select = int(dec["num_select"])
        self.dedup_iou = float(self.recipe["dedup"]["iou"])
        self.class_of = {int(k): int(v) for k, v in self.recipe["category_to_class"].items()}
        self.default_class = int(self.recipe["default_class"])
        self.names = {int(c["id"]): str(c["name"]) for c in self.recipe.get("classes", [])}

        file = recipe_path.parent / model["file"]
        outs = model["outputs"]
        names = [outs["boxes"], outs["logits"], outs["masks"]]
        if self.format == "openvino":
            self.engine: Any = _InstanceOpenVino(file, names, device=device, config=config)
        elif self.format == "coreml":
            self.engine = _InstanceCoreML(file, model.get("input") or "input", names, compute_units=compute_units)
        else:
            self.engine = _InstanceOnnx(file, names, providers=providers, session_options=session_options)

    # ------------------------------------------------------------------ steps

    @staticmethod
    def _rgb(image: str | Path | np.ndarray | Any) -> np.ndarray:
        from PIL import Image

        if isinstance(image, (str, Path)):
            return np.asarray(Image.open(image).convert("RGB"))
        if isinstance(image, np.ndarray):
            arr = image if image.ndim == 3 else np.repeat(image[..., None], 3, axis=2)
            return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        return np.asarray(image.convert("RGB"))

    def network_input(self, rgb: np.ndarray) -> np.ndarray:
        """(1, 3, S, S) float32 from an (h, w, 3) uint8 view."""
        chw = rgb.transpose(2, 0, 1).astype(np.float64) / self.divisor
        resized = resize_bilinear_aa(chw, self.input_size, self.input_size)
        return ((resized - self.mean) / self.std).astype(np.float32)[None]

    def detect(self, rgb: np.ndarray, threshold: float) -> tuple[list[np.ndarray], list[float], list[int], list[list[float]]]:
        """One view through the network: masks at the view's size, scores, label columns
        and boxes (x0, y0, x1, y1) in the view's pixels, most confident pair first."""
        h, w = rgb.shape[:2]
        boxes, logits, mask_logits = self.engine(self.network_input(rgb))
        q, c = logits.shape
        scores = sigmoid(logits).reshape(-1)
        order = _stable_desc(scores.tolist())[:min(self.num_select, q * c)]
        masks: list[np.ndarray] = []
        confs: list[float] = []
        labels: list[int] = []
        rects: list[list[float]] = []
        for flat in order:
            score = float(scores[flat])
            if not score > threshold:
                continue
            query, label = divmod(flat, c)
            cx, cy, bw, bh = (float(v) for v in boxes[query])
            rect = [(cx - 0.5 * bw) * w, (cy - 0.5 * bh) * h, (cx + 0.5 * bw) * w, (cy + 0.5 * bh) * h]
            rect = [min(max(rect[0], 0.0), w), min(max(rect[1], 0.0), h),
                    min(max(rect[2], 0.0), w), min(max(rect[3], 0.0), h)]
            masks.append(upsample_mask_logits(mask_logits[query], h, w))
            confs.append(score)
            labels.append(label)
            rects.append(rect)
        return masks, confs, labels, rects

    def _tiled(self, rgb: np.ndarray, threshold: float) -> tuple[list[np.ndarray], list[float], list[int]]:
        H, W = rgb.shape[:2]
        p = self.patch
        masks: list[np.ndarray] = []
        confs: list[float] = []
        labels: list[int] = []
        clipped: list[bool] = []
        for y in tile_starts(H, p, self.stride):
            for x in tile_starts(W, p, self.stride):
                view = rgb[y:min(y + p, H), x:min(x + p, W)]
                if view.shape[0] != p or view.shape[1] != p:
                    view = mirror_pad_to(view, p)
                tile_masks, tile_confs, tile_labels, rects = self.detect(view, threshold)
                for m, conf, label, r in zip(tile_masks, tile_confs, tile_labels, rects):
                    if self.seam_test == "mask":
                        # The extent of the mask's own pixels, of which only the image's count.
                        r = _mask_box(m[:H - y, :W - x])
                        if r is None:
                            continue
                    x0, y0, x1, y1 = r[0] + x, r[1] + y, r[2] + x, r[3] + y
                    cut = ((x > 0 and x0 <= x + self.seam) or (y > 0 and y0 <= y + self.seam)
                           or (x + p < W and x1 >= x + p - self.seam) or (y + p < H and y1 >= y + p - self.seam))
                    if cut and not self.stitch:
                        continue
                    full = np.zeros((H, W), dtype=bool)
                    full[y:y + p, x:x + p] = m[:H - y, :W - x]
                    if not full.any():
                        continue
                    masks.append(full)
                    confs.append(conf)
                    labels.append(label)
                    clipped.append(cut)
        if self.stitch and masks:
            merged_m, merged_c, merged_l = [], [], []
            for group in merge_fragments(masks, labels, clipped, self.fragment_share):
                union = masks[group[0]].copy()
                for i in group[1:]:
                    union |= masks[i]
                best = group[0]
                for i in group[1:]:
                    if confs[i] > confs[best]:
                        best = i
                merged_m.append(union)
                merged_c.append(confs[best])
                merged_l.append(labels[best])
            masks, confs, labels = merged_m, merged_c, merged_l
        boxes = []
        for m in masks:
            b = _mask_box(m)
            boxes.append([float(v) for v in b])
        keep = merge_by_box(boxes, confs, labels, self.merge_iou)
        return [masks[i] for i in keep], [confs[i] for i in keep], [labels[i] for i in keep]

    def predict(self, image: str | Path | np.ndarray | Any, threshold: float | None = None) -> InstancePrediction:
        """The results tab's objects for one image, most confident first.

        ``threshold`` detects at another score than the recipe's (or the constructor's) for this call;
        :attr:`min_confidence` is applied to the objects at the end.
        """
        thr = self.threshold if threshold is None else float(threshold)
        if not 0.0 < thr < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        rgb = self._rgb(image)
        if self.patch > 0:
            masks, confs, labels = self._tiled(rgb, thr)
        else:
            masks, confs, labels, _ = self.detect(rgb, thr)
        classes = [self.class_of.get(label + 1) or self.default_class for label in labels]
        kept = dedup_by_mask(masks, confs, classes, self.dedup_iou)
        kept = sorted(kept, key=lambda i: -confs[i])
        if self.min_confidence > 0:
            # The results tab keeps what reaches its confidence as it stores the score: four decimals.
            kept = [i for i in kept if round(confs[i], 4) >= self.min_confidence]
        return InstancePrediction([
            Instance(class_id=classes[i], class_name=self.names.get(classes[i], f"class{classes[i]}"),
                     confidence=confs[i], mask=masks[i])
            for i in kept if masks[i].any()
        ])


def encode_rle(mask: np.ndarray) -> dict[str, Any]:
    """COCO uncompressed RLE of a (H, W) mask: column-major runs, starting with a zero run."""
    h, w = mask.shape
    flat = mask.astype(bool).flatten(order="F")
    counts: list[int] = []
    if flat.size:
        boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        counts = [int(c) for c in np.diff(np.concatenate(([0], boundaries, [flat.size])))]
        if flat[0]:
            counts.insert(0, 0)
    return {"size": [int(h), int(w)], "counts": counts}


__all__ = ["TASK", "INSTANCE_VERSION", "Instance", "InstancePrediction", "InstanceSegmenter",
           "encode_rle", "resize_bilinear_aa", "upsample_mask_logits", "mirror_pad_to", "tile_starts"]

