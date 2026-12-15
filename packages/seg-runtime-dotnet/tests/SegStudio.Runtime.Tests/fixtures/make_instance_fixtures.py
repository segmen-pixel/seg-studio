# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Write the counting-model fixtures (instance/) of the C# and Swift runtimes, from the Python runtime.

A small fixed "detector" with RF-DETR-Seg's inputs and outputs -- one (1, 3, 64, 64) view in; boxes (cx, cy,
w, h), class logits and 16 x 16 mask logits for eight queries out -- as an ONNX graph, OpenVINO IR (for C#)
and a Core ML model (for Swift); three recipes (the whole frame, tiles, tiles with seam stitching); two
images, one larger than a tile and one smaller, as Pillow reads them; and seg_sdk.runtime.InstanceSegmenter's
objects for each. Also the network input the runtime builds for each image (the resize) and a mask cut at
three sizes, for the steps on their own. test_instance_runtime_steps holds the Python runtime to the app.

Run from the seg-studio tree with the app's environment (torch, onnx, openvino, coremltools):

    python packages/seg-runtime-dotnet/tests/SegStudio.Runtime.Tests/fixtures/make_instance_fixtures.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[4]
OUTS = [HERE / "instance", TREE / "packages" / "seg-runtime-swift" / "Tests" / "SegStudioRuntimeTests" / "Fixtures" / "instance"]
sys.path[:0] = [str(TREE / "packages" / "seg-sdk"), str(TREE / "packages" / "segcore")]

from seg_sdk.instance_runtime import InstanceSegmenter, encode_rle, upsample_mask_logits  # noqa: E402

S, Q, C, HM = 64, 8, 3, 16
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class TinyDetector(torch.nn.Module):
    """Fixed weights; each query's mask is a mix of the pooled colour planes, its class logits follow the mask."""

    def __init__(self) -> None:
        super().__init__()
        rng = np.random.default_rng(7)
        self.register_buffer("w", torch.from_numpy(rng.normal(size=(Q, 3)).astype(np.float32)))
        self.register_buffer("b", torch.from_numpy(rng.normal(size=(Q,)).astype(np.float32)))
        self.register_buffer("a", torch.from_numpy(rng.normal(size=(Q, C)).astype(np.float32)))
        self.register_buffer("lin", torch.linspace(-0.5, 0.5, C))
        g = (torch.arange(HM, dtype=torch.float32) + 0.5) / HM
        self.register_buffer("gx", g[None, :].expand(HM, HM).contiguous())
        self.register_buffer("gy", g[:, None].expand(HM, HM).contiguous())

    def forward(self, x):
        pooled = F.avg_pool2d(x, S // HM)
        masks = (torch.einsum("qc,bchw->bqhw", self.w, pooled) + self.b[None, :, None, None]) * 2
        logits = 2.5 * torch.tanh(masks.mean(dim=(2, 3))[..., None] * self.a[None]) + self.lin
        pos = torch.sigmoid(masks)
        total = pos.sum(dim=(2, 3)) + 1e-6
        cx = (pos * self.gx).sum(dim=(2, 3)) / total
        cy = (pos * self.gy).sum(dim=(2, 3)) / total
        side = torch.sqrt(total / (HM * HM))
        boxes = torch.stack([cx, cy, side, side], dim=-1)
        return boxes, logits, masks


def recipe(fmt: str, file: str, patch: int, span: int | None, seam_test: str | None = None) -> dict:
    tiling = {"seam_test": seam_test} if seam_test else {}      # left out, as recipes made before the key leave it
    return {
        "schema": "seg-studio/inference-recipe", "version": 4 if seam_test == "mask" else 3,
        "task": "instance_segmentation",
        "model": {"file": file, "format": fmt, "precision": "fp32", "input": "input",
                  "outputs": {"boxes": "dets", "logits": "labels", "masks": "masks"}, "layout": "NCHW",
                  "channels": 3, "input_size": S, "num_queries": Q, "num_label_columns": C, "mask_size": HM},
        "preprocess": {"color_order": "RGB", "divisor": 255.0, "resize": "bilinear_antialias", "mean": MEAN, "std": STD},
        "tiling": {"patch_size": patch, "stride": patch * 3 // 4 if patch else 0, "pad": "mirror", "seam_margin": 1.0,
                   "object_span_px": span, "fragment_share": 0.1, "merge_iou": 0.5, **tiling},
        "decision": {"threshold": 0.4, "num_select": 20, "mask_logit_threshold": 0.0},
        "dedup": {"iou": 0.5},
        "category_to_class": {"1": 4, "2": 5},
        "default_class": 4,
        "classes": [{"id": 4, "name": "screw", "color": [213, 94, 0]}, {"id": 5, "name": "nut", "color": [0, 114, 178]}],
    }


# The first three name no seam test and ask the network's box; the last two ask the mask's own extent.
CASES = {"whole": (0, None, None), "tiled": (64, None, None), "stitched": (64, 60, None),
         "tiled_mask": (64, None, "mask"), "stitched_mask": (64, 60, "mask")}


def images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:110, 0:150]
    scene = np.stack([(xx * 1.7) % 255, (yy * 2.3) % 255, (xx + yy) % 255], axis=2)
    scene = np.clip(scene + rng.normal(0, 25, scene.shape), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:30, 0:40]
    small = np.stack([(xx * 6) % 255, (yy * 8) % 255, (xx * yy) % 255], axis=2).astype(np.uint8)
    return {"scene": scene, "small": small}


def main() -> None:
    work = HERE / "_instance_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    net = TinyDetector().eval()
    x = torch.zeros(1, 3, S, S)
    torch.onnx.export(net, x, str(work / "model.onnx"), input_names=["input"], output_names=["dets", "labels", "masks"],
                      opset_version=17, dynamo=False)
    import openvino as ov
    ov.save_model(ov.convert_model(str(work / "model.onnx")), str(work / "model.xml"), compress_to_fp16=False)
    import coremltools as ct
    traced = torch.jit.trace(net, x)
    ml = ct.convert(traced, convert_to="neuralnetwork", inputs=[ct.TensorType(name="input", shape=(1, 3, S, S))])
    spec = ml.get_spec()
    for out, name in zip(list(spec.description.output), ["dets", "labels", "masks"]):
        ct.utils.rename_feature(spec, out.name, name)
    ct.models.MLModel(spec).save(str(work / "model.mlmodel"))

    imgs = images()
    expected: dict[str, dict] = {}
    for case, (patch, span, seam_test) in CASES.items():
        for suffix, fmt, file in (("", "onnx", "model.onnx"), ("_openvino", "openvino", "model.xml"),
                                  ("_coreml", "coreml", "model.mlmodel")):
            (work / f"recipe_{case}{suffix}.json").write_text(
                json.dumps(recipe(fmt, file, patch, span, seam_test), indent=1), encoding="utf-8")
        seg = InstanceSegmenter(work / f"recipe_{case}.json")
        for name, img in imgs.items():
            result = seg.predict(img)
            expected[f"{case}/{name}"] = {"instances": [
                {"class_id": i.class_id, "class_name": i.class_name, "confidence": i.confidence, "area": i.area,
                 "bbox": list(i.bbox), "rle": encode_rle(i.mask)["counts"]} for i in result.instances]}
            print(case, name, [(i.class_id, round(i.confidence, 4), i.area) for i in result.instances])
    seg = InstanceSegmenter(work / "recipe_whole.json")
    for name, img in imgs.items():
        Image.fromarray(img).save(work / f"{name}.png")
        (work / f"{name}_rgb.bin").write_bytes(np.ascontiguousarray(img).tobytes())
        (work / f"{name}_input.bin").write_bytes(seg.network_input(img).astype("<f4").tobytes())
    logits = (np.random.default_rng(5).normal(size=(HM, HM)) * 4).astype(np.float32)
    (work / "mask_logits.bin").write_bytes(logits.astype("<f4").tobytes())
    cuts = {f"{h}x{w}": encode_rle(upsample_mask_logits(logits, h, w))["counts"] for h, w in ((110, 150), (64, 64), (30, 40))}
    (work / "expected.json").write_text(json.dumps({"size": {k: list(v.shape) for k, v in imgs.items()},
                                                    "objects": expected, "mask_cuts": cuts}), encoding="utf-8")
    for a, b in (("tiled", "tiled_mask"), ("stitched", "stitched_mask")):
        # Else a runtime that asked the box of every recipe would pass the mask cases too.
        assert expected[f"{a}/scene"] != expected[f"{b}/scene"], f"{a} and {b} find the same objects in the scene"
    for out in OUTS:
        swift = out != OUTS[0]
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for f in work.iterdir():
            engine = ("coreml" if f.suffix == ".mlmodel" or "coreml" in f.name else
                      "openvino" if f.name in ("model.xml", "model.bin") or "openvino" in f.name else
                      "onnx" if f.suffix == ".onnx" or f.name.startswith("recipe_") else None)
            # C# runs the ONNX and OpenVINO networks, Swift the Core ML one; the rest is shared.
            if engine and (engine == "coreml") != swift:
                continue
            shutil.copy2(f, out / f.name)
        print("wrote", out, len(list(out.iterdir())), "files")
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
