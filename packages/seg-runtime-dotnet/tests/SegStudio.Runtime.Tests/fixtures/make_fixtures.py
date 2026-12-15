# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Write the C# runtime's test fixtures from the Python runtime, which test_runtime_parity holds to the app.

A small random network exported to ONNX with its recipe (a suppressed class, a threshold that bites, a size
filter that removes something), an odd-sized image, and what seg_sdk.runtime makes of it; OpenCV's nearest
resize and Pillow's Lanczos resize on a few sizes; the decision step under each threshold rule. openvino/ holds the same network as OpenVINO IR with the
same recipe; the threshold sits in a gap between pixels wide enough that another engine's last bits cannot
move a pixel across it. Run from the seg-studio tree with the app's environment, with openvino installed:

    python packages/seg-runtime-dotnet/tests/SegStudio.Runtime.Tests/fixtures/make_fixtures.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[4]
sys.path[:0] = [str(TREE / "packages" / "segcore"), str(TREE / "apps" / "trainer_api"), str(TREE / "packages" / "seg-sdk")]

from seg_sdk.runtime import Segmenter  # noqa: E402

from app.core.inference_recipe import build_inference_recipe  # noqa: E402
from app.core.openvino_backend import export_openvino_model  # noqa: E402
from app.core.ort_infra import _export_onnx_model  # noqa: E402
from segcore.training.model import build_model  # noqa: E402

PATCH, STRIDE, OS, C = 32, 16, 2, 3


def gap_threshold(fg: np.ndarray, q: float = 0.6) -> tuple[float, float]:
    """The middle of the widest gap between foreground probabilities near the q quantile, and its width."""
    v = np.sort(fg.ravel())
    lo, hi = int(len(v) * (q - 0.05)), int(len(v) * (q + 0.05))
    gaps = np.diff(v[lo:hi])
    k = int(np.argmax(gaps))
    return float((v[lo + k] + v[lo + k + 1]) / 2), float(gaps[k])


def write_decide_rules(out: Path) -> None:
    """decide_rules.json: the decision step alone, under each threshold rule, as segcore decides it.

    Three classes, so a pixel the argmax gave to the background has a foreground class to take; four
    thresholds, two of them under the argmax point; no pixel within 1e-4 of a threshold, so single
    precision cannot move one across it.
    """
    from segcore.training.prediction_rules import THRESHOLD_RULES, prediction_from_probs

    probs = np.random.default_rng(11).dirichlet([1.0, 1.0, 1.0], size=(6, 8)).transpose(2, 0, 1).astype("float32")
    fg = probs.sum(axis=0) - probs[0]
    cases = []
    for threshold in (0.2, 0.35, 0.5, 0.8):
        assert np.abs(fg - np.float32(threshold)).min() > 1e-4, threshold
        for rule in THRESHOLD_RULES:
            decided = prediction_from_probs(probs, fg_threshold=threshold, rule=rule)
            cases.append({"threshold": threshold, "rule": rule, "expected": decided.astype(int).ravel().tolist()})
    assert any(a["expected"] != b["expected"] for a, b in zip(cases[::2], cases[1::2])), "the rules never differ"
    out.write_text(json.dumps({"classes": 3, "height": 6, "width": 8, "background": 0,
                               "probs": [float(v) for v in probs.ravel()], "cases": cases}), encoding="utf-8")


def main() -> None:
    torch.manual_seed(0)
    model = build_model("simpleunet", num_classes=C, output_stride=OS, base_channels=8)
    torch.save(model.state_dict(), HERE / "model.pt")
    (HERE / "train_config.json").write_text(json.dumps({
        "patch_size": PATCH, "sw_stride": STRIDE, "output_stride": OS, "num_classes": C,
        "arch": "simpleunet", "base_channels": 8, "input_size": [64, 64],
        "active_class_ids": [0, 1], "inference_threshold": 0.05,
    }), encoding="utf-8")
    (HERE / "classes.json").write_text(json.dumps({"version": 1, "classes": [
        {"id": 0, "name": "background", "color": [0, 0, 0]},
        {"id": 1, "name": "scratch", "color": [213, 94, 0]},
        {"id": 2, "name": "dent", "color": [240, 228, 66]},
    ]}), encoding="utf-8")
    try:
        _export_onnx_model(HERE, HERE / "model.pt", HERE / "model.onnx", num_classes=C, run_output_stride=OS,
                           run_base_channels=8, run_arch="simpleunet", infer_w=64, infer_h=64)
        rng = np.random.default_rng(7)
        image = cv2.GaussianBlur((rng.random((90, 130, 3)) * 255).astype(np.uint8), (0, 0), 3)
        Image.fromarray(image).save(HERE / "image.png")

        (HERE / "inference_recipe.json").write_text(json.dumps(build_inference_recipe("unused", HERE)), encoding="utf-8")
        probs = Segmenter(HERE, providers=["CPUExecutionProvider"]).predict(image).probs
        threshold, gap = gap_threshold(probs.sum(axis=0) - probs[0])
        assert gap > 1e-4, gap
        unfiltered = Segmenter(HERE, providers=["CPUExecutionProvider"])
        unfiltered.recipe["decision"]["threshold"] = threshold
        mask0 = unfiltered.predict(image).mask
        n, _, stats, _ = cv2.connectedComponentsWithStats((mask0 == 1).astype(np.uint8), connectivity=4)
        min_area = int(np.median(stats[1:, cv2.CC_STAT_AREA])) + 1
        recipe = build_inference_recipe("unused", HERE, threshold=threshold, min_area=min_area)
        (HERE / "inference_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")

        result = Segmenter(HERE, providers=["CPUExecutionProvider"]).predict(image)
        assert {0, 1} <= set(np.unique(result.mask).tolist()) and (result.mask != mask0).any()
        Image.fromarray(result.mask).save(HERE / "expected_mask.png")
        result.probs.astype("<f4").tofile(HERE / "expected_probs.bin")
        (HERE / "expected.json").write_text(json.dumps({
            "probs_shape": list(result.probs.shape), "threshold": threshold, "min_area": min_area,
        }, indent=2), encoding="utf-8")

        # The app's OpenVINO export of the same run, as a package of its own.
        ov_dir = HERE / "openvino"
        xml = export_openvino_model(HERE, HERE / "model.pt", "fp32")
        for f in (xml, xml.with_suffix(".bin")):
            shutil.copy2(f, ov_dir / f.name)
        shutil.rmtree(xml.parent)
        ov_recipe = build_inference_recipe("unused", HERE, threshold=threshold, min_area=min_area, model_format="openvino")
        (ov_dir / "inference_recipe.json").write_text(json.dumps(ov_recipe, indent=2), encoding="utf-8")
        got = Segmenter(ov_dir).predict(image)
        assert np.abs(got.probs - result.probs).max() <= 1e-5 and (got.mask == result.mask).all()

        cases = []
        for (sh, sw), (dh, dw) in (((45, 65), (90, 130)), ((45, 65), (91, 131)), ((7, 5), (23, 17)), ((40, 40), (13, 29))):
            src = np.random.default_rng(sh * dw).integers(0, 4, size=(sh, sw), dtype=np.uint8)
            dst = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_NEAREST)
            cases.append({"src": src.tolist(), "dst": dst.tolist()})
        (HERE / "nearest.json").write_text(json.dumps(cases), encoding="utf-8")

        lanczos = []
        for w, h in ((61, 47), (200, 140), (130, 90)):
            out = np.asarray(Image.fromarray(image).resize((w, h), Image.LANCZOS))
            name = f"lanczos_{w}x{h}.png"
            Image.fromarray(out).save(HERE / name)
            lanczos.append({"width": w, "height": h, "file": name})
        (HERE / "lanczos.json").write_text(json.dumps(lanczos), encoding="utf-8")
        write_decide_rules(HERE / "decide_rules.json")
    finally:
        for f in ("model.pt", "train_config.json", "classes.json"):
            (HERE / f).unlink(missing_ok=True)
    print("fixtures written to", HERE)


if __name__ == "__main__":
    main()
