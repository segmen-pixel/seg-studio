#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Make a counting model's Core ML package one that holds an ML program.

Seg-Studio writes a counting model's Core ML package with the model in the
neural network format, which coremltools writes on every system. On an iPhone
or a Mac that format computes in full precision on the CPU only. An ML program
keeps full precision on the GPU as well, and exported at FP16 it runs on the
Neural Engine; but coremltools writes one on macOS and Linux only. This script
is for a run trained where it cannot be written. Export the run's
"CoreML (Runtime)" package there, then, on a Mac or under Linux (WSL counts):

    python scripts/counting_mlprogram.py <package folder> \\
        --checkpoint <run folder>/rfdetr/checkpoint_best_total.pth \\
        [--precision fp32|fp16] [--out <folder>]

The checkpoint is converted by the conversion the export itself uses
(segcore.instseg.coreml_export). The result is a copy of the package with
``model.mlpackage`` in place of ``model.mlmodel``, and a recipe whose
``model`` and ``compute`` sections say so. The rest of the recipe, and the
self-check pictures if the package carries them, are taken over as they are:
the steps around the network are the same steps.

It needs torch, rfdetr and coremltools, which a Seg-Studio environment has.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

RECIPE = "inference_recipe.json"
TASK = "instance_segmentation"
ARCHITECTURE = "rf-detr-seg-"
#: What of the network the recipe and the checkpoint must agree on.
NETWORK_KEYS = ("input_size", "num_queries", "num_label_columns", "mask_size")

README = """Seg-Studio counting model for Core ML (ML program, computing in {precision})

model.mlpackage        the network, an ML program for iOS 18 and macOS 15 on: one
                       NCHW float32 view in; boxes, class logits and mask logits out
inference_recipe.json  everything applied around it: the tiles, the resize,
                       the threshold, the mask cut, merging and duplicate removal
{selfcheck}
Swift:   packages/seg-runtime-swift (InstanceSegmenter; iOS, iPadOS, macOS)
Python:  pip install "./packages/seg-sdk[coreml]"   (macOS)   (in a Seg-Studio checkout)
         from seg_sdk.runtime import InstanceSegmenter
         result = InstanceSegmenter("<this folder>").predict("image.png")

Converted from the run's checkpoint by scripts/counting_mlprogram.py.
The steps, for writing a runtime of your own: docs/onnx_runtime.md
"""

SELFCHECK = """selfcheck.json         the run's validation pictures in selfcheck/ and the results tab's
                       answers for them: a device runs them once to see that it
                       counts what the tab counted
"""


class PackageError(ValueError):
    """The package or the checkpoint is not what this script converts."""


def _segcore() -> None:
    """segcore from this checkout, when it is not installed."""
    try:
        import segcore  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "packages" / "segcore"))


def _refuse_links(package: Path) -> None:
    """Refuse a package holding a symbolic link.

    The package's files are copied into the new one, and a copy follows a link:
    a link in an unzipped package would put whatever it points at -- anywhere
    on this computer -- into a package meant to leave it. An exported package
    holds none.
    """
    for root, dirs, files in os.walk(package):
        for name in dirs + files:
            path = Path(root) / name
            if path.is_symlink() or getattr(os.path, "isjunction", lambda _p: False)(path):
                raise PackageError(f"{path} is a link; a package holds files only")


def _build(model_size: str, checkpoint: Path) -> Any:
    from segcore.instseg.train_rfdetr import build_model

    return build_model(model_size, pretrain_weights=str(checkpoint))


def convert_package(package: Path, checkpoint: Path, out: Path, precision: str | None = None, *,
                    build: Callable[[str, Path], Any] | None = None,
                    convert: Callable[..., dict] | None = None) -> dict[str, Any]:
    """Write at *out* the package at *package* with *checkpoint* as an ML program; returns the new recipe.

    *precision* is the package's own unless given. *build* (model size, checkpoint -> an rfdetr model)
    and *convert* (segcore's convert_rfdetr_to_coreml) are named so a test can stand in for them.
    """
    package, checkpoint, out = Path(package), Path(checkpoint), Path(out)
    try:
        recipe = json.loads((package / RECIPE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError(f"{package} holds no readable {RECIPE}: {exc}")
    model = recipe.get("model") if isinstance(recipe, dict) else None
    if not isinstance(model, dict) or recipe.get("task") != TASK:
        raise PackageError(f"{package} is not a counting model's package")
    if model.get("format") != "coreml":
        raise PackageError(f"the package is for {model.get('format')!r}; export the run's CoreML (Runtime) package")
    architecture = str(model.get("architecture") or "")
    if not architecture.startswith(ARCHITECTURE):
        raise PackageError(f"the recipe names the architecture {architecture!r}, not an RF-DETR-Seg size")
    precision = precision or str(model.get("precision") or "fp32")
    if precision not in ("fp32", "fp16"):
        raise PackageError(f"an ML program is exported at fp32 or fp16, not {precision}")
    if not checkpoint.is_file():
        raise PackageError(f"no checkpoint at {checkpoint}")
    if out.exists():
        raise PackageError(f"{out} is already there")
    _refuse_links(package)

    _segcore()
    from segcore.instseg.coreml_export import COMPUTE_UNITS, KIND_ML_PROGRAM, MODEL_FILES, model_facts

    if convert is None:
        from segcore.instseg.coreml_export import convert_rfdetr_to_coreml as convert
    rf = (build or _build)(architecture[len(ARCHITECTURE):], checkpoint)
    out.mkdir(parents=True)
    try:
        path = out / MODEL_FILES[KIND_ML_PROGRAM]
        network = convert(rf, path, precision=precision, kind=KIND_ML_PROGRAM,
                          metadata={"task": TASK, "converted_by": "scripts/counting_mlprogram.py"})
        differing = {key: (network.get(key), model.get(key)) for key in NETWORK_KEYS
                     if network.get(key) != model.get(key)}
        if differing:
            raise PackageError("the checkpoint is not this package's model: its network and the recipe differ in "
                               + ", ".join(f"{key} ({a} and {b})" for key, (a, b) in differing.items()))
        # Everything but the model it replaces, the recipe and the README, which are written anew.
        left_out = {str(model.get("file") or ""), RECIPE, "README.txt"}
        for entry in sorted(package.iterdir()):
            if entry.name in left_out:
                continue
            if entry.is_dir():
                shutil.copytree(entry, out / entry.name)
            else:
                shutil.copy2(entry, out / entry.name)
        model.update(file=path.name, precision=precision, **model_facts(path))
        recipe["compute"] = {"units": COMPUTE_UNITS[KIND_ML_PROGRAM, precision]}
        (out / RECIPE).write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
        has_selfcheck = isinstance(recipe.get("selfcheck"), dict) and (out / "selfcheck.json").is_file()
        (out / "README.txt").write_text(README.format(precision=precision.upper(),
                                                      selfcheck=SELFCHECK if has_selfcheck else ""), encoding="utf-8")
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)        # no half a package left behind
        raise
    return recipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("package", type=Path, help="the unzipped CoreML (Runtime) package of a counting run")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="the run's checkpoint: <run folder>/rfdetr/checkpoint_best_total.pth")
    parser.add_argument("--precision", choices=("fp32", "fp16"),
                        help="fp32 keeps full precision on the CPU and the GPU; fp16 computes in half "
                             "precision everywhere and runs on the Neural Engine. The package's own when left out")
    parser.add_argument("--out", type=Path, help="the folder to write; <package>_mlprogram_<precision> when left out")
    args = parser.parse_args(argv)
    package = args.package.resolve()
    try:
        precision = args.precision
        if precision is None:
            try:
                precision = str(json.loads((package / RECIPE).read_text(encoding="utf-8"))["model"]["precision"])
            except (OSError, ValueError, KeyError, TypeError):
                precision = "fp32"
        out = args.out or package.with_name(f"{package.name}_mlprogram_{precision}")
        recipe = convert_package(package, args.checkpoint, out, precision)
    except PackageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model = recipe["model"]
    print(f"{out}: {model['file']} ({model['precision']}), computes on {recipe['compute']['units']}, "
          f"weights {model['weights_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
