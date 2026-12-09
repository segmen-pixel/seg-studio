# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The per-image pass reads the split files one name per line.

A split file holds one image name per line, and a name may contain spaces
("part 01 top"). The pass cut the file at every whitespace instead, so such
a name arrived as fragments that match no image: every image was skipped,
the run still finished as completed, and the Results tab, the saved
predictions and everything calibrated from them came out empty. The only
trace was a "0/N images" line in the log.

Two angles, because the failure is silent: the names handed to the
evaluator are whole, and a run over real files with such names writes its
metrics and its predictions.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from segcore.training import train_finalize
from segcore.training.layout import PRED_DIRNAME
from segcore.training.model import build_model
from segcore.training.train_finalize import run_per_image_and_iterative

NORMALIZE = {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}

# Spaces inside a name, two in a row, a full-width one, and a name without
# any -- the last is the only one the whitespace cut left intact.
SPLITS = {
    "train": ["part 01 top", "plain"],
    "val": ["lot 7  b", "lot\u3000a"],
    "test": ["ng 3 (retake)"],
}
EXPECTED = {stem: name for name, stems in SPLITS.items() for stem in stems}


class _Config:
    patch_size = 16
    output_stride = 4
    ignore_index = 255
    normalize = NORMALIZE


class _ImageSource:
    """Truthy stand-in for train_ds.image_source."""


class _TrainDS:
    image_source = _ImageSource()


def _write_splits(prepared, newline="\n"):
    splits = prepared / "splits"
    splits.mkdir()
    for name, stems in SPLITS.items():
        # No trailing newline: that is how dataset preparation writes them.
        (splits / f"{name}.txt").write_bytes(newline.join(stems).encode("utf-8"))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_evaluator_is_handed_whole_names(tmp_path, monkeypatch, newline):
    _write_splits(tmp_path, newline)
    captured: dict = {}

    def probe(model, image_source, masks_dir, split_map, *args, **kwargs):
        captured["split_map"] = dict(split_map)
        return {}

    monkeypatch.setattr(train_finalize, "compute_per_image_metrics_sw", probe)
    logs: list[str] = []
    run_per_image_and_iterative(
        None, _Config(), tmp_path, tmp_path, 2, "cpu",
        [0, 1], None, _TrainDS(), None, None, None, logs.append,
    )
    assert not [line for line in logs if "WARN" in line], logs
    assert captured["split_map"] == EXPECTED


@pytest.fixture
def prepared(tmp_path):
    """A prepared dir, descriptor and all, whose image names contain spaces."""
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    rng = np.random.default_rng(0)
    for stem in EXPECTED:
        Image.fromarray(
            rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(images / f"{stem}.png")
        Image.fromarray(
            np.zeros((16, 16), dtype=np.uint8)).save(masks / f"{stem}.png")
    (tmp_path / "dataset.json").write_text(json.dumps({
        "schema": 1,
        "images_layout": "prepared_images",
        "images_dir": "images",
        "masks_dir": "masks",
        "splits_dir": "splits",
        "image_format": "png",
        "stats_schema": 1,
        "generated_at": "2026-01-01T00:00:00Z",
        "items": {stem: {"file": f"{stem}.png"} for stem in EXPECTED},
    }), encoding="utf-8")
    _write_splits(tmp_path)
    return tmp_path


def test_a_run_over_names_with_spaces_writes_its_metrics(prepared):
    run_dir = prepared / "run"
    run_dir.mkdir()
    model = build_model("simpleunet", num_classes=2, output_stride=4, base_channels=8)
    model.eval()
    logs: list[str] = []
    # No train_ds: the pass resolves the images from the descriptor itself,
    # and the real evaluator runs.
    run_per_image_and_iterative(
        model, _Config(), prepared, run_dir, 2, "cpu",
        [0, 1], None, None, None, None, None, logs.append,
    )
    assert not [line for line in logs if "WARN" in line], logs
    assert any(f"{len(EXPECTED)}/{len(EXPECTED)} images" in line for line in logs), logs
    saved = json.loads((run_dir / "per_image_metrics.json").read_text(encoding="utf-8"))
    assert {stem: entry["split"] for stem, entry in saved.items()} == EXPECTED
    for stem in EXPECTED:
        assert (run_dir / PRED_DIRNAME / f"{stem}.png").exists(), stem
