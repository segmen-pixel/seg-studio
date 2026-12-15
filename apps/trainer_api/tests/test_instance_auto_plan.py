# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""An instance run, and its preview, plan the patch and objects per canvas.

The run used to compose at a fixed 768 and four to eight objects whatever the
objects were. On photos filled by one part that cut the part at every seam;
the preview did not even use the patch, so it showed whole plates while the
run composed 768 crops.
"""
from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from app.core import instance_predict, instance_training


def _sources(n=8, size_hw=(240, 320), box_hw=(150, 200)):
    (h, w), (bh, bw) = size_hw, box_hw
    out = []
    for k in range(n):
        img = np.full((h, w, 3), 230 - k, np.uint8)
        fg = np.zeros((h, w), np.uint8)
        oy, ox = 10 + (k % 3), 12 + (k % 4)
        img[oy:oy + bh, ox:ox + bw] = (70, 120 + k, 190)
        fg[oy:oy + bh, ox:ox + bw] = 1
        out.append((f"item{k:03d}", img, fg))
    return out


@pytest.fixture
def big_parts(monkeypatch):
    monkeypatch.setattr(instance_training, "_load_sources", lambda pid, cids, log: _sources())
    monkeypatch.setattr(instance_training, "resolve_class_ids", lambda root, params: [1])
    monkeypatch.setattr(instance_training, "class_name_map", lambda root: {1: "part"})
    return "synthetic"


def test_the_preview_shows_the_planned_composition(big_parts):
    out = instance_predict.compose_preview_samples(big_parts, {"n_samples": 1})
    assert out["patch_auto"] is True
    assert out["patch_size"] is None
    assert (out["objects_min"], out["objects_max"]) == (1, 1)
    assert out["samples"][0]["n_instances"] == 1


def test_the_preview_keeps_an_explicit_patch(big_parts):
    out = instance_predict.compose_preview_samples(
        big_parts, {"n_samples": 1, "instance_patch_size": 512})
    assert out["patch_auto"] is False
    assert out["patch_size"] == 512


def test_the_run_composes_with_the_plan_and_says_so(big_parts, tmp_path):
    lines: list[str] = []
    stop = threading.Event()
    stop.set()  # compose, then return before the fine-tune
    instance_training.run_instance_phases(
        "synthetic", "run1", tmp_path, tmp_path / "train.log",
        {"instance_n_train": 4, "instance_n_val": 2}, stop, lines.append)
    stats = json.loads((tmp_path / "instseg_dataset" / "stats.json").read_text(encoding="utf-8"))
    assert stats["patch_size"] is None
    assert (stats["objects_min"], stats["objects_max"]) == (1, 1)
    log = "".join(lines)
    assert "patch size: auto" in log
    assert "patch size (auto): off" in log
    assert "objects per canvas (auto): 1-1" in log
    # The planned patch clears the object, so the too-small note stays quiet.
    assert "NOTE: the largest annotated object" not in log
