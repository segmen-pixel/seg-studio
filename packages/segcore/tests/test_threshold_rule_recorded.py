# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A run writes the rule beside the threshold it found.

The number in train_config.json is a different mask under each rule below 0.5,
and nothing in the number says which rule found it. So the run that searched
writes both, a chain hands both on, and a config that carries a threshold and
no rule keeps meaning what it meant before there were two.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from segcore.training.metrics_threshold import FG_PROB_THRESHOLD_FLOOR
from segcore.training.prediction_rules import THRESHOLD_RULE_ARGMAX_CUT, THRESHOLD_RULE_FG_PROB
from segcore.training.train import train
from segcore.training.train_config import TrainConfig

NORMALIZE = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def _prepared(root: Path) -> Path:
    prepared = root / "prepared"
    for sub in ("images", "masks", "splits"):
        (prepared / sub).mkdir(parents=True)
    rng = np.random.default_rng(20261119)
    ids = [f"t_{i:02d}" for i in range(6)]
    for i, stem in enumerate(ids):
        Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8), "RGB").save(prepared / "images" / f"{stem}.png")
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[4 + 4 * i : 24 + 4 * i, 3 + 3 * i : 23 + 3 * i] = 1
        Image.fromarray(mask, "L").save(prepared / "masks" / f"{stem}.png")
    (prepared / "splits" / "train.txt").write_text("\n".join(ids[:4]) + "\n")
    (prepared / "splits" / "val.txt").write_text("\n".join(ids[4:]) + "\n")
    return prepared


def _run(tmp_path: Path, inherited: dict | None = None, **overrides) -> tuple[dict, dict]:
    torch.manual_seed(7)
    np.random.seed(7)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "train_config.json").write_text(json.dumps(inherited or {}), encoding="utf-8")
    config = TrainConfig(
        input_size=[64, 64], output_stride=2, epochs=2, batch_size=2, lr=1e-3, ignore_index=255,
        normalize=NORMALIZE, arch="simpleunet", base_channels=8, patch_size=32, sw_stride=24,
        patches_per_image=2, fg_patch_prob=0.7, augment_enabled=False, auto_epochs=False,
        min_epochs=1, device="cpu", active_class_ids=[0, 1], **overrides,
    )
    train(_prepared(tmp_path), run_dir, 2, config, lambda s: None, lambda: False)
    read = lambda name: json.loads((run_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    return read("train_config.json"), read("metrics.json")


def test_a_new_run_searches_under_fg_prob_and_records_it(tmp_path):
    cfg, metrics = _run(tmp_path)
    assert cfg["threshold_rule"] == THRESHOLD_RULE_FG_PROB
    assert metrics["threshold_rule"] == THRESHOLD_RULE_FG_PROB
    assert cfg["inference_threshold"] == metrics["optimal_threshold"]
    assert cfg["inference_threshold"] >= FG_PROB_THRESHOLD_FLOOR
    assert min(p["threshold"] for p in metrics["f1_curve"]) == FG_PROB_THRESHOLD_FLOOR


def test_a_run_asked_for_argmax_cut_searches_and_records_as_before(tmp_path):
    cfg, metrics = _run(tmp_path, threshold_rule=THRESHOLD_RULE_ARGMAX_CUT)
    assert cfg["threshold_rule"] == THRESHOLD_RULE_ARGMAX_CUT
    assert metrics["threshold_rule"] == THRESHOLD_RULE_ARGMAX_CUT
    assert len(metrics["f1_curve"]) == 49
    assert cfg["inference_threshold"] == metrics["optimal_threshold"]


def test_a_chain_iteration_keeps_the_threshold_and_the_rule_it_inherited(tmp_path):
    # A chain started before there were two rules: a threshold, no rule. The
    # iteration searches under its own default and must not stamp that rule
    # onto a number it did not find.
    cfg, _metrics = _run(tmp_path, inherited={"inference_threshold": 0.66}, iterative_mode=True, iter_index=1)
    assert cfg["inference_threshold"] == 0.66
    assert "threshold_rule" not in cfg


def test_a_chain_iteration_keeps_an_inherited_fg_prob_pair(tmp_path):
    cfg, _metrics = _run(
        tmp_path, inherited={"inference_threshold": 0.3, "threshold_rule": THRESHOLD_RULE_FG_PROB},
        iterative_mode=True, iter_index=1, threshold_rule=THRESHOLD_RULE_ARGMAX_CUT,
    )
    assert cfg["inference_threshold"] == 0.3
    assert cfg["threshold_rule"] == THRESHOLD_RULE_FG_PROB


def test_the_default_is_the_rule_prediction_rules_calls_fg_prob():
    # train_config.py is loaded on its own by tools that must not import the
    # engine, so it spells the default instead of importing the name.
    config = TrainConfig(
        input_size=[64, 64], output_stride=2, epochs=1, batch_size=2, lr=1e-3, ignore_index=255, normalize=NORMALIZE,
    )
    assert config.threshold_rule == THRESHOLD_RULE_FG_PROB


def test_a_rule_this_version_does_not_know_stops_the_run_before_it_starts(tmp_path):
    import pytest

    config = TrainConfig(
        input_size=[64, 64], output_stride=2, epochs=1, batch_size=2, lr=1e-3, ignore_index=255,
        normalize=NORMALIZE, threshold_rule="margin",
    )
    # nothing has been prepared: the name is refused before the data is looked at
    with pytest.raises(ValueError, match="unknown threshold rule"):
        train(tmp_path / "no-such-prepared", tmp_path / "no-such-run", 2, config, lambda s: None, lambda: False)
