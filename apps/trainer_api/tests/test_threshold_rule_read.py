# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The app reads a run's threshold rule beside its threshold.

A run that names no rule was calibrated under ``argmax_cut``; reading it any
other way would turn the 0.02 such runs carry into a mask of everything above
0.02. A name this version does not know is refused.
"""
from __future__ import annotations

import json

import pytest

from app.core.run_config import _load_run_inference_threshold, _load_run_threshold_rule


def _run(tmp_path, cfg):
    if cfg is not None:
        (tmp_path / "train_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tmp_path


def test_a_run_that_names_no_rule_is_read_as_argmax_cut(tmp_path):
    assert _load_run_threshold_rule(_run(tmp_path, None)) == "argmax_cut"                       # no config at all
    run = _run(tmp_path, {"inference_threshold": 0.02})
    assert _load_run_threshold_rule(run) == "argmax_cut"
    assert _load_run_inference_threshold(run) == 0.02


def test_a_run_that_names_fg_prob_is_read_as_fg_prob(tmp_path):
    run = _run(tmp_path, {"inference_threshold": 0.26, "threshold_rule": "fg_prob"})
    assert _load_run_threshold_rule(run) == "fg_prob"
    assert _load_run_inference_threshold(run) == 0.26


def test_a_config_that_cannot_be_read_is_read_as_no_rule(tmp_path):
    (tmp_path / "train_config.json").write_text("{not json", encoding="utf-8")
    assert _load_run_threshold_rule(tmp_path) == "argmax_cut"


def test_a_rule_this_version_does_not_know_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown threshold rule"):
        _load_run_threshold_rule(_run(tmp_path, {"inference_threshold": 0.3, "threshold_rule": "margin"}))
