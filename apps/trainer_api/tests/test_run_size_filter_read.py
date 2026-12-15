# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The run list carries the size filter training chose, beside the threshold.

train() stores inference_min_area in train_config.json and the results tab
fills its size filter from the run list. A 0 there is training's answer --
the filter off scored best -- not a missing one.
"""
from __future__ import annotations

import json

from app.routers.training_status import _read_run_optimization


def _read(tmp_path, **keys):
    (tmp_path / "train_config.json").write_text(json.dumps(keys), encoding="utf-8")
    return _read_run_optimization(tmp_path)


def test_the_size_filter_is_read_beside_the_threshold(tmp_path):
    *_, threshold, _mode, min_area = _read(tmp_path, inference_threshold=0.84, inference_min_area=80)
    assert (threshold, min_area) == (0.84, 80)


def test_zero_is_an_answer_and_absence_is_none(tmp_path):
    assert _read(tmp_path, inference_min_area=0)[-1] == 0
    assert _read(tmp_path, inference_threshold=0.5)[-1] is None


def test_a_run_without_a_config_has_none(tmp_path):
    assert _read_run_optimization(tmp_path)[-1] is None
