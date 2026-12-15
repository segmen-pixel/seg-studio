# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Contributors
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_DIR = str(_REPO_ROOT / "packages")
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from segcore.training.prediction_rules import (  # noqa: E402
    THRESHOLD_RULE_ARGMAX_CUT,
    THRESHOLD_RULE_FG_PROB,
    apply_border_background_to_prediction,
    apply_border_ignore_to_target,
    normalize_fg_threshold,
    normalize_threshold_rule,
    prediction_from_probs,
    scaled_border_ignore_px,
)


def test_normalize_fg_threshold():
    assert normalize_fg_threshold(None) is None
    assert normalize_fg_threshold(0.0) is None
    assert normalize_fg_threshold(0.6) == 0.6


def test_prediction_from_probs_applies_threshold():
    probs = np.array(
        [
            [[0.6, 0.3], [0.7, 0.1]],
            [[0.4, 0.7], [0.3, 0.9]],
        ],
        dtype=np.float32,
    )
    pred = prediction_from_probs(probs, fg_threshold=0.5)
    assert pred.tolist() == [[0, 1], [0, 1]]


def _weak_defect() -> np.ndarray:
    """Two classes, one row: foreground at 0.30, 0.45, 0.55 and 0.90."""
    fg = np.array([[0.30, 0.45, 0.55, 0.90]], dtype=np.float32)
    return np.stack([1.0 - fg, fg])


def test_a_rule_left_out_is_the_rule_every_older_run_was_calibrated_under():
    assert normalize_threshold_rule(None) == THRESHOLD_RULE_ARGMAX_CUT
    probs = _weak_defect()
    for thr in (None, 0.02, 0.25, 0.5, 0.8):
        assert np.array_equal(
            prediction_from_probs(probs, fg_threshold=thr),
            prediction_from_probs(probs, fg_threshold=thr, rule=THRESHOLD_RULE_ARGMAX_CUT),
        )


def test_argmax_cut_cannot_keep_a_defect_scored_under_the_argmax_point():
    # 0.02 is what a run's search stored when every threshold under the argmax
    # point tied: it has to go on meaning "the argmax", or every such run
    # would start marking everything above 0.02.
    probs = _weak_defect()
    assert prediction_from_probs(probs, fg_threshold=0.02).tolist() == [[0, 0, 1, 1]]
    assert prediction_from_probs(probs, fg_threshold=0.25).tolist() == [[0, 0, 1, 1]]
    assert prediction_from_probs(probs, fg_threshold=0.8).tolist() == [[0, 0, 0, 1]]


def test_fg_prob_moves_the_decision_both_ways():
    probs = _weak_defect()
    assert prediction_from_probs(probs, fg_threshold=0.25, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[1, 1, 1, 1]]
    assert prediction_from_probs(probs, fg_threshold=0.40, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[0, 1, 1, 1]]
    assert prediction_from_probs(probs, fg_threshold=0.80, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[0, 0, 0, 1]]
    # no threshold: both rules are the argmax
    assert prediction_from_probs(probs, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[0, 0, 1, 1]]


def test_fg_prob_gives_a_lifted_pixel_its_most_probable_foreground_class():
    # background 0.5 is the argmax; the foreground is split 0.2 / 0.3 and
    # sums to 0.5. Second pixel: a tie between the two foreground classes.
    probs = np.array([[[0.5, 0.5]], [[0.2, 0.25]], [[0.3, 0.25]]], dtype=np.float32)
    assert prediction_from_probs(probs, fg_threshold=0.4).tolist() == [[0, 0]]
    assert prediction_from_probs(probs, fg_threshold=0.4, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[2, 1]]
    # where a foreground class is already the argmax, the rule leaves it alone
    sure = np.array([[[0.1]], [[0.6]], [[0.3]]], dtype=np.float32)
    assert prediction_from_probs(sure, fg_threshold=0.4, rule=THRESHOLD_RULE_FG_PROB).tolist() == [[1]]


def test_fg_prob_agrees_with_argmax_cut_from_one_half_up_on_two_classes():
    rng = np.random.default_rng(0)
    fg = rng.random((1, 64, 64), dtype=np.float32)
    probs = np.concatenate([1.0 - fg, fg])
    for thr in (0.52, 0.6, 0.75, 0.9, 0.98):
        assert np.array_equal(
            prediction_from_probs(probs, fg_threshold=thr),
            prediction_from_probs(probs, fg_threshold=thr, rule=THRESHOLD_RULE_FG_PROB),
        )


def test_a_rule_this_version_does_not_know_is_an_error():
    import pytest

    with pytest.raises(ValueError, match="unknown threshold rule"):
        prediction_from_probs(_weak_defect(), fg_threshold=0.3, rule="margin")


def test_apply_border_ignore_to_target():
    target = np.zeros((5, 5), dtype=np.int64)
    result = apply_border_ignore_to_target(target, border_ignore_px=1, ignore_index=255)
    assert np.all(result[0, :] == 255)
    assert np.all(result[-1, :] == 255)
    assert np.all(result[:, 0] == 255)
    assert np.all(result[:, -1] == 255)
    assert result[2, 2] == 0


def test_apply_border_background_to_prediction():
    pred = np.ones((4, 4), dtype=np.int64)
    result = apply_border_background_to_prediction(pred, border_ignore_px=1)
    assert np.all(result[0, :] == 0)
    assert np.all(result[-1, :] == 0)
    assert np.all(result[:, 0] == 0)
    assert np.all(result[:, -1] == 0)
    assert result[1, 1] == 1


def test_scaled_border_ignore_px():
    assert scaled_border_ignore_px(0, 2) == 0
    assert scaled_border_ignore_px(3, 2) == 2
