# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Unit tests for metrics_threshold (extracted in the pre-OSS refactor)."""
from __future__ import annotations

import numpy as np

from segcore.training.metrics_threshold import (
    FG_PROB_THRESHOLD_FLOOR,
    THRESHOLD_CANDIDATES,
    build_f1_curve,
    find_optimal_threshold,
    threshold_candidates,
)
from segcore.training.prediction_rules import THRESHOLD_RULE_ARGMAX_CUT, THRESHOLD_RULE_FG_PROB


def _stats(tp1: float, fp1: float, fn1: float):
    """Per-class TP/FP/FN arrays for 2 classes (background + class 1)."""
    tp = np.array([0.0, tp1])
    fp = np.array([0.0, fp1])
    fn = np.array([0.0, fn1])
    return tp, fp, fn


def test_threshold_candidates_shape():
    assert THRESHOLD_CANDIDATES[0] == 0.02
    assert THRESHOLD_CANDIDATES[-1] == 0.98
    assert len(THRESHOLD_CANDIDATES) == 49


def test_find_optimal_threshold_picks_best_f1():
    per_t = {
        0.2: _stats(50, 50, 0),   # F1 = 2*50/(100+50+0) ~ 0.667
        0.5: _stats(45, 5, 5),    # F1 = 90/100 = 0.9  <- best
        0.8: _stats(20, 0, 30),   # F1 = 40/70 ~ 0.571
    }
    best_t, best_f1 = find_optimal_threshold(per_t, num_classes=2, ignore_index=255)
    assert best_t == 0.5
    assert abs(best_f1 - 0.9) < 1e-9


def test_the_search_under_fg_prob_starts_at_the_floor():
    assert threshold_candidates() is THRESHOLD_CANDIDATES
    assert threshold_candidates(THRESHOLD_RULE_ARGMAX_CUT) is THRESHOLD_CANDIDATES
    grid = threshold_candidates(THRESHOLD_RULE_FG_PROB)
    assert grid[0] == FG_PROB_THRESHOLD_FLOOR == 0.5
    assert grid[-1] == 0.98
    assert len(grid) == 25
    assert set(grid) <= set(THRESHOLD_CANDIDATES)


def test_a_tie_under_argmax_cut_still_goes_to_the_lowest_threshold():
    # Every threshold under the argmax point ties under this rule, and the
    # lowest of them is what existing runs store.
    same = _stats(45, 5, 5)
    per_t = {0.02: same, 0.26: same, 0.5: same, 0.8: _stats(20, 0, 30)}
    assert find_optimal_threshold(per_t, num_classes=2, ignore_index=255)[0] == 0.02
    assert find_optimal_threshold(per_t, 2, 255, rule=THRESHOLD_RULE_ARGMAX_CUT)[0] == 0.02


def test_a_tie_over_the_thresholds_the_search_tries_under_fg_prob_goes_to_one_half():
    same = _stats(45, 5, 5)
    per_t = dict.fromkeys(threshold_candidates(THRESHOLD_RULE_FG_PROB), same)
    assert find_optimal_threshold(per_t, 2, 255, rule=THRESHOLD_RULE_FG_PROB) == (0.5, 0.9)


def test_a_tie_under_fg_prob_goes_to_the_threshold_nearest_one_half():
    # The tie-break itself, on whatever thresholds a curve holds: it also
    # places the "balanced" point of a stored curve (build_operating_points).
    same = _stats(45, 5, 5)
    worse = _stats(20, 0, 30)
    below = {0.2: same, 0.3: same, 0.8: worse}
    assert find_optimal_threshold(below, 2, 255, rule=THRESHOLD_RULE_FG_PROB) == (0.3, 0.9)
    # 0.48 and 0.52 are equally near: the higher, which marks less
    around = {0.2: same, 0.48: same, 0.52: same, 0.8: worse}
    assert find_optimal_threshold(around, 2, 255, rule=THRESHOLD_RULE_FG_PROB)[0] == 0.52


def test_the_search_under_fg_prob_follows_the_score_above_one_half():
    per_t = {
        0.5: _stats(76, 60, 24),   # F1 152 / 236 ~ 0.644
        0.74: _stats(70, 10, 30),  # F1 140 / 180 ~ 0.778  <- best
        0.9: _stats(20, 0, 80),    # F1 40 / 120 ~ 0.333
    }
    best_t, best_f1 = find_optimal_threshold(per_t, 2, 255, rule=THRESHOLD_RULE_FG_PROB)
    assert best_t == 0.74
    assert abs(best_f1 - 140 / 180) < 1e-9


def test_build_f1_curve_is_sorted_and_complete():
    per_t = {
        0.5: _stats(45, 5, 5),
        0.2: _stats(50, 50, 0),
        0.8: _stats(20, 0, 30),
    }
    curve = build_f1_curve(per_t, num_classes=2, ignore_index=255)
    assert [p["threshold"] for p in curve] == [0.2, 0.5, 0.8]
    assert abs(curve[1]["f1"] - 0.9) < 1e-9


def test_reexport_from_metrics_is_same_object():
    from segcore.training import metrics, metrics_threshold

    assert metrics.find_optimal_threshold is metrics_threshold.find_optimal_threshold
    assert metrics.THRESHOLD_CANDIDATES is metrics_threshold.THRESHOLD_CANDIDATES
