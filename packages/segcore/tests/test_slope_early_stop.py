# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Slope-based early stop and the monitoring subset floor (train_phase_eval)."""
import pytest

from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_eval import (
    _MONITOR_SUBSET_FLOOR,
    _SLOPE_CONFIRM_ROUNDS,
    _SLOPE_MIN_EPOCH,
    EvalState,
    early_stop_due,
    monitor_subset_size,
    slope_window,
    theil_sen_slope,
    update_slope_stop,
)

_REQUIRED = dict(
    input_size=[64, 64], output_stride=2, batch_size=2, lr=1e-3, ignore_index=255,
    normalize={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
)


def _rounds(last):
    """Epochs the trainer scores: every epoch up to 10, then every fifth."""
    return [e for e in range(1, last + 1) if e <= 10 or e % 5 == 0]


def _feed(f1_of, last, **cfg):
    """Feed one round per scored epoch; the counter after each, by epoch."""
    config = TrainConfig(**_REQUIRED, epochs=last, **cfg)
    state = EvalState()
    counters = {}
    for epoch in _rounds(last):
        update_slope_stop(state, config, epoch, f1_of(epoch))
        counters[epoch] = state.flat_slope_rounds
    return state, config, counters


def test_defaults():
    assert (_SLOPE_CONFIRM_ROUNDS, _SLOPE_MIN_EPOCH, _MONITOR_SUBSET_FLOOR) == (3, 40, 16)


@pytest.mark.parametrize(
    ("patience", "window"), [(15, 12), (25, 22), (8, 5), (7, 4), (1, 4)],
)
def test_slope_window(patience, window):
    assert slope_window(patience) == window


def test_theil_sen_slope_ignores_one_spike():
    xs = [10, 15, 20, 25, 30, 35]
    assert theil_sen_slope(xs, [0.1 * x for x in xs]) == pytest.approx(0.1)
    assert theil_sen_slope(xs, [0.50, 0.52, 0.54, 0.95, 0.58, 0.60]) == pytest.approx(0.004)
    assert theil_sen_slope(xs, [0.5] * 6) == 0.0


def test_nothing_is_judged_before_the_floor_epoch():
    # A flat run: the window of 12 rounds is full at epoch 15, but the first
    # verdict is at epoch 40.
    _, _, counters = _feed(lambda _e: 0.5, 60, early_stopping_patience=15)
    assert [counters[e] for e in (30, 35, 40, 45, 50, 55)] == [0, 0, 1, 2, 3, 4]


def test_one_spike_on_a_rising_run_counts_nothing():
    # Counting rounds since the raw best would stop this run at epoch 115:
    # the spike at epoch 40 is not beaten until epoch 155.
    _, _, counters = _feed(
        lambda e: 0.90 if e == 40 else 0.30 + 0.004 * e, 160, early_stopping_patience=15,
    )
    assert max(counters.values()) == 0


def test_a_run_that_starts_rising_again_resets_the_counter():
    # Flat to epoch 100, rising after it. The slope stays at zero while most
    # pairs in the window are level; with four rising rounds in the twelve
    # it turns positive.
    _, _, counters = _feed(
        lambda e: 0.5 if e <= 100 else 0.5 + 0.002 * (e - 100), 160, early_stopping_patience=15,
    )
    assert [counters[e] for e in (100, 105, 110, 115)] == [13, 14, 15, 16]
    assert all(counters[e] == 0 for e in range(120, 161, 5))


def test_patience_zero_keeps_the_history_and_counts_nothing():
    state, _, counters = _feed(lambda _e: 0.5, 80, early_stopping_patience=0)
    assert max(counters.values()) == 0
    assert len(state.monitor_f1_history) == len(_rounds(80))
    assert state.monitor_epoch_history == _rounds(80)


def test_min_epochs_holds_a_due_stop():
    config = TrainConfig(**_REQUIRED, epochs=80, early_stopping_patience=15, min_epochs=70)
    state = EvalState(flat_slope_rounds=5)
    assert not early_stop_due(state, config, 69)
    assert early_stop_due(state, config, 70)


@pytest.mark.parametrize(
    ("n_val", "expected"),
    [(0, 0), (5, 5), (16, 16), (17, 16), (30, 16), (256, 16), (257, 17), (800, 29)],
)
def test_monitor_subset_size(n_val, expected):
    assert monitor_subset_size(n_val) == expected
