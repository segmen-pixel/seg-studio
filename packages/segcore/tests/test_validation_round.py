# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""run_validation_round with the evaluator stubbed, as the training loop
drives it: which epochs are scored, which weights land in model.pt, and
when the loop stops (train_phase_eval.early_stop_due).

The model's one weight is set to the epoch number before each round, so
model.pt says which epoch it was saved at.
"""
import torch

from segcore.training import train_phase_eval
from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_eval import EvalState, early_stop_due, run_validation_round

_REQUIRED = dict(
    input_size=[64, 64], output_stride=2, batch_size=2, lr=1e-3, ignore_index=255,
    normalize={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
)


def _replay(monkeypatch, tmp_path, f1_of, epochs, **cfg):
    config = TrainConfig(**_REQUIRED, epochs=epochs, **cfg)
    model = torch.nn.Linear(1, 1, bias=False)
    scored = []
    now = {"epoch": 0}

    def fake_eval(*_a, **_k):
        scored.append(now["epoch"])
        f1 = f1_of(now["epoch"])
        return f1, f1, {}, {}, {}, {}, None, None

    monkeypatch.setattr(train_phase_eval, "evaluate_loader", fake_eval)
    state = EvalState()
    stopped_at = None
    for epoch in range(1, epochs + 1):
        now["epoch"] = epoch
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        run_validation_round(
            model, epoch, epochs, state, config, False,
            None, tmp_path, [], 0, 0, object(), 2, [1], tmp_path,
            lambda _line: None, None,
        )
        if early_stop_due(state, config, epoch):
            stopped_at = epoch
            break
    saved = torch.load(tmp_path / "model.pt", weights_only=True)["weight"].item()
    return state, scored, stopped_at, int(saved)


def test_skip_eval_epochs_are_not_rounds(monkeypatch, tmp_path):
    state, scored, stopped_at, _ = _replay(
        monkeypatch, tmp_path, lambda e: 0.3 + 0.01 * e, 30, early_stopping_patience=0,
    )
    assert scored == list(range(1, 11)) + [15, 20, 25, 30]
    assert len(state.monitor_f1_history) == len(scored)
    assert stopped_at is None


def test_model_pt_holds_the_raw_best_epoch(monkeypatch, tmp_path):
    # A lucky round at epoch 7, then a plateau below it: the checkpoint is
    # the single best round.
    def f1(e):
        return 0.9 if e == 7 else (0.8 if e >= 15 else 0.5)

    state, _, _, saved = _replay(monkeypatch, tmp_path, f1, 40, early_stopping_patience=0)
    assert state.best_epoch == 7
    assert saved == 7


def test_a_rising_run_is_not_stopped(monkeypatch, tmp_path):
    _, _, stopped_at, saved = _replay(
        monkeypatch, tmp_path, lambda e: 0.3 + 0.01 * e, 60, early_stopping_patience=15,
    )
    assert stopped_at is None
    assert saved == 60


def test_a_plateau_stops_on_the_slope_counter(monkeypatch, tmp_path):
    # Rising to epoch 10, flat at 0.6 from epoch 15. With the patience of 15
    # the slope is fitted over 12 rounds. At epoch 55 nine of the twelve are
    # on the plateau, so more than half of the pairs are level and the median
    # slope is zero; the third such round in a row is epoch 65.
    _, scored, stopped_at, saved = _replay(
        monkeypatch, tmp_path, lambda e: 0.40 + 0.01 * e if e <= 10 else 0.6, 80,
        early_stopping_patience=15,
    )
    assert stopped_at == 65
    assert scored[-3:] == [55, 60, 65]
    assert saved == 15


def test_a_flat_run_stops_at_epoch_50(monkeypatch, tmp_path):
    # No slope is judged before epoch 40, and the stop needs three flat
    # rounds in a row: 40, 45 and 50. Only scheduled rounds are scored.
    _, scored, stopped_at, saved = _replay(
        monkeypatch, tmp_path, lambda _e: 0.5, 80, early_stopping_patience=15,
    )
    assert stopped_at == 50
    assert scored[-3:] == [40, 45, 50]
    assert saved == 1


def test_min_epochs_holds_the_stop(monkeypatch, tmp_path):
    # The counter is at three from epoch 50; min_epochs holds the stop, which
    # then lands on epoch 62 without a new round.
    _, scored, stopped_at, _ = _replay(
        monkeypatch, tmp_path, lambda _e: 0.5, 80, early_stopping_patience=15, min_epochs=62,
    )
    assert stopped_at == 62
    assert scored[-1] == 60


def test_patience_zero_never_stops():
    config = TrainConfig(**_REQUIRED, epochs=10, early_stopping_patience=0)
    state = EvalState(flat_slope_rounds=99)
    assert not early_stop_due(state, config, 10)
