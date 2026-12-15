# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""train_instance must fail loudly when training yields no checkpoint.

A run that "completes" with ``checkpoint: null`` in the contract would look
usable in the UI while every inference 404s.
"""
from __future__ import annotations

import json

import pytest

from segcore.instseg import train_rfdetr


@pytest.fixture(autouse=True)
def _label_boxes_left_alone(monkeypatch):
    """These tests train a stand-in model. The crop's label-box switch is
    test_instseg_label_boxes's to check; set here, it would change the real
    rfdetr for every test that runs after these, and need rfdetr installed."""
    monkeypatch.setattr(train_rfdetr, "_keep_label_boxes", lambda log_fn, coco_module=None: False)


class _NoCheckpointModel:
    """Fake rfdetr model whose train() writes nothing to output_dir."""

    def train(self, **kwargs):
        return None


def test_train_without_checkpoint_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _NoCheckpointModel()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint"):
        train_rfdetr.train_instance(
            dataset_dir, run_dir,
            {"model_size": "nano", "epochs": 1, "batch_size": 2},
            lambda _line: None, lambda: False)
    # Neither the contract nor metrics may exist for a failed run.
    assert not (run_dir / "instance_inference.json").exists()
    assert not (run_dir / "metrics.json").exists()


def test_stop_during_training_is_not_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _NoCheckpointModel()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Stop requested -> quiet return (parent marks the run stopped), no contract.
    train_rfdetr.train_instance(
        dataset_dir, run_dir,
        {"model_size": "nano", "epochs": 1, "batch_size": 2},
        lambda _line: None, lambda: True)
    assert not (run_dir / "instance_inference.json").exists()


def test_training_runs_at_the_model_input_not_the_multi_scale_max(
        tmp_path, monkeypatch):
    """multi_scale must be off: training runs at the model's own input size.

    Validation, predict() and the tiled inference path all stay at the config
    resolution, and composition sizes its canvas at twice the model input for
    a clean 2:1. A training size that is not the model's hands it every
    object larger or smaller than inference will ever show it.
    """
    seen = {}

    class _Recorder:
        def train(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _Recorder()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint"):
        train_rfdetr.train_instance(
            dataset_dir, run_dir,
            {"model_size": "nano", "epochs": 1, "batch_size": 2},
            lambda _line: None, lambda: False)

    assert seen["multi_scale"] is False
    assert seen["eval_interval"] == train_rfdetr._EVAL_INTERVAL
    # Both sets of weights are validated, with the evaluator that is installed.
    assert seen["eval_base_model"] is True
    assert seen["eval_backend"] == "faster_coco_eval"


def test_patience_is_handed_over_in_evaluations():
    """The setting is in epochs; rfdetr spends a step of patience per validation.

    It validates every _EVAL_INTERVAL epochs, so the number is divided by that
    and rounded up: nobody who asks for 12 epochs of patience gets 10.
    """
    assert train_rfdetr._EVAL_INTERVAL == 5
    for epochs, evaluations in ((1, 1), (5, 1), (6, 2), (12, 3), (15, 3), (80, 16)):
        assert train_rfdetr.early_stopping_patience_evaluations(epochs) == evaluations


def test_a_non_positive_patience_means_run_every_epoch():
    for value in (0, -1, None, "", "nonsense"):
        assert train_rfdetr.early_stopping_patience_evaluations(value) == 0


def test_early_stopping_reaches_the_trainer(tmp_path, monkeypatch):
    seen = {}

    class _Recorder:
        def train(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _Recorder()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint"):
        train_rfdetr.train_instance(
            dataset_dir, run_dir,
            {"model_size": "nano", "epochs": 80, "batch_size": 2,
             "early_stopping_patience": 15},
            lambda _line: None, lambda: False)

    assert seen["early_stopping"] is True
    assert seen["early_stopping_patience"] == 3


def _train_kwargs(tmp_path, monkeypatch) -> dict:
    seen = {}

    class _Recorder:
        def train(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _Recorder()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint"):
        train_rfdetr.train_instance(
            dataset_dir, run_dir,
            {"model_size": "nano", "epochs": 1, "batch_size": 2, "device": "cuda:0"},
            lambda _line: None, lambda: False)
    return seen


def test_training_takes_mixed_precision_from_the_shared_policy(tmp_path, monkeypatch):
    """Left alone the SDK trains under fp16 autocast below Ampere, which is wrong here."""
    monkeypatch.setattr("segcore.training.amp_policy.amp_supported", lambda device: False)
    assert train_rfdetr.amp_train_kwargs("cuda:0") == {"amp_dtype": None}
    seen = _train_kwargs(tmp_path, monkeypatch)
    assert "amp_dtype" in seen and seen["amp_dtype"] is None


def test_where_the_policy_allows_it_the_precision_is_the_sdks_own(tmp_path, monkeypatch):
    monkeypatch.setattr("segcore.training.amp_policy.amp_supported", lambda device: True)
    assert train_rfdetr.amp_train_kwargs("cuda:0") == {}
    assert "amp_dtype" not in _train_kwargs(tmp_path, monkeypatch)


def test_a_model_is_built_with_the_sdks_own_arguments_and_no_others(monkeypatch):
    seen = {}

    class _FakeModel:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(train_rfdetr, "_load_model_class", lambda size: _FakeModel)
    train_rfdetr.build_model("small", pretrain_weights="ckpt.pth")
    assert seen == {"pretrain_weights": "ckpt.pth"}


def test_early_stopping_stays_off_when_the_patience_is_zero(tmp_path, monkeypatch):
    seen = {}

    class _Recorder:
        def train(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(
        train_rfdetr, "_load_model_class",
        lambda size: (lambda **kw: _Recorder()))
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint"):
        train_rfdetr.train_instance(
            dataset_dir, run_dir,
            {"model_size": "nano", "epochs": 80, "batch_size": 2,
             "early_stopping_patience": 0},
            lambda _line: None, lambda: False)

    assert "early_stopping" not in seen


def test_write_run_contract_keeps_a_stopped_run(tmp_path):
    """A stop must leave the checkpoints it paid for reachable.

    instance_inference.json is what marks a model available, so a run without
    it reports nothing however many epochs it trained.
    """
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    (run_dir / "rfdetr").mkdir(parents=True)
    (run_dir / "rfdetr" / "checkpoint_best_regular.pth").write_bytes(b"")

    kept = train_rfdetr.write_run_contract(
        dataset_dir, run_dir,
        {"model_size": "small", "patch_size": 768, "class_ids": [1]},
        lambda _line: None, calibrate=False)

    assert kept
    contract = json.loads(
        (run_dir / "instance_inference.json").read_text(encoding="utf-8"))
    assert contract["checkpoint"] == "checkpoint_best_regular.pth"
    assert contract["patch_size"] == 768
    # Skipped, not measured -- the contract has to say so rather than ship a
    # grid minimum that reads like a calibrated number.
    assert contract["threshold_calibrated"] is False


def test_write_run_contract_reports_a_stop_before_the_first_checkpoint(tmp_path):
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    (run_dir / "rfdetr").mkdir(parents=True)

    assert train_rfdetr.write_run_contract(
        dataset_dir, run_dir, {"model_size": "small"},
        lambda _line: None, calibrate=False) is False
    assert not (run_dir / "instance_inference.json").exists()


def test_a_stopped_run_ships_the_weights_its_metrics_report(tmp_path):
    """No checkpoint_best_total without rfdetr's on_fit_end: the EMA weights when
    their mAP was strictly higher, as it would have shipped, and as metrics.json
    reports. The trained ones were shipped under the EMA weights' numbers."""
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    run_dir = tmp_path / "run"
    out = run_dir / "rfdetr"
    out.mkdir(parents=True)
    for name in ("checkpoint_best_regular.pth", "checkpoint_best_ema.pth"):
        (out / name).write_bytes(b"")
    (out / "metrics.csv").write_text(
        "epoch,val/segm_mAP_50_95,val/ema_segm_mAP_50_95\n4,0.70,0.72\n9,0.75,0.81\n", encoding="utf-8")

    assert train_rfdetr.write_run_contract(
        dataset_dir, run_dir, {"model_size": "small", "class_ids": [1]},
        lambda _line: None, calibrate=False)
    contract = json.loads((run_dir / "instance_inference.json").read_text(encoding="utf-8"))
    assert contract["checkpoint"] == "checkpoint_best_ema.pth"
