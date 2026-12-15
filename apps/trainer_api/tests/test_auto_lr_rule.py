# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Auto-config's learning-rate rule (segcore.auto_select.lr_rule) as the
orchestrator applies it: only while lr holds the request default, only
with Auto-config on, only for a single from-scratch run, after the recipe
and the sanity rules have settled the architecture and width.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.core.auto_feature_bundle import FeatureBundle
from app.core.training_job_phases import apply_auto_select_and_config
from segcore.auto_select.schema import ProjectProfile


def _bundle(project_id: str, prepared_dir: Path) -> FeatureBundle:
    profile = ProjectProfile(
        project_id=project_id,
        run_id="query",
        arch="simpleunet",
        base_channels=64,
        handcrafted=np.zeros(1, dtype=np.float32),
        meta={"num_train": 0, "num_active_classes": 2, "mean_fg_area_px": 0},
    )
    return FeatureBundle(
        project_id=project_id,
        images_dir=prepared_dir / "images",
        masks_dir=prepared_dir / "masks",
        basic_stats={"num_train": 60.0, "min_width": 1200.0},
        query_profile=profile,
        runtime_features={},
        dino_global_768=None,
        min_width=1200.0,
        notes=[],
    )


def _run(monkeypatch, tmp_path: Path, config: dict, pretrained_checkpoint: str | None = None) -> list[str]:
    logs: list[str] = []
    monkeypatch.setattr(
        "app.core.auto_orchestrator.build_feature_bundle",
        lambda pid, pd, **_kw: _bundle(pid, pd),
    )
    monkeypatch.setattr(
        "segcore.auto_select.config_selector.load_combo_library", lambda: {},
    )
    monkeypatch.setattr(
        "segcore.auto_select.config_selector.recommend_combo",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("recipe inert")),
    )
    apply_auto_select_and_config(
        project_id="test-proj",
        config=config,
        prepared_dir=tmp_path,
        run_path=tmp_path,
        pretrained_checkpoint=pretrained_checkpoint,
        log_fn=logs.append,
    )
    return logs


def _lr_logs(logs: list[str]) -> list[str]:
    return [m for m in logs if "[lr rule]" in m]


@pytest.mark.parametrize(
    ("base_channels", "expected"),
    [(16, 1e-3), (32, 1e-3), (64, 5e-4), (128, 2e-4)],
)
def test_default_lr_follows_the_width(monkeypatch, tmp_path, base_channels, expected):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc",
                    "base_channels": base_channels, "lr": 5e-4, "epochs": 80}
    logs = _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(expected)
    assert bool(_lr_logs(logs)) is (expected != 5e-4)


def test_runs_after_the_sanity_rule_settles_the_arch(monkeypatch, tmp_path):
    # The UI defaults: simpleunet, which the sanity rule turns into stdc,
    # at 128 channels.
    config: dict = {"auto_mode": "recipe_only", "arch": "simpleunet",
                    "base_channels": 128, "lr": 0.0005, "epochs": 80}
    logs = _run(monkeypatch, tmp_path, config)
    assert config["arch"] == "stdc"
    assert config["lr"] == pytest.approx(2e-4)
    assert any("lr 0.0005 -> 0.0002" in m for m in logs)


def test_missing_lr_counts_as_the_default(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc", "base_channels": 128}
    _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(2e-4)


def test_the_change_is_persisted(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc",
                    "base_channels": 128, "lr": 5e-4, "epochs": 50}
    _run(monkeypatch, tmp_path, config)
    saved = json.loads((tmp_path / "train_config.json").read_text(encoding="utf-8"))
    assert saved["lr"] == pytest.approx(2e-4)


def test_a_typed_lr_is_kept(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc",
                    "base_channels": 128, "lr": 1e-3, "epochs": 80}
    logs = _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(1e-3)
    assert not _lr_logs(logs)


def test_auto_mode_off_keeps_the_lr(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "off", "arch": "stdc",
                    "base_channels": 128, "lr": 5e-4, "epochs": 80}
    _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(5e-4)


def test_iterative_chain_keeps_the_lr(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc", "base_channels": 128,
                    "lr": 5e-4, "epochs": 80, "iterative_mode": True}
    _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(5e-4)


def test_fine_tune_keeps_the_lr(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc",
                    "base_channels": 128, "lr": 5e-4, "epochs": 80}
    _run(monkeypatch, tmp_path, config, pretrained_checkpoint="some/path.pt")
    assert config["lr"] == pytest.approx(5e-4)


def test_uncovered_arch_keeps_the_lr(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "arch": "unet",
                    "base_channels": 128, "lr": 5e-4, "epochs": 80}
    _run(monkeypatch, tmp_path, config)
    assert config["lr"] == pytest.approx(5e-4)


def test_the_default_is_the_request_default():
    from app.core.auto_orchestrator import _DEFAULT_REQUEST_LR
    from app.schemas import TrainRequest

    assert TrainRequest().lr == _DEFAULT_REQUEST_LR


@pytest.mark.parametrize(
    ("config", "checkpoint", "expected"),
    [
        ({"lr": 5e-4}, None, None),
        ({}, None, None),
        ({"lr": 1e-4}, None, 1e-4),
        ({"lr": 5e-4, "iterative_mode": True}, None, 5e-4),
        ({"lr": 5e-4}, "some/path.pt", 5e-4),
        ({"lr": 2e-3, "iterative_mode": True}, None, 2e-3),
    ],
)
def test_the_predictor_scores_at_the_rate_the_run_trains_with(config, checkpoint, expected):
    # None: the lr rule sets the rate, so each candidate is scored at the
    # rule's rate. Otherwise the run's rate is fixed and every candidate is
    # scored at it.
    from app.core.auto_orchestrator import _scoring_lr

    got = _scoring_lr(config, checkpoint)
    assert got == (None if expected is None else pytest.approx(expected))


def test_recommend_combo_receives_the_scoring_rate(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_rc(*_a, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("recipe inert")

    monkeypatch.setattr(
        "app.core.auto_orchestrator.build_feature_bundle",
        lambda pid, pd, **_kw: _bundle(pid, pd),
    )
    monkeypatch.setattr("segcore.auto_select.config_selector.load_combo_library", lambda: {})
    monkeypatch.setattr("segcore.auto_select.config_selector.recommend_combo", fake_rc)
    config: dict = {"auto_mode": "recipe_only", "arch": "stdc",
                    "base_channels": 128, "lr": 1e-4, "epochs": 80}
    apply_auto_select_and_config(
        project_id="test-proj", config=config, prepared_dir=tmp_path, run_path=tmp_path,
        pretrained_checkpoint=None, log_fn=lambda _line: None,
    )
    assert seen["lr"] == pytest.approx(1e-4)
