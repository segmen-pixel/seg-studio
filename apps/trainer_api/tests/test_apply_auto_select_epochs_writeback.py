# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Integration tests for the from-scratch epochs writeback.

Semantics (2026-11 training-volume rule): with Auto-config on, a single
from-scratch run whose request left ``epochs`` unset (missing, None or
<= 0) or at the request default (80, what the web UI sends) gets the
training-volume budget for its training image count, and
``apply_decision`` writes it back to config and train_config.json. Any
other epoch count is honoured. ``auto_epochs=False``, iterative chains
and runs from a checkpoint keep the default; Auto-config off never
writes epochs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.core.auto_feature_bundle import FeatureBundle
from app.core.training_job_phases import apply_auto_select_and_config
from segcore.auto_select.schema import ProjectProfile


def _bundle(project_id: str, prepared_dir: Path, num_train: float | None) -> FeatureBundle:
    profile = ProjectProfile(
        project_id=project_id,
        run_id="query",
        arch="simpleunet",
        base_channels=64,
        handcrafted=np.zeros(1, dtype=np.float32),
        meta={"num_train": 0, "num_active_classes": 2, "mean_fg_area_px": 0},
    )
    stats: dict[str, float] = {"min_width": 1200.0}
    if num_train is not None:
        stats["num_train"] = float(num_train)
    return FeatureBundle(
        project_id=project_id,
        images_dir=prepared_dir / "images",
        masks_dir=prepared_dir / "masks",
        basic_stats=stats,
        query_profile=profile,
        runtime_features={},
        dino_global_768=None,
        min_width=1200.0,
        notes=[],
    )


def _run(
    monkeypatch,
    tmp_path: Path,
    config: dict,
    num_train: float | None = 60,
    pretrained_checkpoint: str | None = None,
) -> list[str]:
    logs: list[str] = []
    monkeypatch.setattr(
        "app.core.auto_orchestrator.build_feature_bundle",
        lambda pid, pd, **_kw: _bundle(pid, pd, num_train),
    )
    # Keep the recipe machinery inert; the epochs budget must not depend
    # on the recipe call succeeding.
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


def _epoch_logs(logs: list[str]) -> list[str]:
    return [m for m in logs if "Auto-config: epochs" in m]


class TestVolumeBudget:
    def test_missing_epochs_gets_the_volume_budget(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only"}
        logs = _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 320
        assert any(
            "epochs None -> 320 (training-volume budget for 60 training images)" in m
            for m in logs
        )

    def test_the_ui_default_gets_the_volume_budget(self, monkeypatch, tmp_path):
        # The web UI always sends epochs (80 by default); the old unset-only
        # trigger never reached a UI run.
        config: dict = {"auto_mode": "recipe_only", "epochs": 80}
        logs = _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 320
        assert any("epochs 80 -> 320" in m for m in logs)

    def test_larger_projects_are_capped(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80}
        _run(monkeypatch, tmp_path, config, num_train=400)
        assert config["epochs"] == 200

    def test_very_large_projects_keep_the_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80}
        logs = _run(monkeypatch, tmp_path, config, num_train=2000)
        assert config["epochs"] == 80
        assert not _epoch_logs(logs)

    def test_patches_per_image_scale_the_budget(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80, "patches_per_image": 16}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 160

    def test_unknown_image_count_uses_the_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only"}
        _run(monkeypatch, tmp_path, config, num_train=None)
        assert config["epochs"] == 80

    def test_zero_epochs_treated_as_unset(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 0}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 320

    def test_the_budget_is_persisted(self, monkeypatch, tmp_path):
        # The recipe is inert here, so nothing else writes train_config.json;
        # the epochs change must still reach it.
        config: dict = {"auto_mode": "recipe_only", "epochs": 80}
        _run(monkeypatch, tmp_path, config, num_train=60)
        saved = json.loads((tmp_path / "train_config.json").read_text(encoding="utf-8"))
        assert saved["epochs"] == 320


class TestHonouredRequests:
    def test_explicit_epochs_never_modified(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 50}
        logs = _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 50
        assert not _epoch_logs(logs)

    def test_explicit_epochs_above_the_default_never_modified(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 120}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 120

    def test_auto_mode_off_skips_writeback(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "off"}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert "epochs" not in config

    def test_auto_mode_off_keeps_the_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "off", "epochs": 80}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 80

    def test_auto_epochs_off_keeps_the_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80, "auto_epochs": False}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 80

    def test_auto_epochs_off_still_fills_an_unset_count(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "auto_epochs": False}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 80

    def test_iterative_chain_keeps_the_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80, "iterative_mode": True}
        _run(monkeypatch, tmp_path, config, num_train=60)
        assert config["epochs"] == 80

    def test_explicit_checkpoint_gets_the_default_when_unset(self, monkeypatch, tmp_path):
        # A fine-tune starts from trained weights; the volume evidence is
        # from-scratch only, so it gets the plain default.
        config: dict = {"auto_mode": "recipe_only"}
        logs = _run(
            monkeypatch, tmp_path, config, num_train=60,
            pretrained_checkpoint="some/path.pt",
        )
        assert config["epochs"] == 80
        assert any("user-specified checkpoint" in m for m in logs)

    def test_explicit_checkpoint_keeps_the_ui_default(self, monkeypatch, tmp_path):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80}
        _run(
            monkeypatch, tmp_path, config, num_train=60,
            pretrained_checkpoint="some/path.pt",
        )
        assert config["epochs"] == 80
