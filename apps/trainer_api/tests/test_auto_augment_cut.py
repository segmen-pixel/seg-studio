# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Auto-config's augmentation cut (segcore training/augment_cut.py) as the
orchestrator applies it: on while the request left it unset, only with
Auto-config on, only for a single from-scratch run; a value sent either way
is kept.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.core.auto_feature_bundle import FeatureBundle
from app.core.training_job_phases import apply_auto_select_and_config
from app.schemas import TrainRequest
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


def _cut_logs(logs: list[str]) -> list[str]:
    return [m for m in logs if "[augmentation cut]" in m]


def test_the_request_leaves_it_unset():
    assert TrainRequest().augment_off_at_stop is None
    assert TrainRequest().model_dump()["augment_off_at_stop"] is None


def test_on_for_a_single_from_scratch_run(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "epochs": 80}
    logs = _run(monkeypatch, tmp_path, config)
    assert config["augment_off_at_stop"] is True
    assert len(_cut_logs(logs)) == 1


def test_on_when_the_request_sends_none(monkeypatch, tmp_path):
    # What the launcher sends: the whole request, model_dump()ed.
    config: dict = {"auto_mode": "recipe_only", "epochs": 80, "augment_off_at_stop": None}
    _run(monkeypatch, tmp_path, config)
    assert config["augment_off_at_stop"] is True


def test_the_change_is_persisted(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "epochs": 50}
    _run(monkeypatch, tmp_path, config)
    saved = json.loads((tmp_path / "train_config.json").read_text(encoding="utf-8"))
    assert saved["augment_off_at_stop"] is True


def test_a_value_sent_either_way_is_kept(monkeypatch, tmp_path):
    for sent in (False, True):
        config: dict = {"auto_mode": "recipe_only", "epochs": 80, "augment_off_at_stop": sent}
        logs = _run(monkeypatch, tmp_path, config)
        assert config["augment_off_at_stop"] is sent
        assert not _cut_logs(logs)


def test_auto_mode_off_leaves_it_off(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "off", "epochs": 80, "augment_off_at_stop": None}
    logs = _run(monkeypatch, tmp_path, config)
    assert config["augment_off_at_stop"] is None
    assert not _cut_logs(logs)


def test_iterative_chain_leaves_it_off(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "epochs": 80, "iterative_mode": True}
    _run(monkeypatch, tmp_path, config)
    assert config.get("augment_off_at_stop") is None


def test_fine_tune_leaves_it_off(monkeypatch, tmp_path):
    config: dict = {"auto_mode": "recipe_only", "epochs": 80}
    _run(monkeypatch, tmp_path, config, pretrained_checkpoint="some/path.pt")
    assert config.get("augment_off_at_stop") is None
