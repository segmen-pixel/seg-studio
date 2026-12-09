# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A patch run trains at its patch size, whatever input_size the client sends.

Training resizes each patch to input_size before the network; prediction
slides patch_size windows over the picture unresized (segcore
sliding_window.py). The training form always sends input 256, so a 512 patch
trained at half the scale it predicted at, and no error said so. The launcher,
the out-of-memory retry and the auto-config now all take the input from the
patch through segcore's model_input_size.
"""
from __future__ import annotations

import json

import pytest

from app.core import training_launcher
from app.core.paths import run_dir
from app.core.torch_device import _build_oom_retry_config


@pytest.fixture
def no_job(monkeypatch):
    """Launch without training: the job thread is a no-op."""
    monkeypatch.setattr(training_launcher, "_run_training_job_lazy", lambda *a, **k: None)


def _launch(client, project_id, **payload):
    body = {"torch_device": "cpu", "epochs": 1, **payload}
    return client.post(f"/api/v1/projects/{project_id}/train", json=body)


def _recorded(project_id, run_id):
    config = json.loads((run_dir(project_id, run_id) / "train_config.json").read_text(encoding="utf-8"))
    dev = config.get("resolved_torch_device")
    if dev:
        training_launcher.release_torch_device(dev, owner_id=run_id)
    return config


def test_a_patch_run_records_its_patch_as_its_input(client, project_id, no_job):
    r = _launch(client, project_id, patch_size=512, input_size=[256, 256])
    assert r.status_code == 200, r.text
    config = _recorded(project_id, r.json()["run_id"])
    assert config["patch_size"] == 512
    assert config["input_size"] == [512, 512]


def test_a_whole_picture_run_keeps_the_input_it_asked_for(client, project_id, no_job):
    r = _launch(client, project_id, patch_size=0, input_size=[320, 240])
    assert r.status_code == 200, r.text
    config = _recorded(project_id, r.json()["run_id"])
    assert config["input_size"] == [320, 240]


def test_a_patch_the_stride_does_not_divide_is_named_as_the_patch(client, project_id, no_job):
    r = _launch(client, project_id, patch_size=258, input_size=[256, 256], output_stride=4)
    assert r.status_code == 400
    assert "patch_size must be divisible" in r.text


def test_the_oom_retry_shrinks_the_input_with_the_patch():
    out = _build_oom_retry_config(
        {"batch_size": 8, "patches_per_image": 6, "patch_size": 512, "input_size": [256, 256]}, 2)
    assert out["patch_size"] == 384
    assert out["input_size"] == [384, 384]


def test_the_oom_retry_keeps_a_patch_on_the_stride():
    out = _build_oom_retry_config(
        {"batch_size": 8, "patches_per_image": 6, "patch_size": 250, "input_size": [250, 250]}, 4)
    assert out["patch_size"] % 4 == 0
    assert out["input_size"] == [out["patch_size"], out["patch_size"]]


def test_the_oom_retry_of_a_whole_picture_run_shrinks_its_input():
    out = _build_oom_retry_config(
        {"batch_size": 8, "patches_per_image": 6, "patch_size": 0, "input_size": [512, 512]}, 2)
    assert out["patch_size"] == 0
    assert out["input_size"] == [384, 384]
