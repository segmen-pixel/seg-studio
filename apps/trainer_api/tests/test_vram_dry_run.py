# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The app's VRAM dry run hands the run's own config to the training step, in a
child process and in every build, and the U-Net formula covers what its
training was measured to hold."""

from __future__ import annotations

import inspect
import json
import types

import pytest
import torch

from app.core import torch_device as td
from app.core import training_job_phases as phases


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _patch_steps(monkeypatch, fits_up_to: int) -> list:
    import segcore.training.dry_run as dry_run

    calls = []

    def fake(config, num_classes, batch_size, device, *, steps=3, log_fn=None):
        calls.append((config, batch_size, steps))
        if batch_size > fits_up_to:
            raise RuntimeError("CUDA out of memory. Tried to allocate 768.00 MiB")

    monkeypatch.setattr(dry_run, "run_dry_steps", fake)
    return calls


def test_the_dry_run_halves_until_the_training_step_fits(monkeypatch, fake_cuda):
    calls = _patch_steps(monkeypatch, fits_up_to=16)
    assert td._profile_max_batch_size("cuda:0", [256, 256], num_classes=2, target_batch=64) == 16
    assert [bs for _cfg, bs, _steps in calls] == [64, 32, 16]
    assert all(steps == td._DRY_RUN_STEPS for _cfg, _bs, steps in calls)


def test_the_dry_run_is_given_the_runs_own_config(monkeypatch, fake_cuda):
    from segcore.training.train_config import TrainConfig

    calls = _patch_steps(monkeypatch, fits_up_to=64)
    cfg = TrainConfig(
        input_size=[256, 256], output_stride=2, epochs=5, batch_size=64, lr=5e-4,
        ignore_index=255, normalize=td.NORMALIZE, arch="stdc", loss_type="lovasz",
    )
    assert td._profile_max_batch_size(
        "cuda:0", [256, 256], num_classes=2, target_batch=64, train_config=cfg) == 64
    assert calls[0][0] is cfg


def test_without_a_config_one_of_the_models_shape_stands_in(monkeypatch, fake_cuda):
    calls = _patch_steps(monkeypatch, fits_up_to=64)
    td._profile_max_batch_size(
        "cuda:0", [256, 128], num_classes=2, target_batch=8, base_channels=32, output_stride=2,
        arch="simpleunet", distill_mode="feature", distill_teacher_model_dir="dinov2_vitb14",
        gpu_augment=True,
    )
    cfg = calls[0][0]
    assert (cfg.arch, cfg.base_channels, cfg.input_size, cfg.distill_mode,
            cfg.distill_teacher_model_dir, cfg.gpu_augment) == (
        "simpleunet", 32, [256, 128], "feature", "dinov2_vitb14", True)


def test_another_error_of_the_step_is_not_taken_for_a_batch_too_large(monkeypatch, fake_cuda):
    import segcore.training.dry_run as dry_run

    def boom(*_args, **_kwargs):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(dry_run, "run_dry_steps", boom)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        td._profile_max_batch_size("cuda:0", [256, 256], num_classes=2, target_batch=8)


def test_off_cuda_the_batch_is_returned_unchecked():
    assert td._profile_max_batch_size("cpu", [256, 256], num_classes=2, target_batch=8) == 8


# Peak of the training step (torch.cuda.max_memory_allocated, MiB) on an RTX 3090:
# AMP, 256 px patches, output stride 2, one fresh process a measurement, 2026-12-03.
_UNET_MEASURED = [
    (64, "off", 16, 3902), (64, "off", 32, 7788),
    (64, "feature", 16, 5026), (64, "feature", 32, 9681),
    (32, "off", 32, 4167), (32, "off", 64, 8330),
    (32, "feature", 16, 3237), (32, "feature", 32, 6120), (32, "feature", 64, 11891),
]


@pytest.mark.parametrize("base_channels, distill, batch, measured_mb", _UNET_MEASURED)
def test_the_unet_formula_covers_what_its_training_was_measured_to_hold(
        base_channels, distill, batch, measured_mb):
    base_mb, kb_per_px = td._estimate_sample_cost("simpleunet", base_channels, 2, True, distill)
    predicted = base_mb + 256 * 256 * kb_per_px / 1024.0 * batch
    assert measured_mb <= predicted <= 1.6 * measured_mb


def test_a_12gb_card_is_no_longer_offered_the_batch_that_ran_out():
    """A U-Net of 32 channels with a teacher holds 11.9 GB of tensors at batch 64;
    the formula of before allowed that batch on a 12 GB card."""
    limit = td._batch_limit_for_input(
        256, 12288, arch="simpleunet", base_channels=32, output_stride=2,
        distill_mode="feature", free_mb=11900)
    assert 40 <= limit < 64


def test_the_stdc_formula_is_as_it_was():
    assert td._estimate_sample_cost("stdc", 64, 2, True, "off") == (900.0, pytest.approx(1.6 * 0.82))
    assert td._estimate_sample_cost("stdc", 64, 2, True, "feature") == (
        1500.0, pytest.approx(1.6 * 0.82 * 1.25))
    assert td._estimate_sample_cost("stdc", 32, 2, True, "feature") == (
        1050.0, pytest.approx(1.6 * 0.5 * 0.82 * 1.25))


def _prep():
    return types.SimpleNamespace(
        num_classes=2, ignore_index=255, train_fg_ratio=0.01, use_class_weights=False,
        class_weight_strength=None, background_weight_boost=1.0, active_class_ids=[0, 1],
        pretrained_checkpoint=None,
    )


_ATTEMPT = {
    "epochs": 10, "batch_size": 32, "patch_size": 256, "input_size": [256, 256],
    "arch": "simpleunet", "base_channels": 32, "distill_mode": "feature",
    "distill_teacher_model_dir": "dinov2_vitb14", "distill_feature_tap": "s2", "loss_type": "focal",
}


def test_the_subprocess_and_the_dry_run_build_one_config():
    from segcore.training.train_config import train_config_from_kwargs

    kwargs = phases.build_train_config_kwargs(dict(_ATTEMPT), _prep(), 2, "cuda:0", None)
    cfg = train_config_from_kwargs(kwargs)
    assert (cfg.arch, cfg.base_channels, cfg.distill_mode, cfg.distill_teacher_model_dir,
            cfg.distill_feature_tap, cfg.loss_type, cfg.batch_size, cfg.input_size) == (
        "simpleunet", 32, "feature", "dinov2_vitb14", "s2", "focal", 32, [256, 256])
    launch_src = inspect.getsource(phases.run_training_subprocess)
    assert "build_train_config_kwargs(" in launch_src and "config_kwargs = dict(" not in launch_src


def _fake_child(seen: dict, answer: int | None = -1):
    """Stands in for _profile_batch_in_child: records what it is given, answers the target."""
    def fake(profile_kwargs, config_kwargs, log_fn):
        seen["profile"] = profile_kwargs
        seen["config"] = config_kwargs
        return profile_kwargs["target_batch"] if answer == -1 else answer
    return fake


def test_the_job_gives_the_dry_run_the_config_of_the_run(monkeypatch):
    from segcore.training.train_config import train_config_from_kwargs

    seen: dict = {}
    monkeypatch.setattr(phases, "_profile_batch_in_child", _fake_child(seen))
    monkeypatch.setattr(phases, "_cuda_free_memory_mb", lambda device: 11900)
    out = phases.cap_batch_for_vram(
        dict(_ATTEMPT), "cuda:0", 2, 12288, 2, lambda _msg: None,
        prep=_prep(), pretrained_checkpoint=None,
    )
    cfg = train_config_from_kwargs(seen["config"])
    assert (cfg.arch, cfg.base_channels, cfg.distill_mode, cfg.distill_teacher_model_dir,
            cfg.distill_feature_tap, cfg.loss_type) == (
        "simpleunet", 32, "feature", "dinov2_vitb14", "s2", "focal")
    assert seen["profile"]["target_batch"] == 32 and out["batch_size"] == 32


def test_a_caller_without_the_dataset_result_still_gets_a_dry_run(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(phases, "_profile_batch_in_child", _fake_child(seen))
    monkeypatch.setattr(phases, "_cuda_free_memory_mb", lambda device: 11900)
    phases.cap_batch_for_vram(dict(_ATTEMPT), "cuda:0", 2, 12288, 2, lambda _msg: None)
    assert seen["config"] is None and seen["profile"]["arch"] == "simpleunet"


def test_a_batch_the_dry_run_fits_is_trained_above_the_heuristic_cap(monkeypatch):
    """The heuristic stops at 64 on any card; the packaged build, which skipped the
    dry run until 2026-12, trained there. A dry run that fits 128 now trains at 128."""
    seen: dict = {}
    monkeypatch.setattr(phases, "_profile_batch_in_child", _fake_child(seen))
    monkeypatch.setattr(phases, "_cuda_free_memory_mb", lambda device: 23000)
    attempt = dict(_ATTEMPT, arch="stdc", base_channels=64, batch_size=128)
    out = phases.cap_batch_for_vram(attempt, "cuda:0", 2, 24576, 2, lambda _msg: None)
    assert seen["profile"]["target_batch"] == 128 and out["batch_size"] == 128


def test_a_dry_run_without_an_answer_leaves_the_heuristic(monkeypatch):
    msgs: list[str] = []
    monkeypatch.setattr(phases, "_profile_batch_in_child", _fake_child({}, answer=None))
    monkeypatch.setattr(phases, "_cuda_free_memory_mb", lambda device: 11900)
    out = phases.cap_batch_for_vram(dict(_ATTEMPT, batch_size=128), "cuda:0", 2, 12288, 2, msgs.append)
    limit = td._batch_limit_for_input(
        256, 12288, arch="simpleunet", base_channels=32, output_stride=2,
        distill_mode="feature", free_mb=11900)
    assert out["batch_size"] == limit < 128
    assert any(f"using heuristic: batch={limit}" in m for m in msgs)


def test_the_dry_run_child_answers_through_its_file():
    """The real child, spawned: on a CPU device the profiler answers the target at once."""
    msgs: list[str] = []
    got = phases._profile_batch_in_child(
        dict(device="cpu", input_size=[64, 64], num_classes=2, target_batch=8), None, msgs.append)
    assert got == 8 and msgs == []


def test_a_dry_run_child_that_fails_gives_no_answer():
    msgs: list[str] = []
    got = phases._profile_batch_in_child(dict(device="cpu", no_such_argument=1), None, msgs.append)
    assert got is None and any("exited with code 1" in m for m in msgs)


def test_the_dry_run_result_gives_the_batch_and_logs_the_budget(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"batch": 64, "total_mb": 24576, "in_use_mb": 16896,
                                "limit_mb": 7168, "source": "NVML"}), encoding="utf-8")
    msgs: list[str] = []
    assert phases._read_dry_run_result(str(path), msgs.append) == 64
    assert msgs == ["VRAM budget: 24.0 GiB card, 16.5 GiB in use by other processes (NVML); "
                    "the run may use 7.0 GiB\n"]


def test_a_dry_run_result_of_no_batch_is_no_answer(tmp_path):
    path = tmp_path / "result.json"
    path.write_text('{"batch": 0}', encoding="utf-8")
    assert phases._read_dry_run_result(str(path), lambda _msg: None) is None


def test_the_heuristic_s_free_memory_counts_every_process(monkeypatch):
    """On Windows the CUDA runtime does not count other processes' memory; NVML does."""
    import segcore.training.vram_budget as vb

    monkeypatch.setattr(td, "resolve_torch_device_or_cpu", lambda device: device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(vb, "free_mb", lambda index: (7680.4, "NVML"))
    assert td._cuda_free_memory_mb("cuda:0") == 7680
