# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The VRAM dry run runs the training step itself, not an imitation of it.

Until 2026-12 the trainer app's check that a batch fits the GPU ran a step of
its own, without the distillation loss, and passed a U-Net with a teacher at a
batch its training then could not hold.
"""

from __future__ import annotations

import inspect
import re
import types

import pytest
import torch

from segcore.training import distill as distill_mod
from segcore.training import dry_run, train_phase_train
from segcore.training import train as train_mod
from segcore.training.dataset import SegDataset
from segcore.training.train_config import TrainConfig, train_config_from_kwargs

_NORM = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}


def _config(**overrides) -> TrainConfig:
    kwargs = dict(
        input_size=[64, 64], output_stride=2, epochs=2, batch_size=2, lr=1e-3,
        ignore_index=255, normalize=_NORM, base_channels=8,
        augment_brightness=0.1, augment_contrast=0.1, augment_noise_std=0.01,
    )
    kwargs.update(overrides)
    return TrainConfig(**kwargs)


def test_train_and_the_dry_run_share_their_building_blocks():
    assert train_mod.build_student is dry_run.build_student
    assert train_mod.finishes_on_device is dry_run.finishes_on_device
    train_src = inspect.getsource(train_mod.train)
    assert "build_student(config, num_classes)" in train_src
    assert "finishes_on_device(config, _is_cuda)" in train_src
    assert "build_model(" not in train_src
    dry_src = inspect.getsource(dry_run.run_dry_steps)
    for shared in ("build_student(", "resolve_distill_flags(", "setup_distillation(",
                   "build_optimization(", "run_train_epoch("):
        assert shared in dry_src, shared


@pytest.mark.parametrize("arch", ["simpleunet", "stdc"])
@pytest.mark.parametrize("loss_type", [None, "ce", "focal", "lovasz"])
def test_the_dry_run_is_one_call_of_the_epoch_function(monkeypatch, arch, loss_type):
    calls = []
    real = dry_run.run_train_epoch

    def spy(model, epoch, loader, *args, **kwargs):
        calls.append(len(loader))
        return real(model, epoch, loader, *args, **kwargs)

    monkeypatch.setattr(dry_run, "run_train_epoch", spy)
    dry_run.run_dry_steps(
        _config(arch=arch, loss_type=loss_type), num_classes=3, batch_size=2, device="cpu", steps=3,
    )
    assert calls == [3]


def test_the_synthetic_batches_have_the_datasets_format():
    cfg = _config()
    images, masks, weights = next(iter(
        dry_run.SyntheticPatches(cfg, 3, 4, 1, return_meta=False, finish_on_device=False)))
    assert images.shape == (4, 3, 64, 64) and images.dtype == torch.float32
    assert masks.shape == (4, 32, 32) and masks.dtype == torch.int64 and int(masks.max()) < 3
    assert weights.shape == (4,) and weights.dtype == torch.float32

    loader = dry_run.SyntheticPatches(cfg, 3, 4, 2, return_meta=True, finish_on_device=True)
    assert len(loader) == 2 and loader.dataset is loader and loader.finish_on_device
    images, masks, meta, pending = next(iter(loader))
    # As the dataset leaves a picture for the device finish.
    assert images.shape == (4, 64, 64, 3) and images.dtype == torch.uint8
    assert meta["sample_weight"].shape == (4,)
    assert pending.dtype == torch.bool and bool(pending.all())
    # The keys of the dataset's own meta: a key added there has to be added here.
    dataset_src = inspect.getsource(SegDataset.__getitem__)
    meta_literal = dataset_src[dataset_src.index("meta = {"):]
    meta_literal = meta_literal[:meta_literal.index("}")]
    assert set(re.findall(r'"(\w+)":', meta_literal)) == set(meta)


def test_the_device_finish_is_part_of_the_dry_run(monkeypatch):
    """With GPU augmentation the batches arrive as uint8 and are finished in the step, as in training."""
    monkeypatch.setattr(dry_run, "finishes_on_device", lambda config, is_cuda: True)
    seen = []
    real = train_phase_train.DeviceFinisher.__call__

    def spy(self, images, pending):
        seen.append((images.dtype, tuple(images.shape)))
        return real(self, images, pending)

    monkeypatch.setattr(train_phase_train.DeviceFinisher, "__call__", spy)
    dry_run.run_dry_steps(_config(), num_classes=2, batch_size=2, device="cpu", steps=2)
    assert seen == [(torch.uint8, (2, 64, 64, 3))] * 2


def test_the_distillation_loss_is_part_of_the_dry_run(monkeypatch):
    """The regression: the teacher ran in the old dry run, the loss on the student's features did not."""
    teacher_calls = []

    class FakeTeacher(torch.nn.Module):
        def forward(self, images):
            teacher_calls.append(tuple(images.shape))
            feat = torch.zeros(images.shape[0], 16, 4, 4, dtype=images.dtype)
            return types.SimpleNamespace(hidden_states=[feat] * 8)

    monkeypatch.setattr(distill_mod, "load_dinov2_teacher", lambda variant, device, tap: (FakeTeacher(), 16))
    loss_calls = []
    real_loss = distill_mod.feature_distillation_loss

    def spy(student_feat, teacher_feat, projector, loss_type="smooth_l1"):
        loss_calls.append(projector.proj.out_channels)
        return real_loss(student_feat, teacher_feat, projector, loss_type)

    monkeypatch.setattr(distill_mod, "feature_distillation_loss", spy)
    cfg = _config(distill_mode="feature")
    cfg.distill_teacher_model_dir = "dinov2_vitb14"
    dry_run.run_dry_steps(cfg, num_classes=2, batch_size=2, device="cpu", steps=3)
    assert teacher_calls == [(2, 3, 64, 64)] * 3
    assert loss_calls == [16] * 3


def test_the_cudnn_setting_is_put_back():
    before = torch.backends.cudnn.benchmark
    dry_run.run_dry_steps(_config(), num_classes=2, batch_size=2, device="cpu", steps=1)
    assert torch.backends.cudnn.benchmark == before


def test_train_config_from_kwargs_sets_the_teacher_and_leaves_the_dict():
    kwargs = dict(
        input_size=[64, 64], output_stride=2, epochs=2, batch_size=2, lr=1e-3, ignore_index=255,
        normalize=_NORM, distill_mode="feature", distill_teacher_model_dir="dinov2_vitb14",
    )
    cfg = train_config_from_kwargs(kwargs)
    assert cfg.distill_mode == "feature" and cfg.distill_teacher_model_dir == "dinov2_vitb14"
    assert kwargs["distill_teacher_model_dir"] == "dinov2_vitb14"
    kwargs.pop("distill_teacher_model_dir")
    assert train_config_from_kwargs(kwargs).distill_teacher_model_dir is None
