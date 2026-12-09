# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""GPU augmentation: a batch finished on the device is the batch the dataset would have made.

With ``finish_on_device`` set, SegDataset hands over uint8 patches and leaves
the photometric step and the normalisation to device_finish. Everything here
runs on the CPU device; the code is the same on CUDA, where train() turns it
on.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from segcore.training.dataset import SegDataset
from segcore.training.device_finish import DeviceFinisher, apply_photometric, finish_batch
from segcore.training.model import build_model
from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_train import run_train_epoch

_CPU = torch.device("cpu")


def _dataset(root, ids, normalize, **kw) -> SegDataset:
    """64-pixel images cut into 32-pixel patches, trained at 32: the patch is the input size."""
    args = dict(
        images_dir=root / "images",
        masks_dir=root / "masks",
        split_ids=ids,
        input_size=[32, 32],
        normalize=normalize,
        output_stride=2,
        patch_size=32,
        patches_per_image=2,
        augment_enabled=True,
        augment_hflip_prob=0.5,
        augment_rotate90_prob=0.5,
    )
    args.update(kw)
    return SegDataset(**args)


def _finish(ds, items, epoch=1):
    images = torch.stack([it[0] for it in items])
    pending = torch.stack([it[3] for it in items])
    return DeviceFinisher(ds, _CPU, epoch)(images, pending)


class TestDatasetPassesToFinisher:
    def test_without_a_photometric_step_the_finished_batch_is_the_datasets_own(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        plain = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        dev.finish_on_device = True
        a = [plain[i] for i in range(8)]
        b = [dev[i] for i in range(8)]
        for (_, ma, wa), (ib, mb, wb, pb) in zip(a, b):
            assert ib.dtype == torch.uint8 and tuple(ib.shape) == (32, 32, 3)
            assert not bool(pb)
            assert torch.equal(ma, mb) and torch.equal(wa, wb)
        assert torch.equal(_finish(dev, b), torch.stack([it[0] for it in a]))

    def test_the_step_is_left_pending_when_the_patch_is_the_input_size(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        # The step is skipped, not run: the dataset's draws, and so its patches
        # and flips, are those of a dataset with no photometric step at all.
        photometric = dict(augment_brightness=0.2, augment_contrast=0.2, augment_noise_std=0.05)
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, **photometric)
        bare = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        dev.finish_on_device = bare.finish_on_device = True
        for i in range(8):
            got, want = dev[i], bare[i]
            assert bool(got[3])
            assert torch.equal(got[0], want[0])

    def test_a_patch_that_is_resized_has_its_step_in_the_dataset(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        # Resizing after the step would not commute with it, so the dataset
        # runs it as before and only the normalisation moves.
        kw = dict(patch_size=64, augment_brightness=0.2, augment_contrast=0.2, augment_noise_std=0.05)
        plain = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, **kw)
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, **kw)
        dev.finish_on_device = True
        a = [plain[i] for i in range(8)]
        b = [dev[i] for i in range(8)]
        assert not any(bool(it[3]) for it in b)
        assert torch.equal(_finish(dev, b), torch.stack([it[0] for it in a]))

    def test_return_meta_keeps_its_dict_and_gains_the_flag(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, return_meta=True)
        dev.finish_on_device = True
        img, _mask, meta, pending = dev[0]
        assert img.dtype == torch.uint8
        assert set(meta) == {"stem_idx", "hflip", "vflip", "rot90_k", "sample_weight"}
        assert pending.dtype == torch.bool


class _Draws:
    """Stands in for the dataset's numpy stream: no flips, and the photometric draws given."""

    def __init__(self, brightness_u: float, contrast_u: float, noise: np.ndarray):
        self._uniform = [brightness_u, contrast_u]
        self._noise = noise

    def random(self):
        return 1.0

    def uniform(self, low, high):
        return self._uniform.pop(0)

    def normal(self, loc, scale, size):
        return self._noise


class TestSameStep:
    def test_the_device_step_matches_the_datasets_on_the_same_draws(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        rng = np.random.default_rng(7)
        src = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        noise = rng.normal(0.0, 0.05, src.shape).astype("float32")
        ds = _dataset(
            synthetic_data_dir, synthetic_split_ids, default_normalize,
            augment_brightness=0.3, augment_contrast=0.3, augment_noise_std=0.05,
        )
        ds._rng = _Draws(0.2, -0.25, noise)
        out, _, _ = ds._apply_augment(Image.fromarray(src, "RGB"), Image.new("L", (32, 32), 0))
        want = np.asarray(out).astype(np.int16)

        x = torch.from_numpy(src).permute(2, 0, 1)[None].float() / 255.0
        got = apply_photometric(
            x,
            torch.full((1, 1, 1, 1), 1.2),
            torch.full((1, 1, 1, 1), 0.75),
            torch.from_numpy(noise).permute(2, 0, 1)[None],
        )
        got = (got[0].permute(1, 2, 0) * 255.0).round().to(torch.int16).numpy()
        diff = np.abs(got - want)
        # float32 sums in a different order can land a value on the other
        # side of a step of 1/255; nothing else may differ.
        assert diff.max() <= 1
        assert (diff > 0).mean() < 0.01

    def test_only_the_pending_samples_get_the_step(self):
        images = torch.full((2, 8, 8, 3), 128, dtype=torch.uint8)
        pending = torch.tensor([True, False])
        zero, one = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        out = finish_batch(images, pending, zero, one, 0.5, 0.0, 0.0, torch.Generator().manual_seed(0))
        assert torch.equal(out[1], torch.full((3, 8, 8), 128.0).div(255.0))
        # brightness is one factor per sample, in [0.5, 1.5]
        assert out[0].unique().numel() == 1
        assert 63 / 255 <= float(out[0, 0, 0, 0]) <= 192 / 255
        assert not torch.equal(out[0], out[1])

    def test_the_draws_are_fixed_per_epoch(self, synthetic_data_dir, synthetic_split_ids, default_normalize):
        ds = _dataset(
            synthetic_data_dir, synthetic_split_ids, default_normalize,
            augment_brightness=0.2, augment_contrast=0.2, augment_noise_std=0.05,
        )
        images = torch.full((4, 32, 32, 3), 100, dtype=torch.uint8)
        pending = torch.ones(4, dtype=torch.bool)
        first = DeviceFinisher(ds, _CPU, 3)(images, pending)
        assert torch.equal(first, DeviceFinisher(ds, _CPU, 3)(images, pending))
        assert not torch.equal(first, DeviceFinisher(ds, _CPU, 4)(images, pending))


class _Recorder(nn.Module):
    """The model, keeping every input batch it is given."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.seen: list[torch.Tensor] = []

    def forward(self, x, return_features: bool = False):
        self.seen.append(x.detach().clone())
        return self.inner(x, return_features=return_features)


def _epoch_inputs(ds, distill_on: bool) -> torch.Tensor:
    model = _Recorder(build_model("simpleunet", num_classes=2, output_stride=2, base_channels=8))
    config = TrainConfig(
        input_size=[32, 32], output_stride=2, epochs=1, batch_size=4, lr=1e-3,
        ignore_index=255, normalize=ds.normalize,
    )
    distill = SimpleNamespace(
        distill_projector=None, teacher_model_online=None, distill_on=distill_on,
        distill_spatial=False, distill_online=False,
        teacher_model_online2=None, distill_projector2=None,
    )
    run_train_epoch(
        model, 1, DataLoader(ds, batch_size=4, shuffle=False), torch.optim.SGD(model.parameters(), lr=1e-3),
        torch.amp.GradScaler("cpu", enabled=False), _CPU, False, False, False,
        config, 2, list(ds.split_ids), [], [0, 1], None, "ce", 0.0, 0.5, 1, 1.0,
        distill, lambda _msg: None, None,
    )
    return torch.cat(model.seen)


class TestTrainEpoch:
    def test_the_model_is_given_the_batch_the_dataset_would_have_made(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        plain = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        dev.finish_on_device = True
        assert torch.equal(_epoch_inputs(dev, False), _epoch_inputs(plain, False))

    def test_so_is_it_on_the_distillation_layout(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        # Distillation reads the third element as a dict, and an online
        # teacher reads the same input the student does.
        plain = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, return_meta=True)
        dev = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize, return_meta=True)
        dev.finish_on_device = True
        assert torch.equal(_epoch_inputs(dev, True), _epoch_inputs(plain, True))


class TestConfig:
    def test_on_by_default(self):
        config = TrainConfig(
            input_size=[32, 32], output_stride=2, epochs=1, batch_size=4, lr=1e-3,
            ignore_index=255, normalize={"mean": [0.0] * 3, "std": [1.0] * 3},
        )
        assert config.gpu_augment is True

    def test_can_be_turned_off(self):
        config = TrainConfig(
            input_size=[32, 32], output_stride=2, epochs=1, batch_size=4, lr=1e-3,
            ignore_index=255, normalize={"mean": [0.0] * 3, "std": [1.0] * 3},
            gpu_augment=False,
        )
        assert config.gpu_augment is False
