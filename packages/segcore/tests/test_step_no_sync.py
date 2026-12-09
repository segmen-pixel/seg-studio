# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The training step queues its backward pass without waiting for the GPU, and computes what it did.

Three places read a value back from the device before the backward pass: the
inactive-class mask (_suppress_inactive_logits), the valid-pixel mean of the
focal and cross-entropy losses (_valid_mean) and the out-of-range mask check
in run_train_epoch. The CPU tests hold the new code to the old results; the
CUDA tests, skipped without a GPU, run it under
torch.cuda.set_sync_debug_mode("error").
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from segcore.training.checkpoint_adapter import _suppress_inactive_logits
from segcore.training.dataset import SegDataset
from segcore.training.losses import _valid_mean, _valid_mean_unsynced, focal_loss
from segcore.training.model import build_model
from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_train import run_train_epoch

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _old_suppress(logits, active_class_ids):
    """_suppress_inactive_logits as it was, with the mask on the logits' device."""
    mask = torch.ones(logits.shape[1], dtype=torch.bool, device=logits.device)
    mask[active_class_ids] = False
    if not torch.any(mask):
        return logits
    logits = logits.clone()
    logits[:, mask, :, :] = -1e4
    return logits


class TestSuppress:
    def test_all_active_returns_the_logits_themselves(self):
        logits = torch.randn(2, 3, 4, 4)
        assert _suppress_inactive_logits(logits, [0, 1, 2]) is logits

    @pytest.mark.parametrize("active", [[0, 2], [0], [-1], [0, 1, 1]])
    def test_the_same_channels_are_suppressed(self, active):
        logits = torch.randn(2, 4, 4, 4)
        assert torch.equal(_suppress_inactive_logits(logits, active), _old_suppress(logits, active))


def _values_and_valid(seed: int, invalid_frac: float):
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(2, 16, 16, generator=g, dtype=torch.float32)
    valid = torch.rand(2, 16, 16, generator=g) >= invalid_frac
    return values, valid


def _mean_and_grad(fn, values, valid):
    v = values.clone().requires_grad_(True)
    out = fn(v, valid)
    out.backward()
    return out.detach(), v.grad


def _indexed(values, valid):
    return values[valid].mean() if valid.any() else values.mean()


class TestValidMean:
    def test_on_the_cpu_it_is_the_indexed_mean(self):
        values, valid = _values_and_valid(0, 0.3)
        assert torch.equal(_valid_mean(values, valid), values[valid].mean())

    @pytest.mark.parametrize("invalid_frac", [0.0, 0.3, 0.99])
    def test_unsynced_matches_the_indexed_mean_and_its_gradient(self, invalid_frac):
        values, valid = _values_and_valid(1, invalid_frac)
        assert valid.any()
        got, got_grad = _mean_and_grad(_valid_mean_unsynced, values, valid)
        want, want_grad = _mean_and_grad(_indexed, values, valid)
        assert torch.allclose(got, want, rtol=1e-6, atol=0)
        assert torch.allclose(got_grad, want_grad, rtol=1e-6, atol=0)

    def test_with_no_valid_pixel_it_is_the_mean_of_all(self):
        values, _ = _values_and_valid(2, 0.0)
        valid = torch.zeros_like(values, dtype=torch.bool)
        got, got_grad = _mean_and_grad(_valid_mean_unsynced, values, valid)
        want, want_grad = _mean_and_grad(_indexed, values, valid)
        assert torch.allclose(got, want, rtol=1e-6, atol=0)
        assert torch.allclose(got_grad, want_grad, rtol=1e-6, atol=0)


class _OutOfRange(Dataset):
    """SegDataset items with the first four pixels of each mask set to *label*."""

    def __init__(self, ds: SegDataset, label: int):
        self.ds = ds
        self.label = label

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        image, mask, third = self.ds[idx]
        mask = mask.clone()
        mask.view(-1)[:4] = self.label
        return image, mask, third


def _two_epochs(root, ids, normalize, label: int):
    ds = SegDataset(
        images_dir=root / "images", masks_dir=root / "masks", split_ids=ids,
        input_size=[32, 32], normalize=normalize, output_stride=2,
        patch_size=32, patches_per_image=2, augment_enabled=False,
    )
    loader = DataLoader(_OutOfRange(ds, label), batch_size=4, shuffle=False)
    torch.manual_seed(0)
    model = build_model("simpleunet", num_classes=2, output_stride=2, base_channels=8)
    config = TrainConfig(
        input_size=[32, 32], output_stride=2, epochs=2, batch_size=4, lr=1e-3,
        ignore_index=255, normalize=normalize,
    )
    distill = SimpleNamespace(
        distill_projector=None, teacher_model_online=None, distill_on=False,
        distill_spatial=False, distill_online=False,
        teacher_model_online2=None, distill_projector2=None,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    messages: list[str] = []
    losses = []
    for epoch in (1, 2):
        avg, _ = run_train_epoch(
            model, epoch, loader, optimizer, scaler, torch.device("cpu"), False, False, False,
            config, 2, list(ids), [], [0, 1], None, "focal", 0.0, 0.5, 1, 1.0,
            distill, messages.append, None,
        )
        losses.append(avg)
    return losses, messages


class TestOutOfRangeMask:
    def test_out_of_range_labels_train_as_ignored_ones_and_warn_once(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        got, got_msgs = _two_epochs(synthetic_data_dir, synthetic_split_ids, default_normalize, 5)
        want, want_msgs = _two_epochs(synthetic_data_dir, synthetic_split_ids, default_normalize, 255)
        assert got == want
        assert [m for m in got_msgs if "WARNING: mask has values [5]" in m] == got_msgs
        assert len(got_msgs) == 1
        assert want_msgs == []


@_CUDA
class TestOnTheGpu:
    def test_focal_loss_and_its_backward_do_not_wait(self):
        dev = torch.device("cuda")
        logits = torch.randn(2, 3, 16, 16, device=dev, requires_grad=True)
        targets = torch.randint(0, 3, (2, 16, 16), device=dev)
        targets[:, :2] = 255
        pixel_weights = torch.rand(2, 16, 16, device=dev)
        weight = torch.tensor([0.5, 1.0, 2.0], device=dev)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            loss = focal_loss(logits, targets, weight=weight, pixel_weights=pixel_weights)
            loss.backward()
        finally:
            torch.cuda.set_sync_debug_mode(0)
        want = focal_loss(logits.detach().cpu(), targets.cpu(), weight=weight.cpu(),
                          pixel_weights=pixel_weights.cpu())
        assert torch.allclose(loss.detach().cpu(), want, rtol=1e-5, atol=0)

    def test_suppress_with_every_class_active_does_not_wait(self):
        logits = torch.randn(2, 3, 8, 8, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = _suppress_inactive_logits(logits, [0, 1, 2])
        finally:
            torch.cuda.set_sync_debug_mode(0)
        assert out is logits
