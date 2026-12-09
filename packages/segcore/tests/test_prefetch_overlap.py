# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The next training batch is loaded while the GPU runs the step, and the batches stay the same.

_CudaPrefetcher.stage_next() loads the next batch; run_train_epoch calls it
once the backward pass is queued. On a CPU device the prefetcher has no
stream and copies with a plain .to(), so all of this runs without a GPU.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from segcore.training.dataset import SegDataset
from segcore.training.model import build_model
from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_train import run_train_epoch
from segcore.training.train_phase_utils import _CudaPrefetcher

_CPU = torch.device("cpu")


class _Numbers(Dataset):
    """Item i is (i, i), and every load is counted."""

    def __init__(self, n: int):
        self.n = n
        self.loads = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.loads += 1
        return torch.tensor(float(i)), torch.tensor(i)


class TestStaging:
    def test_every_batch_in_order_when_stage_next_is_never_called(self):
        loader = DataLoader(_Numbers(10), batch_size=3)
        got = [b[1].tolist() for b in _CudaPrefetcher(loader, _CPU)]
        assert got == [b[1].tolist() for b in loader]

    def test_stage_next_loads_the_next_batch_once_per_step(self):
        ds = _Numbers(9)
        it = iter(_CudaPrefetcher(DataLoader(ds, batch_size=3), _CPU))
        assert ds.loads == 3  # the first batch, ready before the first step
        assert next(it)[1].tolist() == [0, 1, 2]
        assert ds.loads == 3  # handing a batch over loads nothing
        it.stage_next()
        it.stage_next()
        assert ds.loads == 6
        assert next(it)[1].tolist() == [3, 4, 5]
        it.stage_next()
        assert next(it)[1].tolist() == [6, 7, 8]
        it.stage_next()
        with pytest.raises(StopIteration):
            next(it)


class _Counted(SegDataset):
    """SegDataset counting the patches it has made."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.loads = 0

    def __getitem__(self, idx):
        self.loads += 1
        return super().__getitem__(idx)


class _Recorder(nn.Module):
    """The model, keeping each input batch and how many patches had been made when it came."""

    def __init__(self, inner: nn.Module, ds: _Counted):
        super().__init__()
        self.inner = inner
        self.ds = ds
        self.seen: list[tuple[torch.Tensor, int]] = []

    def forward(self, x, return_features: bool = False):
        self.seen.append((x.detach().clone(), self.ds.loads))
        return self.inner(x, return_features=return_features)


def _epoch(root, ids, normalize, through_prefetcher: bool):
    ds = _Counted(
        images_dir=root / "images", masks_dir=root / "masks", split_ids=ids,
        input_size=[32, 32], normalize=normalize, output_stride=2,
        patch_size=32, patches_per_image=2, augment_enabled=True,
        augment_hflip_prob=0.5, augment_rotate90_prob=0.5,
        augment_brightness=0.2, augment_contrast=0.2, augment_noise_std=0.05,
    )
    # As train() sets it on a CUDA run.
    ds.finish_on_device = True
    model = _Recorder(build_model("simpleunet", num_classes=2, output_stride=2, base_channels=8), ds)
    config = TrainConfig(
        input_size=[32, 32], output_stride=2, epochs=1, batch_size=4, lr=1e-3,
        ignore_index=255, normalize=normalize,
    )
    distill = SimpleNamespace(
        distill_projector=None, teacher_model_online=None, distill_on=False,
        distill_spatial=False, distill_online=False,
        teacher_model_online2=None, distill_projector2=None,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    # is_cuda routes the epoch through _CudaPrefetcher; the device stays the CPU.
    run_train_epoch(
        model, 1, loader, torch.optim.SGD(model.parameters(), lr=1e-3),
        torch.amp.GradScaler("cpu", enabled=False), _CPU, through_prefetcher, False, False,
        config, 2, list(ids), [], [0, 1], None, "ce", 0.0, 0.5, 1, 1.0,
        distill, lambda _msg: None, None,
    )
    sizes = [len(b) for b in DataLoader(range(len(ds)), batch_size=4)]
    return model.seen, sizes


class TestTrainEpoch:
    def test_the_next_batch_is_made_after_the_step_is_queued(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        seen, sizes = _epoch(synthetic_data_dir, synthetic_split_ids, default_normalize, True)
        # When step k runs, batches 0..k have been made and k+1 not yet: it
        # is made after the backward pass, not before the forward one.
        made = [sum(sizes[:k + 1]) for k in range(len(sizes))]
        assert [n for _, n in seen] == made

    def test_the_model_is_given_the_batches_it_was_given_without_it(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        staged, _ = _epoch(synthetic_data_dir, synthetic_split_ids, default_normalize, True)
        plain, _ = _epoch(synthetic_data_dir, synthetic_split_ids, default_normalize, False)
        assert len(staged) == len(plain) > 1
        for (a, _), (b, _) in zip(staged, plain):
            assert torch.equal(a, b)
