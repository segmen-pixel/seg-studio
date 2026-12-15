# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A training step that runs out of CUDA memory runs again in pieces instead of ending the run.

run_train_epoch with an OomSplit runs the step again on the same batch in twice
as many pieces, each piece's gradients added to the others' before the one
update; without one (the VRAM dry run) the error goes to the caller. On the CPU
a model that raises CUDA's out-of-memory error above a batch size stands in for
a card that is full.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from segcore.training.model import build_model
from segcore.training.train_config import TrainConfig
from segcore.training.train_phase_train import OomSplit, run_train_epoch

_NO_DISTILL = SimpleNamespace(
    distill_projector=None, teacher_model_online=None, distill_on=False,
    distill_spatial=False, distill_online=False,
    teacher_model_online2=None, distill_projector2=None,
)


class _Full(nn.Module):
    """*inner*, out of CUDA memory above *cap* samples; records the batch sizes it was given."""

    def __init__(self, inner: nn.Module, cap: int, message: str = "CUDA out of memory. Tried to allocate 2.00 GiB"):
        super().__init__()
        self.inner = inner
        self.cap = cap
        self.message = message
        self.seen: list[int] = []

    def forward(self, x, **kwargs):
        self.seen.append(int(x.shape[0]))
        if x.shape[0] > self.cap:
            raise RuntimeError(self.message)
        return self.inner(x, **kwargs)


def _loader(n: int = 16, batch: int = 8) -> DataLoader:
    g = torch.Generator().manual_seed(1)
    images = torch.rand(n, 3, 32, 32, generator=g)
    masks = (torch.rand(n, 16, 16, generator=g) > 0.8).long()
    return DataLoader(TensorDataset(images, masks, torch.ones(n)), batch_size=batch, shuffle=False)


def _epochs(model, normalize, oom_split, epochs=(1,), loss_type="focal", dice_weight=0.5,
            tversky_weight=1.0, lr=1e-3, accum=1):
    loader = _loader()
    config = TrainConfig(
        input_size=[32, 32], output_stride=2, epochs=2, batch_size=8, lr=lr,
        ignore_index=255, normalize=normalize,
    )
    config.tversky_weight = tversky_weight
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    messages: list[str] = []
    for epoch in epochs:
        run_train_epoch(
            model, epoch, loader, optimizer, scaler, torch.device("cpu"), False, False, False,
            config, 2, [], [], [0, 1], None, loss_type, 0.0, dice_weight, accum, 1.0,
            _NO_DISTILL, messages.append, None, oom_split=oom_split,
        )
    return messages


def _unet():
    torch.manual_seed(0)
    return build_model("simpleunet", num_classes=2, output_stride=2, base_channels=8)


class TestBounds:
    @pytest.mark.parametrize("pieces, n, want", [
        (1, 8, [(0, 8)]),
        (2, 8, [(0, 4), (4, 8)]),
        (4, 8, [(0, 2), (2, 4), (4, 6), (6, 8)]),
        (2, 5, [(0, 3), (3, 5)]),
        (8, 5, [(0, 3), (3, 5)]),      # never a piece of one
        (4, 3, [(0, 3)]),
    ])
    def test_the_pieces_are_as_even_as_they_go(self, pieces, n, want):
        split = OomSplit()
        split.pieces = pieces
        assert split.bounds(n) == want

    def test_a_batch_splits_down_to_pieces_of_two(self):
        split = OomSplit()
        got = []
        while split.can_split(128):
            split.pieces *= 2
            got.append(split.pieces)
        assert got[-1] == 64 and {b - a for a, b in split.bounds(128)} == {2}


class TestOutOfMemory:
    def test_the_step_runs_again_in_pieces_and_the_run_goes_on(self, default_normalize):
        model = _Full(_unet(), cap=4)
        before = [p.detach().clone() for p in model.parameters()]
        split = OomSplit()
        msgs = _epochs(model, default_normalize, split)
        assert split.pieces == 2
        assert model.seen == [8, 4, 4, 4, 4]
        oom = [m for m in msgs if "CUDA out of memory" in m]
        assert len(oom) == 1 and "epoch 1, step 1: the batch of 8 now runs in 2 pieces of 4" in oom[0]
        assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))

    def test_the_pieces_hold_for_the_rest_of_the_run(self, default_normalize):
        model = _Full(_unet(), cap=4)
        split = OomSplit()
        _epochs(model, default_normalize, split, epochs=(1, 2))
        assert model.seen[5:] == [4, 4, 4, 4]

    def test_the_update_is_the_one_the_whole_batch_makes(self, default_normalize):
        """With a loss that is a mean over the pixels (cross-entropy only) and a model
        without batch statistics, two pieces of four make the update a batch of eight makes."""
        def conv():
            torch.manual_seed(0)
            return nn.Conv2d(3, 2, 3, stride=2, padding=1)

        whole = conv()
        _epochs(whole, default_normalize, None, loss_type="ce", dice_weight=0.0, tversky_weight=0.0, lr=0.5)
        pieces = _Full(conv(), cap=4)
        split = OomSplit()
        _epochs(pieces, default_normalize, split, loss_type="ce", dice_weight=0.0, tversky_weight=0.0, lr=0.5)
        assert split.pieces == 2
        for a, b in zip(whole.parameters(), pieces.inner.parameters()):
            assert torch.allclose(a, b, rtol=0, atol=1e-6)

    def test_without_a_splitter_the_error_reaches_the_caller(self, default_normalize):
        model = _Full(_unet(), cap=4)
        with pytest.raises(RuntimeError, match="out of memory"):
            _epochs(model, default_normalize, None)
        assert model.seen == [8]

    def test_a_piece_is_never_smaller_than_two(self, default_normalize):
        model = _Full(_unet(), cap=1)
        split = OomSplit()
        with pytest.raises(RuntimeError, match="out of memory"):
            _epochs(model, default_normalize, split)
        assert model.seen == [8, 4, 2] and split.pieces == 4

    def test_another_error_is_not_taken_for_one_of_memory(self, default_normalize):
        model = _Full(_unet(), cap=4, message="Expected input batch_size to match target batch_size")
        split = OomSplit()
        with pytest.raises(RuntimeError, match="batch_size to match"):
            _epochs(model, default_normalize, split)
        assert split.pieces == 1 and model.seen == [8]


def test_train_hands_one_splitter_to_every_epoch(tmp_path, monkeypatch, default_normalize):
    """train() makes one OomSplit for the run, so the pieces an error asked for hold."""
    import segcore.training.train as train_module

    seen = []
    real = train_module.run_train_epoch

    def spy(*args, **kwargs):
        seen.append(kwargs.get("oom_split"))
        return real(*args, **kwargs)

    monkeypatch.setattr(train_module, "run_train_epoch", spy)
    prepared = tmp_path / "prepared"
    for sub in ("images", "masks", "splits"):
        (prepared / sub).mkdir(parents=True)
    rng = np.random.default_rng(7)
    ids = [f"s_{i:02d}" for i in range(6)]
    for i, stem in enumerate(ids):
        Image.fromarray(rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8), "RGB").save(
            prepared / "images" / f"{stem}.png")
        mask = np.zeros((48, 48), dtype=np.uint8)
        mask[8 + 2 * i:28 + 2 * i, 10:30] = 1
        Image.fromarray(mask, "L").save(prepared / "masks" / f"{stem}.png")
    (prepared / "splits" / "train.txt").write_text("\n".join(ids[:4]) + "\n")
    (prepared / "splits" / "val.txt").write_text("\n".join(ids[4:]) + "\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = TrainConfig(
        input_size=[48, 48], output_stride=2, epochs=2, batch_size=2, lr=1e-3,
        ignore_index=255, normalize=default_normalize, arch="simpleunet", base_channels=8,
        patch_size=0, sw_stride=0, augment_enabled=False, early_stopping_patience=10,
        min_epochs=1, auto_epochs=False, device="cpu", active_class_ids=[0, 1],
    )
    train_module.train(prepared, run_dir, 2, config, lambda _s: None, lambda: False)
    assert len(seen) == 2 and isinstance(seen[0], OomSplit) and seen[0] is seen[1]


class TestFewerPieces:
    def test_the_batch_goes_back_to_fewer_pieces_when_the_step_fits(self):
        split = OomSplit()
        split.pieces = 4
        assert split.try_fewer(limit_mb=10000, reserved_mb=3000, allocated_mb=1000)
        assert split.pieces == 2

    def test_not_while_half_as_many_pieces_would_not_fit(self):
        split = OomSplit()
        split.pieces = 2
        assert not split.try_fewer(limit_mb=5000, reserved_mb=3000, allocated_mb=1000)
        assert split.pieces == 2

    def test_a_return_that_ran_out_holds_off_until_the_limit_rises(self):
        split = OomSplit()
        split.pieces = 2
        assert split.try_fewer(10000, 3000, 1000) and split.pieces == 1
        split.ran_out()
        split.pieces = 2
        assert not split.try_fewer(10000, 3000, 1000)
        assert not split.try_fewer(10000 + OomSplit.RETRY_STEP_MB - 1, 3000, 1000)
        assert split.try_fewer(10000 + OomSplit.RETRY_STEP_MB, 3000, 1000)

    def test_a_return_that_held_for_an_epoch_is_not_blamed_later(self):
        split = OomSplit()
        split.pieces = 2
        assert split.try_fewer(10000, 3000, 1000)
        split.settle()
        split.ran_out()
        split.pieces = 2
        assert split.try_fewer(10000, 3000, 1000)

    def test_in_an_epoch_a_return_that_runs_out_splits_again(self, default_normalize):
        model = _Full(_unet(), cap=4)
        split = OomSplit()
        split.pieces = 2
        assert split.try_fewer(10000, 3000, 1000) and split.pieces == 1
        _epochs(model, default_normalize, split)
        assert model.seen == [8, 4, 4, 4, 4] and split.pieces == 2
        assert not split.try_fewer(10000, 3000, 1000)
