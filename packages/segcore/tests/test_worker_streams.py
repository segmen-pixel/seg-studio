# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Loader workers start a new augmentation stream each time they start, and take a tuned fg_patch_prob.

A persistent worker holds the copy of the training dataset it was given when it
started. Two things went wrong with that copy:

- it seeded its random stream from the worker id alone, so every rebuild of
  the loader after hard-negative mining started the streams over and drew the
  first epoch's patch positions, flips and noise again;
- fg_patch_prob, which train() tunes from precision and recall, changed only in
  the training process, so the workers kept the old value until a mining round
  rebuilt the loader, or for the whole run if none did.

The stream tests start real workers. The fg_patch_prob test runs train() with
loader kwargs that say the loader has workers, and builds every loader without
them.
"""
from __future__ import annotations

import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import segcore.training.train as train_mod
from segcore.training.dataset import SegDataset
from segcore.training.train_config import TrainConfig


def _dataset(root, ids, normalize) -> SegDataset:
    # 16-pixel patches from 64-pixel images: the position is drawn too.
    return SegDataset(
        images_dir=root / "images", masks_dir=root / "masks", split_ids=ids,
        input_size=[64, 64], normalize=normalize, output_stride=2,
        patch_size=16, patches_per_image=2, augment_enabled=True,
        augment_hflip_prob=0.5, augment_rotate90_prob=0.5, augment_noise_std=0.05,
    )


def _images(ds: SegDataset, workers: int) -> list[torch.Tensor]:
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers,
                        persistent_workers=workers > 0)
    out = [batch[0] for batch in loader]
    del loader
    return out


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


class TestStreams:
    def test_a_rebuilt_loader_does_not_draw_the_first_patches_again(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        ds = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        assert not _same(_images(ds, 2), _images(ds, 2))

    def test_workers_reproduce_under_the_same_torch_seed(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        torch.manual_seed(5)
        first = _images(_dataset(synthetic_data_dir, synthetic_split_ids, default_normalize), 2)
        torch.manual_seed(5)
        again = _images(_dataset(synthetic_data_dir, synthetic_split_ids, default_normalize), 2)
        assert _same(first, again)

    def test_without_workers_the_stream_carries_on_across_loaders(
        self, synthetic_data_dir, synthetic_split_ids, default_normalize,
    ):
        ds = _dataset(synthetic_data_dir, synthetic_split_ids, default_normalize)
        assert not _same(_images(ds, 0), _images(ds, 0))


def _prepared(root):
    prepared = root / "prepared"
    for sub in ("images", "masks", "splits"):
        (prepared / sub).mkdir(parents=True)
    rng = np.random.default_rng(20260703)
    ids = [f"g_{i:02d}" for i in range(6)]
    for i, stem in enumerate(ids):
        Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8), "RGB").save(
            prepared / "images" / f"{stem}.png")
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[4 + 4 * i: 24 + 4 * i, 3 + 3 * i: 23 + 3 * i] = 1
        Image.fromarray(mask, "L").save(prepared / "masks" / f"{stem}.png")
    (prepared / "splits" / "train.txt").write_text("\n".join(ids[:4]) + "\n")
    (prepared / "splits" / "val.txt").write_text("\n".join(ids[4:]) + "\n")
    return prepared


def _train(tmp_path, monkeypatch, workers: int):
    """train() for a few CPU epochs with fg_patch_prob tuned after every validation round.

    Returns the values the tuning set and the fg_patch_prob of the dataset at
    each rebuild of the train loader. The loader kwargs say *workers*; every
    loader is built without workers.
    """
    real_setup = train_mod.setup_device_and_loaders
    real_build = train_mod.build_train_loader
    rebuilt: list[float] = []

    def setup(*args, **kwargs):
        s = real_setup(*args, **kwargs)
        s.train_loader_kwargs = dict(s.train_loader_kwargs, num_workers=workers)
        return s

    def build(ds, batch_size, kwargs):
        rebuilt.append(ds.fg_patch_prob)
        return real_build(ds, batch_size, dict(kwargs, num_workers=0, persistent_workers=False))

    monkeypatch.setattr(train_mod, "setup_device_and_loaders", setup)
    monkeypatch.setattr(train_mod, "build_train_loader", build)
    monkeypatch.setattr(train_mod, "should_tune_fg_patch_prob", lambda **kw: kw["did_eval"])
    monkeypatch.setattr(train_mod, "next_fg_patch_prob", lambda old, p, r: round(max(0.3, old - 0.1), 2))

    config = TrainConfig(
        input_size=[64, 64], output_stride=2, epochs=6, auto_epochs=False, batch_size=2, lr=1e-3,
        ignore_index=255, normalize={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        arch="simpleunet", base_channels=8, patch_size=32, sw_stride=24, patches_per_image=2,
        fg_patch_prob=0.7, augment_enabled=False, early_stopping_patience=0, min_epochs=1,
        device="cpu", active_class_ids=[0, 1],
    )
    lines: list[str] = []
    torch.manual_seed(1234)
    np.random.seed(1234)
    run_dir = tmp_path / f"run{workers}"
    run_dir.mkdir()
    train_mod.train(_prepared(tmp_path / f"data{workers}"), run_dir, 2, config, lines.append, lambda: False)
    tuned = [float(m) for line in lines for m in re.findall(r"fg_patch_prob: [0-9.]+ -> ([0-9.]+)", line)]
    return tuned, rebuilt


class TestTunedFgPatchProb:
    def test_a_loader_with_workers_is_rebuilt_with_each_new_value(self, tmp_path, monkeypatch):
        tuned, rebuilt = _train(tmp_path, monkeypatch, workers=2)
        assert tuned, "no validation round tuned fg_patch_prob; the test needs one"
        assert rebuilt == tuned

    def test_a_loader_without_workers_is_not_rebuilt(self, tmp_path, monkeypatch):
        tuned, rebuilt = _train(tmp_path, monkeypatch, workers=0)
        assert tuned, "no validation round tuned fg_patch_prob; the test needs one"
        assert rebuilt == []
