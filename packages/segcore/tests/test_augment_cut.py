# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The augmentation cut (training/augment_cut.py, TrainConfig.augment_off_at_stop).

When the augmentation goes off and when the run then ends, and, through
train() on a tiny CPU run, that the batches after the cut come without it --
with loader workers too, which hold their own copy of the dataset -- that
the dataset gets its amounts back afterwards, and that a run without the
cut stops as before.

The training images are dark on the left and bright on the right, and the
only augmentation is a left-right flip with probability 1, so the first
batch of an epoch says whether that epoch was augmented.
"""
from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest
import torch
from PIL import Image

from segcore.training.augment_cut import (
    AUGMENT_AMOUNTS,
    MIN_BUDGET,
    AugmentCut,
    augmentation_on,
    tail_epochs,
)
from segcore.training.dataset import SegDataset
from segcore.training.train_config import TrainConfig, train_config_from_kwargs

train_module = importlib.import_module("segcore.training.train")

NORMALIZE = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
_REQUIRED = dict(input_size=[48, 48], output_stride=2, epochs=80, batch_size=2, lr=1e-3,
                 ignore_index=255, normalize=NORMALIZE)


# ---------------------------------------------------------------- the rule


def test_the_tail_is_a_third_rounded_up_to_a_validation_round():
    assert tail_epochs(40) == 15
    assert tail_epochs(45) == 15
    assert tail_epochs(100) == 35
    assert tail_epochs(240) == 80


def test_the_early_stop_sets_the_cut_and_the_end():
    cut = AugmentCut(320)
    assert all(cut.step(False, e) is None for e in range(1, 100))
    assert cut.step(True, 100) == "cut"
    assert (cut.cut_after, cut.end_at, cut.by_rule) == (100, 135, True)
    # The early stop is not read after the cut.
    assert all(cut.step(True, e) is None for e in range(101, 135))
    assert cut.step(False, 135) == "end"


def test_no_stop_by_three_quarters_cuts_there_and_runs_to_the_budget():
    cut = AugmentCut(320)
    assert all(cut.step(False, e) is None for e in range(1, 240))
    assert cut.step(False, 240) == "cut"
    assert (cut.cut_after, cut.end_at, cut.by_rule) == (240, 320, False)
    # The loop ends at the budget by itself.
    assert all(cut.step(False, e) is None for e in range(241, 321))


def test_a_stop_at_three_quarters_counts_as_the_early_stop():
    cut = AugmentCut(320)
    assert cut.step(True, 240) == "cut"
    assert cut.by_rule is True


def test_the_end_never_passes_the_budget():
    cut = AugmentCut(200)
    assert cut.step(True, 145) == "cut"
    assert cut.end_at == 195
    cut = AugmentCut(200)
    assert cut.step(True, 150) == "cut"
    assert cut.end_at == 200
    assert all(cut.step(False, e) is None for e in range(151, 201))


def test_switch_off_zeroes_every_amount_and_restore_puts_them_back():
    class _Ds:
        augment_enabled = True

    ds = _Ds()
    for i, k in enumerate(AUGMENT_AMOUNTS):
        setattr(ds, k, 0.05 * (i + 1))
    before = {k: getattr(ds, k) for k in AUGMENT_AMOUNTS}
    cut = AugmentCut(80)
    assert augmentation_on(ds)
    cut.switch_off(ds)
    assert all(getattr(ds, k) == 0.0 for k in AUGMENT_AMOUNTS)
    assert not augmentation_on(ds)
    cut.restore(ds)
    assert {k: getattr(ds, k) for k in AUGMENT_AMOUNTS} == before
    cut.restore(ds)  # nothing saved any more: a no-op
    assert {k: getattr(ds, k) for k in AUGMENT_AMOUNTS} == before


def test_the_amounts_are_every_augment_setting_of_the_dataset():
    params = {p for p in inspect.signature(SegDataset.__init__).parameters if p.startswith("augment_")}
    assert params - {"augment_enabled"} == set(AUGMENT_AMOUNTS)


def test_the_config_default_is_off_and_the_kwargs_pass_it():
    assert TrainConfig(**_REQUIRED).augment_off_at_stop is False
    assert train_config_from_kwargs(dict(_REQUIRED, augment_off_at_stop=True)).augment_off_at_stop is True


# ---------------------------------------------------------------- through train()


def _build_prepared(root):
    prepared = root / "prepared"
    for d in ("images", "masks", "splits"):
        (prepared / d).mkdir(parents=True)
    ids = [f"s_{i:02d}" for i in range(6)]
    for i, stem in enumerate(ids):
        img = np.full((48, 48, 3), 30, dtype=np.uint8)
        img[:, 24:] = 220
        Image.fromarray(img, "RGB").save(prepared / "images" / f"{stem}.png")
        mask = np.zeros((48, 48), dtype=np.uint8)
        mask[8 + 2 * i: 28 + 2 * i, 10:30] = 1
        Image.fromarray(mask, "L").save(prepared / "masks" / f"{stem}.png")
    (prepared / "splits" / "train.txt").write_text("\n".join(ids[:4]) + "\n")
    (prepared / "splits" / "val.txt").write_text("\n".join(ids[4:]) + "\n")
    return prepared


def _run(tmp_path, monkeypatch, *, epochs, cut, hflip=1.0, workers=0, stop_from=None):
    """train() on the tiny project. Returns metrics, the log lines, whether
    each epoch's first batch was flipped, and the training dataset."""
    torch.manual_seed(1234)
    np.random.seed(1234)
    monkeypatch.setenv("SEG_NUM_WORKERS", str(workers))
    if stop_from is not None:
        monkeypatch.setattr(train_module, "early_stop_due", lambda _s, _c, e: e >= stop_from)
    flipped: dict[int, bool] = {}
    datasets: list = []
    inner = train_module.run_train_epoch

    def spy(model, epoch, loader, *args, **kwargs):
        x = next(iter(loader))[0]
        flipped[int(epoch)] = bool(x[..., :24].mean() > x[..., 24:].mean())
        datasets.append(loader.dataset)
        return inner(model, epoch, loader, *args, **kwargs)

    monkeypatch.setattr(train_module, "run_train_epoch", spy)
    prepared = _build_prepared(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = TrainConfig(
        **dict(_REQUIRED, epochs=epochs),
        arch="simpleunet",
        base_channels=8,
        patch_size=0,
        sw_stride=0,
        crop_foreground=False,
        augment_enabled=True,
        augment_hflip_prob=hflip,
        augment_off_at_stop=cut,
        use_class_weights=True,
        early_stopping_patience=15,
        min_epochs=1,
        auto_epochs=False,
        device="cpu",
        active_class_ids=[0, 1],
    )
    logs: list[str] = []
    metrics = train_module.train(prepared, run_dir, 2, config, logs.append, lambda: False)
    return metrics, logs, flipped, datasets[-1]


def _last_epoch(logs, epochs):
    return max(int(m.split("/")[0].split()[-1]) for m in logs if m.startswith("Epoch ") and f"/{epochs} " in m)


def test_the_early_stop_turns_the_augmentation_off_and_the_run_ends_a_third_later(tmp_path, monkeypatch):
    metrics, logs, flipped, ds = _run(tmp_path, monkeypatch, epochs=40, cut=True, stop_from=12)
    assert all(flipped[e] for e in range(1, 13))
    assert not any(flipped[e] for e in range(13, 18))
    assert _last_epoch(logs, 40) == 17
    assert any("Augmentation off from epoch 13 on (the early stop would have ended the run here" in m
               and "the run ends at epoch 17" in m for m in logs)
    assert any(m.startswith("Ending at epoch 17, 5 epochs after the augmentation went off") for m in logs)
    assert not any(m.startswith("Early stopping at epoch") for m in logs)
    assert metrics["augment_off_after_epoch"] == 12
    assert metrics["augment_off_by"] == "early_stop"
    assert ds.augment_hflip_prob == 1.0  # given back after the loop


def test_loader_workers_get_the_cut_and_the_budget_share_sets_it(tmp_path, monkeypatch):
    # No early stop (the rule is replaced by one that never fires): the cut
    # comes after three quarters of the 20 epochs, and the run goes to 20.
    metrics, logs, flipped, ds = _run(tmp_path, monkeypatch, epochs=MIN_BUDGET, cut=True, workers=2,
                                      stop_from=10 ** 6)
    assert any("SEG_NUM_WORKERS override: workers=2" in m for m in logs)
    assert all(flipped[e] for e in range(1, 16))
    assert not any(flipped[e] for e in range(16, 21))
    assert _last_epoch(logs, 20) == 20
    assert any("Augmentation off from epoch 16 on (no early stop by 75 % of the budget" in m for m in logs)
    assert metrics["augment_off_by"] == "budget"
    assert ds.augment_hflip_prob == 1.0


def test_without_the_cut_the_early_stop_stops_as_before(tmp_path, monkeypatch):
    metrics, logs, flipped, _ds = _run(tmp_path, monkeypatch, epochs=40, cut=False, stop_from=12)
    assert all(flipped.values())
    assert _last_epoch(logs, 40) == 12
    assert any(m.startswith("Early stopping at epoch 12") for m in logs)
    assert not any("Augmentation" in m and "cut" in m for m in logs)
    assert "augment_off_after_epoch" not in metrics


@pytest.mark.parametrize(
    ("epochs", "hflip", "why"),
    [(40, 0.0, "the run has no augmentation"), (12, 1.0, "12 epochs, fewer than 20")],
)
def test_no_cut_without_augmentation_or_on_a_short_budget(tmp_path, monkeypatch, epochs, hflip, why):
    metrics, logs, _flipped, _ds = _run(tmp_path, monkeypatch, epochs=epochs, cut=True, hflip=hflip,
                                        stop_from=8)
    assert any(f"Augmentation cut: off ({why})" in m for m in logs)
    assert _last_epoch(logs, epochs) == 8
    assert any(m.startswith("Early stopping at epoch 8") for m in logs)
    assert "augment_off_after_epoch" not in metrics
