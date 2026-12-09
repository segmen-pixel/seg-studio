# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Validation metric updates are skipped on epochs that throw them away.

rfdetr updated its mAP metrics on every validation batch of every epoch --
RLE-encoding each predicted mask at the source resolution, twice -- and reset
them unused on the four epochs in five that eval_interval=5 does not evaluate.
On 1280x960 photos that was about half of every epoch with the GPU idle.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

coco_eval = pytest.importorskip("rfdetr.training.callbacks.coco_eval")

from segcore.instseg.train_rfdetr import (  # noqa: E402
    _EVAL_INTERVAL,
    _epoch_discards_metrics,
    _skip_discarded_validation_updates,
)


def _patched_class():
    # A subclass, so the real callback is never modified by the test run.
    class Callback(coco_eval.COCOEvalCallback):
        pass

    assert _skip_discarded_validation_updates(lambda _m: None, Callback)
    return Callback


def _callback(cls, interval=_EVAL_INTERVAL):
    cb = cls.__new__(cls)
    cb._eval_interval = interval
    return cb


def _trainer(epoch_index, max_epochs=80):
    return SimpleNamespace(current_epoch=epoch_index, max_epochs=max_epochs)


def test_an_epoch_that_is_not_evaluated_does_no_metric_work():
    cb = _callback(_patched_class())
    # outputs=None would raise inside rfdetr's update: returning cleanly
    # shows the update never ran.
    assert cb.on_validation_batch_end(_trainer(0), None, None, None, 0) is None


@pytest.mark.parametrize("epoch_index,max_epochs", [(4, 80), (9, 80), (79, 80), (12, 13)])
def test_an_evaluated_epoch_and_the_last_still_update(epoch_index, max_epochs):
    cb = _callback(_patched_class())
    with pytest.raises(TypeError):
        cb.on_validation_batch_end(_trainer(epoch_index, max_epochs), None, None, None, 0)


def test_evaluating_every_epoch_skips_nothing():
    cb = _callback(_patched_class(), interval=1)
    with pytest.raises(TypeError):
        cb.on_validation_batch_end(_trainer(0), None, None, None, 0)


def test_the_skip_is_exactly_the_epochs_rfdetr_resets():
    # Drive rfdetr's own on_validation_epoch_end and record, per epoch,
    # whether it computed or reset; the skip has to agree on every one.
    computed = []

    class Recorder(coco_eval.COCOEvalCallback):
        def _compute_and_log(self, trainer, pl_module, split, *, metric=None):
            computed.append(trainer.current_epoch)

        def _reset_keypoint_split(self, split):
            pass

    cb = _callback(Recorder)
    cb.map_metric = SimpleNamespace(reset=lambda: None)
    cb.map_metric_ema = None
    for epoch_index in range(80):
        cb.on_validation_epoch_end(_trainer(epoch_index), None)
    for epoch_index in range(80):
        assert _epoch_discards_metrics(cb, _trainer(epoch_index)) == (epoch_index not in computed), epoch_index


def test_patching_twice_wraps_once():
    cls = _patched_class()
    first = cls.on_validation_batch_end
    assert _skip_discarded_validation_updates(lambda _m: None, cls)
    assert cls.on_validation_batch_end is first


def test_an_unrecognised_callback_is_left_alone():
    class Other:
        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            return "ran"

        def on_validation_epoch_end(self, trainer, pl_module):
            return None

    notes = []
    before = Other.on_validation_batch_end
    assert _skip_discarded_validation_updates(notes.append, Other) is False
    assert Other.on_validation_batch_end is before
    assert notes and "does not look as expected" in notes[0]
