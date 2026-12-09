# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""rfdetr's EMA is updated in one batched pass, with bit-identical weights.

RFDETREMACallback gave AveragedModel a per-tensor avg_fn: torch then walked all
545 parameters and buffers of RF-DETR-Seg small in Python on every optimizer
step, and each one read the step counter back from the GPU. That was about a
seventh of the main thread's time while training, with the GPU waiting on it.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
ema = pytest.importorskip("rfdetr.training.callbacks.ema")

from torch.optim.swa_utils import AveragedModel  # noqa: E402

from segcore.instseg import train_rfdetr as tr  # noqa: E402


def _subclass():
    # Patching a subclass keeps the real callback untouched by the test run.
    class Callback(ema.RFDETREMACallback):
        pass
    return Callback


def _net():
    net = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.BatchNorm1d(12), torch.nn.Linear(12, 3))
    net.register_buffer("flag", torch.zeros(2, dtype=torch.bool))
    return net


@pytest.mark.parametrize("kwargs", [{}, {"tau": 0}, {"decay": 0.9, "tau": 5}])
def test_the_batched_step_gives_the_same_weights_bit_for_bit(kwargs):
    callback = ema.RFDETREMACallback(**kwargs)
    gen = torch.Generator().manual_seed(1)
    net = _net()
    ref = AveragedModel(net, use_buffers=True, avg_fn=callback._avg_fn)
    new = AveragedModel(net, use_buffers=True, avg_fn=callback._avg_fn)
    new.multi_avg_fn = tr._ema_multi_avg_fn(callback)
    for _ in range(10):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn(p.shape, generator=gen) * 1e-2)
            net[1].num_batches_tracked.add_(3)
            net.flag.bitwise_not_()
        ref.update_parameters(net)
        new.update_parameters(net)
    for a, b in zip(list(ref.module.parameters()) + list(ref.module.buffers()),
                    list(new.module.parameters()) + list(new.module.buffers())):
        assert a.dtype == b.dtype and torch.equal(a, b)


def test_installing_wraps_setup_once():
    cls = _subclass()
    assert tr._batch_ema_updates(lambda _m: None, cls)
    first = cls.setup
    assert getattr(first, "_batched_ema", False)
    assert tr._batch_ema_updates(lambda _m: None, cls)
    assert cls.setup is first


def test_the_wrapped_setup_gives_the_averaged_model_the_batched_step():
    cls = _subclass()
    assert tr._batch_ema_updates(lambda _m: None, cls)
    callback = cls()

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        @property
        def device(self):
            return torch.device("cpu")

    callback.setup(trainer=None, pl_module=Module(), stage="fit")
    assert callback._average_model is not None
    assert callback._average_model.multi_avg_fn is not None


def test_a_callback_whose_formula_changed_is_left_alone():
    class Changed(ema.RFDETREMACallback):
        def _avg_fn(self, averaged_param, model_param, num_averaged):
            return averaged_param * 0.5 + model_param * 0.5

    before = Changed.setup
    notes = []
    assert tr._batch_ema_updates(notes.append, Changed) is False
    assert Changed.setup is before
    assert notes and "per-tensor update" in notes[0]
