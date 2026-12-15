# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""On a CUDA GPU the trainer's Adam is the fused one, and its step does not wait for the GPU.

build_optimization asks for torch.optim.Adam(fused=True) on CUDA and for the
default Adam elsewhere. Under GradScaler the fused Adam takes the check for
overflowed gradients as a tensor, so the optimizer part of a training step
(unscale_, clip_grad_norm_, step, update, zero_grad, as run_train_epoch runs
them) passes torch.cuda.set_sync_debug_mode("error"), which the default Adam
trips, and a step whose gradients overflowed still leaves the weights alone.
The CUDA tests are skipped without a GPU.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from segcore.training.train_config import TrainConfig
from segcore.training.train_optimization import build_optimization

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _model(device):
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(8, 2, 1),
    ).to(device)


def _setup(model, device):
    config = TrainConfig(
        input_size=[32, 32], output_stride=2, batch_size=2, lr=1e-3, ignore_index=255,
        normalize={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, epochs=4,
    )
    distill = SimpleNamespace(distill_projector=None, distill_projector2=None)
    return build_optimization(
        model, distill, 1e-3, 1, config, device.type == "cuda", False, device, lambda s: None,
    )


def _backward(model, scaler, seed, overflow=False):
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    dev = next(model.parameters()).device
    x = torch.randn(2, 3, 32, 32, device=dev, generator=g)
    y = torch.randint(0, 2, (2, 32, 32), device=dev, generator=g)
    with torch.amp.autocast(dev.type, enabled=scaler.is_enabled()):
        loss = torch.nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    if overflow:
        next(model.parameters()).grad.view(-1)[0] = float("inf")


def _optimizer_step(model, optimizer, scaler):
    """The optimizer part of run_train_epoch's step."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(list(model.parameters()), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()


def test_off_cuda_adam_is_the_default_one():
    setup = _setup(_model(torch.device("cpu")), torch.device("cpu"))
    assert isinstance(setup.optimizer, torch.optim.Adam)
    assert not setup.optimizer.defaults.get("fused")


@_CUDA
def test_on_cuda_adam_is_fused():
    setup = _setup(_model(torch.device("cuda")), torch.device("cuda"))
    assert setup.optimizer.defaults.get("fused") is True


@_CUDA
def test_the_optimizer_step_does_not_wait_for_the_gpu():
    model = _model(torch.device("cuda"))
    setup = _setup(model, torch.device("cuda"))
    for seed in range(2):  # the first step creates Adam's state
        _backward(model, setup.scaler, seed)
        _optimizer_step(model, setup.optimizer, setup.scaler)
    _backward(model, setup.scaler, 2)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _optimizer_step(model, setup.optimizer, setup.scaler)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@_CUDA
def test_the_default_adam_waits_there():
    """The check above holds the old optimizer to account: it trips it."""
    model = _model(torch.device("cuda"))
    setup = _setup(model, torch.device("cuda"))
    if not setup.use_amp:
        pytest.skip("no mixed precision on this GPU: the scaler is off")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for seed in range(2):
        _backward(model, setup.scaler, seed)
        _optimizer_step(model, optimizer, setup.scaler)
    _backward(model, setup.scaler, 2)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError, match="synchroniz"):
            _optimizer_step(model, optimizer, setup.scaler)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@_CUDA
def test_a_step_with_overflowed_gradients_leaves_the_weights_alone():
    model = _model(torch.device("cuda"))
    setup = _setup(model, torch.device("cuda"))
    if not setup.use_amp:
        pytest.skip("no mixed precision on this GPU: the scaler is off")
    _backward(model, setup.scaler, 0)
    _optimizer_step(model, setup.optimizer, setup.scaler)
    before = [p.detach().clone() for p in model.parameters()]
    steps = [setup.optimizer.state[p]["step"].clone() for p in model.parameters()]
    scale = setup.scaler.get_scale()
    _backward(model, setup.scaler, 1, overflow=True)
    _optimizer_step(model, setup.optimizer, setup.scaler)
    assert all(torch.equal(a, p) for a, p in zip(before, model.parameters()))
    assert all(torch.equal(s, setup.optimizer.state[p]["step"]) for s, p in zip(steps, model.parameters()))
    assert setup.scaler.get_scale() == scale * setup.scaler.get_backoff_factor()


@_CUDA
def test_fused_and_default_adam_take_the_same_steps():
    fused_model, default_model = _model(torch.device("cuda")), _model(torch.device("cuda"))
    fused = _setup(fused_model, torch.device("cuda"))
    # The warmup schedule has already scaled the learning rate down.
    default = torch.optim.Adam(default_model.parameters(), lr=fused.optimizer.param_groups[0]["lr"])
    default_scaler = torch.amp.GradScaler("cuda", enabled=fused.scaler.is_enabled())
    # Deterministic convolutions, so that both models get the same gradients.
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
        for seed in range(4):
            _backward(fused_model, fused.scaler, seed)
            _optimizer_step(fused_model, fused.optimizer, fused.scaler)
            _backward(default_model, default_scaler, seed)
            _optimizer_step(default_model, default, default_scaler)
    for a, b in zip(fused_model.parameters(), default_model.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
