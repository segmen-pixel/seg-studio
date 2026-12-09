# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""lr_final_factor: the floor the cosine anneals to, as a share of the peak."""
from types import SimpleNamespace

import pytest
import torch

from segcore.training.train_config import TrainConfig, TuningPolicy
from segcore.training.train_optimization import build_optimization

_REQUIRED = dict(
    input_size=[64, 64], output_stride=2, epochs=20, batch_size=2, lr=1e-3, ignore_index=255,
    normalize={"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
)


def _lr_at_the_end(factor):
    cfg = TrainConfig(**_REQUIRED, lr_final_factor=factor)
    setup = build_optimization(
        torch.nn.Linear(2, 2), SimpleNamespace(distill_projector=None, distill_projector2=None),
        1e-3, 2, cfg, False, False, torch.device("cpu"), lambda _s: None,
    )
    setup.optimizer.step()  # torch warns when a scheduler steps before its optimizer ever did
    for _ in range(cfg.epochs):  # warmup 2, then the cosine's T_max = 18 steps
        setup.scheduler.step()
    return setup.optimizer.param_groups[0]["lr"]


def test_default_anneals_to_zero():
    assert TrainConfig(**_REQUIRED).lr_final_factor == TuningPolicy.ETA_MIN_FACTOR == 0.0
    assert _lr_at_the_end(None) == pytest.approx(0.0, abs=1e-9)


def test_the_historical_floor_is_still_available():
    assert TrainConfig(**_REQUIRED, lr_final_factor=0.1).lr_final_factor == 0.1
    assert _lr_at_the_end(0.1) == pytest.approx(1e-4, rel=1e-2)


def test_zero_anneals_to_zero():
    assert TrainConfig(**_REQUIRED, lr_final_factor=0.0).lr_final_factor == 0.0
    assert _lr_at_the_end(0.0) == pytest.approx(0.0, abs=1e-9)


def test_out_of_range_is_clipped():
    assert TrainConfig(**_REQUIRED, lr_final_factor=3.0).lr_final_factor == 1.0
    assert TrainConfig(**_REQUIRED, lr_final_factor=-1.0).lr_final_factor == 0.0


def test_api_schema_carries_the_field():
    import sys
    from pathlib import Path as _P
    api = _P(__file__).resolve().parents[3] / "apps" / "trainer_api"
    if str(api) not in sys.path:
        sys.path.insert(0, str(api))
    from app.schemas import TrainRequest  # noqa: PLC0415

    assert TrainRequest().lr_final_factor == 0.0
    assert TrainRequest(lr_final_factor=0.1).model_dump()["lr_final_factor"] == 0.1
    assert TrainRequest(lr_final_factor=0.0).model_dump()["lr_final_factor"] == 0.0
