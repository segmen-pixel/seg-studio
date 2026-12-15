# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Learning rate by model size, for from-scratch training.

The 2026-11 sweep trained the benchmark projects for 80 epochs at four
learning rates (1e-4, 2e-4, 5e-4 and 1e-3) across architectures and
widths. Which rate won tracked the model's width: the narrowest models
learned best at the highest rate, the widest at a low one. The optimizer
update count and the effective batch explained almost none of it.

    stdc, base_channels <= 32  -> 1e-3
    stdc, base_channels <= 64  -> 5e-4
    stdc, base_channels  > 64  -> 2e-4

Only stdc is covered, the architecture Auto-config trains; any other
architecture keeps the requested rate. 2e-4 for the widest model is a
compromise: some loss settings did best at 1e-4 there and others at
2e-4.

Shared by the Auto-config orchestrator, which applies it, and the combo
predictor, which scores each candidate at the rate it would train with.
See ``docs/auto-config-rationale.md`` for the sweep and its limits.
"""
from __future__ import annotations

#: Architectures the rule covers.
_COVERED_ARCHS = frozenset({"stdc"})


def recommend_lr(arch: str, base_channels: int | None) -> float | None:
    """The learning rate for a from-scratch run of ``arch`` at
    ``base_channels``, or None when the rule does not cover the model
    (the caller then keeps the requested rate)."""
    if str(arch).strip().lower() not in _COVERED_ARCHS:
        return None
    try:
        bc = int(base_channels)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if bc <= 0:
        return None
    if bc <= 32:
        return 1e-3
    if bc <= 64:
        return 5e-4
    return 2e-4
