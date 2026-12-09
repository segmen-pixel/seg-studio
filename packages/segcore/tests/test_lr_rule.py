# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""recommend_lr: the from-scratch learning rate by model width."""
import pytest

from segcore.auto_select.lr_rule import recommend_lr


@pytest.mark.parametrize(
    ("base_channels", "expected"),
    [(8, 1e-3), (16, 1e-3), (32, 1e-3), (48, 5e-4), (64, 5e-4), (96, 2e-4), (128, 2e-4)],
)
def test_stdc_by_width(base_channels, expected):
    assert recommend_lr("stdc", base_channels) == pytest.approx(expected)


def test_arch_name_is_case_insensitive():
    assert recommend_lr(" STDC ", 64) == pytest.approx(5e-4)


@pytest.mark.parametrize("arch", ["simpleunet", "unet", "", "deeplabv3plus"])
def test_uncovered_arch_returns_none(arch):
    assert recommend_lr(arch, 64) is None


@pytest.mark.parametrize("bad", [None, 0, -32, "wide"])
def test_invalid_width_returns_none(bad):
    assert recommend_lr("stdc", bad) is None
