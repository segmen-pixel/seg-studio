# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The RF-DETR fit runs with a small torch CPU pool, and gives it back after."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from segcore.instseg import train_rfdetr as tr  # noqa: E402


def test_the_fit_is_held_to_the_small_pool_and_the_count_comes_back():
    before = torch.get_num_threads()
    torch.set_num_threads(max(before, tr._FIT_CPU_THREADS + 2))
    try:
        start = torch.get_num_threads()
        notes = []
        with tr._fit_cpu_threads(notes.append) as n:
            assert n == min(tr._FIT_CPU_THREADS, start)
            assert torch.get_num_threads() <= tr._FIT_CPU_THREADS
        assert torch.get_num_threads() == start
    finally:
        torch.set_num_threads(before)


def test_a_pool_already_small_is_left_alone():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        notes = []
        with tr._fit_cpu_threads(notes.append) as n:
            assert n == 1 and torch.get_num_threads() == 1
        assert notes == []
    finally:
        torch.set_num_threads(before)


def test_the_count_comes_back_when_the_fit_fails():
    before = torch.get_num_threads()
    torch.set_num_threads(max(before, tr._FIT_CPU_THREADS + 2))
    try:
        start = torch.get_num_threads()
        with pytest.raises(RuntimeError):
            with tr._fit_cpu_threads(lambda _m: None):
                raise RuntimeError("fit failed")
        assert torch.get_num_threads() == start
    finally:
        torch.set_num_threads(before)
