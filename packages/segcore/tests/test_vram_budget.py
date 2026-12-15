# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The GPU memory a run may use is the card's, less what is in use on it now.

On the CPU a card is stood in for: the CUDA calls VramBudget makes are replaced,
and the driver's count (NVML) is a number the test sets. The CUDA runtime's own
count sees only this process, as it does on Windows.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from segcore.training import vram_budget as vb

_MIB = 1024 * 1024


class _Card:
    """A 24 GiB card with *used_mb* in use as the driver counts it."""

    def __init__(self, monkeypatch, total_mb=24576.0, used_mb=16384.0, nvml=True):
        self.total_mb = total_mb
        self.used_mb = used_mb
        self.reserved_mb = 0.0
        self.runtime_used_mb = 300.0  # what the CUDA runtime counts: this process alone
        self.fractions: list[float] = []
        self.emptied = 0
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index=0: (
            int((self.total_mb - self.runtime_used_mb) * _MIB), int(self.total_mb * _MIB)))
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(
            total_memory=int(self.total_mb * _MIB), name="Test GPU", uuid="0000-test"))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=0: int(self.reserved_mb * _MIB))
        monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                            lambda fraction, index=0: self.fractions.append(fraction))
        monkeypatch.setattr(torch.cuda, "empty_cache", self._empty)
        monkeypatch.setattr(vb, "nvml_memory_mb",
                            (lambda uuid: (self.total_mb, self.used_mb)) if nvml else (lambda uuid: None))
        self.processes: dict | None = None  # Windows' GPU counters: {(pid, luid): MiB committed}
        monkeypatch.setattr(vb, "_adapter_luid", lambda index: "0x0_0x1" if self.processes is not None else None)
        monkeypatch.setattr(vb, "gpu_process_memory_mb", lambda: self.processes)

    def _empty(self):
        self.emptied += 1

    @property
    def limit_mb(self):
        return self.fractions[-1] * self.total_mb


def test_the_limit_is_the_card_less_what_is_in_use(monkeypatch):
    card = _Card(monkeypatch, used_mb=16384)
    msgs: list[str] = []
    budget = vb.VramBudget.apply("cuda:0", msgs.append)
    assert budget.limit_mb == pytest.approx(24576 - 16384 - vb.RESERVE_MB)
    assert card.limit_mb == pytest.approx(budget.limit_mb)
    assert budget.source == "NVML"
    assert len(msgs) == 1 and "16.0 GiB in use now" in msgs[0] and "this run may use 7.5 GiB" in msgs[0]


def test_what_this_process_holds_itself_is_not_in_use_by_others(monkeypatch):
    card = _Card(monkeypatch, used_mb=18432)
    card.reserved_mb = 2048
    budget = vb.VramBudget.apply("cuda:0")
    assert budget.in_use_mb == pytest.approx(16384)
    assert budget.limit_mb == pytest.approx(24576 - 16384 - vb.RESERVE_MB)


def test_without_nvml_the_cuda_runtime_count_is_taken(monkeypatch):
    card = _Card(monkeypatch, nvml=False)
    card.runtime_used_mb = 4096
    budget = vb.VramBudget.apply("cuda:0")
    assert budget.source == "CUDA"
    assert budget.limit_mb == pytest.approx(24576 - 4096 - vb.RESERVE_MB)


def test_a_device_that_is_not_cuda_gets_no_limit(monkeypatch):
    card = _Card(monkeypatch)
    assert vb.VramBudget.apply("cpu") is None
    assert card.fractions == []


def test_others_taking_memory_lower_the_limit_and_the_cache_goes_back(monkeypatch):
    card = _Card(monkeypatch, used_mb=1024)
    budget = vb.VramBudget.apply("cuda:0")
    card.reserved_mb = 10240              # this run grew to 10 GiB
    card.used_mb = 1024 + 10240 + 13312   # and another process took 13 GiB
    msgs: list[str] = []
    budget.refresh(msgs.append)
    assert budget.limit_mb == pytest.approx(24576 - 14336 - vb.RESERVE_MB)  # below the 10 GiB held
    assert card.emptied == 1
    assert len(msgs) == 1 and "in use by others now 14.0 GiB (was 1.0)" in msgs[0]


def test_others_letting_go_raise_the_limit_again(monkeypatch):
    card = _Card(monkeypatch, used_mb=16384)
    budget = vb.VramBudget.apply("cuda:0")
    card.used_mb = 1024
    budget.refresh()
    assert budget.limit_mb == pytest.approx(24576 - 1024 - vb.RESERVE_MB)
    assert card.emptied == 0


def test_a_small_change_leaves_the_limit_where_it_is(monkeypatch):
    card = _Card(monkeypatch, used_mb=4096)
    budget = vb.VramBudget.apply("cuda:0")
    card.used_mb = 4096 + vb.REFRESH_STEP_MB / 2
    budget.refresh()
    assert len(card.fractions) == 1


def test_a_full_card_still_gets_its_floor_and_a_warning(monkeypatch):
    card = _Card(monkeypatch, total_mb=8192, used_mb=8000)
    msgs: list[str] = []
    budget = vb.VramBudget.apply("cuda:0", msgs.append)
    assert budget.limit_mb == pytest.approx(8192 * vb.MIN_FRACTION)
    assert card.fractions[-1] == pytest.approx(vb.MIN_FRACTION)
    assert any("less than 1 GiB" in m for m in msgs)


def test_free_memory_is_the_drivers_count_where_nvml_loads(monkeypatch):
    _Card(monkeypatch, used_mb=16384)
    assert vb.free_mb(0) == (pytest.approx(24576 - 16384), "NVML")


def test_free_memory_without_nvml_is_the_runtimes(monkeypatch):
    _Card(monkeypatch, nvml=False)
    assert vb.free_mb(0) == (pytest.approx(24576 - 300), "CUDA")


def test_on_windows_what_others_committed_counts_even_paged_out(monkeypatch):
    """Another process took 16 GiB while this run held 10: the driver paged part of it
    out, and NVML counts only what is left on the card; the GPU counters keep it all."""
    card = _Card(monkeypatch, used_mb=1024)
    card.processes = {(os.getpid(), "0x0_0x1"): 300.0}
    budget = vb.VramBudget.apply("cuda:0")
    card.reserved_mb = 10240
    card.used_mb = 300 + 10240 + 13900          # 13.6 of the 16 GiB still on the card
    card.processes = {(os.getpid(), "0x0_0x1"): 300.0 + 10240, (4242, "0x0_0x1"): 16384.0,
                      (4343, "0x0_0x2"): 5000.0}  # a process on another card does not count
    msgs: list[str] = []
    budget.refresh(msgs.append)
    assert budget.in_use_mb == pytest.approx(16384 + 300)
    assert budget.source == "Windows GPU counters"
    assert budget.limit_mb == pytest.approx(24576 - 16684 - vb.RESERVE_MB)
    assert card.emptied == 1


def test_where_nvml_counts_more_it_is_taken(monkeypatch):
    card = _Card(monkeypatch, used_mb=8192)
    card.processes = {(os.getpid(), "0x0_0x1"): 300.0, (4242, "0x0_0x1"): 2048.0}
    budget = vb.VramBudget.apply("cuda:0")
    assert budget.source == "NVML" and budget.in_use_mb == pytest.approx(8192)


def test_free_memory_takes_the_larger_count(monkeypatch):
    card = _Card(monkeypatch, used_mb=4096)
    card.processes = {(1, "0x0_0x1"): 6000.0, (2, "0x0_0x1"): 1000.0, (3, "0x0_0x9"): 9000.0}
    assert vb.free_mb(0) == (pytest.approx(24576 - 7000), "Windows GPU counters")


def test_the_windows_counters_read_where_there_are_some():
    if os.name != "nt":
        pytest.skip("Windows only")
    processes = vb.gpu_process_memory_mb()
    assert processes is None or all(isinstance(k[0], int) and k[1].startswith("0x") for k in processes)


def test_an_unknown_uuid_reads_as_no_count():
    if vb._nvml() is None:
        pytest.skip("no NVIDIA driver library here")
    assert vb.nvml_memory_mb("GPU-00000000-0000-0000-0000-000000000000") is None
