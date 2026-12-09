# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The GPU memory a run may use: the card's, less what is in use on it now.

On Windows (WDDM) the CUDA runtime does not count other processes' memory.
With another process holding 16 GiB of a 24 GiB RTX 3090,
``torch.cuda.mem_get_info`` answered 22.8 GiB free, and an allocation past
what was really free succeeded: the driver paged the other process out to
system memory, and from then on both ran slower, with no error to say so.
NVML, the driver's own count, showed the 16 GiB -- until the driver had paged
part of it out, when NVML counts only what is left on the card (13.6 of the
16 GiB). Windows' GPU counters keep what each process has committed on the
card, paged out or not (GPU Process Memory, Total Committed); on
Windows the memory in use is the larger of the two counts.

``VramBudget.apply`` reads that count once this process has its CUDA context,
and holds the CUDA caching allocator to the rest of the card, less
``RESERVE_MB`` (``torch.cuda.set_per_process_memory_fraction``). Past the
limit an allocation fails as out of memory, which the VRAM dry run answers
with a smaller batch and the training loop by running the step in pieces
(``train_phase_train.OomSplit``); nothing is paged out. ``refresh``, between
epochs, reads the count again and moves the limit with what the others hold.

On Linux the CUDA runtime does count other processes, and the limit comes to
the memory it reports free. Where NVML cannot be loaded (no NVIDIA driver
library) that free memory is what the limit is taken from.
"""
from __future__ import annotations

import ctypes
import os
import re
from collections.abc import Callable

import torch

#: Left free for the desktop, the driver and other processes' growth (the
#: trainer's batch heuristic leaves the same, torch_device._VRAM_RESERVE_MB).
RESERVE_MB = 512.0
#: The smallest change in what the others hold that moves the limit (refresh).
REFRESH_STEP_MB = 256.0
#: The limit is never set below this share of the card.
MIN_FRACTION = 0.05

_MIB = 1024.0 * 1024.0
_nvml_lib = None
_nvml_tried = False


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _nvml():
    """The NVIDIA driver's NVML library, initialised; None where there is none."""
    global _nvml_lib, _nvml_tried
    if _nvml_tried:
        return _nvml_lib
    _nvml_tried = True
    if os.name == "nt":
        names = [
            "nvml.dll",
            os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll"),
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                         "NVIDIA Corporation", "NVSMI", "nvml.dll"),
        ]
    else:
        names = ["libnvidia-ml.so.1"]
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            if lib.nvmlInit_v2() == 0:
                _nvml_lib = lib
                break
        except (OSError, AttributeError):
            continue
    return _nvml_lib


def nvml_memory_mb(uuid: str) -> tuple[float, float] | None:
    """(total, used) MiB of the GPU with this UUID as the driver counts them,
    every process included; None without NVML or without such a GPU."""
    lib = _nvml()
    if lib is None or not uuid:
        return None
    ident = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    handle = ctypes.c_void_p()
    if lib.nvmlDeviceGetHandleByUUID(ident.encode("ascii"), ctypes.byref(handle)) != 0:
        return None
    mem = _NvmlMemory()
    if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
        return None
    return mem.total / _MIB, mem.used / _MIB


_PDH_FMT_DOUBLE = 0x00000200
_PDH_MORE_DATA = 0x800007D2
_INSTANCE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+")


class _PdhValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_uint32), ("doubleValue", ctypes.c_double)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PdhValue)]


def _adapter_luid(index: int) -> str | None:
    """The Windows adapter LUID of CUDA device *index* as the GPU counters name
    it (``0x<high>_0x<low>``, lower case); None off Windows or where the CUDA
    driver does not say."""
    if os.name != "nt":
        return None
    try:
        cu = ctypes.WinDLL("nvcuda.dll")
        if cu.cuInit(0) != 0:
            return None
        props = torch.cuda.get_device_properties(index)
        bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        dev = ctypes.c_int()
        if cu.cuDeviceGetByPCIBusId(ctypes.byref(dev), bus.encode("ascii")) != 0:
            return None
        luid = (ctypes.c_ubyte * 8)()
        mask = ctypes.c_uint()
        if cu.cuDeviceGetLuid(luid, ctypes.byref(mask), dev) != 0:
            return None
        low = int.from_bytes(bytes(luid[0:4]), "little")
        high = int.from_bytes(bytes(luid[4:8]), "little")
        return f"0x{high:08x}_0x{low:08x}"
    except (OSError, AttributeError, ValueError):
        return None


def gpu_process_memory_mb() -> dict[tuple[int, str], float] | None:
    """{(pid, adapter luid): MiB} each process has committed on each card, paged
    out or not, from Windows' GPU counters (Total Committed less Shared Usage,
    the part in system memory); None off Windows or where they cannot be read."""
    if os.name != "nt":
        return None
    try:
        pdh = ctypes.WinDLL("pdh.dll")
    except OSError:
        return None
    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
        return None
    try:
        handles = {}
        for name in ("Total Committed", "Shared Usage"):
            handle = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(query, f"\\GPU Process Memory(*)\\{name}", None,
                                         ctypes.byref(handle)) != 0:
                return None
            handles[name] = handle
        if pdh.PdhCollectQueryData(query) != 0:
            return None
        values: dict[str, dict[str, float]] = {}
        for name, handle in handles.items():
            size = ctypes.c_uint32(0)
            count = ctypes.c_uint32(0)
            rc = pdh.PdhGetFormattedCounterArrayW(handle, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                  ctypes.byref(count), None)
            if (rc & 0xFFFFFFFF) != _PDH_MORE_DATA or size.value == 0:
                return None
            buf = (ctypes.c_byte * size.value)()
            if pdh.PdhGetFormattedCounterArrayW(handle, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                ctypes.byref(count), buf) != 0:
                return None
            items = ctypes.cast(buf, ctypes.POINTER(_PdhItem))
            for i in range(count.value):
                values.setdefault(items[i].szName or "", {})[name] = items[i].FmtValue.doubleValue
    finally:
        pdh.PdhCloseQuery(query)
    out: dict[tuple[int, str], float] = {}
    for instance, v in values.items():
        m = _INSTANCE.match(instance.lower())
        if m:
            key = (int(m.group(1)), m.group(2))
            local = max(0.0, v.get("Total Committed", 0.0) - v.get("Shared Usage", 0.0)) / _MIB
            out[key] = out.get(key, 0.0) + local
    return out


def _uuid(index: int) -> str:
    return str(getattr(torch.cuda.get_device_properties(index), "uuid", "") or "")


def free_mb(index: int) -> tuple[float, str]:
    """MiB free on CUDA device *index* for a new process, and where it was read:
    NVML where it loads (every process counted), else the CUDA runtime."""
    total_mb = torch.cuda.get_device_properties(index).total_memory / _MIB
    readings = []
    counted = nvml_memory_mb(_uuid(index))
    if counted is not None:
        readings.append((counted[1], "NVML"))
    luid = _adapter_luid(index)
    processes = gpu_process_memory_mb() if luid else None
    if processes:
        readings.append((sum(mb for (_pid, card), mb in processes.items() if card == luid), "Windows GPU counters"))
    if readings:
        used, source = max(readings)
        return max(0.0, total_mb - used), source
    free_b, _total_b = torch.cuda.mem_get_info(index)
    return free_b / _MIB, "CUDA"


class VramBudget:
    """The limit this process's CUDA caching allocator is held to on one device."""

    def __init__(self, index: int, total_mb: float, name: str, uuid: str, luid: str | None = None) -> None:
        self.index = index
        self.total_mb = total_mb
        self.name = name
        self.uuid = uuid
        self.luid = luid
        self.in_use_mb = 0.0
        self.limit_mb = total_mb
        self.source = ""

    @classmethod
    def apply(cls, device, log_fn: Callable[[str], None] | None = None) -> VramBudget | None:
        """Read what is in use on *device* now and hold this process to the rest.

        None for a device that is not CUDA, or where the limit could not be set
        (said in the log)."""
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        try:
            index = device.index if device.index is not None else torch.cuda.current_device()
            # This process's CUDA context first, so that it counts as in use.
            torch.cuda.mem_get_info(index)
            props = torch.cuda.get_device_properties(index)
            budget = cls(index, props.total_memory / _MIB, str(props.name), str(getattr(props, "uuid", "") or ""),
                         _adapter_luid(index))
            budget._set(*budget._in_use())
        except (RuntimeError, OSError, ValueError, AttributeError) as exc:
            if log_fn is not None:
                log_fn(f"[vram] no memory limit set ({type(exc).__name__}: {exc})\n")
            return None
        if log_fn is not None:
            log_fn(
                f"[vram] {budget.name}: {budget.total_mb / 1024:.1f} GiB, {budget.in_use_mb / 1024:.1f} GiB "
                f"in use now by other processes and this one's CUDA context ({budget.source}); "
                f"this run may use {budget.limit_mb / 1024:.1f} GiB, {RESERVE_MB / 1024:.1f} GiB left spare\n"
            )
            if budget.limit_mb < 1024.0:
                log_fn("[vram] WARNING: less than 1 GiB left for this run; the batch will be small\n")
        return budget

    def refresh(self, log_fn: Callable[[str], None] | None = None) -> None:
        """Between epochs: move the limit with what the others hold now."""
        try:
            in_use, source = self._in_use()
        except (RuntimeError, OSError, ValueError):
            return
        before_limit, before_in_use = self.limit_mb, self.in_use_mb
        if abs(self._limit_for(in_use) - before_limit) < REFRESH_STEP_MB:
            return
        self._set(in_use, source)
        if self.limit_mb < before_limit and torch.cuda.memory_reserved(self.index) / _MIB > self.limit_mb:
            # The cached blocks above the new limit go back to the card.
            torch.cuda.empty_cache()
        if log_fn is not None:
            log_fn(
                f"[vram] in use by others now {in_use / 1024:.1f} GiB (was {before_in_use / 1024:.1f}): "
                f"this run may use {self.limit_mb / 1024:.1f} GiB (was {before_limit / 1024:.1f})\n"
            )

    def _in_use(self) -> tuple[float, str]:
        """MiB in use on the card but for this process's caching allocator, and
        where it was read: the larger of NVML's count and, on Windows, what the
        GPU counters say the other processes have committed (paged out or not)
        plus this process's own CUDA context."""
        ours = torch.cuda.memory_reserved(self.index) / _MIB
        readings = []
        counted = nvml_memory_mb(self.uuid)
        if counted is not None:
            readings.append((max(0.0, counted[1] - ours), "NVML"))
        processes = gpu_process_memory_mb() if self.luid else None
        if processes:
            pid = os.getpid()
            others = sum(mb for (p, card), mb in processes.items() if card == self.luid and p != pid)
            mine = sum(mb for (p, card), mb in processes.items() if card == self.luid and p == pid)
            readings.append((others + max(0.0, mine - ours), "Windows GPU counters"))
        if readings:
            return max(readings)
        free_b, total_b = torch.cuda.mem_get_info(self.index)
        return max(0.0, (total_b - free_b) / _MIB - ours), "CUDA"

    def _limit_for(self, in_use_mb: float) -> float:
        return max(self.total_mb * MIN_FRACTION, self.total_mb - in_use_mb - RESERVE_MB)

    def _set(self, in_use_mb: float, source: str) -> None:
        self.in_use_mb = in_use_mb
        self.source = source
        self.limit_mb = min(self.total_mb, self._limit_for(in_use_mb))
        torch.cuda.set_per_process_memory_fraction(self.limit_mb / self.total_mb, self.index)
