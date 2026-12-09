# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""GPU claims are kept per user on the machine, and a reserved run is started whenever its card frees.

The claims were kept in the project store, so two servers on one PC with
different stores -- the other app, or a copy started for tests -- each saw the
card free while the other trained on it, and both trained there. A reserved
run was started only when one of this server's trainings ended, so a card
freed by anything else was noticed by nobody.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from app.core import state as _state
from app.core import torch_device as td
from app.core import training_launcher as tl

DEVICES = [
    {"id": "cpu", "label": "CPU", "kind": "cpu", "available": True},
    {"id": "cuda:0", "label": "GPU0", "kind": "cuda", "memory_mb": 8000, "available": True},
]
ELSEWHERE = os.path.normcase(str(Path(td.PROJECTS_DIR).resolve().parent / "another-store" / "projects"))


def setup_function() -> None:
    with _state.ACTIVE_TORCH_JOBS_LOCK:
        _state.ACTIVE_TORCH_JOBS.clear()
    td._torch_devices_cache.clear()
    for root in (td._GPU_LOCK_ROOT, td._LEGACY_GPU_LOCK_ROOT):
        shutil.rmtree(root, ignore_errors=True)


def _hold(root: Path, device_id: str, *, store: str | None) -> None:
    """A claim as a server writes it, held by a live process (this one)."""
    lock_dir = root / device_id.replace(":", "_")
    lock_dir.mkdir(parents=True)
    meta = {
        "device_id": device_id, "owner_kind": "training", "owner_id": "their-run",
        "project_id": "their-project", "pid": str(os.getpid()), "worker_pid": "",
        "claimed_at": td._utcnow_iso(), "heartbeat_at": td._utcnow_iso(),
    }
    if store is not None:
        meta["projects_dir"] = store
    td.write_json(lock_dir / "owner.json", meta)


def test_the_claims_live_outside_the_project_store(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = td._machine_gpu_lock_root()
    assert root == tmp_path / "seg-gpu-locks"
    assert Path(td.PROJECTS_DIR) not in root.parents


def test_another_servers_claim_holds_the_card(monkeypatch):
    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    monkeypatch.setattr(td, "_query_nvidia_smi", lambda: {})
    monkeypatch.setattr(td, "current_configured_torch_device", lambda: "cuda:0")
    _hold(td._GPU_LOCK_ROOT, "cuda:0", store=ELSEWHERE)

    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="our-run") is None
    job = td.active_torch_jobs()["cuda:0"]
    assert td.torch_job_elsewhere(job)
    card = {d["id"]: d for d in td.torch_device_state()["devices"]}["cuda:0"]
    assert card["busy"] is True
    assert card["busy_elsewhere"] is True
    assert card["busy_owner_id"] is None


def test_our_own_claim_is_not_elsewhere(monkeypatch):
    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    monkeypatch.setattr(td, "_query_nvidia_smi", lambda: {})
    monkeypatch.setattr(td, "current_configured_torch_device", lambda: "cuda:0")
    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="our-run") == "cuda:0"
    try:
        assert not td.torch_job_elsewhere(td.active_torch_jobs()["cuda:0"])
        card = {d["id"]: d for d in td.torch_device_state()["devices"]}["cuda:0"]
        assert card["busy_owner_id"] == "our-run"
        assert card["busy_elsewhere"] is False
    finally:
        td.release_torch_device("cuda:0", owner_id="our-run")
    assert "cuda:0" not in td.active_torch_jobs()


def test_a_claim_an_earlier_version_left_in_the_store_holds_the_card(monkeypatch):
    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    _hold(td._LEGACY_GPU_LOCK_ROOT, "cuda:0", store=None)

    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="our-run") is None
    job = td.active_torch_job_for("cuda:0")
    assert job is not None and job["owner_id"] == "their-run"
    assert not td.torch_job_elsewhere(job)


def test_the_status_says_the_card_is_held_elsewhere_without_its_ids(client, monkeypatch):
    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    monkeypatch.setattr(td, "_query_nvidia_smi", lambda: {})
    _hold(td._GPU_LOCK_ROOT, "cuda:0", store=ELSEWHERE)

    status = client.get("/api/v1/train/global-status").json()
    assert status["gpu_busy"] is True
    assert status["elsewhere"] is True
    assert status["project_id"] is None and status["owner_id"] is None
    assert status["progress"] is None

    lane = client.get("/api/v1/train/fleet-status").json()["items"][0]
    assert lane["busy"] is True and lane["elsewhere"] is True
    assert lane["project_id"] is None and lane["run_id"] is None


def test_the_pump_starts_a_reserved_run_only_when_one_waits(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(tl, "_start_next_reserved_unlocked", lambda: calls.append(1))
    monkeypatch.setattr(tl, "get_queue_positions", lambda: {})
    tl._pump_reserved_once()
    assert calls == []
    monkeypatch.setattr(tl, "get_queue_positions", lambda: {"waiting-run": 1})
    tl._pump_reserved_once()
    assert calls == [1]


def test_two_callers_never_start_reserved_runs_at_once(monkeypatch):
    inside = 0
    most = 0
    guard = threading.Lock()

    def start() -> None:
        nonlocal inside, most
        with guard:
            inside += 1
            most = max(most, inside)
        time.sleep(0.05)
        with guard:
            inside -= 1

    monkeypatch.setattr(tl, "_start_next_reserved_unlocked", start)
    threads = [threading.Thread(target=tl._start_next_reserved) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == 1


def _age(device_id: str, seconds: float) -> None:
    """Make a claim's file say it last beat ``seconds`` ago, as a long data preparation would leave it."""
    from datetime import datetime, timedelta, timezone

    meta = td._read_device_lock(device_id)
    old = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
    meta["heartbeat_at"] = meta["claimed_at"] = old
    td.write_json(td._device_lock_meta_path(device_id), meta)


def test_a_claim_held_here_is_not_taken_while_its_job_prepares(monkeypatch):
    """The reserved-run pump in this process took a card whose job was still
    preparing its data or dry-running past the stale window, and started a
    second training on it: every fold after the first of a k-fold run."""
    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    monkeypatch.setattr(td, "_HEARTBEAT_SEC", 3600.0)   # no beat during the test: the file alone says stale
    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="fold-1") == "cuda:0"
    try:
        _age("cuda:0", 600)
        assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="fold-2") is None
    finally:
        td.release_torch_device("cuda:0", owner_id="fold-1")
    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="fold-2") == "cuda:0"
    td.release_torch_device("cuda:0", owner_id="fold-2")
    assert not td._heartbeats


def test_the_heartbeat_keeps_a_held_claim_fresh_for_other_servers(monkeypatch):
    """Another server on the machine judges the claim by its file alone."""
    from datetime import datetime, timedelta, timezone

    monkeypatch.setattr(td, "list_torch_devices", lambda: DEVICES)
    monkeypatch.setattr(td, "_HEARTBEAT_SEC", 0.05)
    assert td.claim_torch_device("cuda:0", owner_kind="training", owner_id="fold-1") == "cuda:0"
    try:
        _age("cuda:0", 600)
        deadline = time.time() + 5
        fresh = False
        while time.time() < deadline and not fresh:
            beat = td._parse_lock_time(td._read_device_lock("cuda:0")["heartbeat_at"])
            fresh = beat > datetime.now(timezone.utc) - timedelta(seconds=5)
            time.sleep(0.05)
        assert fresh
        monkeypatch.setattr(td, "_held_here", lambda meta: False)
        assert not td._lock_is_stale(td._read_device_lock("cuda:0"))
    finally:
        td.release_torch_device("cuda:0", owner_id="fold-1")
    time.sleep(0.2)
    assert not td._heartbeats
