# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""ONNX exports run one at a time, the file is never read half written, and /v2/infer exports off the loop.

torch.onnx.export keeps its state in module globals and asserts that no
other export is under way. File Inspect's /v2/model/config exports a model
on its first use; a picture sent to /v2/infer before that was through
started a second export, which failed with an AssertionError: a 500.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import threading
import time
from pathlib import Path

import torch
from fastapi import HTTPException

from app.core import ort_infra
from app.routers import infer_v2
from segcore.training.model import build_model


def _checkpoint(run_path: Path) -> Path:
    (run_path / "train_config.json").write_text(json.dumps({"input_size": [32, 32]}), encoding="utf-8")
    model = build_model("simpleunet", num_classes=2, output_stride=4, base_channels=8, use_se=False)
    ckpt = run_path / "model.pt"
    torch.save(model.state_dict(), ckpt)
    return ckpt


def _ensure(run_path: Path, ckpt: Path) -> Path:
    return ort_infra._ensure_onnx_model(
        run_path, ckpt, num_classes=2, run_output_stride=4, run_base_channels=8, run_arch="simpleunet",
    )


def test_two_first_uses_at_once_export_the_model_once(tmp_path, monkeypatch):
    """As torch's exporter does, the stand-in refuses an export while another runs."""
    ckpt = _checkpoint(tmp_path)
    real_export = torch.onnx.export
    state = {"running": False, "exports": 0}

    def export(*args, **kwargs):
        assert not state["running"], "a second export started while one ran"
        state["running"] = True
        try:
            time.sleep(0.5)
            real_export(*args, **kwargs)
            state["exports"] += 1
        finally:
            state["running"] = False

    monkeypatch.setattr(torch.onnx, "export", export)
    start = threading.Barrier(2)
    got, errors = [], []

    def first_use():
        start.wait()
        try:
            got.append(_ensure(tmp_path, ckpt))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=first_use) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert got == [tmp_path / "model.onnx"] * 2
    assert state["exports"] == 1


def test_a_reader_never_finds_the_file_half_written(tmp_path, monkeypatch):
    """torch wrote the graph where it is read from: a model loaded while it
    wrote got half of it. While one is written, the place holds nothing on a
    first use, and the file before it, whole, on a re-export."""
    ckpt = _checkpoint(tmp_path)
    onnx_path = tmp_path / "model.onnx"
    real_export = torch.onnx.export
    there = []

    def export(model, args, f, *rest, **kwargs):
        real_export(model, args, f, *rest, **kwargs)
        there.append(onnx_path.read_bytes() if onnx_path.exists() else None)

    monkeypatch.setattr(torch.onnx, "export", export)
    _ensure(tmp_path, ckpt)
    first = onnx_path.read_bytes()
    # Older than its checkpoint, as after more training: exported again.
    older = ckpt.stat().st_mtime - 60
    os.utime(onnx_path, (older, older))
    _ensure(tmp_path, ckpt)
    assert there == [None, first]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.onnx", "model.pt", "train_config.json"]


def test_every_onnx_export_in_the_trainer_holds_the_lock():
    """Read off the source: an export added later without the lock is the race again."""
    app_dir = Path(ort_infra.__file__).resolve().parents[1]
    exports = []
    for path in sorted(app_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        held = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.With) and any(
                ast.unparse(item.context_expr).endswith("_onnx_export_lock") for item in node.items
            ):
                held.update(id(n) for n in ast.walk(node))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.onnx.export":
                exports.append((path.name, node.lineno, id(node) in held))
    assert {name for name, _, _ in exports} >= {"ort_infra.py", "training.py"}, exports
    assert all(locked for _, _, locked in exports), exports


def test_v2_infer_resolves_the_model_off_the_event_loop(client, monkeypatch):
    """A model's first use exports it, seconds of work: on the event loop, it
    held up every other request to the trainer until it was through."""
    seen = {}

    def resolve(*args):
        try:
            asyncio.get_running_loop()
            seen["on_the_loop"] = True
        except RuntimeError:
            seen["on_the_loop"] = False
        raise HTTPException(status_code=404, detail="no such run")

    monkeypatch.setattr(infer_v2, "_resolve_model_info", resolve)
    res = client.post("/v2/infer", data={"project_id": "p", "run_id": "r"},
                      files={"file": ("a.png", b"\x89PNG", "image/png")})
    assert res.status_code == 404, res.text
    assert seen == {"on_the_loop": False}
