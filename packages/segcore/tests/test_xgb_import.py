# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""xgboost starts its OpenMP runtime on one thread on macOS, and leaves the environment as it was.

The crash it prevents (two libomp runtimes in one process with torch) needs
macOS with Homebrew's libomp to happen; this checks the part that can be
checked anywhere: the window is one thread, it closes, and only on macOS.
"""
from __future__ import annotations

import os

import pytest

from segcore.auto_select import _xgb

xgboost = pytest.importorskip("xgboost")


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(_xgb, "_started", False)
    seen = []
    monkeypatch.setattr(xgboost, "DMatrix", lambda *a, **k: seen.append(os.environ.get("OMP_NUM_THREADS")))
    return seen


@pytest.mark.parametrize("before", [None, "6"])
def test_on_macos_the_runtime_starts_on_one_thread_and_the_setting_is_restored(monkeypatch, fresh, before):
    monkeypatch.setattr(_xgb.sys, "platform", "darwin")
    if before is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", before)
    assert _xgb.import_xgboost() is xgboost
    assert fresh == ["1"]
    assert os.environ.get("OMP_NUM_THREADS") == before
    _xgb.import_xgboost()
    assert fresh == ["1"], "started once"


def test_elsewhere_nothing_is_touched(monkeypatch, fresh):
    monkeypatch.setattr(_xgb.sys, "platform", "win32")
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert _xgb.import_xgboost() is xgboost
    assert fresh == [] and os.environ["OMP_NUM_THREADS"] == "6"


def test_every_xgboost_import_goes_through_it():
    for name in ("combo_predictor.py", "vram_predictor.py"):
        text = (os.path.dirname(_xgb.__file__) + os.sep + name)
        src = open(text, encoding="utf-8").read()
        assert "import xgboost" not in src, name
        assert "import_xgboost()" in src, name
