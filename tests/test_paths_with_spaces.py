# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The scripts run from a folder whose path has a space in it.

A path with a space is common on Windows: the user's own folder, Program
Files, an install folder named after the app. Run as it stands, such a path
splits at the space and the command never starts. Each check here is a line
that once did that.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "scripts" / "windows"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["start_local_windows.bat", "start_api.bat", "start_api_only.bat",
                                  "start_serving_api.bat", "install_windows.bat"])
def test_the_venv_python_is_always_quoted(name):
    # Every path to the venv's Python ends at a closing quote: in a set "...",
    # in a for /f command, and where it is run.
    loose = [ln.strip() for ln in _text(WIN / name).splitlines()
             if re.search(r'\\Scripts\\pythonw?\.exe(?!")', ln)]
    assert loose == [], loose


def test_cmd_c_keeps_the_python_path_in_its_own_quotes():
    bat = _text(WIN / "start_local_windows.bat")
    starts = [ln for ln in bat.splitlines() if "-m uvicorn apps." in ln]
    assert len(starts) == 2 and all('cmd /c ""%SEG_VENV%\\Scripts\\python.exe" -m uvicorn' in ln
                                    for ln in starts), starts
    # cmd takes no backslash escapes: \"path\" is not a quoted path.
    label = [ln for ln in bat.splitlines() if "label_studio.server" in ln]
    assert len(label) == 1 and '\\"' not in label[0], label
    assert ('cmd /c "set PYTHONUTF8=1&& "%PYTHON_EXE%" -m label_studio.server start --port 8081 --no-browser '
            '>> "%LOG_DIR%\\label_studio.log" 2>&1"') in label[0], label


def test_the_firewall_script_gets_its_paths_whole():
    # Start-Process joins -ArgumentList with spaces and quotes nothing.
    bat = _text(WIN / "start_local_windows.bat")
    assert ("'-File','\\\"!REPO_ROOT!\\scripts\\windows\\_setup_firewall.ps1\\\"',"
            "'-BasePython','\\\"!BASE_PY!\\\"'") in bat


def test_python_installed_by_winget_is_run_quoted():
    bat = _text(WIN / "install_windows.bat")
    assert 'set "PY_BOOTSTRAP="%LocalAppData%\\Programs\\Python\\Python311\\python.exe""' in bat
    assert 'set "PY_BOOTSTRAP=%LocalAppData%' not in bat


def test_the_macos_installer_runs_pip_with_the_path_whole():
    sh = _text(ROOT / "scripts" / "macos" / "install_macos.sh")
    assert 'venv_pip() { "$PYTHON" -m pip "$@"; }' in sh
    assert "$PIP" not in sh
