# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""xgboost, imported so that it can run in a process that runs torch, on macOS too.

On macOS the xgboost wheel loads Homebrew's libomp, and torch carries its own
copy. Once torch's OpenMP pool is running, xgboost's runtime starting a pool
of its own crashes the process: the first load_model of the Auto settings'
predictors ended the trainer API with a segmentation fault, and the training
sat on its first phase. xgboost's runtime reads OMP_NUM_THREADS once, when it
starts; started on one thread it does not collide, and torch keeps its pool.
The predictors score a few dozen rows, so one thread costs nothing. Where
Homebrew's libomp is missing, importing xgboost fails as it did before and the
callers fall back. On Linux and Windows nothing changes.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any

_lock = threading.Lock()
_started = False


def import_xgboost() -> Any:
    """The xgboost module, its OpenMP runtime started on one thread on macOS."""
    global _started
    if sys.platform != "darwin" or _started:
        import xgboost as xgb
        return xgb
    with _lock:
        prev = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"
        try:
            import numpy as np
            import xgboost as xgb
            if not _started:
                xgb.DMatrix(np.zeros((2, 2), dtype=np.float32))   # the runtime starts here
                _started = True
        finally:
            if prev is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = prev
    return xgb
