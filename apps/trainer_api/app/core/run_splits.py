# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Which images a run trained on, and which it held out.

Training writes the split each image was in to the run's
``per_image_metrics.json`` when it finishes. The project's prepared split
moves with every new training, so for a run that exists this file, not the
project, is the answer. The results tab overlays it on the image list, and
the operating point sweep leaves the training images out of its count.
"""
from __future__ import annotations

import json
from pathlib import Path

#: The names a split can have. Anything else in the file is not a split.
SPLITS = ("train", "val", "test")


def read_run_splits(run_path: Path) -> dict[str, str]:
    """Item id -> "train", "val" or "test", for every image the run recorded.

    Empty when the run has no ``per_image_metrics.json`` or it cannot be
    read: a run from before the file existed, or one still training. An image
    the file does not name was not among those the run trained on.
    """
    path = run_path / "per_image_metrics.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    splits: dict[str, str] = {}
    for item_id, entry in data.items():
        split = entry.get("split") if isinstance(entry, dict) else None
        if split in SPLITS:
            splits[item_id] = split
    return splits
