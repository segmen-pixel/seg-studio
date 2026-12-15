# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""COCO-compatible uncompressed run-length encoding for binary masks.

Pure numpy so serving_api can reuse it without pycocotools. The format is
the COCO "uncompressed RLE" dict: ``{"size": [h, w], "counts": [...]}`` with
column-major (Fortran) pixel order and counts alternating background /
foreground runs, starting with a background run (0 when the first pixel is
foreground). JSON-serializable as-is, so it embeds directly in
``instances.json``.
"""
from __future__ import annotations

import numpy as np


def encode_rle(mask: np.ndarray) -> dict:
    """Encode a binary HxW mask as an uncompressed COCO RLE dict."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    h, w = m.shape
    flat = (m != 0).flatten(order="F")
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": []}
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], boundaries, [flat.size])))
    counts = [int(c) for c in runs]
    if flat[0]:
        counts.insert(0, 0)
    return {"size": [int(h), int(w)], "counts": counts}


def encode_rle_placed(bits: np.ndarray, x: int, y: int, height: int, width: int) -> dict:
    """Encode a ``height`` x ``width`` mask that is empty but for *bits*, whose first pixel is at (x, y).

    What ``encode_rle`` gives for that mask written out whole, without writing
    it out. The whole frame was flattened once per object -- 16 MB on a
    4608x3456 photo -- to find runs that all lie in the object's own rectangle.
    Here the set pixels are numbered where the flattened frame has them
    (column-major: ``x * height + y``), and a run ends wherever two neighbours
    in that order are not consecutive. That also joins a run that leaves the
    bottom of one column and enters the top of the next, as flattening does.
    """
    b = np.asarray(bits) != 0
    if b.ndim != 2:
        raise ValueError(f"bits must be 2-D, got shape {b.shape}")
    h, w, x, y = int(height), int(width), int(x), int(y)
    if x < 0 or y < 0 or x + b.shape[1] > w or y + b.shape[0] > h:
        raise ValueError("bits do not lie inside the mask")
    total = h * w
    if total == 0:
        return {"size": [h, w], "counts": []}
    cols, rows = np.nonzero(b.T)                 # column by column, top to bottom
    if cols.size == 0:
        return {"size": [h, w], "counts": [total]}
    flat = (cols + x) * h + (rows + y)
    gaps = np.flatnonzero(np.diff(flat) != 1)
    starts = np.concatenate((flat[:1], flat[gaps + 1]))
    ends = np.concatenate((flat[gaps], flat[-1:])) + 1
    runs = np.empty(2 * starts.size, dtype=np.int64)
    runs[0] = starts[0]                          # 0 when the first pixel is set, as encode_rle has it
    runs[1::2] = ends - starts
    runs[2::2] = starts[1:] - ends[:-1]
    counts = [int(c) for c in runs]
    if ends[-1] < total:
        counts.append(int(total - ends[-1]))
    return {"size": [h, w], "counts": counts}


def decode_rle(rle: dict) -> np.ndarray:
    """Decode an uncompressed COCO RLE dict back to a uint8 HxW mask."""
    h, w = (int(v) for v in rle["size"])
    counts = rle.get("counts", [])
    if sum(counts) != h * w and not (h == w == 0 and not counts):
        raise ValueError("RLE counts do not cover the mask size")
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    value = 0
    for c in counts:
        if value:
            flat[pos:pos + c] = 1
        pos += c
        value = 1 - value
    return flat.reshape((h, w), order="F")
