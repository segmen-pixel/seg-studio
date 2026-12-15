# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A detection's mask at its own size, with where it sits in the frame.

A mask stored as the whole frame is 16 MB on a 4608x3456 photo, nearly all of
it False, and every question asked of it -- where is it, how large, how much
of it does that other one share -- reads all 16 MB to find out. Tiled
inference asks those questions of every view of every tile: on such a photo,
with objects longer than the tile overlap, 5 of the 7.6 seconds a count took
went to it.

A view holds only the rectangle the object occupies. The answers are the same
integers counted over the same pixels, so everything decided from them --
which fragments are one object, which detections are duplicates -- comes out
exactly as it did. Only the pixels that were never part of the answer are no
longer visited.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class MaskView:
    """One mask, cropped to its own bounds.

    ``bits`` is boolean, ``(y1 - y0, x1 - x0)``. The box is in frame pixels,
    upper bounds exclusive, and is exactly the extent of the set pixels. A mask
    with nothing set has no extent and an area of zero.
    """

    bits: np.ndarray
    x0: int
    y0: int
    x1: int
    y1: int
    area: int

    @property
    def box(self) -> list[int]:
        """``[x0, y0, x1, y1]``, the extent of the set pixels."""
        return [self.x0, self.y0, self.x1, self.y1]

    def paste(self, height: int, width: int, dtype=bool) -> np.ndarray:
        """The mask written out as a whole ``height`` x ``width`` frame."""
        full = np.zeros((height, width), dtype=dtype)
        full[self.y0:self.y1, self.x0:self.x1] = self.bits
        return full

    def paint(self, canvas: np.ndarray, value) -> None:
        """Set *canvas*, a whole frame, to *value* wherever the mask is set."""
        canvas[self.y0:self.y1, self.x0:self.x1][self.bits] = value


def mask_view(mask, x: int = 0, y: int = 0) -> MaskView:
    """The view of *mask*, an array whose first pixel sits at (x, y) in the frame.

    Anything nonzero counts as set, as ``astype(bool)`` has it.
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        # Not an image. Such arrays were only ever compared element for
        # element, and one reshape applied to all of them keeps that.
        m = m.reshape(m.shape[0], -1) if m.ndim > 2 else m.reshape(1, -1)
    x, y = int(x), int(y)
    rows = np.any(m, axis=1)
    if not rows.any():
        return MaskView(np.zeros((0, 0), dtype=bool), x, y, x, y, 0)
    r0 = int(np.argmax(rows))
    r1 = len(rows) - int(np.argmax(rows[::-1]))
    cols = np.any(m[r0:r1], axis=0)
    c0 = int(np.argmax(cols))
    c1 = len(cols) - int(np.argmax(cols[::-1]))
    # A copy, so the view does not keep the array it was cut from alive.
    bits = m[r0:r1, c0:c1].astype(bool)
    return MaskView(bits, x + c0, y + r0, x + c1, y + r1, int(np.count_nonzero(bits)))


def as_views(masks) -> list[MaskView]:
    """Every mask as a view. Those that already are one pass through untouched."""
    return [m if isinstance(m, MaskView) else mask_view(m) for m in masks]


def shared_pixels(a: MaskView, b: MaskView) -> int:
    """Pixels set in both: ``count_nonzero(a & b)`` over the frame."""
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(np.count_nonzero(
        a.bits[y0 - a.y0:y1 - a.y0, x0 - a.x0:x1 - a.x0]
        & b.bits[y0 - b.y0:y1 - b.y0, x0 - b.x0:x1 - b.x0]))


def union_views(views: Sequence[MaskView]) -> MaskView:
    """One view holding every pixel set in any of *views*."""
    parts = [v for v in views if v.area]
    if not parts:
        return MaskView(np.zeros((0, 0), dtype=bool), 0, 0, 0, 0, 0)
    if len(parts) == 1:
        return parts[0]
    x0, y0 = min(v.x0 for v in parts), min(v.y0 for v in parts)
    x1, y1 = max(v.x1 for v in parts), max(v.y1 for v in parts)
    bits = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for v in parts:
        bits[v.y0 - y0:v.y1 - y0, v.x0 - x0:v.x1 - x0] |= v.bits
    return MaskView(bits, x0, y0, x1, y1, int(np.count_nonzero(bits)))
