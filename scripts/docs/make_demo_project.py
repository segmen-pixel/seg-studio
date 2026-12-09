#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Draw the inspection demo the handbook works through and its pictures show:
11 brushed-metal panels, eight with scratches and dents painted in, three
confirmed clean.

    python scripts/docs/make_demo_project.py [folder]

Writes samples/seg-studio-inspection-demo-ja.zip (classes キズ and 打痕) and
seg-studio-inspection-demo-en.zip (scratch and dent), or into the folder given.
Each imports from the Projects tab as a project ZIP (docs/import_export.md).
Every panel is drawn here from a fixed seed and the archives carry no dates,
so running it again with the same Pillow, NumPy and SciPy writes the same files.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
W, H = 800, 600
#: name, seed, scratches, dents
PANELS = [("panel_a", 11, 2, 1), ("panel_b", 12, 3, 0), ("panel_c", 13, 1, 2), ("panel_d", 14, 2, 1),
          ("panel_e", 15, 1, 1), ("panel_f", 16, 2, 0), ("panel_g", 17, 0, 2), ("panel_h", 18, 2, 2),
          ("panel_ok1", 21, 0, 0), ("panel_ok2", 22, 0, 0), ("panel_ok3", 23, 0, 0)]
CLASSES = {"ja": ("キズ", "打痕"), "en": ("scratch", "dent")}


def _metal(rng) -> np.ndarray:
    """Grey with horizontal brushing and a soft light across it."""
    streak = gaussian_filter(rng.normal(0, 1, (H, W)), sigma=(0.7, 60)) * 21.6
    fine = gaussian_filter(rng.normal(0, 1, (H, W)), 0.6) * 2.2
    yy, xx = np.mgrid[0:H, 0:W]
    return 128 + streak + fine + 10 * np.cos((xx - W * 0.35) / W * 2.2) + 6 * (yy / H - 0.5)


def _scratch(rng, grey: np.ndarray, mask: np.ndarray) -> None:
    """A thin dark curve with a lit edge; the mask takes it 7 px wide."""
    depth = rng.uniform(30, 48)
    x0, y0 = rng.uniform(80, W - 80), rng.uniform(60, H - 60)
    angle, length = rng.uniform(0, np.pi), rng.uniform(140, 380)
    dx, dy = np.cos(angle) * length, np.sin(angle) * length
    ends = np.array([(x0, y0),
                     (x0 + dx * 0.33 + rng.normal(0, 30), y0 + dy * 0.33 + rng.normal(0, 30)),
                     (x0 + dx * 0.66 + rng.normal(0, 30), y0 + dy * 0.66 + rng.normal(0, 30)),
                     (x0 + dx, y0 + dy)])
    t = np.linspace(0, 1, 200)[:, None]
    curve = ((1 - t) ** 3 * ends[0] + 3 * (1 - t) ** 2 * t * ends[1] + 3 * (1 - t) * t * t * ends[2]
             + t ** 3 * ends[3])
    curve = np.clip(curve, 4, (W - 5, H - 5))
    points = [tuple(p) for p in curve]
    for offset, width, sign in (((0, 0), 2, -1.0), ((1.5, -1.5), 1, 0.45)):
        line = Image.new("L", (W, H), 0)
        ImageDraw.Draw(line).line([(x + offset[0], y + offset[1]) for x, y in points], fill=255, width=width)
        grey += sign * depth * np.asarray(line.filter(ImageFilter.GaussianBlur(0.6)), float) / 255
    painted = Image.new("L", (W, H), 0)
    ImageDraw.Draw(painted).line(points, fill=1, width=7)
    mask[np.asarray(painted) == 1] = 1


def _dent(rng, grey: np.ndarray, mask: np.ndarray) -> None:
    """A small shaded hollow; the mask takes it a little wider."""
    cx, cy = rng.uniform(60, W - 60), rng.uniform(50, H - 50)
    rx, ry = rng.uniform(9, 17), rng.uniform(7, 13)
    yy, xx = np.mgrid[0:H, 0:W]
    r = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    grey -= np.clip(1 - r, 0, None) * 38
    lit = ((xx - cx + rx * 0.35) / (rx * 0.5)) ** 2 + ((yy - cy + ry * 0.35) / (ry * 0.5)) ** 2
    grey += np.clip(1 - lit, 0, None) * 22
    mask[r <= 1.25] = 2


def panel(seed: int, scratches: int, dents: int) -> tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(seed)
    grey, mask = _metal(rng), np.zeros((H, W), np.uint8)
    for _ in range(scratches):
        _scratch(rng, grey, mask)
    for _ in range(dents):
        _dent(rng, grey, mask)
    rgb = np.clip(np.stack([grey * 0.99, grey, grey * 1.03], -1), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb), Image.fromarray(mask)


def _encoded(image: Image.Image, fmt: str) -> bytes:
    """The tutorial's way: JPEG at quality 95 with no chroma subsampling, masks as PNG."""
    out = io.BytesIO()
    image.save(out, fmt, **({"quality": 95, "subsampling": 0} if fmt == "JPEG" else {}))
    return out.getvalue()


def _member(z: zipfile.ZipFile, name: str, data: bytes) -> None:
    z.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    drawn = {name: panel(seed, s, d) for name, seed, s, d in PANELS}
    for lang, (scratch, dent) in CLASSES.items():
        meta = {"classes": [{"id": 0, "name": "background", "color": [0, 0, 0], "active": True},
                            {"id": 1, "name": scratch, "color": [213, 94, 0], "active": True},
                            {"id": 2, "name": dent, "color": [0, 114, 178], "active": True}],
                "ignore_index": 255,
                "items": [{"id": name, "filename": f"{name}.jpg", "hasMask": True, "markedClean": s + d == 0}
                          for name, _, s, d in PANELS]}
        top = f"seg-studio-inspection-demo-{lang}"
        path = folder / f"{top}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name, (image, mask) in drawn.items():
                _member(z, f"{top}/images/{name}.jpg", _encoded(image, "JPEG"))
                _member(z, f"{top}/masks/{name}.png", _encoded(mask, "PNG"))
            _member(z, f"{top}/metadata.json", json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
