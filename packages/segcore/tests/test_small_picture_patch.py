# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A picture smaller than the patch trains at the scale it is predicted at.

Sliding-window prediction (sliding_window.py) reflect-pads a picture by half a
patch on every side and reads it in whole patch windows at its own resolution,
so a picture narrower or shorter than the patch is never resized there.
Training cut such a picture to min(patch, picture) on each axis -- the whole
picture, or a full-height strip -- and __getitem__ resized the cut to
input_size, which for a patch run is the patch. The picture trained stretched,
and nothing said so.

The pictures here encode their own coordinates (R = x, G = y), so a resample
shows up as a value no source pixel had. Each draw is compared with the window
it was cut from, taken out of the picture padded the way prediction pads it.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from segcore.training.dataset import SegDataset
from segcore.training.train_config import model_input_size

PATCH = 64
MARGIN = PATCH // 2
# Identity normalisation, so a tensor decodes back to the stored bytes exactly.
NORMALIZE = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
DRAWS = 24


def _picture(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx, yy, (xx * 7 + yy * 13) % 256], axis=-1).astype("uint8")
    mask = np.zeros((h, w), dtype="uint8")
    mask[0:5, 2:9] = 1        # touches the top edge, so it mirrors into the margin
    mask[h - 3:, w - 6:] = 2  # touches the bottom-right corner
    return img, mask


def _dataset(tmp_path, w: int, h: int, patch_size: int = PATCH):
    img, mask = _picture(w, h)
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(img, "RGB").save(tmp_path / "images" / "pic.png")
    Image.fromarray(mask, "L").save(tmp_path / "masks" / "pic.png")
    ds = SegDataset(
        images_dir=tmp_path / "images",
        masks_dir=tmp_path / "masks",
        split_ids=["pic"],
        # The input size a run is trained at: a patch run's is its patch.
        input_size=model_input_size(patch_size, [256, 256]),
        normalize=NORMALIZE,
        output_stride=1,
        patch_size=patch_size,
    )
    return ds, img, mask


def _as_prediction_pads(arr: np.ndarray) -> np.ndarray:
    """The picture padded the way sliding_window pads it before tiling."""
    pad = ((MARGIN, MARGIN), (MARGIN, MARGIN)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(arr, pad, mode="reflect")


def _draw(ds: SegDataset, monkeypatch, n: int = DRAWS):
    """n items through __getitem__, each with the window it was cut from."""
    windows = []
    cut = ds._sample_patch

    def spy(image, mask, stem=""):
        out = cut(image, mask, stem=stem)
        windows.append(out[2])
        return out

    monkeypatch.setattr(ds, "_sample_patch", spy)
    items = [ds[i] for i in range(n)]
    assert len(windows) == n
    return list(zip(items, windows))


def _bytes(img_t) -> np.ndarray:
    return np.rint(img_t.permute(1, 2, 0).numpy() * 255.0).astype("uint8")


def _assert_native_scale(tmp_path, monkeypatch, w: int, h: int) -> list:
    ds, img, mask = _dataset(tmp_path, w, h)
    ref_img, ref_mask = _as_prediction_pads(img), _as_prediction_pads(mask)
    draws = _draw(ds, monkeypatch)
    for (img_t, mask_t, _w), (x0, y0, ww, hh) in draws:
        assert (ww, hh) == (PATCH, PATCH)
        assert tuple(img_t.shape) == (3, PATCH, PATCH)
        assert tuple(mask_t.shape) == (PATCH, PATCH)
        # The window lies inside the padded frame prediction tiles.
        assert -MARGIN <= x0 <= w + MARGIN - PATCH
        assert -MARGIN <= y0 <= h + MARGIN - PATCH
        rows = slice(y0 + MARGIN, y0 + MARGIN + PATCH)
        cols = slice(x0 + MARGIN, x0 + MARGIN + PATCH)
        np.testing.assert_array_equal(_bytes(img_t), ref_img[rows, cols])
        np.testing.assert_array_equal(mask_t.numpy(), ref_mask[rows, cols])
    # Like prediction's windows, the draws see the picture at more than one
    # offset rather than pinned to one corner.
    assert len({win[:2] for _item, win in draws}) > 1
    return draws


@pytest.mark.parametrize("w,h", [(40, 24), (24, 40), (5, 3)])
def test_smaller_in_both_dimensions_reaches_the_network_unscaled(tmp_path, monkeypatch, w, h):
    """Before: the whole picture, resized to 64 x 64 (x1.6 by x2.67 for 40 x 24)."""
    _assert_native_scale(tmp_path, monkeypatch, w, h)


@pytest.mark.parametrize("w,h", [(100, 40), (40, 100), (100, 1)])
def test_smaller_in_one_dimension_reaches_the_network_unscaled(tmp_path, monkeypatch, w, h):
    """Before: a full-height (or full-width) strip, stretched along the short side."""
    _assert_native_scale(tmp_path, monkeypatch, w, h)


def test_a_larger_picture_is_cut_by_the_same_rule(tmp_path, monkeypatch):
    """The control: windows on a larger picture already came out of this frame."""
    _assert_native_scale(tmp_path, monkeypatch, 100, 90)


def test_the_margin_carries_the_mirrored_labels(tmp_path, monkeypatch):
    """Not ignore and not background.

    255 written here would be relabelled to background by __getitem__ while
    relabel_ignore_as_bg is on (the default), and a mirrored defect trained as
    background teaches the network that a defect is background. Prediction
    discards its margin's output, so the margin's label never meets a score.
    """
    ds, _img, mask = _dataset(tmp_path, 40, 24)
    mirrored_defect_seen = False
    for (_img_t, mask_t, _w), (x0, y0, ww, hh) in _draw(ds, monkeypatch):
        assert (ww, hh) == (PATCH, PATCH)
        m = mask_t.numpy()
        assert 255 not in m
        yy, xx = np.mgrid[y0:y0 + PATCH, x0:x0 + PATCH]
        outside = (xx < 0) | (xx >= 40) | (yy < 0) | (yy >= 24)
        assert outside.any(), "a 64 patch over a 40 x 24 picture always shows margin"
        mirrored_defect_seen |= bool((m[outside] > 0).any())
    assert mirrored_defect_seen
    assert set(np.unique(mask).tolist()) == {0, 1, 2}


def test_a_picture_exactly_one_patch_is_returned_whole(tmp_path, monkeypatch):
    ds, img, mask = _dataset(tmp_path, PATCH, PATCH)
    for (img_t, mask_t, _w), window in _draw(ds, monkeypatch, n=4):
        assert window == (0, 0, PATCH, PATCH)
        np.testing.assert_array_equal(_bytes(img_t), img)
        np.testing.assert_array_equal(mask_t.numpy(), mask)


def test_whole_picture_mode_still_resizes_to_input_size(tmp_path):
    """patch_size 0 trains the whole picture at input_size, as its prediction resizes it."""
    img, mask = _picture(40, 24)
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(img, "RGB").save(tmp_path / "images" / "pic.png")
    Image.fromarray(mask, "L").save(tmp_path / "masks" / "pic.png")
    ds = SegDataset(
        images_dir=tmp_path / "images",
        masks_dir=tmp_path / "masks",
        split_ids=["pic"],
        input_size=model_input_size(0, [64, 32]),
        normalize=NORMALIZE,
        output_stride=1,
        patch_size=0,
    )
    img_t, mask_t, _w = ds[0]
    want_img = Image.fromarray(img, "RGB").resize((64, 32), resample=Image.BILINEAR)
    want_mask = Image.fromarray(mask, "L").resize((64, 32), resample=Image.NEAREST)
    np.testing.assert_array_equal(_bytes(img_t), np.asarray(want_img))
    np.testing.assert_array_equal(mask_t.numpy(), np.asarray(want_mask))
