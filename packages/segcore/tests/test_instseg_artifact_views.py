# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""What is made of a kept mask is the same from its own rectangle as from the frame.

After the count, each object's mask is encoded as RLE, painted into the
composites and drawn on the overlay. Those used to take the mask as a whole
frame; they now take the rectangle the object occupies. The whole-frame code is
kept here as the definition of the answer: ``encode_rle`` of the mask written
out, and the overlay as it was drawn before masks became views.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from segcore.instseg import overlay as overlay_module
from segcore.instseg.mask_view import MaskView, mask_view
from segcore.instseg.overlay import draw_instance_overlay
from segcore.instseg.rle import decode_rle, encode_rle, encode_rle_placed

# --------------------------------------------------------------------- RLE


def _placed(bits, x, y, height, width):
    full = np.zeros((height, width), dtype=np.uint8)
    b = np.asarray(bits) != 0
    full[y:y + b.shape[0], x:x + b.shape[1]] = b
    return full


def _random_placing(rng, height, width):
    bh, bw = int(rng.integers(1, height + 1)), int(rng.integers(1, width + 1))
    y, x = int(rng.integers(0, height - bh + 1)), int(rng.integers(0, width - bw + 1))
    bits = rng.random((bh, bw)) < float(rng.choice([0.03, 0.5, 0.97, 1.0]))
    return bits, x, y


@pytest.mark.parametrize("seed", range(40))
def test_rle_of_a_placed_rectangle_is_the_rle_of_the_frame(seed):
    rng = np.random.default_rng(seed)
    height, width = int(rng.integers(1, 40)), int(rng.integers(1, 40))
    bits, x, y = _random_placing(rng, height, width)
    full = _placed(bits, x, y, height, width)
    rle = encode_rle_placed(bits, x, y, height, width)
    assert rle == encode_rle(full)
    assert all(type(c) is int for c in rle["counts"]) and type(rle["size"][0]) is int
    assert np.array_equal(decode_rle(rle), full)


@pytest.mark.parametrize("seed", range(20))
def test_rle_from_a_view_is_the_rle_of_its_mask(seed):
    rng = np.random.default_rng(1000 + seed)
    height, width = int(rng.integers(2, 60)), int(rng.integers(2, 60))
    full = _placed(*_random_placing(rng, height, width), height, width)
    v = mask_view(full)
    assert encode_rle_placed(v.bits, v.x0, v.y0, height, width) == encode_rle(full)


def test_rle_first_pixel_set_starts_with_an_empty_run():
    bits = np.array([[1, 0], [1, 1]], dtype=bool)
    rle = encode_rle_placed(bits, 0, 0, 5, 4)
    assert rle == encode_rle(_placed(bits, 0, 0, 5, 4))
    assert rle["counts"][0] == 0


def test_rle_last_pixel_set_ends_on_its_run():
    bits = np.ones((2, 3), dtype=bool)
    rle = encode_rle_placed(bits, 1, 3, 5, 4)
    assert rle == encode_rle(_placed(bits, 1, 3, 5, 4))
    assert sum(rle["counts"]) == 20 and len(rle["counts"]) % 2 == 0


def test_rle_run_leaving_one_column_enters_the_next():
    # Columns are laid end to end: a mask as tall as the frame is one run,
    # however many columns it covers.
    bits = np.ones((6, 3), dtype=bool)
    assert encode_rle_placed(bits, 2, 0, 6, 7) == encode_rle(_placed(bits, 2, 0, 6, 7)) \
        == {"size": [6, 7], "counts": [12, 18, 12]}
    # And with one pixel missing at a column's foot it is two.
    bits[5, 1] = False
    assert encode_rle_placed(bits, 2, 0, 6, 7) == encode_rle(_placed(bits, 2, 0, 6, 7))


def test_rle_whole_frame_set():
    bits = np.ones((4, 5), dtype=bool)
    assert encode_rle_placed(bits, 0, 0, 4, 5) == encode_rle(bits) == {"size": [4, 5], "counts": [0, 20]}


@pytest.mark.parametrize("bits", [np.zeros((0, 0), dtype=bool), np.zeros((3, 2), dtype=bool)])
def test_rle_nothing_set(bits):
    assert encode_rle_placed(bits, 1, 1, 6, 5) == encode_rle(np.zeros((6, 5))) == {"size": [6, 5], "counts": [30]}


@pytest.mark.parametrize("shape", [(0, 0), (4, 0), (0, 4)])
def test_rle_frame_without_pixels(shape):
    assert encode_rle_placed(np.zeros((0, 0), dtype=bool), 0, 0, *shape) == encode_rle(np.zeros(shape))


def test_rle_anything_nonzero_is_set():
    bits = np.array([[0, 255, 3], [7, 0, 0]], dtype=np.uint8)
    assert encode_rle_placed(bits, 2, 1, 4, 6) == encode_rle(_placed(bits, 2, 1, 4, 6))


@pytest.mark.parametrize("x, y", [(-1, 0), (0, -1), (4, 0), (0, 3)])
def test_rle_refuses_a_rectangle_outside_the_frame(x, y):
    with pytest.raises(ValueError):
        encode_rle_placed(np.ones((2, 2), dtype=bool), x, y, 4, 5)


def test_rle_refuses_what_is_not_an_image():
    with pytest.raises(ValueError):
        encode_rle_placed(np.ones(4, dtype=bool), 0, 0, 4, 5)


# ------------------------------------------------------------------- paint


def test_paint_sets_the_frame_where_the_mask_is_set():
    full = np.zeros((9, 11), dtype=np.uint8)
    full[2:5, 3:9] = 1
    full[3, 4:8] = 0
    canvas = np.full((9, 11), 7, dtype=np.uint8)
    mask_view(full).paint(canvas, 200)
    expected = np.full((9, 11), 7, dtype=np.uint8)
    expected[full.astype(bool)] = 200
    assert np.array_equal(canvas, expected)


def test_paint_of_nothing_changes_nothing():
    canvas = np.full((4, 4), 5, dtype=np.uint8)
    mask_view(np.zeros((4, 4))).paint(canvas, 9)
    assert (canvas == 5).all()


# ----------------------------------------------------------------- overlay


def _frames_overlay(image_bgr, masks, confidences=None, alpha=0.45, draw_badges=True, class_ids=None,
                    class_names=None, style="highlight", color_mode="class"):
    """draw_instance_overlay as it was when every mask was a whole frame."""
    o = overlay_module
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(h, w) / 1024.0
    thickness = max(1, int(round(2 * scale)))
    font_scale = max(0.4, 0.55 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    highlight = style == "highlight"
    per_instance = color_mode == "instance"
    if per_instance:
        palette = o._INSTANCE_PALETTE_BGR
    elif highlight:
        palette = o._HIGHLIGHT_FILL_BGR
    else:
        palette = o.OKABE_ITO_BGR
    fill_alpha = o._HIGHLIGHT_FILL_ALPHA if highlight else alpha
    kept = []
    for i, mask in enumerate(masks):
        m = (np.asarray(mask) != 0).astype(np.uint8)
        if m.shape == (h, w) and int(m.sum()) > 0:
            kept.append((i, m))
    if highlight and kept:
        union = np.zeros((h, w), dtype=bool)
        for _i, m in kept:
            union |= m.astype(bool)
        bg = ~union
        if bg.any():
            wash = np.empty_like(out[bg])
            wash[:] = o._HIGHLIGHT_BG_BGR
            out[bg] = (out[bg].astype(np.float32) * (1 - o._HIGHLIGHT_BG_ALPHA)
                       + wash.astype(np.float32) * o._HIGHLIGHT_BG_ALPHA).astype(np.uint8)
    badges = []
    order = sorted(set(class_ids)) if class_ids is not None else []
    for slot, (i, m) in enumerate(kept):
        if per_instance:
            color = palette[slot % len(palette)]
        elif class_ids is not None and i < len(class_ids):
            color = palette[order.index(class_ids[i]) % len(palette)]
        else:
            color = palette[i % len(palette)]
        sel = m.astype(bool)
        fill = np.empty_like(out[sel])
        fill[:] = color
        out[sel] = (out[sel].astype(np.float32) * (1 - fill_alpha)
                    + fill.astype(np.float32) * fill_alpha).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ys, xs = np.nonzero(m)
        if highlight:
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            diag = (bw * bw + bh * bh) ** 0.5
            lw = int(round(max(o._OUTLINE_MIN_PX, thickness, min(o._OUTLINE_MAX_PX, diag * o._OUTLINE_DIAG_FRAC))))
            cv2.drawContours(out, contours, -1, o._HALO_BGR, lw + max(2, lw // 2))
            cv2.drawContours(out, contours, -1, color, lw)
        else:
            cv2.drawContours(out, contours, -1, color, thickness)
        badges.append((int(xs.min()), int(ys.min()), i, color))
    if draw_badges:
        for x0, y0, i, color in badges:
            label = str(i + 1)
            if class_ids is not None and i < len(class_ids):
                cid = class_ids[i]
                label += " " + ((class_names or {}).get(cid) or f"c{cid}")
            if confidences is not None and i < len(confidences):
                label += f" {confidences[i]:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            bx = min(max(x0, 0), max(w - tw - 6, 0))
            by = min(max(y0 - th - baseline - 4, 0), max(h - th - baseline - 6, 0))
            cv2.rectangle(out, (bx, by), (bx + tw + 6, by + th + baseline + 4), color, -1)
            cv2.putText(out, label, (bx + 3, by + th + 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _scene(height, width, seed=0):
    """A noisy picture and masks of every kind the drawing has to get right."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    s = min(height, width)

    def blank():
        return np.zeros((height, width), dtype=np.uint8)

    masks = []
    m = blank()                                               # an ellipse
    cv2.ellipse(m, (width // 3, height // 3), (s // 5, s // 8), 30, 0, 360, 1, -1)
    masks.append(m)
    m = blank()                                               # a ring: its hole is not outlined
    cv2.circle(m, (2 * width // 3, height // 2), s // 5, 1, -1)
    cv2.circle(m, (2 * width // 3, height // 2), s // 9, 0, -1)
    masks.append(m)
    m = blank()                                               # two parts of one mask
    m[height // 8:height // 6 + 2, width // 2:width // 2 + s // 6] = 1
    m[5 * height // 6:5 * height // 6 + s // 10, width // 10:width // 5] = 1
    masks.append(m)
    m = blank()                                               # in the first corner
    m[0:s // 7, 0:s // 5] = 1
    masks.append(m)
    m = blank()                                               # in the last corner, through the last pixel
    m[height - s // 6:, width - s // 9:] = 1
    masks.append(m)
    m = blank()                                               # one pixel
    m[height // 2, width // 9] = 1
    masks.append(m)
    m = blank()                                               # a line one pixel wide, edge to edge
    m[:, 4 * width // 5] = 1
    masks.append(m)
    m = blank()                                               # over the ellipse and the ring
    cv2.rectangle(m, (width // 4, height // 4), (3 * width // 4, 2 * height // 3), 1, -1)
    masks.append(m)
    m = blank()                                               # set by a value other than 1
    m[2 * height // 3:2 * height // 3 + s // 12, width // 3:width // 2] = 255
    masks.append(m)
    masks.append(blank())                                     # nothing set: not drawn, and it keeps its number
    masks.append(np.ones((height + 1, width), dtype=np.uint8))   # another picture's mask: not drawn
    confidences = [round(0.99 - 0.07 * i, 2) for i in range(len(masks))]
    class_ids = [3, 1, 3, 2, 1, 2, 3, 1, 2, 3, 1]
    return image, masks, confidences, class_ids


def _as_views(masks, height, width):
    return [mask_view(m) if m.shape == (height, width) else m for m in masks]


@pytest.mark.parametrize("size", [(61, 83), (240, 320), (700, 1100)])
@pytest.mark.parametrize("style", ["tint", "highlight"])
@pytest.mark.parametrize("color_mode", ["class", "instance"])
@pytest.mark.parametrize("labelled", [True, False])
def test_overlay_is_the_one_whole_frames_gave(size, style, color_mode, labelled):
    height, width = size
    image, masks, confidences, class_ids = _scene(height, width, seed=height)
    before = image.copy()
    kwargs = {"style": style, "color_mode": color_mode, "draw_badges": True}
    if labelled:
        kwargs.update(confidences=confidences, class_ids=class_ids, class_names={1: "bolt", 2: "nut"})
    expected = _frames_overlay(image, masks, **kwargs)
    assert not np.array_equal(expected, image)
    views = _as_views(masks, height, width)
    mixed = [v if i % 2 else m for i, (m, v) in enumerate(zip(masks, views))]
    for given in (masks, views, mixed):
        assert np.array_equal(draw_instance_overlay(image, given, **kwargs), expected)
    assert np.array_equal(image, before)


@pytest.mark.parametrize("style", ["tint", "highlight"])
def test_overlay_without_badges_and_with_its_own_alpha(style):
    image, masks, confidences, class_ids = _scene(180, 150, seed=3)
    kwargs = {"style": style, "draw_badges": False, "alpha": 0.35, "class_ids": class_ids}
    expected = _frames_overlay(image, masks, None, **kwargs)
    assert np.array_equal(draw_instance_overlay(image, _as_views(masks, 180, 150), None, **kwargs), expected)
    assert np.array_equal(draw_instance_overlay(image, masks, None, **kwargs), expected)


@pytest.mark.parametrize("style", ["tint", "highlight"])
def test_overlay_of_nothing_is_the_picture(style):
    image = np.random.default_rng(5).integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    for given in ([], [np.zeros((40, 50), dtype=np.uint8)], [mask_view(np.zeros((40, 50)))]):
        assert np.array_equal(draw_instance_overlay(image, given, style=style), image)


def test_overlay_skips_a_view_that_is_not_inside_the_picture():
    # As it skips an array of another shape: the object after it keeps its number and its colour.
    image, masks, confidences, class_ids = _scene(90, 120, seed=9)
    inside = mask_view(masks[0])
    for outside in (MaskView(np.ones((5, 5), dtype=bool), 118, 0, 123, 5, 25),
                    MaskView(np.ones((5, 5), dtype=bool), 0, 88, 5, 93, 25),
                    MaskView(np.ones((5, 5), dtype=bool), -2, 3, 3, 8, 25)):
        got = draw_instance_overlay(image, [outside, inside], confidences[:2], class_ids=class_ids[:2])
        expected = _frames_overlay(image, [np.ones((3, 3)), masks[0]], confidences[:2], class_ids=class_ids[:2])
        assert np.array_equal(got, expected)


def test_overlay_draws_a_view_wider_than_its_object():
    # A view made by hand need not be cut to its object's extent; what is drawn is the mask.
    image, masks, _confidences, _class_ids = _scene(100, 130, seed=11)
    loose = MaskView(masks[0][10:80, 5:110].astype(bool), 5, 10, 110, 80, int(masks[0].sum()))
    assert int(masks[0][10:80, 5:110].sum()) == int(masks[0].sum())
    for style in ("tint", "highlight"):
        assert np.array_equal(draw_instance_overlay(image, [loose], style=style),
                              _frames_overlay(image, [masks[0]], style=style))
