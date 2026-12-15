# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The results tab applies a threshold where the prediction does.

At or below the run's own threshold the saved mask is the answer. Above it
the threshold goes to the saved probabilities at the model's resolution and
the result is brought up by nearest neighbour -- the rule an exported runtime
follows -- not to the 8-bit, linearly upsampled confidence PNG, which shaved
the rim off every blob.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from app.core.mask_threshold import mask_at_threshold
from segcore.training.prediction_rules import THRESHOLD_RULE_ARGMAX_CUT, THRESHOLD_RULE_FG_PROB, prediction_from_probs

SHIPPED = 0.5


def _artifacts(tmp_path, with_probs=True):
    rng = np.random.default_rng(0)
    fg = cv2.GaussianBlur(rng.random((24, 32)).astype("float32"), (0, 0), 2)
    fg = (fg - fg.min()) / (fg.max() - fg.min())
    probs = np.stack([1.0 - fg, fg]).astype("float16").astype("float32")
    small = prediction_from_probs(probs, fg_threshold=SHIPPED).astype("uint8")
    pred = cv2.resize(small, (64, 48), interpolation=cv2.INTER_NEAREST)
    conf = np.clip(cv2.resize(probs[1], (64, 48), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype("uint8")
    Image.fromarray(pred).save(tmp_path / "img.png")
    Image.fromarray(conf).save(tmp_path / "img.confidence.png")
    if with_probs:
        np.save(tmp_path / "img.probs.npy", probs.astype("float16"))
    return probs, pred


def test_the_runs_own_threshold_is_the_saved_mask(tmp_path):
    _, pred = _artifacts(tmp_path)
    for t in (0.0, 0.3, SHIPPED):
        out = mask_at_threshold(tmp_path / "img.png", tmp_path / "img.confidence.png", t, SHIPPED)
        np.testing.assert_array_equal(out, pred)


def test_a_higher_threshold_is_applied_at_the_models_resolution(tmp_path):
    probs, _ = _artifacts(tmp_path)
    out = mask_at_threshold(tmp_path / "img.png", tmp_path / "img.confidence.png", 0.7, SHIPPED)
    small = prediction_from_probs(probs, fg_threshold=0.7).astype("uint8")
    np.testing.assert_array_equal(out, cv2.resize(small, (64, 48), interpolation=cv2.INTER_NEAREST))
    # Every kept pixel is a whole 2x2 block of one model pixel: no rim shaved off.
    blocks = out.reshape(24, 2, 32, 2)
    assert (blocks.min(axis=(1, 3)) == blocks.max(axis=(1, 3))).all()


def test_without_saved_probabilities_the_confidence_png_still_answers(tmp_path):
    _, pred = _artifacts(tmp_path, with_probs=False)
    out = mask_at_threshold(tmp_path / "img.png", tmp_path / "img.confidence.png", 0.7, SHIPPED)
    conf = np.asarray(Image.open(tmp_path / "img.confidence.png")).astype("float32") / 255.0
    expected = pred.copy()
    expected[(pred > 0) & (conf < 0.7)] = 0
    np.testing.assert_array_equal(out, expected)


def _at(tmp_path, threshold, rule):
    return mask_at_threshold(tmp_path / "img.png", tmp_path / "img.confidence.png", threshold, SHIPPED, rule)


def test_naming_argmax_cut_changes_nothing(tmp_path):
    probs, pred = _artifacts(tmp_path)
    np.testing.assert_array_equal(_at(tmp_path, 0.3, THRESHOLD_RULE_ARGMAX_CUT), pred)
    np.testing.assert_array_equal(
        _at(tmp_path, 0.7, THRESHOLD_RULE_ARGMAX_CUT),
        mask_at_threshold(tmp_path / "img.png", tmp_path / "img.confidence.png", 0.7, SHIPPED),
    )


def test_under_fg_prob_a_lower_threshold_is_another_mask_made_the_same_way(tmp_path):
    probs, pred = _artifacts(tmp_path)
    for t in (0.3, 0.7):
        small = prediction_from_probs(probs, fg_threshold=t, rule=THRESHOLD_RULE_FG_PROB).astype("uint8")
        np.testing.assert_array_equal(
            _at(tmp_path, t, THRESHOLD_RULE_FG_PROB), cv2.resize(small, (64, 48), interpolation=cv2.INTER_NEAREST),
        )
    assert (_at(tmp_path, 0.3, THRESHOLD_RULE_FG_PROB) > 0).sum() > (pred > 0).sum()
    # the run's own threshold, and no threshold asked for, are the saved mask
    for t in (0.0, SHIPPED):
        np.testing.assert_array_equal(_at(tmp_path, t, THRESHOLD_RULE_FG_PROB), pred)


def test_under_fg_prob_a_lower_threshold_needs_the_saved_probabilities(tmp_path):
    # The saved mask has nothing under its own threshold to give back, and the
    # 8-bit confidence image is not what the prediction was decided on.
    _, pred = _artifacts(tmp_path, with_probs=False)
    np.testing.assert_array_equal(_at(tmp_path, 0.3, THRESHOLD_RULE_FG_PROB), pred)
    # a higher one still has the confidence image to fall back on
    assert (_at(tmp_path, 0.7, THRESHOLD_RULE_FG_PROB) > 0).sum() < (pred > 0).sum()
