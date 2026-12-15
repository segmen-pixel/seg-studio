# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""One threshold, applied where the prediction applies it.

A prediction thresholds the summed foreground probability at the model's
output resolution (segcore prediction_from_probs) and brings the class map up
to the image by nearest neighbour. The results tab used to apply any other
threshold a second way: to the confidence PNG, probabilities linearly
upsampled and rounded to 8 bits. That shaved half a source pixel off every
blob, and it was a mask nothing outside the app could reproduce from the
model and its numbers -- the exported runtimes (inference_recipe) apply the
threshold once, as the prediction does. Here another threshold is applied the
same way, to the probabilities the prediction saved.

Which other thresholds there are depends on the rule the run decides under
(segcore prediction_rules.THRESHOLD_RULES). Under ``argmax_cut`` only a higher
one changes the mask. Under ``fg_prob`` a lower one does too, and it is
answered from the same saved probabilities.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def mask_at_threshold(
    pred_path: Path,
    confidence_path: Path,
    threshold: float,
    shipped: float | None,
    rule: str | None = None,
) -> np.ndarray:
    """The class map at ``threshold``, at the size of the saved mask.

    The saved mask already holds the run's own threshold. Under ``argmax_cut``
    (*rule* left out) there is nothing to redo at or below it, and nothing
    below it can be undone from that mask. A higher one is applied to
    ``<item>.probs.npy`` at its own resolution and brought up by nearest
    neighbour, as the prediction was. A prediction whose probabilities are not
    on disk yet -- they are written after the mask -- falls back to the
    confidence PNG.

    Under ``fg_prob`` a lower threshold is a different mask as well, and is
    made from the probabilities the same way. Without them a lower threshold
    cannot be shown -- the saved mask has nothing under its own threshold to
    give back -- and the saved mask is returned.
    """
    import cv2
    from PIL import Image

    from segcore.training.prediction_rules import (
        THRESHOLD_RULE_FG_PROB,
        normalize_threshold_rule,
        prediction_from_probs,
    )

    rule = normalize_threshold_rule(rule)
    pred = np.asarray(Image.open(pred_path).convert("L"))
    if threshold <= 0.0:
        return pred
    lower = threshold < (shipped or 0.0)
    if threshold == (shipped or 0.0) or (lower and rule != THRESHOLD_RULE_FG_PROB):
        return pred
    probs_path = pred_path.with_name(f"{pred_path.stem}.probs.npy")
    if not probs_path.exists():
        if lower:
            return pred
        from segcore.postprocess import apply_confidence_threshold

        conf = np.asarray(Image.open(confidence_path).convert("L")).astype("float32") / 255.0
        return apply_confidence_threshold(pred, conf, threshold)
    probs = np.load(probs_path).astype("float32")
    small = prediction_from_probs(probs, fg_threshold=threshold, rule=rule).astype("uint8")
    return cv2.resize(small, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
