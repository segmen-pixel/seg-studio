# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The threshold search, run end to end, under each of the two rules.

A network that scores a real defect at 0.31 is the case the second rule exists
for. Under ``argmax_cut`` no threshold keeps that defect. Under ``fg_prob`` a
threshold of 0.3 keeps it, and that threshold is for whoever looks at the
result to choose: the search does not go under one half on its own
(metrics_threshold.FG_PROB_THRESHOLD_FLOOR). It says which rule its number
belongs to, so a lower one chosen afterwards is read the same way.
"""
from __future__ import annotations

import numpy as np
import torch

from segcore.training.metrics import evaluate_loader
from segcore.training.prediction_rules import (
    THRESHOLD_RULE_ARGMAX_CUT,
    THRESHOLD_RULE_FG_PROB,
    prediction_from_probs,
)

IGNORE = 255


class _Fixed(torch.nn.Module):
    """Returns the same logits for every batch."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.logits = logits

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits[: images.shape[0]] + 0.0 * self.anchor


def _weak_defect_batch():
    """One 8x8 image: a 2x2 defect the network scores at 0.31, background at 0.05."""
    mask = torch.zeros(1, 8, 8, dtype=torch.long)
    mask[0, 3:5, 3:5] = 1
    fg = torch.full((1, 8, 8), 0.05)
    fg[mask == 1] = 0.31
    logits = torch.log(torch.stack([1.0 - fg, fg], dim=1))
    return _Fixed(logits), [(torch.zeros(1, 3, 8, 8), mask)]


def _search(rule):
    model, loader = _weak_defect_batch()
    return evaluate_loader(model, loader, 2, IGNORE, threshold_search=True, threshold_rule=rule)[-1]


def test_argmax_cut_cannot_find_a_threshold_that_keeps_a_weak_defect():
    for rule in (None, THRESHOLD_RULE_ARGMAX_CUT):
        info = _search(rule)
        assert info["threshold_rule"] == THRESHOLD_RULE_ARGMAX_CUT
        assert info["optimal_threshold_f1"] == 0.0
        assert info["optimal_threshold"] == 0.02           # the lowest of 49 that tie
        assert len(info["f1_curve"]) == 49
        assert {p["f1"] for p in info["f1_curve"]} == {0.0}


def test_the_search_under_fg_prob_names_the_rule_and_stays_at_one_half():
    info = _search(THRESHOLD_RULE_FG_PROB)
    assert info["threshold_rule"] == THRESHOLD_RULE_FG_PROB
    # nothing from 0.5 up finds the defect: every candidate ties at 0 and the
    # one nearest 0.5 is kept
    assert info["optimal_threshold"] == 0.5
    assert info["optimal_threshold_f1"] == 0.0
    curve = {p["threshold"]: p["f1"] for p in info["f1_curve"]}
    assert len(curve) == 25 and min(curve) == 0.5
    assert set(curve.values()) == {0.0}
    assert info["operating_points"]["balanced"]["threshold"] == info["optimal_threshold"]


def test_a_threshold_under_one_half_finds_it_under_fg_prob_when_asked_for():
    model, loader = _weak_defect_batch()
    images, mask = loader[0]
    probs = torch.softmax(model(images), dim=1)[0].detach().numpy()
    wanted = mask[0].numpy()
    assert (prediction_from_probs(probs, fg_threshold=0.3, rule=THRESHOLD_RULE_FG_PROB) == wanted).all()
    assert not prediction_from_probs(probs, fg_threshold=0.5, rule=THRESHOLD_RULE_FG_PROB).any()
    assert not prediction_from_probs(probs, fg_threshold=0.3, rule=THRESHOLD_RULE_ARGMAX_CUT).any()


def test_the_two_rules_agree_where_the_network_is_sure():
    mask = torch.zeros(1, 8, 8, dtype=torch.long)
    mask[0, 2:6, 2:6] = 1
    fg = torch.full((1, 8, 8), 0.02)
    fg[mask == 1] = 0.97
    model = _Fixed(torch.log(torch.stack([1.0 - fg, fg], dim=1)))
    loader = [(torch.zeros(1, 3, 8, 8), mask)]
    a = evaluate_loader(model, loader, 2, IGNORE, threshold_search=True, threshold_rule=THRESHOLD_RULE_ARGMAX_CUT)[-1]
    b = evaluate_loader(model, loader, 2, IGNORE, threshold_search=True, threshold_rule=THRESHOLD_RULE_FG_PROB)[-1]
    assert a["optimal_threshold_f1"] == b["optimal_threshold_f1"] == 1.0
    shared = {p["threshold"]: p["f1"] for p in b["f1_curve"]}
    assert np.allclose([p["f1"] for p in a["f1_curve"] if p["threshold"] in shared], list(shared.values()))
