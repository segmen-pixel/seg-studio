# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Label boxes reach the detector where the objects are.

rfdetr 1.13's training crop puts the bounds of each object's resized mask in
place of its label's box, which moves the boxes of small objects by up to a
pixel of the model input. train_rfdetr._keep_label_boxes tells the crop to
keep the boxes it is handed, and only after measuring the case both ways.
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from segcore.instseg import train_rfdetr as tr

_NAME = "_build_train_resize_transforms"


def _fake_coco(takes_switch: bool = True):
    calls = []
    if takes_switch:
        def build(scales, *, square, max_size=None, scale_jitter=True,
                  recompute_boxes_from_masks=True):
            calls.append(recompute_boxes_from_masks)
            return "resize"
    else:
        def build(scales, *, square, max_size=None, scale_jitter=True):
            calls.append(None)
            return "resize"
    return SimpleNamespace(**{_NAME: build}), calls


def _drift(off: float, kept: float):
    """Stands in for label_box_drift: *off* as the SDK ships, *kept* with the switch set."""
    def measure(coco_module, *args, **kwargs):
        wrapped = getattr(getattr(coco_module, _NAME), "_keeps_label_boxes", False)
        return kept if wrapped else off
    return measure


def test_boxes_already_where_the_objects_are_are_left_alone(monkeypatch):
    coco, _ = _fake_coco()
    original = getattr(coco, _NAME)
    monkeypatch.setattr(tr, "label_box_drift", _drift(0.24, 0.24))
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is False
    assert getattr(coco, _NAME) is original
    assert notes == []


def test_the_crop_is_told_to_keep_the_boxes_when_that_puts_them_back(monkeypatch):
    coco, calls = _fake_coco()
    original = getattr(coco, _NAME)
    monkeypatch.setattr(tr, "label_box_drift", _drift(0.94, 0.06))
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is True
    wrapped = getattr(coco, _NAME)
    assert wrapped is not original and wrapped._keeps_label_boxes
    assert notes == []
    assert wrapped([384], square=True) == "resize"
    # Even a caller that asks for the mask bounds gets the label's box.
    wrapped([384], square=True, recompute_boxes_from_masks=True)
    assert calls == [False, False]
    # Asked again, it is already done and nothing is measured.
    monkeypatch.setattr(tr, "label_box_drift",
                        lambda *a, **k: pytest.fail("measured a second time"))
    assert tr._keep_label_boxes(notes.append, coco) is True


def test_a_resize_step_without_the_switch_is_left_alone_and_said_so(monkeypatch):
    coco, _ = _fake_coco(takes_switch=False)
    original = getattr(coco, _NAME)
    monkeypatch.setattr(tr, "label_box_drift", _drift(0.94, 0.06))
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is False
    assert getattr(coco, _NAME) is original
    assert len(notes) == 1 and "NOTE" in notes[0] and "not the one" in notes[0]


def test_a_switch_that_does_not_put_the_boxes_back_is_taken_off_again(monkeypatch):
    coco, _ = _fake_coco()
    original = getattr(coco, _NAME)
    monkeypatch.setattr(tr, "label_box_drift", _drift(0.94, 0.9))
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is False
    assert getattr(coco, _NAME) is original
    assert len(notes) == 1 and "0.90 px off" in notes[0]


def test_a_measurement_that_fails_leaves_the_sdk_as_it_ships(monkeypatch):
    coco, _ = _fake_coco()
    original = getattr(coco, _NAME)

    def broken(*args, **kwargs):
        raise KeyError("boxes")

    monkeypatch.setattr(tr, "label_box_drift", broken)
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is False
    assert getattr(coco, _NAME) is original
    assert len(notes) == 1 and "KeyError" in notes[0]


def test_a_failure_once_the_switch_is_set_takes_it_off_again(monkeypatch):
    coco, _ = _fake_coco()
    original = getattr(coco, _NAME)
    measured = []

    def measure(coco_module, *args, **kwargs):
        measured.append(coco_module)
        if len(measured) == 2:
            raise RuntimeError("no box of the test picture came through")
        return 0.94

    monkeypatch.setattr(tr, "label_box_drift", measure)
    notes = []
    assert tr._keep_label_boxes(notes.append, coco) is False
    assert getattr(coco, _NAME) is original
    assert len(notes) == 1 and "RuntimeError" in notes[0]


@pytest.fixture
def real_coco(monkeypatch):
    pytest.importorskip("torch")
    coco = pytest.importorskip("rfdetr.datasets.coco")
    if hasattr(coco, _NAME):
        # Whatever a test does to it is undone afterwards.
        monkeypatch.setattr(coco, _NAME, getattr(coco, _NAME))
    return coco


def test_with_the_installed_sdk_the_boxes_end_up_where_the_objects_are(real_coco):
    notes = []
    tr._keep_label_boxes(notes.append, real_coco)
    assert notes == []
    assert tr.label_box_drift(real_coco) <= tr._BOX_DRIFT_PX


def test_measuring_leaves_the_random_generators_as_they_were(real_coco):
    import torch

    random.seed(7)
    torch.manual_seed(7)
    want_py, want_torch = random.random(), torch.rand(3)
    random.seed(7)
    torch.manual_seed(7)
    tr.label_box_drift(real_coco, draws=2)
    assert random.random() == want_py
    assert torch.equal(torch.rand(3), want_torch)
