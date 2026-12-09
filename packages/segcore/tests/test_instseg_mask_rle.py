# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Validation masks are run-length encoded in torch, byte for byte as COCO does.

torchmetrics' MeanAveragePrecision turned each predicted mask into a COCO RLE
on one core: copy the whole mask to the host, transpose it to column order,
walk it pixel by pixel. On 1280x960 composites that was 39 of the 49 s of an
evaluated epoch. mask_rles finds the runs in torch and lets the COCO backend
pack only their lengths. The mAP must not move, so everything here compares
against the original encoder exactly.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mean_ap = pytest.importorskip("torchmetrics.detection.mean_ap")
helpers = pytest.importorskip("torchmetrics.detection.helpers")

from segcore.instseg import train_rfdetr as tr  # noqa: E402

BACKENDS = []
for _name in ("faster_coco_eval", "pycocotools"):
    try:
        _b = helpers.CocoBackend(_name)
        _b.mask_utils  # noqa: B018
        BACKENDS.append(_name)
    except Exception:
        pass
if not BACKENDS:
    pytest.skip("no COCO backend installed", allow_module_level=True)


def _reference(masks, mask_utils):
    out = []
    for m in masks.cpu().numpy():
        rle = mask_utils.encode(np.asfortranarray(m))
        out.append((tuple(rle["size"]), rle["counts"]))
    return out


def _stacks():
    gen = torch.Generator().manual_seed(1)
    h, w = 9, 5
    edge = torch.zeros(5, h, w, dtype=torch.bool)
    edge[1] = True
    edge[2, 0, 0] = True
    edge[3, h - 1, w - 1] = True
    edge[4, h - 2:, 0] = True
    edge[4, :3, 1] = True
    yield "edges", edge
    yield "edges uint8", edge.to(torch.uint8)
    yield "empty stack", torch.zeros(0, 30, 20, dtype=torch.bool)
    yield "noise", torch.rand(7, 61, 37, generator=gen) > 0.6
    blobs = torch.zeros(3, 96, 128, dtype=torch.bool)
    blobs[0, 10:80, 20:100] = True
    blobs[1, 0:96, 0:5] = True
    blobs[2, 50:51, 127:128] = True
    yield "blobs", blobs


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_encoding_is_the_coco_encoders_byte_for_byte(backend):
    mask_utils = helpers.CocoBackend(backend).mask_utils
    for name, masks in _stacks():
        assert tr.mask_rles(masks, mask_utils) == _reference(masks, mask_utils), name


def _install(monkeypatch):
    # monkeypatch restores the original after the test
    monkeypatch.setattr(mean_ap, "_get_safe_item_values", mean_ap._get_safe_item_values)
    assert tr._encode_masks_on_device(lambda _m: None)
    return mean_ap._get_safe_item_values


def test_installing_swaps_once(monkeypatch):
    original = mean_ap._get_safe_item_values
    patched = _install(monkeypatch)
    assert patched is not original and getattr(patched, "_rle_on_device", False)
    assert tr._encode_masks_on_device(lambda _m: None)
    assert mean_ap._get_safe_item_values is patched


def test_a_self_check_that_fails_leaves_the_original(monkeypatch):
    monkeypatch.setattr(mean_ap, "_get_safe_item_values", mean_ap._get_safe_item_values)
    original = mean_ap._get_safe_item_values
    monkeypatch.setattr(tr, "mask_rles", lambda masks, mask_utils: [((1, 1), b"x")] * int(masks.shape[0]))
    notes = []
    assert tr._encode_masks_on_device(notes.append) is False
    assert mean_ap._get_safe_item_values is original
    assert notes and "stays on the CPU path" in notes[0]


def _random_detections(seed):
    gen = torch.Generator().manual_seed(seed)
    preds, target = [], []
    for _ in range(4):
        h, w = 48, 64
        n_gt, n_pred = 3, 6
        gt = torch.zeros(n_gt, h, w, dtype=torch.bool)
        boxes_gt = []
        for k in range(n_gt):
            y, x = 4 + 12 * k, 6 + 15 * k
            gt[k, y:y + 10, x:x + 14] = True
            boxes_gt.append([x, y, x + 14, y + 10])
        pr = torch.zeros(n_pred, h, w, dtype=torch.bool)
        boxes_pr = []
        for k in range(n_pred):
            y = int(torch.randint(0, h - 12, (1,), generator=gen))
            x = int(torch.randint(0, w - 16, (1,), generator=gen))
            pr[k, y:y + 11, x:x + 15] = True
            boxes_pr.append([x, y, x + 15, y + 11])
        target.append({"masks": gt, "boxes": torch.tensor(boxes_gt, dtype=torch.float),
                       "labels": torch.tensor([1, 2, 1])})
        preds.append({"masks": pr, "boxes": torch.tensor(boxes_pr, dtype=torch.float),
                      "scores": torch.rand(n_pred, generator=gen),
                      "labels": torch.randint(1, 3, (n_pred,), generator=gen)})
    return preds, target


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_map_is_unchanged(monkeypatch, backend):
    from torchmetrics.detection import MeanAveragePrecision

    def run():
        m = MeanAveragePrecision(iou_type=["bbox", "segm"], class_metrics=True, backend=backend)
        for seed in range(3):
            m.update(*_random_detections(seed))
        return m.compute()

    before = run()
    _install(monkeypatch)
    after = run()
    assert before.keys() == after.keys()
    for key in before:
        assert torch.equal(before[key], after[key]), key
