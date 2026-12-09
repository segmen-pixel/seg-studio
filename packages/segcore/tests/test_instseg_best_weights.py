# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The best epoch is reported the way rfdetr picks the checkpoint it ships.

rfdetr ranks a segmentation run by the trained and the EMA weights' segm mAP
and ships the EMA checkpoint only when it is strictly higher. seg-studio read
the trained weights' column alone, so a run that kept the EMA weights' 0.881
from epoch 15 reported 0.877 at epoch 25, and early stopping five epochs
after that looked premature.
"""
from __future__ import annotations

from segcore.instseg.train_rfdetr import _parse_metrics_csv, read_epoch_val_metrics

_HEADER = ("epoch,step,train/loss,val/segm_mAP_50_95,val/segm_mAP_50,val/mAP_50_95,val/mAR,val/F1,"
           "val/ema_segm_mAP_50_95,val/ema_segm_mAP_50,val/ema_mAP_50_95,val/ema_mAR\n")


def _csv(tmp_path, rows):
    p = tmp_path / "metrics.csv"
    body = "".join(",".join("" if v is None else str(v) for v in r) + "\n" for r in rows)
    p.write_text(_HEADER + body, encoding="utf-8")
    return p


# epoch, step, loss, segm, segm50, bbox, AR, F1, ema segm, ema segm50, ema bbox, ema AR
_RUN = [
    (14, 100, None, 0.827, 0.85, 0.818, 0.90, 0.77, 0.881, 0.90, 0.878, 0.93),
    (19, 200, None, 0.830, 0.85, 0.831, 0.90, 0.81, 0.850, 0.88, 0.849, 0.92),
    (24, 300, None, 0.877, 0.90, 0.871, 0.92, 0.84, 0.826, 0.85, 0.827, 0.91),
    (29, 400, None, 0.662, 0.69, 0.668, 0.80, 0.64, 0.850, 0.87, 0.846, 0.92),
]


def test_the_shipped_ema_epoch_is_reported_with_its_own_numbers(tmp_path):
    m = _parse_metrics_csv(_csv(tmp_path, _RUN))
    assert m["best_weights"] == "ema"
    assert m["segm_mAP_50_95_val"] == 0.881
    assert m["best_epoch"] == 14
    assert m["segm_mAP_50_val"] == 0.90 and m["mAP_50_95_val"] == 0.878 and m["AR_val"] == 0.93
    assert m["F1_val"] is None  # rfdetr logs no EMA F1; not the trained weights' instead
    assert m["segm_mAP_50_95_val_trained"] == 0.877
    assert m["segm_mAP_50_95_val_ema"] == 0.881
    assert m["epochs_effective"] == 30


def test_trained_weights_win_a_tie_as_rfdetr_rules(tmp_path):
    rows = [(4, 10, None, 0.80, 0.82, 0.79, 0.9, 0.7, 0.80, 0.83, 0.78, 0.9)]
    m = _parse_metrics_csv(_csv(tmp_path, rows))
    assert m["best_weights"] == "trained"
    assert m["F1_val"] == 0.7 and m["segm_mAP_50_val"] == 0.82


def test_a_run_without_ema_columns_reads_as_before(tmp_path):
    p = tmp_path / "metrics.csv"
    p.write_text("epoch,step,val/segm_mAP_50_95,val/segm_mAP_50,val/F1\n"
                 "4,10,0.5,0.6,0.4\n9,20,0.7,0.8,0.6\n", encoding="utf-8")
    m = _parse_metrics_csv(p)
    assert (m["best_weights"], m["segm_mAP_50_95_val"], m["best_epoch"], m["F1_val"]) == ("trained", 0.7, 9, 0.6)


def test_no_validation_yet(tmp_path):
    p = tmp_path / "metrics.csv"
    p.write_text("epoch,step,train/loss\n0,5,3.0\n2,15,2.0\n", encoding="utf-8")
    assert _parse_metrics_csv(p) == {"epochs_effective": 3}


def test_the_tail_ranks_each_epoch_by_the_higher_weights(tmp_path):
    rows = read_epoch_val_metrics(_csv(tmp_path, _RUN))
    assert [(r["epoch"], r["best_weights"], r["best_of"]) for r in rows] == [
        (14, "ema", 0.881), (19, "ema", 0.850), (24, "trained", 0.877), (29, "ema", 0.850)]
    assert rows[0]["ema_segm_map"] == 0.881 and rows[0]["segm_map"] == 0.827
