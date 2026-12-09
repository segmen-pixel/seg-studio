# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""GET .../predict/operating-points counts the images the run did not train on.

A model scored on its own training images looks better than it is, and on a
run trained on most of a project the presets were chosen almost entirely on
those. The sweep leaves the run's training split out, and says whether it
could.
"""
from __future__ import annotations

import json

from app.core.detection_verdict import CONF_BINS, summary_path
from app.core.paths import predictions_dir, run_dir


def _hist(area: int) -> list[int]:
    h = [0] * CONF_BINS
    h[200] = area
    return h


def _write_summary(pred_dir, item_id: str, *, found: bool) -> None:
    """One annotated image holding one 100 px defect, found or missed."""
    summary = {
        "conf_bins": CONF_BINS,
        "gt": [{"class_id": 1, "area": 100, "hit_hist": _hist(100 if found else 0)}],
        "pred": [{"class_id": 1, "hist": _hist(100), "on_gt_hist": _hist(100)}] if found else [],
    }
    summary_path(pred_dir, item_id).write_text(json.dumps(summary), encoding="utf-8")


def _make_run(project_id: str, run_id: str, splits: dict[str, str] | None) -> None:
    rdir = run_dir(project_id, run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "model.pt").write_bytes(b"")  # resolve_run_path looks for it
    if splits is not None:
        (rdir / "per_image_metrics.json").write_text(
            json.dumps({k: {"f1": 0.5, "split": v} for k, v in splits.items()}),
            encoding="utf-8",
        )
    pred_dir = predictions_dir(rdir, backend="onnx")
    pred_dir.mkdir(parents=True, exist_ok=True)
    # The model has learned its training images: every defect there is found.
    for item in ("tr1", "tr2", "tr3"):
        _write_summary(pred_dir, item, found=True)
    # On the images it did not train on it finds one of three.
    _write_summary(pred_dir, "va1", found=True)
    _write_summary(pred_dir, "te1", found=False)
    # Labelled after the run trained: in no split, and not trained on.
    _write_summary(pred_dir, "new1", found=False)


def _sweep(client, project_id: str, run_id: str) -> dict:
    resp = client.get(
        f"/api/v1/projects/{project_id}/train/runs/{run_id}/predict/operating-points"
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_the_training_images_are_left_out(client, project_id):
    _make_run(project_id, "run-held", {
        "tr1": "train", "tr2": "train", "tr3": "train", "va1": "val", "te1": "test",
    })
    res = _sweep(client, project_id, "run-held")
    assert res["held_out"] is True
    assert res["annotated_images"] == 3, "val, test and the image labelled since"
    point = res["points"]["recall_first"]
    assert point["detected"] + point["missed"] == 3
    assert point["detected"] == 1, "with the training images it would read 4 of 6"


def test_a_run_with_no_split_record_is_swept_whole_and_says_so(client, project_id):
    _make_run(project_id, "run-old", None)
    res = _sweep(client, project_id, "run-old")
    assert res["held_out"] is False
    assert res["annotated_images"] == 6
    assert res["points"]["recall_first"]["detected"] == 4
