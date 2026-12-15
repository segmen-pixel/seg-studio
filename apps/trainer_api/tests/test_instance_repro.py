# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The reproducibility evaluation of a counting run (core/instance_repro).

Nothing here trains: the training, the counting child and the reading of the
labelled photos are replaced, so what is tested is the dealing of the photos,
the comparison, the job's life (start, stop, resume, a server gone under it)
and where its files go.
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from app.core import instance_repro as ir
from app.core.paths import run_dir, runs_root

# -- dealing and comparing ----------------------------------------------------


def test_every_photo_is_dealt_to_exactly_one_group():
    ids = [f"p{n:02d}" for n in range(23)]
    folds = ir.deal_folds(ids, 5, seed=7)
    assert len(folds) == 5
    dealt = [i for f in folds for i in f]
    assert sorted(dealt) == sorted(ids)
    assert len(dealt) == len(set(dealt))
    assert max(map(len, folds)) - min(map(len, folds)) <= 1


def test_the_deal_does_not_depend_on_the_order_the_photos_come_in():
    ids = [f"p{n:02d}" for n in range(12)]
    assert ir.deal_folds(ids, 5, seed=7) == ir.deal_folds(list(reversed(ids)), 5, seed=7)
    assert ir.deal_folds(ids, 5, seed=7) != ir.deal_folds(ids, 5, seed=8)


def test_a_row_says_which_labelled_objects_were_found():
    row = ir.count_row("a", [1, 1, 2], [1, 2, 2], missed=[1], unmatched=1)
    assert row["labelled_counts"] == {"1": 2, "2": 1}
    assert row["counts"] == {"1": 1, "2": 2}
    assert row["exact"] is False
    assert row["found"] == [True, False, True]
    # Three counted and three labelled: equal totals are not an exact count
    # when the classes differ.
    assert row["counted"] == row["labelled"] == 3


def _row(item, counts, found, exact=True):
    return {"item": item, "counts": counts, "found": found, "exact": exact}


def test_the_summary_compares_the_repeats_photo_by_photo_and_object_by_object():
    folds = [["a", "b"], ["c"]]
    results = {
        (0, 0): {"threshold": 0.3, "rows": [_row("a", {"1": 2}, [True, True]),
                                             _row("b", {"1": 1}, [True, False], exact=False)]},
        (0, 1): {"threshold": 0.35, "rows": [_row("a", {"1": 2}, [True, True]),
                                              _row("b", {"1": 2}, [True, True])]},
        (1, 0): {"threshold": 0.3, "rows": [_row("c", {"1": 1}, [False], exact=False)]},
        (1, 1): {"threshold": 0.3, "rows": [_row("c", {"1": 0}, [False], exact=False)]},
    }
    s = ir.summarize(folds, results)
    assert (s["photos"], s["same_count"]) == (3, 1)
    assert (s["objects"], s["found_both"], s["found_one"], s["found_neither"]) == (5, 3, 1, 1)
    assert s["repeats"] == [{"exact": 1, "found": 3}, {"exact": 2, "found": 4}]
    assert s["groups"][0]["thresholds"] == [0.3, 0.35]
    assert (s["groups_done"], s["groups_total"]) == (2, 2)


def test_a_group_is_compared_only_once_every_repeat_has_counted_it():
    folds = [["a"], ["b"]]
    results = {
        (0, 0): {"rows": [_row("a", {"1": 1}, [True])]},
        (0, 1): {"rows": [_row("a", {"1": 1}, [True])]},
        (1, 0): {"rows": [_row("b", {"1": 1}, [True])]},
    }
    s = ir.summarize(folds, results)
    assert (s["photos"], s["groups_done"], s["groups_total"]) == (1, 1, 2)


# -- training without the held-out photos --------------------------------------


def test_held_out_photos_never_reach_the_composition(monkeypatch, tmp_path):
    import numpy as np

    from app.core import instance_training as it

    img = np.zeros((8, 8, 3), np.uint8)
    lab = np.zeros((8, 8), np.uint8)
    sources = [(f"p{n}", img, lab) for n in range(8)]
    monkeypatch.setattr(it, "_load_sources", lambda *a, **k: list(sources))
    monkeypatch.setattr(it, "resolve_class_ids", lambda *a, **k: [1])
    monkeypatch.setattr(it, "class_name_map", lambda *a, **k: {1: "a"})
    seen = {}

    class _Composed(Exception):
        pass

    def compose(srcs, *_a, **_k):
        seen["ids"] = [s[0] for s in srcs]
        raise _Composed

    monkeypatch.setattr("segcore.instseg.compose.compose_dataset_split", compose)
    lines = []
    with pytest.raises(_Composed):
        it.run_instance_phases("p", "r", tmp_path, tmp_path / "log", {
            "instance_held_out_ids": ["p1", "p5"]}, threading.Event(), lines.append)
    assert seen["ids"] == ["p0", "p2", "p3", "p4", "p6", "p7"]
    assert any("held out for evaluation: 2 photos" in line for line in lines)


# -- the job, with the training and the counting replaced ---------------------


def _counting_run(project_id: str, run_id: str = "cnt-run", patch_size=None) -> str:
    path = run_dir(project_id, run_id)
    path.mkdir(parents=True, exist_ok=True)
    (path / "instance_inference.json").write_text(
        json.dumps({"threshold": 0.3, "patch_size": patch_size}), encoding="utf-8")
    (path / "train_config.json").write_text(json.dumps({
        "training_mode": "instance", "torch_device": "cpu",
        "instance_patch_size": "auto"}), encoding="utf-8")
    (path / "classes.json").write_text(json.dumps([{"id": 1, "name": "a"}]), encoding="utf-8")
    return run_id


PHOTOS = [f"photo{n:02d}" for n in range(12)]


@pytest.fixture
def fake_job(monkeypatch):
    """The plan, the training and the counting, replaced by stand-ins."""
    calls = {"trained": [], "counted": [], "block": None}

    def plan(project_id, job_dir, job, stop):
        p = {"folds": ir.deal_folds(PHOTOS, ir.FOLDS, 7), "seed": 7,
             "labelled": len(PHOTOS) + 1, "left_out": ["blurred"]}
        ir._write_json(job_dir / "plan.json", p)
        (job_dir / "truth").mkdir(exist_ok=True)     # the labels the counting reads
        return p

    def train(project_id, run_id, run_path, logs, config, stop_event, log_fn):
        calls["trained"].append((run_path.name, sorted(config["instance_held_out_ids"])))
        (run_path / "rfdetr").mkdir()
        (run_path / "rfdetr" / "checkpoint_best_total.pth").write_bytes(b"weights")
        log_fn("[instance] Epoch 3/80: segm mAP50-95=0.5\n")
        block = calls["block"]
        if block is not None and len(calls["trained"]) == block:
            stop_event.wait(10)

    def count(project_id, unit_dir, items, truth_dir, result_path, device, stop, **_kw):
        calls["counted"].append(unit_dir.name)
        repeat = int(unit_dir.name[-1])
        rows = [ir.count_row(i, [1, 1], [1, 1] if repeat == 0 or i != items[0] else [1],
                             missed=[] if repeat == 0 or i != items[0] else [1], unmatched=0)
                for i in items]
        ir._write_json(result_path, {"threshold": 0.3, "rows": rows})

    monkeypatch.setattr(ir, "_make_plan", plan)
    monkeypatch.setattr("app.core.instance_training.run_instance_phases", train)
    monkeypatch.setattr(ir, "_count_in_child", count)
    monkeypatch.setattr(ir, "labelled_photo_count", lambda _pid: len(PHOTOS))
    # Nothing here is on a card, and the release collects the whole heap twice
    # a training: late in a full test session that is most of a second each,
    # and a job of ten trainings ran past _wait_for on a slower machine.
    monkeypatch.setattr("app.core.training_launcher._release_gpu_caches", lambda: None)
    yield calls
    # No job outlives its test: with the stand-ins gone it would train for real.
    with ir._JOBS_LOCK:
        stops = [entry.stop for entry in ir._JOBS.values()]
    for stop in stops:
        stop.set()
    _join_jobs()


def _join_jobs():
    for thread in threading.enumerate():
        if thread.name.startswith("repro-"):
            thread.join(30)
            assert not thread.is_alive(), thread.name


def _wait_for(client, project_id, run_id, done, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").json()["job"]
        if job and done(job):
            return job
        time.sleep(0.05)
    raise AssertionError(f"timed out; last state {job}")


def test_a_run_that_does_not_count_is_not_evaluated(client, project_id):
    path = run_dir(project_id, "seg-run")
    path.mkdir(parents=True, exist_ok=True)
    assert client.get(f"/api/v1/projects/{project_id}/train/runs/seg-run/repro").status_code == 404
    assert client.post(f"/api/v1/projects/{project_id}/train/runs/seg-run/repro").status_code == 404


def test_too_few_labelled_photos_is_refused_before_anything_starts(client, project_id):
    run_id = _counting_run(project_id)
    state = client.get(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").json()
    assert state["job"] is None
    assert (state["trainings"], state["min_photos"], state["labelled_photos"]) == (10, 10, 0)
    resp = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro")
    assert resp.status_code == 400
    assert not ir.repro_root(project_id).exists()


def test_the_job_trains_every_group_twice_and_keeps_only_the_counts(client, project_id, fake_job):
    run_id = _counting_run(project_id)
    resp = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro")
    assert resp.status_code == 200
    job = _wait_for(client, project_id, run_id, lambda j: j["status"] not in ir._ACTIVE_STATES)
    assert job["status"] == "completed", job
    assert job["units_done"] == job["units_total"] == 10

    # Each group trained twice, without its own photos.
    folds = ir.deal_folds(PHOTOS, ir.FOLDS, 7)
    assert [name for name, _ in fake_job["trained"]] == [f"u{f}{r}" for f in range(5) for r in range(2)]
    for name, held in fake_job["trained"]:
        assert held == folds[int(name[1])]

    s = job["summary"]
    assert (s["photos"], s["objects"]) == (12, 24)
    # The second training finds one object fewer on the first photo of each group.
    assert (s["same_count"], s["found_both"], s["found_one"], s["found_neither"]) == (7, 19, 5, 0)
    assert s["left_out"] == 1

    # The models went, and the labels read for the counting; the counts and
    # the logs stayed; nothing became a run.
    job_dir = ir.repro_root(project_id) / job["id"]
    assert not list(job_dir.glob("u*"))
    assert not (job_dir / "truth").exists()
    assert len(list((job_dir / "results").glob("*.json"))) == 10
    assert len(list((job_dir / "logs").glob("*.log"))) == 10
    assert sorted(p.name for p in runs_root(project_id).iterdir()) == [run_id]
    runs = client.get(f"/api/v1/projects/{project_id}/train/runs").json()
    assert all(not str(r.get("run_id", "")).startswith("repro") for r in runs)
    from app.core.state import RUN_FLAGS
    assert not [k for k in RUN_FLAGS if k.startswith("repro-")]


def test_a_stopped_job_resumes_from_the_trainings_it_has_not_finished(client, project_id, fake_job):
    run_id = _counting_run(project_id)
    fake_job["block"] = 3
    job = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").json()
    _wait_for(client, project_id, run_id, lambda j: j["units_done"] == 2 and j["status"] == "training")
    from app.core.state import RUN_FLAGS
    assert f"repro-{job['id']}" in RUN_FLAGS

    # Another evaluation cannot start meanwhile.
    assert client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").status_code == 409
    assert client.post(f"/api/v1/projects/{project_id}/repro/{job['id']}/stop").status_code == 200
    stopped = _wait_for(client, project_id, run_id, lambda j: j["status"] == "stopped")
    assert stopped["units_done"] == 2
    assert not list((ir.repro_root(project_id) / job["id"]).glob("u*"))

    fake_job["block"] = None
    resp = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro",
                       params={"resume": job["id"]})
    assert resp.status_code == 200
    done = _wait_for(client, project_id, run_id, lambda j: j["status"] == "completed")
    assert done["id"] == job["id"]
    names = [name for name, _ in fake_job["trained"]]
    # u10 was cut short and trained again; u00 and u01 were not.
    assert names.count("u00") == names.count("u01") == 1
    assert names.count("u10") == 2
    assert len(fake_job["counted"]) == 10


def test_a_job_whose_thread_is_gone_reads_as_interrupted(client, project_id):
    run_id = _counting_run(project_id)
    job_dir = ir.repro_root(project_id) / "0123456789ab"
    (job_dir / "u31").mkdir(parents=True)
    ir._write_json(job_dir / "job.json", {
        "id": "0123456789ab", "source_run": run_id, "created_at": "2026-12-14T00:00:00+00:00",
        "status": "training", "units_total": 10, "units_done": 7,
        "current": {"unit": "31", "fold": 3, "repeat": 1}})
    job = client.get(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").json()["job"]
    assert job["status"] == "interrupted"
    assert job["current"] is None
    assert not (job_dir / "u31").exists()


def test_a_job_id_that_is_not_one_is_not_looked_up(client, project_id):
    for job_id in ("not-a-job", "0123456789AB", "0123456789abc"):
        resp = client.post(f"/api/v1/projects/{project_id}/repro/{job_id}/stop")
        assert resp.status_code == 404, job_id


# -- stopping, deleting, starting again ----------------------------------------


def _start_and_hold(client, project_id, run_id, fake_job):
    """Start a job that stays in its first training until it is stopped."""
    fake_job["block"] = 1
    job = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").json()
    _wait_for(client, project_id, run_id, lambda j: j["status"] == "training")
    return job["id"]


def test_a_stop_sent_under_another_project_stops_nothing(client, project_id, fake_job):
    run_id = _counting_run(project_id)
    job_id = _start_and_hold(client, project_id, run_id, fake_job)
    other = client.post("/api/v1/projects", json={"name": "pytest-other"}).json()["id"]
    try:
        assert client.post(f"/api/v1/projects/{other}/repro/{job_id}/stop").status_code == 404
        assert not ir._JOBS[job_id].stop.is_set()
    finally:
        client.delete(f"/api/v1/projects/{other}")
    assert client.post(f"/api/v1/projects/{project_id}/repro/{job_id}/stop").status_code == 200
    assert _wait_for(client, project_id, run_id, lambda j: j["status"] == "stopped")


def test_deleting_the_run_stops_its_evaluation_and_removes_its_evaluations(
        client, project_id, fake_job):
    run_id = _counting_run(project_id)
    other_run = _counting_run(project_id, "cnt-other")
    root = ir.repro_root(project_id)
    for name, source in (("aaaaaaaaaaaa", run_id), ("bbbbbbbbbbbb", other_run)):
        (root / name).mkdir(parents=True)
        ir._write_json(root / name / "job.json", {"id": name, "source_run": source,
                                                  "status": "stopped"})
    job_id = _start_and_hold(client, project_id, run_id, fake_job)
    assert not (root / "aaaaaaaaaaaa").exists()  # starting removed the run's earlier one

    assert client.delete(f"/api/v1/projects/{project_id}/train/runs/{run_id}").status_code == 200
    _join_jobs()
    assert job_id not in ir._JOBS
    assert not (root / job_id).exists()
    # Another run's evaluation is left as it was.
    assert (root / "bbbbbbbbbbbb" / "job.json").exists()
    from app.core.state import RUN_FLAGS
    assert f"repro-{job_id}" not in RUN_FLAGS
    # Nothing holds the job slot: the other run can be evaluated.
    state = client.get(f"/api/v1/projects/{project_id}/train/runs/{other_run}/repro").json()
    assert state["another_running"] is False


def test_deleting_the_project_stops_its_evaluation(client, fake_job):
    pid = client.post("/api/v1/projects", json={"name": "pytest-repro-del"}).json()["id"]
    run_id = _counting_run(pid)
    job_id = _start_and_hold(client, pid, run_id, fake_job)
    assert client.delete(f"/api/v1/projects/{pid}").status_code == 200
    _join_jobs()
    assert job_id not in ir._JOBS


def test_a_project_that_cannot_be_counted_is_refused_with_its_numbers(
        client, project_id, fake_job, monkeypatch):
    run_id = _counting_run(project_id)

    def refuse(project_id, job_dir, job, stop):
        raise ir._Refused("too_few_countable", "3 of 12", countable=3, labelled=12, min=10)

    monkeypatch.setattr(ir, "_make_plan", refuse)
    client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro")
    job = _wait_for(client, project_id, run_id, lambda j: j["status"] == "failed")
    assert job["error_code"] == "too_few_countable"
    assert job["error_detail"] == {"countable": 3, "labelled": 12, "min": 10}
    assert fake_job["trained"] == []


def test_an_unreadable_record_is_not_written_back(tmp_path):
    with pytest.raises(OSError):
        ir._update(tmp_path, status="training")
    assert not (tmp_path / "job.json").exists()


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"\xff\xfe"])
def test_a_record_that_is_there_but_cannot_be_read_is_not_taken_for_none(tmp_path, content):
    path = tmp_path / "plan.json"
    path.write_bytes(content)
    assert ir._read_json(path) == {}
    with pytest.raises(OSError):
        ir._read_json(path, strict=True)
    assert ir._read_json(tmp_path / "missing.json", strict=True) == {}


def test_settings_that_cannot_be_read_start_nothing_and_keep_the_last_evaluation(client, project_id, fake_job):
    run_id = _counting_run(project_id)
    assert client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").status_code == 200
    first = _wait_for(client, project_id, run_id, lambda j: j["status"] not in ir._ACTIVE_STATES)
    (run_dir(project_id, run_id) / "train_config.json").write_text("{damaged", encoding="utf-8")
    resp = client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro")
    assert resp.status_code == 409
    assert "settings could not be read" in resp.json()["detail"]
    assert [p.name for p in ir.repro_root(project_id).iterdir()] == [first["id"]]


# -- the plan and the counting, with real photos' worth of arrays ---------------


def _squares(n_photos=12, size=160):
    """Photos with three separate squares of class 1 each: every one countable.

    24 px a side: the band is read from regions of 300 px and more.
    """
    import numpy as np

    sources = []
    for k in range(n_photos):
        img = np.full((size, size, 3), 40, np.uint8)
        lab = np.zeros((size, size), np.uint8)
        for x in (20, 68, 116):
            lab[40 + k % 3:64 + k % 3, x:x + 24] = 1
            img[40 + k % 3:64 + k % 3, x:x + 24] = 200
        sources.append((f"p{k:02d}", img, lab))
    return sources


def test_the_plan_writes_each_countable_photo_s_labels_and_deals_them(monkeypatch, tmp_path):
    import numpy as np

    monkeypatch.setattr("app.core.instance_training._load_sources",
                        lambda *a, **k: _squares())
    monkeypatch.setattr("app.core.instance_training.resolve_class_ids", lambda *a, **k: [1])
    plan = ir._make_plan("p", tmp_path, {"config": {}}, threading.Event())
    dealt = sorted(i for fold in plan["folds"] for i in fold)
    assert dealt == [f"p{k:02d}" for k in range(12)]
    assert plan["left_out"] == []
    assert ir._read_json(tmp_path / "plan.json") == plan
    truth = np.load(tmp_path / "truth" / ir._truth_name("p00"))
    assert sorted(set(np.unique(truth["lab"]).tolist())) == [0, 1, 2, 3]
    assert truth["classes"].tolist() == [1, 1, 1]


def test_the_plan_stops_when_asked(monkeypatch, tmp_path):
    monkeypatch.setattr("app.core.instance_training._load_sources",
                        lambda *a, **k: _squares())
    monkeypatch.setattr("app.core.instance_training.resolve_class_ids", lambda *a, **k: [1])
    stop = threading.Event()
    stop.set()
    with pytest.raises(ir._Stopped):
        ir._make_plan("p", tmp_path, {"config": {}}, stop)
    assert not (tmp_path / "plan.json").exists()


def test_truth_views_are_the_whole_frame_views(tmp_path):
    import numpy as np

    from segcore.instseg.mask_view import mask_view

    lab = np.zeros((40, 50), np.int16)
    lab[3:9, 4:20] = 1
    lab[20:35, 30:33] = 2
    lab[5:7, 40:45] = 4  # 3 is absent: overwritten when the plan drew the labels
    got = ir._truth_views(lab, 4)
    want = [mask_view(lab == n) for n in range(1, 5)]
    for a, b in zip(got, want):
        assert (a.x0, a.y0, a.x1, a.y1, a.area) == (b.x0, b.y0, b.x1, b.y1, b.area)
        assert np.array_equal(a.bits, b.bits)


def test_counting_compares_each_photo_with_its_labels_and_reports_the_rest(
        monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image

    from segcore.instseg.mask_view import mask_view

    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    lab = np.zeros((32, 32), np.int16)
    lab[2:10, 2:10] = 1
    lab[20:30, 20:30] = 2
    for item in ("a", "b", "c"):
        np.savez_compressed(truth_dir / ir._truth_name(item), lab=lab,
                            classes=np.asarray([1, 1], np.int16))
    good = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(good)
    broken = tmp_path / "c.png"
    broken.write_bytes(b"not a picture")

    import app.core.instance_predict as ip

    monkeypatch.setattr("segcore.instseg.train_rfdetr.build_model", lambda *a, **k: object())
    monkeypatch.setattr(ip, "instance_contract", lambda _d: {"threshold": 0.4, "patch_size": 0})
    monkeypatch.setattr(ip, "_resolve_checkpoint", lambda *_a: tmp_path / "w.pth")
    monkeypatch.setattr(ip, "detect_instances", lambda *a, **k: "det")
    # One detection, on the first labelled object only.
    monkeypatch.setattr(ip, "kept_instances",
                        lambda *a, **k: ([mask_view(lab == 1)], [0.9], [1]))
    result = tmp_path / "results" / "00.json"
    result.parent.mkdir()
    ir._count_photos(tmp_path, ["a", "b", "c"], {"a": str(good), "b": None, "c": str(broken)},
                     truth_dir, result)
    out = ir._read_json(result)
    assert out["threshold"] == 0.4
    assert [row["item"] for row in out["rows"]] == ["a"]
    assert out["rows"][0]["found"] == [True, False]
    assert out["rows"][0]["counts"] == {"1": 1}
    assert out["not_counted"] == ["b", "c"]


def test_a_counting_child_that_fails_says_why(tmp_path):
    result = tmp_path / "00.json"
    with pytest.raises(SystemExit):
        # No contract in the unit folder.
        ir._count_worker(str(tmp_path), [], {}, str(tmp_path), str(result), "")
    assert "no contract" in result.with_suffix(".err").read_text(encoding="utf-8")


@pytest.mark.parametrize("settled, expected", [(768, 768), (None, 0)])
def test_every_group_trains_at_the_patch_the_run_settled_on(
        client, project_id, fake_job, settled, expected):
    """Planned again from four fifths of the photos, a group could tile at
    another patch, or count whole, and measure a pipeline the run never uses."""
    run_id = _counting_run(project_id, patch_size=settled)
    job_id = _start_and_hold(client, project_id, run_id, fake_job)
    job = ir._read_json(ir.repro_root(project_id) / job_id / "job.json")
    assert job["config"]["instance_patch_size"] == expected
    client.post(f"/api/v1/projects/{project_id}/repro/{job_id}/stop")
    _wait_for(client, project_id, run_id, lambda j: j["status"] == "stopped")


def test_the_gpu_widget_names_the_project_an_evaluation_trains_for(client, project_id, monkeypatch):
    from app.core import torch_device as td

    monkeypatch.setattr(td, "list_torch_devices", lambda: [
        {"id": "cuda:0", "label": "GPU0", "kind": "cuda", "memory_mb": 8000, "available": True}])
    monkeypatch.setattr(td, "_query_nvidia_smi", lambda: {})
    job_id = "0123456789ab"
    job_dir = ir.repro_root(project_id) / job_id
    (job_dir / "u20").mkdir(parents=True)
    ir._write_json(job_dir / "job.json", {"id": job_id, "status": "training",
                                          "current": {"unit": "20", "fold": 2, "repeat": 0}})
    (job_dir / "u20" / "train.log").write_text("Epoch 3/12 ...\n", encoding="utf-8")
    owner_id = f"repro-{job_id}-20-a1b2c3"
    assert td.claim_torch_device("cuda:0", owner_kind="repro", owner_id=owner_id,
                                 project_id=project_id, wait=False) == "cuda:0"
    try:
        lane = client.get("/api/v1/train/fleet-status").json()["items"][0]
    finally:
        td.release_torch_device("cuda:0", owner_id=owner_id)
    assert (lane["busy"], lane["owner_kind"], lane["project_id"], lane["run_id"]) == (True, "repro", project_id, None)
    assert lane["project_name"]
    assert (lane["epoch"], lane["total_epochs"], lane["progress_pct"]) == (3, 12, 25)


def test_what_an_interrupted_evaluation_left_goes_at_start_up(project_id):
    job_id = "abcdef012345"
    job_dir = ir.repro_root(project_id) / job_id
    unit = job_dir / "u31"
    (unit / "rfdetr").mkdir(parents=True)
    (unit / "rfdetr" / "checkpoint.pth").write_bytes(b"weights")
    (unit / "train.log").write_text("Epoch 4/80\n", encoding="utf-8")
    ir._write_json(job_dir / "job.json", {"id": job_id, "status": "training",
                                          "current": {"unit": "31", "fold": 3, "repeat": 1}})
    done = ir.repro_root(project_id) / "fedcba543210"
    done.mkdir()
    ir._write_json(done / "job.json", {"id": "fedcba543210", "status": "completed"})

    ir.tidy_project_on_startup(project_id)

    assert not unit.exists()
    assert (job_dir / "logs" / "31.log").read_text(encoding="utf-8") == "Epoch 4/80\n"
    job = ir._read_json(job_dir / "job.json")
    assert (job["status"], job["current"]) == ("interrupted", None)
    assert ir._read_json(done / "job.json")["status"] == "completed"


@pytest.mark.parametrize("ours, theirs, same", [
    ("cuda:0", "cuda:1", False), ("cuda:0", "cuda:0", True), ("cuda", "cuda:0", True),
    ("cuda:1", "auto", True), ("auto", "cuda:1", True), ("cuda:0", "cpu", False),
    ("cpu", "cpu", True), ("", "cuda:1", True),
])
def test_an_evaluation_waits_only_for_trainings_that_could_take_its_card(ours, theirs, same):
    assert ir._wants_the_same_card(ours, theirs) is same


def test_a_training_reserved_for_another_card_does_not_hold_the_evaluation_back(monkeypatch):
    from app.core import torch_device as td
    from app.core import training_launcher as tl

    monkeypatch.setattr(tl, "reserved_run_devices", lambda: ["cuda:1"])
    taken = []
    monkeypatch.setattr(td, "claim_torch_device", lambda dev, **kw: taken.append(dev) or "cuda:0")
    waited = []
    device = ir._claim_device({"torch_device": "cuda:0"}, "repro-x-00", "p", threading.Event(),
                              lambda: waited.append(1))
    assert (device, taken, waited) == ("cuda:0", ["cuda:0"], [])



def test_each_attempt_at_a_group_claims_the_card_under_its_own_name(client, project_id, fake_job,
                                                                     monkeypatch):
    """A resume must not be handed a card a child of the last attempt still holds."""
    owners = []
    real = ir._claim_device

    def claim(config, owner_id, *a, **kw):
        owners.append(owner_id)
        return real(config, owner_id, *a, **kw)

    monkeypatch.setattr(ir, "_claim_device", claim)
    run_id = _counting_run(project_id)
    assert client.post(f"/api/v1/projects/{project_id}/train/runs/{run_id}/repro").status_code == 200
    job = _wait_for(client, project_id, run_id, lambda j: j["status"] not in ir._ACTIVE_STATES)
    assert job["status"] == "completed", job
    # repro-<job>-<group>-<attempt>: a resume of a group claims under a new attempt.
    assert [o.split("-")[:3] for o in owners] == [
        ["repro", job["id"], f"{f}{r}"] for f in range(5) for r in range(2)]
    assert all(len(o.split("-")) == 4 and o.split("-")[3] for o in owners)
    assert len(set(owners)) == len(owners)
