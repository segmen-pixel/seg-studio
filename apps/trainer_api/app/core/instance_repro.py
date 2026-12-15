# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""Retrain a counting run's settings and see whether its judgments repeat.

A counting model's weights are not reproducible. Trained twice from the same
labelled photos with the same settings, hardly a weight comes out bit for bit
the same: the training starts from a random draw and a GPU adds up in no fixed
order. What can be asked instead is whether the JUDGMENTS repeat, and this job
answers that on the project's own photos:

- the labelled photos are dealt into FOLDS groups;
- for each group, a model is trained REPEATS times on the other groups, with
  the settings of the run the evaluation was started from, and each model
  counts the group's photos the way the results tab does: the same tiling, at
  its own calibrated threshold;
- each photo is then compared across the repeats -- are the counts the same --
  and so is each labelled object: did every model find it, some, or none.

So every labelled photo is counted once per repeat, each time by a model that
never saw it. The models are by-products of the measurement. They are trained
outside the runs directory, so nothing lists them or offers them for export,
and each is deleted once it has counted its photos. What stays is the counts.

A photo is counted only when the app can say how many objects it holds: every
labelled region of it reads as one object, or splits into single objects
(collect_material's real_full, which threshold calibration also uses). The
others are reported as left out, never guessed at.
"""
from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import random
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import state as _state
from .paths import new_id, project_dir

logger = logging.getLogger(__name__)

#: Groups the labelled photos are dealt into. Each model trains on four fifths.
FOLDS = 5
#: Models trained per group. Two is what agreement can be read from.
REPEATS = 2
#: Countable photos needed: with fewer, a group's model would train on so few
#: photos that its counts would say more about the split than about the model.
MIN_PHOTOS = 10
#: Fixed, so a resumed job deals the photos the way it first did.
_DEAL_SEED = 7
_WAIT_SECONDS = 5.0
_ACTIVE_STATES = ("planning", "waiting", "training", "counting")


@dataclass
class _Running:
    project_id: str
    run_id: str
    stop: threading.Event
    #: Set when the run was deleted: the job removes its folder as it ends.
    discard: bool = False


#: Running jobs by job id. One at a time.
_JOBS: dict[str, _Running] = {}
_JOBS_LOCK = threading.Lock()
#: Every read and write of a job's files. On Windows a file cannot be replaced
#: while it is open, nor opened while it is being replaced: the results tab
#: polling job.json while the job rewrites it would otherwise see no job at
#: all, or make the job's write fail.
_IO_LOCK = threading.RLock()
_IO_TRIES = 5


class _Stopped(Exception):
    pass


def repro_root(project_id: str) -> Path:
    return project_dir(project_id) / "repro"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path, *, strict: bool = False) -> dict:
    """The JSON object at *path*; {} when there is none.

    *strict*: a file that is there but cannot be read -- held past the
    retries, damaged, not an object -- raises OSError instead of reading as
    {}, for a record whose absence would be mistaken for a fresh start.
    """
    for attempt in range(_IO_TRIES):
        try:
            with _IO_LOCK:
                data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
            if strict:
                raise OSError(f"{path.name} does not hold a JSON object")
            return {}
        except FileNotFoundError:
            return {}
        except PermissionError:
            # Held for a moment by something outside this server, such as a
            # virus scanner looking at the file just written.
            time.sleep(0.05 * (attempt + 1))
        except (OSError, ValueError) as err:  # ValueError: bad JSON or bytes that are not UTF-8
            if strict:
                raise OSError(f"cannot read {path.name}: {err}") from err
            return {}
    if strict:
        raise OSError(f"cannot read {path.name}: held by another program")
    return {}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(_IO_TRIES):
        try:
            with _IO_LOCK:
                tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _IO_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _truth_name(item_id: str) -> str:
    return hashlib.sha1(item_id.encode("utf-8")).hexdigest()[:16] + ".npz"


def _unit_name(fold: int, repeat: int) -> str:
    return f"{fold}{repeat}"


def deal_folds(item_ids: list[str], folds: int, seed: int) -> list[list[str]]:
    """Shuffle the photos once and deal them round the groups, like cards."""
    order = sorted(item_ids)
    random.Random(seed).shuffle(order)
    groups: list[list[str]] = [[] for _ in range(folds)]
    for n, item_id in enumerate(order):
        groups[n % folds].append(item_id)
    return [sorted(g) for g in groups]


def count_row(item_id: str, labelled_classes: list[int], counted_classes: list[int],
              missed: list[int], unmatched: int) -> dict[str, Any]:
    """One model's reading of one photo, as the summary compares it."""
    def by_class(classes: list[int]) -> dict[str, int]:
        out: dict[str, int] = {}
        for cid in classes:
            out[str(cid)] = out.get(str(cid), 0) + 1
        return dict(sorted(out.items()))

    labelled, counted = by_class(labelled_classes), by_class(counted_classes)
    gone = set(missed)
    return {
        "item": item_id,
        "labelled": len(labelled_classes),
        "counted": len(counted_classes),
        "labelled_counts": labelled,
        "counts": counted,
        "exact": labelled == counted,
        # Per labelled object, in the order of the photo's labels: did a
        # detection of its class lie on it (mask IoU 0.5, one to one).
        "found": [j not in gone for j in range(len(labelled_classes))],
        "unmatched": int(unmatched),
    }


def summarize(folds: list[list[str]], results: dict[tuple[int, int], dict]) -> dict[str, Any]:
    """Compare the repeats photo by photo and object by object.

    *results* holds each finished unit's result, keyed (fold, repeat). A group
    is compared only once all its repeats have counted it.
    """
    total = {"photos": 0, "same_count": 0, "objects": 0,
             "found_both": 0, "found_one": 0, "found_neither": 0}
    per_repeat = [{"exact": 0, "found": 0} for _ in range(REPEATS)]
    groups = []
    for fold, items in enumerate(folds):
        units = [results.get((fold, r)) for r in range(REPEATS)]
        if any(u is None for u in units):
            continue
        rows = [{row["item"]: row for row in u.get("rows", [])} for u in units]  # type: ignore[union-attr]
        group = {"fold": fold, "photos": 0, "same_count": 0, "objects": 0,
                 "found_both": 0, "found_one": 0, "found_neither": 0,
                 "thresholds": [u.get("threshold") for u in units]}  # type: ignore[union-attr]
        for item in items:
            readings = [r.get(item) for r in rows]
            if any(x is None for x in readings):
                continue
            group["photos"] += 1
            group["same_count"] += int(all(x["counts"] == readings[0]["counts"] for x in readings))
            for r, x in enumerate(readings):
                per_repeat[r]["exact"] += int(bool(x["exact"]))
                per_repeat[r]["found"] += sum(1 for f in x["found"] if f)
            for flags in zip(*(x["found"] for x in readings)):
                group["objects"] += 1
                if all(flags):
                    group["found_both"] += 1
                elif any(flags):
                    group["found_one"] += 1
                else:
                    group["found_neither"] += 1
        for key in total:
            total[key] += group[key]
        groups.append(group)
    return {**total, "repeats": per_repeat, "groups": groups,
            "groups_done": len(groups), "groups_total": len(folds)}


# -- job records --------------------------------------------------------------


def _job_dir(project_id: str, job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", job_id or ""):
        raise HTTPException(status_code=404, detail="evaluation not found")
    return repro_root(project_id) / job_id


def _update(job_dir: Path, **fields: Any) -> dict:
    with _IO_LOCK:
        job = _read_json(job_dir / "job.json")
        if not job:
            # Not read: held past the retries, or gone. The fields written on
            # their own would leave a record without its run and its settings.
            raise OSError(f"cannot read {job_dir / 'job.json'}")
        job.update(fields, updated_at=_now())
        _write_json(job_dir / "job.json", job)
    return job


def _unit_progress(job_dir: Path, job: dict) -> dict | None:
    current = job.get("current") or {}
    name = current.get("unit")
    if not name or job.get("status") != "training":
        return None
    log = job_dir / f"u{name}" / "train.log"
    try:
        with log.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 4096))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    found = re.findall(r"Epoch\s+(\d+)/(\d+)", tail)
    if not found:
        return None
    return {"epoch": int(found[-1][0]), "total_epochs": int(found[-1][1])}


def _drop_training_folders(job_dir: Path) -> None:
    """Remove a job's training folders (composed photos and a model), keeping each one's log.

    A training cut short leaves its folder behind: the server was stopped or
    restarted under it, or a file was still held when it ended. Nothing reads
    the model again -- a resumed job trains that group from the start -- and
    the log is what says how far it got.
    """
    for unit_dir in job_dir.glob("u[0-9][0-9]"):
        log = unit_dir / "train.log"
        kept = job_dir / "logs" / f"{unit_dir.name[1:]}.log"
        try:
            if log.exists() and not kept.exists():
                kept.parent.mkdir(exist_ok=True)
                shutil.copyfile(log, kept)
        except OSError:
            pass
        shutil.rmtree(unit_dir, ignore_errors=True)


def tidy_project_on_startup(project_id: str) -> None:
    """At start-up nothing evaluates: what interrupted evaluations left goes.

    Their training folders are removed (logs kept), and a job still marked
    active reads as interrupted. Done here, and not only when the results tab
    reads the job, so the folders of a run nobody opens again do not stay.
    """
    root = repro_root(project_id)
    if not root.is_dir():
        return
    for job_dir in root.iterdir():
        if not re.fullmatch(r"[0-9a-f]{12}", job_dir.name) or not job_dir.is_dir():
            continue
        _drop_training_folders(job_dir)
        job = _read_json(job_dir / "job.json")
        if job.get("status") in _ACTIVE_STATES:
            try:
                _update(job_dir, status="interrupted", current=None)
            except OSError:
                logger.warning("evaluation %s could not be marked interrupted", job_dir.name)


def evaluation_progress(project_id: str, owner_id: str) -> dict | None:
    """The epoch of the group an evaluation is training on the card it holds as
    *owner_id*, for the GPU widget; None while it counts or waits."""
    found = re.fullmatch(r"repro-([0-9a-f]{12})-\d\d(?:-[0-9a-f]+)?", owner_id or "")
    if not found:
        return None
    job_dir = repro_root(project_id) / found.group(1)
    job = _read_json(job_dir / "job.json")
    return _unit_progress(job_dir, job) if job else None


def read_job(project_id: str, job_id: str) -> dict:
    job_dir = _job_dir(project_id, job_id)
    # Read under the lock the job's thread writes its last status under, so
    # a job that has just finished is never read as one whose thread is gone.
    with _JOBS_LOCK:
        job = _read_json(job_dir / "job.json")
        if not job:
            raise HTTPException(status_code=404, detail="evaluation not found")
        if job.get("status") in _ACTIVE_STATES and job_id not in _JOBS:
            # Its thread is gone: the server was restarted, or stopped, under
            # it. A training it was in the middle of left its model and
            # composed photos behind, which nothing will read: a resumed job
            # trains that group again from the start.
            _drop_training_folders(job_dir)
            job = _update(job_dir, status="interrupted", current=None)
    summary = _read_json(job_dir / "summary.json")
    return {**job, "summary": summary or None, "progress": _unit_progress(job_dir, job)}


def latest_job_for_run(project_id: str, run_id: str) -> dict | None:
    root = repro_root(project_id)
    if not root.is_dir():
        return None
    newest: tuple[str, str] | None = None
    for entry in root.iterdir():
        job = _read_json(entry / "job.json")
        if job.get("source_run") != run_id:
            continue
        stamp = str(job.get("created_at") or "")
        if newest is None or stamp > newest[0]:
            newest = (stamp, entry.name)
    return read_job(project_id, newest[1]) if newest else None


def labelled_photo_count(project_id: str) -> int:
    """Photos with something labelled on them: what the job could start from.

    The real test -- which of them the app can count object by object --
    needs every mask read, and is made when the job plans.
    """
    from .annotate_index import load_annotate_index

    n = 0
    # The cached index: the results tab asks this every few seconds.
    for item in load_annotate_index(project_id, sync=False).get("items", []):
        if (item.get("annotation") or {}).get("hasForeground"):
            n += 1
    return n


def _source_seconds(project_id: str, run_id: str) -> float | None:
    """How long the run took to train: the estimate for each of the trainings."""
    try:
        from sqlmodel import Session, select

        from ..db import get_engine
        from ..models import TrainingRun

        with Session(get_engine()) as session:
            rec = session.exec(select(TrainingRun).where(
                TrainingRun.project_id == project_id, TrainingRun.run_id == run_id)).first()
            if rec is None or rec.started_at is None or rec.status != "completed":
                return None
            seconds = (rec.updated_at - rec.started_at).total_seconds()
            return seconds if seconds > 0 else None
    except Exception:
        return None


def _counting_run_path(project_id: str, run_id: str) -> Path:
    from .instance_predict import resolve_instance_context

    run_path, contract = resolve_instance_context(project_id, run_id)
    if contract is None:
        raise HTTPException(status_code=404, detail="not a counting run")
    return run_path


def evaluation_state(project_id: str, run_id: str) -> dict:
    """What the results tab shows for a counting run: its latest evaluation, or how to start one."""
    _counting_run_path(project_id, run_id)
    seconds = _source_seconds(project_id, run_id)
    with _JOBS_LOCK:
        busy = bool(_JOBS)
    return {
        "job": latest_job_for_run(project_id, run_id),
        "trainings": FOLDS * REPEATS,
        "folds": FOLDS,
        "repeats": REPEATS,
        "seconds_per_training": seconds,
        "labelled_photos": labelled_photo_count(project_id),
        "min_photos": MIN_PHOTOS,
        "another_running": busy,
    }


# -- starting, stopping -------------------------------------------------------


def _settled_patch(run_path: Path) -> int:
    """The patch the run trained and counts at, 0 for a run that counts photos whole.

    Every group trains at it. A group planned again from its four fifths of
    the photos could settle on another patch -- or on none, if the larger
    photos were all held out -- and then count the held-out ones in a way
    the run being measured never does.
    """
    from .instance_predict import instance_contract

    contract = instance_contract(run_path) or {}
    return int(contract.get("patch_size") or 0)


def _remove_jobs_of_run(project_id: str, run_id: str, *, keep: set[str]) -> None:
    root = repro_root(project_id)
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if entry.name in keep or not entry.is_dir():
            continue
        if _read_json(entry / "job.json").get("source_run") == run_id:
            shutil.rmtree(entry, ignore_errors=True)


def start_evaluation(project_id: str, run_id: str, *, resume_job: str | None = None) -> dict:
    run_path = _counting_run_path(project_id, run_id)
    if not (run_path / "train_config.json").exists():
        raise HTTPException(status_code=404, detail="the run's settings are not on disk")
    with _JOBS_LOCK:
        if _JOBS:
            raise HTTPException(status_code=409, detail="another evaluation is running")
        if resume_job is None:
            if labelled_photo_count(project_id) < MIN_PHOTOS:
                raise HTTPException(
                    status_code=400,
                    detail=f"an evaluation needs at least {MIN_PHOTOS} labelled photos")
            # The job keeps its own copy of what it trains with, so it does not
            # depend on the run staying where it is. Read before anything is
            # removed: settings that cannot be read are not taken for defaults.
            try:
                config = _read_json(run_path / "train_config.json", strict=True)
            except OSError as err:
                raise HTTPException(status_code=409,
                                    detail=f"the run's settings could not be read; try again ({err})")
            config["instance_patch_size"] = _settled_patch(run_path)
            job_id = new_id()
            # The results tab shows a run's latest evaluation only: an earlier
            # one could not be reached again, so it goes with its files.
            _remove_jobs_of_run(project_id, run_id, keep=set())
            job_dir = repro_root(project_id) / job_id
            job_dir.mkdir(parents=True)
            shutil.copyfile(run_path / "classes.json", job_dir / "classes.json")
            _write_json(job_dir / "job.json", {
                "id": job_id, "project_id": project_id, "source_run": run_id,
                "created_at": _now(), "updated_at": _now(), "status": "planning",
                "units_total": FOLDS * REPEATS, "units_done": 0,
                "current": None, "error": None, "config": config,
            })
        else:
            job_id = resume_job
            job_dir = _job_dir(project_id, job_id)
            job = _read_json(job_dir / "job.json")
            if not job or job.get("source_run") != run_id:
                raise HTTPException(status_code=404, detail="evaluation not found")
            if job.get("status") == "completed":
                raise HTTPException(status_code=409, detail="the evaluation is complete")
            _update(job_dir, status="planning", error=None, error_code=None, error_detail=None)
        stop = threading.Event()
        _JOBS[job_id] = _Running(project_id, run_id, stop)
        # Counted with the trainings, so whatever asks whether this server is
        # busy before it is stopped or restarted sees the job too.
        _state.RUN_FLAGS[f"repro-{job_id}"] = stop
    threading.Thread(target=_run_job, args=(project_id, job_id, stop), daemon=True,
                     name=f"repro-{job_id}").start()
    return read_job(project_id, job_id)


def stop_evaluation(project_id: str, job_id: str) -> dict:
    _job_dir(project_id, job_id)
    with _JOBS_LOCK:
        entry = _JOBS.get(job_id)
    # Only a job of the project named: the id of another project's job is
    # not found here, and stops nothing.
    if entry is not None and entry.project_id == project_id:
        entry.stop.set()
    return read_job(project_id, job_id)


def stop_project_evaluations(project_id: str) -> None:
    """Stop this project's evaluation, before the project is deleted."""
    with _JOBS_LOCK:
        stops = [e.stop for e in _JOBS.values() if e.project_id == project_id]
    for stop in stops:
        stop.set()


def discard_run_evaluations(project_id: str, run_id: str) -> None:
    """Stop and remove the evaluations of a run that is being deleted.

    Nothing shows them once the run is gone. A running one is stopped and
    removes its folder itself when its thread ends, since its training may
    still have files open there; the others go now.
    """
    with _JOBS_LOCK:
        running = set()
        for job_id, entry in _JOBS.items():
            if entry.project_id == project_id and entry.run_id == run_id:
                entry.discard = True
                entry.stop.set()
                running.add(job_id)
    _remove_jobs_of_run(project_id, run_id, keep=running)


# -- the job ------------------------------------------------------------------


def _run_job(project_id: str, job_id: str, stop: threading.Event) -> None:
    job_dir = repro_root(project_id) / job_id
    final: dict[str, Any] = {"status": "failed", "error": "the evaluation ended unexpectedly"}
    try:
        job = _read_json(job_dir / "job.json", strict=True)
        # A plan that is there but cannot be read is not dealt again: the
        # groups already trained were dealt by it.
        plan = _read_json(job_dir / "plan.json", strict=True) or _make_plan(project_id, job_dir, job, stop)
        results_dir = job_dir / "results"
        results_dir.mkdir(exist_ok=True)
        for fold in range(FOLDS):
            for repeat in range(REPEATS):
                name = _unit_name(fold, repeat)
                if (results_dir / f"{name}.json").exists():
                    continue
                if stop.is_set():
                    raise _Stopped
                _run_unit(project_id, job_dir, job, plan, fold, repeat, stop)
                done = sum(1 for _ in results_dir.glob("*.json"))
                _update(job_dir, units_done=done)
                _write_summary(job_dir, plan)
        _write_summary(job_dir, plan)
        final = {"status": "completed", "error": None}
    except _Stopped:
        final = {"status": "stopped", "error": None}
    except _Refused as err:
        final = {"status": "failed", "error": str(err), "error_code": err.code,
                 "error_detail": err.detail}
    except Exception as err:  # noqa: BLE001 -- the job's record is where a failure is read
        logger.exception("reproducibility evaluation %s failed", job_id)
        final = {"status": "failed", "error": f"{type(err).__name__}: {err}"}
    finally:
        # A model folder a unit could not remove when it ended (a file still
        # held a moment) is tried once more.
        _drop_training_folders(job_dir)
        if final.get("status") == "completed":
            # Each labelled photo's objects, read once for the counting: a
            # complete job counts nothing more, and is not resumed.
            shutil.rmtree(job_dir / "truth", ignore_errors=True)
        # The last status and the end of the job, at once: read_job takes a
        # job still marked active with no thread for one the server lost.
        with _JOBS_LOCK:
            try:
                _update(job_dir, current=None, **final)
            except OSError:
                pass  # the project was deleted under it
            entry = _JOBS.pop(job_id, None)
            _state.RUN_FLAGS.pop(f"repro-{job_id}", None)
        if entry is not None and entry.discard:
            shutil.rmtree(job_dir, ignore_errors=True)


class _Refused(Exception):
    """The project cannot be evaluated: *code* and *detail* say why, for the screen."""

    def __init__(self, code: str, message: str, **detail: int) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def _write_summary(job_dir: Path, plan: dict) -> None:
    results = {}
    not_counted: set[str] = set()
    for path in (job_dir / "results").glob("*.json"):
        fold, repeat = int(path.stem[0]), int(path.stem[1])
        # A group's result that cannot be read fails the job (resumable)
        # rather than counting as a group with nothing in it.
        results[(fold, repeat)] = _read_json(path, strict=True)
        not_counted.update(results[(fold, repeat)].get("not_counted", []))
    summary = summarize(plan["folds"], results)
    summary["left_out"] = len(plan.get("left_out", []))
    # Held-out photos a model could not count: no image found, or an error
    # on that photo (the server log has it). They are left out of the
    # comparison, which needs every repeat's reading.
    summary["not_counted"] = len(not_counted)
    _write_json(job_dir / "summary.json", summary)


def _make_plan(project_id: str, job_dir: Path, job: dict, stop: threading.Event) -> dict:
    """Read every labelled photo's objects once, and deal the photos into groups."""
    import numpy as np

    from segcore.instseg.compose import ComposeConfig, collect_material

    from .instance_training import _load_sources, resolve_class_ids

    config = job.get("config") or {}
    class_ids = resolve_class_ids(job_dir, config)
    sources = _load_sources(project_id, class_ids, lambda _line: None)
    if stop.is_set():
        raise _Stopped
    labelled = [item_id for item_id, _img, _label in sources]
    band_min, band_max = config.get("instance_area_band_min"), config.get("instance_area_band_max")
    # The single-object size is read over every labelled photo, as one run's
    # calibration reads it over its own: no background plates, they are only
    # for composing.
    mat = collect_material(sources, ComposeConfig(
        bg_plate_count=0,
        area_band=(int(band_min), int(band_max)) if band_min and band_max else None))
    del sources
    truth_dir = job_dir / "truth"
    truth_dir.mkdir(exist_ok=True)
    countable = []
    for item_id, img, instances in mat.real_full:
        if stop.is_set():
            raise _Stopped
        h, w = img.shape[:2]
        lab = np.zeros((h, w), dtype=np.int16)
        classes = []
        for n, (mask, cid) in enumerate(instances, start=1):
            lab[np.asarray(mask) > 0] = n
            classes.append(int(cid))
        np.savez_compressed(truth_dir / _truth_name(item_id), lab=lab,
                            classes=np.asarray(classes, dtype=np.int16))
        countable.append(item_id)
    del mat
    if len(countable) < MIN_PHOTOS:
        raise _Refused(
            "too_few_countable",
            f"{len(countable)} of {len(labelled)} labelled photos can be counted object by "
            f"object; an evaluation needs at least {MIN_PHOTOS}",
            countable=len(countable), labelled=len(labelled), min=MIN_PHOTOS)
    plan = {
        "folds": deal_folds(countable, FOLDS, _DEAL_SEED),
        "seed": _DEAL_SEED,
        "labelled": len(labelled),
        "left_out": sorted(set(labelled) - set(countable)),
    }
    _write_json(job_dir / "plan.json", plan)
    return plan


def _wants_the_same_card(ours: str, theirs: str) -> bool:
    """Whether a reserved training asking for *theirs* could want the card a job asking for *ours* takes.

    "auto" (or a name not given) could be any card; a CPU claim holds no card.
    Two different cards named outright do not meet.
    """
    ours, theirs = (ours or "auto").strip(), (theirs or "auto").strip()
    if "cpu" in (ours, theirs):
        return ours == theirs == "cpu"
    if "auto" in (ours, theirs):
        return True
    norm = lambda name: name if ":" in name else f"{name}:0"  # noqa: E731 -- "cuda" is cuda:0
    return norm(ours) == norm(theirs)


def _claim_device(config: dict, owner_id: str, project_id: str,
                  stop: threading.Event, on_wait: Callable[[], None]) -> str:
    """Take the card the run trained on, after any training waiting for it.

    A training the user queued goes first: the job gives the card up between
    its trainings, and takes it back only when no training is waiting for
    that card.
    """
    from .torch_device import claim_torch_device
    from .training_launcher import reserved_run_devices

    requested = str(config.get("torch_device") or config.get("resolved_torch_device") or "auto")
    waited = False
    while not stop.is_set():
        if not any(_wants_the_same_card(requested, theirs) for theirs in reserved_run_devices()):
            device = claim_torch_device(requested, owner_kind="repro", owner_id=owner_id,
                                        project_id=project_id, wait=False)
            if device is not None:
                return device
        if not waited:
            on_wait()
            waited = True
        stop.wait(_WAIT_SECONDS)
    raise _Stopped


def _run_unit(project_id: str, job_dir: Path, job: dict, plan: dict,
              fold: int, repeat: int, stop: threading.Event) -> None:
    from .instance_training import run_instance_phases
    from .torch_device import release_torch_device
    from .training_launcher import _pump_reserved_once, _release_gpu_caches

    name = _unit_name(fold, repeat)
    # One name per attempt: a training child left running by a server that was
    # killed still holds its claim, and a resume under the same name would be
    # handed that card at once (a claim's own owner may claim it again).
    owner_id = f"repro-{job['id']}-{name}-{new_id()[:6]}"
    current = {"unit": name, "fold": fold, "repeat": repeat}
    config = dict(job.get("config") or {})
    device = _claim_device(config, owner_id, project_id, stop,
                           lambda: _update(job_dir, status="waiting", current=current))
    unit_dir = job_dir / f"u{name}"
    try:
        _update(job_dir, status="training", current=current)
        if unit_dir.exists():
            shutil.rmtree(unit_dir)
        unit_dir.mkdir()
        shutil.copyfile(job_dir / "classes.json", unit_dir / "classes.json")
        held = list(plan["folds"][fold])
        config.update(torch_device=device, resolved_torch_device=device,
                      instance_held_out_ids=held)
        _write_json(unit_dir / "train_config.json", config)
        log_path = unit_dir / "train.log"

        def log_fn(line: str) -> None:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line)

        # The evaluation starts from the run's results tab, whose model is
        # most likely still on the card this group trains on.
        _release_gpu_caches()
        run_instance_phases(project_id, owner_id, unit_dir, log_path, config, stop, log_fn)
        if stop.is_set():
            raise _Stopped
        _update(job_dir, status="counting")
        result_path = job_dir / "results" / f"{name}.json"
        _count_in_child(project_id, unit_dir, held, job_dir / "truth", result_path, device, stop,
                        owner_id=owner_id)
    finally:
        try:
            if (unit_dir / "train.log").exists():
                (job_dir / "logs").mkdir(exist_ok=True)
                shutil.copyfile(unit_dir / "train.log", job_dir / "logs" / f"{name}.log")
        except OSError:
            pass  # the project was deleted under it; the card is still given back below
        # The model is a by-product of the measurement: it goes with its
        # composed photos, whatever happened, and only the counts stay.
        shutil.rmtree(unit_dir, ignore_errors=True)
        if unit_dir.exists():
            logger.warning("evaluation model folder %s could not be removed yet; the job "
                           "tries again when it ends", unit_dir)
        release_torch_device(device, owner_id=owner_id)
        try:
            _pump_reserved_once()
        except Exception:
            logger.warning("starting a reserved run after an evaluation training failed",
                           exc_info=True)


def _held_out_images(project_id: str, items: list[str]) -> dict[str, str | None]:
    """Where each held-out photo is, looked up here and handed to the counting child.

    The child does not read the annotation index itself: reading it can
    write it back, and this server is the one process that writes it.
    """
    from .annotate_index import find_annotate_image

    out: dict[str, str | None] = {}
    for item_id in items:
        path = find_annotate_image(project_id, item_id)
        out[item_id] = str(path) if path is not None else None
    return out


def _count_in_child(project_id: str, unit_dir: Path, items: list[str], truth_dir: Path,
                    result_path: Path, device: str, stop: threading.Event,
                    *, owner_id: str) -> None:
    """Count the held-out photos in a process of their own.

    The model is loaded there and goes when the process ends: nothing of it
    stays on the card in this server, which serves the results tab.
    """
    from .torch_device import touch_torch_device_claim

    images = _held_out_images(project_id, items)
    error_path = result_path.with_suffix(".err")
    error_path.unlink(missing_ok=True)
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_count_worker,
        args=(str(unit_dir), list(items), images, str(truth_dir), str(result_path), device),
        daemon=True,
    )
    proc.start()
    # The card's claim names the process using it, so a claim is not taken
    # for a stale one while the child still has the model on the card.
    touch_torch_device_claim(device, owner_id=owner_id, worker_pid=proc.pid)
    while proc.is_alive():
        if stop.is_set():
            proc.terminate()
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join(10)
            raise _Stopped
        proc.join(1.0)
    if proc.exitcode != 0 or not result_path.exists():
        reason = ""
        try:
            text = error_path.read_text(encoding="utf-8").strip()
            error_path.unlink()
        except OSError:
            text = ""
        if text:
            logger.error("counting the held-out photos of %s failed:\n%s", unit_dir.name, text)
            reason = ": " + text.splitlines()[-1]
        raise RuntimeError(
            f"counting the held-out photos failed (exit code {proc.exitcode}){reason}")


def _truth_views(lab, count: int) -> list:
    """The labelled objects of a truth image, each read inside its own box."""
    from scipy import ndimage

    from segcore.instseg.mask_view import mask_view

    boxes = ndimage.find_objects(lab, max_label=count)
    views = []
    for n, box in enumerate(boxes, start=1):
        if box is None:
            views.append(mask_view(lab[:0, :0]))
            continue
        rows, cols = box
        views.append(mask_view(lab[box] == n, x=cols.start, y=rows.start))
    return views


def _count_worker(unit_dir_str: str, items: list[str], images: dict[str, str | None],
                  truth_dir_str: str, result_path_str: str, device: str) -> None:
    """Child process: count each held-out photo and compare it with its labels."""
    import sys

    from .training_workers import _cuda_visible_devices_for

    visible = _cuda_visible_devices_for(device)
    if visible is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass
    try:
        _count_photos(Path(unit_dir_str), items, images, Path(truth_dir_str), Path(result_path_str))
    except BaseException:
        # The parent reads why from here: an exit code alone says nothing.
        import traceback

        try:
            Path(result_path_str).with_suffix(".err").write_text(
                traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        raise


def _count_photos(unit_dir: Path, items: list[str], images: dict[str, str | None],
                  truth_dir: Path, result_path: Path) -> None:
    import sys
    import traceback

    import numpy as np
    from PIL import Image

    from segcore.instseg.match import match_to_labels
    from segcore.instseg.train_rfdetr import build_model

    from .instance_predict import (
        _resolve_checkpoint,
        detect_instances,
        instance_contract,
        kept_instances,
    )

    contract = instance_contract(unit_dir)
    if contract is None:
        raise SystemExit("the trained model has no contract")
    model = build_model(str(contract.get("model_size", "nano")),
                        pretrain_weights=str(_resolve_checkpoint(unit_dir, contract)))
    rows = []
    not_counted = []
    for item_id in items:
        image_path = images.get(item_id)
        if image_path is None:
            print(f"[repro] {item_id}: image not found, not counted", file=sys.stderr)
            not_counted.append(item_id)
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            det = detect_instances(model, contract, unit_dir, image)
            masks, confs, cats = kept_instances(det, contract, unit_dir)
            # What the results tab lists: an object with no pixel is not one.
            keep = [i for i, m in enumerate(masks) if m.area]
            masks, confs, cats = ([masks[i] for i in keep], [confs[i] for i in keep],
                                  [cats[i] for i in keep])
            truth = np.load(truth_dir / _truth_name(item_id))
            lab, classes = truth["lab"], [int(c) for c in truth["classes"]]
            views = _truth_views(lab, len(classes))
            _pairs, extra, missed = match_to_labels(masks, confs, cats, views, classes)
        except Exception:
            # One photo the model cannot be asked about does not cost the
            # training: the others are counted, and this one is reported.
            print(f"[repro] {item_id}: not counted\n{traceback.format_exc()}", file=sys.stderr)
            not_counted.append(item_id)
            continue
        rows.append(count_row(item_id, classes, cats, list(missed), len(extra)))
    _write_json(result_path, {
        "threshold": contract.get("threshold"),
        "patch_size": contract.get("patch_size"),
        "rows": rows,
        "not_counted": not_counted,
    })
