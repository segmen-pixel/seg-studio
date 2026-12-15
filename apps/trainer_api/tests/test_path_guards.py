# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The two functions a path built from a request goes through, and the folders and files made with them.

``resolve_inside`` follows links and ``named_inside`` does not; each refuses what is not under the
folder it is given. They are written with ``os.path.realpath`` / ``os.path.normpath`` and
``str.startswith`` because that is the form CodeQL's path-injection query reads as a check
(``resolve_inside`` says why), and the last tests here hold them to that form: put back as
``Path.resolve`` and ``is_relative_to`` they would check as well as before and be reported, every one,
as unchecked.
"""
from __future__ import annotations

import ast
import inspect
import os
import textwrap
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.core import paths, security
from app.core.security import _safe_child, _safe_dir, named_inside, resolve_inside


def _refused(call) -> int:
    with pytest.raises(HTTPException) as caught:
        call()
    return caught.value.status_code


def _link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this account may not make links")


# -- resolve_inside ----------------------------------------------------------------------------------

def test_a_path_under_the_root_comes_back_resolved(tmp_path):
    root = tmp_path / "store"
    (root / "made").mkdir(parents=True)
    for name in ("made", "not-made-yet", os.path.join("made", "deeper", "x.png")):
        assert resolve_inside(root, root / name) == (root / name).resolve()


def test_the_root_itself_is_its_own(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    assert resolve_inside(root, root) == root.resolve()
    assert resolve_inside(root, root / "a" / "..") == root.resolve()


def test_what_is_not_under_the_root_is_refused(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    (tmp_path / "store-other").mkdir()                    # begins as the root does, and is not in it
    outside = [root / "..", root / ".." / "x", root / "a" / ".." / ".." / "x",
               tmp_path / "store-other" / "x", tmp_path / "elsewhere", tmp_path,
               os.path.join(root, "a\x00b")]             # no file has a NUL in its name
    for candidate in outside:
        assert _refused(lambda c=candidate: resolve_inside(root, c, "no")) == 400, candidate


def test_the_refusal_carries_the_callers_words(tmp_path):
    with pytest.raises(HTTPException) as caught:
        resolve_inside(tmp_path / "store", tmp_path / "elsewhere", "invalid something")
    assert caught.value.detail == "invalid something"


def test_a_link_is_followed_before_the_question_is_asked(tmp_path):
    root = tmp_path / "store"
    (root / "real").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    _link(root / "out", tmp_path / "outside")
    _link(root / "alias", root / "real")
    assert _refused(lambda: resolve_inside(root, root / "out" / "x")) == 400
    assert resolve_inside(root, root / "alias" / "x") == (root / "real" / "x").resolve()


def test_a_root_that_ends_in_a_separator_still_has_children(tmp_path):
    drive = Path(tmp_path.anchor)                          # C:\ or /: the one root that ends in one
    name = "no-such-folder-for-test-path-guards"
    assert resolve_inside(drive, drive / name) == (drive / name).resolve()
    assert named_inside(drive, name) == drive / name


# -- named_inside ------------------------------------------------------------------------------------

def test_a_name_under_the_parent_is_the_path_joined_by_hand(tmp_path, monkeypatch):
    def no_disk(*_args, **_kwargs):
        raise AssertionError("named_inside is to read nothing from the disk")
    monkeypatch.setattr(security.os.path, "realpath", no_disk)
    parent = tmp_path / "masks"                            # never made
    assert named_inside(parent, "a.png") == parent / "a.png"
    assert named_inside(parent, os.path.join("sub", "a.png")) == parent / "sub" / "a.png"
    assert named_inside(str(parent), "a.b.c") == parent / "a.b.c"


def test_a_name_that_is_not_under_the_parent_is_refused(tmp_path):
    parent = tmp_path / "masks"
    names = ["..", os.path.join("..", "x"), os.path.join("sub", "..", "..", "x"), "", ".", "a\x00b",
             os.path.join("..", "masks-other", "x"), str(tmp_path / "elsewhere" / "x"), str(parent)]
    for name in names:
        assert _refused(lambda n=name: named_inside(parent, n, "no")) == 400, name


# -- the folders made with them ----------------------------------------------------------------------

@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    root.mkdir()
    monkeypatch.setattr(paths, "PROJECTS_DIR", root)
    return root


def test_a_project_and_a_run_are_where_they_were(store):
    assert paths.project_dir("abc123def456") == (store / "abc123def456").resolve()
    assert paths.run_dir("abc123def456", "0123456789ab") == (
        store / "abc123def456" / paths.RUNS_DIRNAME / "0123456789ab").resolve()


def test_an_id_shaped_like_a_path_is_refused_before_any_path_is_made(store, monkeypatch):
    def not_reached(*_args, **_kwargs):
        raise AssertionError("the id was to be refused first")
    monkeypatch.setattr(paths, "resolve_inside", not_reached)
    for bad in ("..", "../x", "..\\x", "a/b", "a\\b", "", ".hidden", "a b"):
        assert _refused(lambda b=bad: paths.project_dir(b)) == 400, bad
    for bad in ("..", "../x", "..\\x", "a/b", ""):
        assert _refused(lambda b=bad: paths.run_dir("abc123def456", b)) == 400, bad


def test_a_project_folder_that_is_a_link_out_of_the_store_is_refused(store, tmp_path):
    (tmp_path / "outside").mkdir()
    _link(store / "linkedout0001", tmp_path / "outside")
    assert _refused(lambda: paths.project_dir("linkedout0001")) == 400


def test_an_archived_run_is_found_at_the_path_as_written(store):
    project = paths.project_dir("abc123def456")
    archived = project / "training" / "archive_20260101" / "0123456789ab"
    archived.mkdir(parents=True)
    (archived / "model.pt").write_bytes(b"x")
    assert paths.resolve_run_path("abc123def456", "0123456789ab") == archived


def test_the_older_helpers_answer_as_before(tmp_path):
    parent = tmp_path / "images"
    parent.mkdir()
    assert _safe_child(parent, "a.png") == (parent / "a.png").resolve()
    assert _safe_child(parent, "") == parent.resolve()     # the folder itself, as it always was
    for name in ("..", os.path.join("..", "x"), str(tmp_path / "elsewhere"), "a\x00b"):
        assert _refused(lambda n=name: _safe_child(parent, n)) == 400, name
    assert _safe_dir(parent, str(parent / "export_1")) == (parent / "export_1").resolve()
    assert _refused(lambda: _safe_dir(parent, str(tmp_path / "elsewhere"))) == 400


# -- files named after an item -----------------------------------------------------------------------

PROJECT, RUN = "abc123def456", "0123456789ab"
NAMES = ["img_001", "IMG 0001", "a.b.c", "\u30b3\u30fc\u30d2\u30fc\u8c46_NA", "x" * 100, "..", "\u00e4"]


def test_a_file_named_after_an_item_is_where_it_was(store):
    from app.core.detection_verdict import SUMMARY_SUFFIX, summary_path
    from app.core.instance_predict import instance_artifact_paths, instance_highlight_overlay_path
    from app.core.prediction_engine import _prediction_artifact_paths
    from app.core.zarr_mask import class_tally_path, zarr_mask_path

    run = paths.run_dir(PROJECT, RUN)
    masks = paths.annotate_masks_dir(PROJECT)
    onnx, torch = paths.predictions_dir(run, backend="onnx"), paths.predictions_dir(run)
    for name in NAMES:
        assert _prediction_artifact_paths(run, "onnx", name) == (
            onnx / f"{name}.png", onnx / f"{name}.confidence.png", onnx / f"{name}.score.json")
        assert instance_artifact_paths(run, name) == (
            run / "instances" / f"{name}.json", run / "instances" / f"{name}.overlay.png",
            torch / f"{name}.png", torch / f"{name}.confidence.png", torch / f"{name}.score.json")
        assert instance_highlight_overlay_path(run, name) == run / "instances" / f"{name}.overlay_inst.png"
        assert zarr_mask_path(PROJECT, name) == masks / f"{name}.zarr"
        assert class_tally_path(PROJECT, name) == masks / f"{name}.zarr.classes.json"
        assert summary_path(onnx, name) == onnx / f"{name}{SUMMARY_SUFFIX}"


def test_a_name_that_would_leave_its_folder_is_refused(store, tmp_path):
    from app.core.detection_verdict import summary_path
    from app.core.tiling import has_tiles
    from app.core.zarr_mask import class_tally_path, zarr_mask_path

    out = os.path.join("..", "..", "x")
    assert _refused(lambda: zarr_mask_path(PROJECT, out)) == 400
    assert _refused(lambda: class_tally_path(PROJECT, out)) == 400
    assert _refused(lambda: summary_path(tmp_path / "pred", out)) == 400
    assert _refused(lambda: has_tiles(tmp_path / "tiles", out)) == 400


def test_a_name_cut_to_its_last_part_first_stays_in_its_folder(store):
    from app.core.instance_predict import instance_artifact_paths
    from app.core.prediction_engine import _prediction_artifact_paths

    run = paths.run_dir(PROJECT, RUN)
    folders = {paths.predictions_dir(run, backend="onnx"), paths.predictions_dir(run), run / "instances"}
    for name in ("../../x", "..\\..\\x", "/etc/x"):
        made = _prediction_artifact_paths(run, "onnx", name) + instance_artifact_paths(run, name)
        assert {path.parent for path in made} == folders, name
        assert all(path.name.startswith("x.") for path in made), name


# -- the form an analyser reads ----------------------------------------------------------------------

def _calls(func) -> set[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    return {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}


def test_the_checks_keep_the_form_an_analyser_reads():
    assert {"os.path.realpath", "full.startswith", "resolved.is_relative_to"} <= _calls(resolve_inside)
    assert {"os.path.normpath", "full.startswith"} <= _calls(named_inside)


def test_the_folder_functions_build_nothing_by_hand():
    through = [(paths.project_dir, "resolve_inside"), (paths.run_dir, "resolve_inside"),
               (paths.resolve_run_path, "named_inside"), (_safe_child, "resolve_inside"),
               (_safe_dir, "resolve_inside")]
    for func, helper in through:
        called = {name.split(".")[-1] for name in _calls(func)}
        assert helper in called, func.__name__
        assert not {"resolve", "is_relative_to"} & called, func.__name__


def test_the_files_named_after_an_item_are_made_with_the_helper():
    from app.core import detection_verdict, heatmaps, instance_predict, mask_write, prediction_engine, tiling, zarr_mask

    made_with_it = [prediction_engine._prediction_artifact_paths, instance_predict.instance_artifact_paths,
                    instance_predict.instance_highlight_overlay_path, heatmaps._heatmap_cache_path,
                    mask_write.save_mask_array, mask_write.remove_mask, zarr_mask.zarr_mask_path,
                    zarr_mask.class_tally_path, detection_verdict.summary_path, tiling.has_tiles]
    for func in made_with_it:
        assert "named_inside" in _calls(func), func.__name__
