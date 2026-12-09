# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""A ZIP's class list, written the way docs/import_export.md shows, is one the project can read.

The import wrote the archive's class list into the project's classes.json as
it found it, and the class route reads that back through ClassesPayload,
which wanted version, ignore_index and every class's active. The
documentation makes all three optional, and an export's metadata.json has no
active, so such a ZIP imported with a 200 and left a project whose classes
did not load: the class route answered 500 and the screen said the classes
could not be read.
"""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
from PIL import Image

from app.core.paths import classes_path

#: As docs/import_export.md writes a class: no active, and no version or ignore_index around it.
DOCUMENTED = [{"id": 0, "name": "background", "color": [0, 0, 0]},
              {"id": 1, "name": "キズ", "color": [242, 36, 36]}]


def _png(array: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _picture() -> bytes:
    return _png(np.full((16, 16, 3), 120, np.uint8), "RGB")


def _mask(class_id: int) -> bytes:
    arr = np.zeros((16, 16), np.uint8)
    arr[4:9, 4:9] = class_id
    return _png(arr, "L")


def _import(client, project_id, members) -> dict:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)
    resp = client.post(f"/api/v1/projects/{project_id}/datasets/annotate/import_zip",
                       files=[("file", ("dataset.zip", buf.getvalue(), "application/zip"))])
    assert resp.status_code == 200, resp.text
    return resp.json()


def _classes(client, project_id) -> list[dict]:
    resp = client.get(f"/api/v1/projects/{project_id}/classes")
    assert resp.status_code == 200, resp.text
    return resp.json()["classes"]


def test_metadata_classes_without_active_import_and_read_back(client, project_id):
    body = _import(client, project_id, [
        ("demo/images/a.png", _picture()), ("demo/masks/a.png", _mask(1)),
        ("demo/metadata.json", json.dumps({"classes": DOCUMENTED, "items": [{"id": "a", "filename": "a.png"}]})),
    ])
    assert body["classes_imported"] is True
    assert [(c["id"], c["name"], c["active"]) for c in _classes(client, project_id)] == [
        (0, "background", True), (1, "キズ", True)]
    stored = json.loads(classes_path(project_id).read_text(encoding="utf-8"))
    assert stored["version"] == 1 and stored["ignore_index"] == 255
    assert all(c["active"] is True for c in stored["classes"])


def test_a_classes_json_holding_only_the_list_imports(client, project_id):
    body = _import(client, project_id, [
        ("images/a.png", _picture()), ("classes.json", json.dumps({"classes": DOCUMENTED})),
    ])
    assert body["classes_imported"] is True
    assert [c["name"] for c in _classes(client, project_id)] == ["background", "キズ"]


def test_an_inactive_class_stays_inactive(client, project_id):
    listed = [*DOCUMENTED, {"id": 2, "name": "打痕", "color": [36, 36, 242], "active": False}]
    _import(client, project_id, [("images/a.png", _picture()), ("classes.json", json.dumps({"classes": listed}))])
    assert [c["active"] for c in _classes(client, project_id)] == [True, True, False]


def test_a_list_that_cannot_be_read_is_left_out_and_the_masks_give_the_classes(client, project_id):
    no_colours = {"classes": [{"id": 0, "name": "background"}, {"id": 1, "name": "scratch"}]}
    body = _import(client, project_id, [
        ("images/a.png", _picture()), ("masks/a.png", _mask(1)), ("classes.json", json.dumps(no_colours)),
    ])
    assert body["classes_imported"] is False
    assert 1 in [c["id"] for c in _classes(client, project_id)], "the mask's class is still there"


def test_a_class_file_without_the_optional_keys_reads(client, project_id):
    """A project an earlier import left that way loads as it is."""
    classes_path(project_id).write_text(json.dumps({"classes": DOCUMENTED}), encoding="utf-8")
    assert [(c["name"], c["active"]) for c in _classes(client, project_id)] == [("background", True), ("キズ", True)]
