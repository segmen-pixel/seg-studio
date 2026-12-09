# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The UI page is served no-cache, so an update reaches the browser.

index.html went out with no Cache-Control header, which lets a browser cache it
by heuristic. After an update the previous build's page could load from that
cache, and an instance run started from it sent the old form default (a fixed
768 patch) to a server whose default had become auto.
"""
from __future__ import annotations

import inspect

from starlette.applications import Starlette
from starlette.testclient import TestClient

from app import main
from app.main import _UiStaticFiles


def _client(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>ui</title>", encoding="utf-8")
    (tmp_path / "ui-build.json").write_text('{"build_id": "b1"}', encoding="utf-8")
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    app = Starlette()
    app.mount("/ui", _UiStaticFiles(directory=tmp_path, html=True))
    return TestClient(app)


def test_the_page_is_never_reused_without_asking(tmp_path):
    client = _client(tmp_path)
    for url in ("/ui/", "/ui/index.html"):
        res = client.get(url)
        assert res.status_code == 200
        assert res.headers["cache-control"] == "no-cache", url


def test_the_build_id_is_never_reused_without_asking(tmp_path):
    res = _client(tmp_path).get("/ui/ui-build.json")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-cache"


def test_hashed_assets_stay_cacheable(tmp_path):
    res = _client(tmp_path).get("/ui/assets/index-abc123.js")
    assert res.status_code == 200
    assert "cache-control" not in res.headers


def test_an_unchanged_page_is_a_304_that_still_says_no_cache(tmp_path):
    client = _client(tmp_path)
    etag = client.get("/ui/").headers["etag"]
    res = client.get("/ui/", headers={"If-None-Match": etag})
    assert res.status_code == 304
    assert res.headers["cache-control"] == "no-cache"


def test_the_app_serves_its_ui_this_way():
    src = inspect.getsource(main._mount_static_files)
    assert "StaticFiles(directory=UI_DIR" not in src.replace("_UiStaticFiles(directory=UI_DIR", "")
    assert src.count("_UiStaticFiles(") == 2
