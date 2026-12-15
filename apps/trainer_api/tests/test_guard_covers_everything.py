# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
"""The guard covers every route but the few the UI needs first, on the path the routes see.

It guarded the prefixes it listed, judged on the path with uvicorn's root
path in front: started with --root-path, no path began with a listed prefix,
and every route answered with no token. What an agent writes or clears is
the agent's; a model server's key stays with that server.
"""
from __future__ import annotations

import http.server
import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.routing import Mount

from app.core.security import route_path, secrets_equal
from app.main import _is_guarded_path, app

#: Every route the app has that answers with no credential: the page, the
#: version and start-up state, the icon, and the sign-in routes.
OPEN_ROUTES = {"/", "/favicon.ico", "/version", "/startup-status",
               "/api/v1/auth/status", "/api/v1/auth/session", "/api/v1/auth/logout"}


@pytest.mark.parametrize("path", ["/", "/ui", "/ui/index.html", "/assets/app.js", "/favicon.ico",
                                  "/version", "/startup-status", "/api/v1/auth/status",
                                  "/api/v1/auth/session", "/api/v1/auth/logout"])
def test_what_the_ui_loads_first_is_open(path):
    assert not _is_guarded_path(path)


@pytest.mark.parametrize("path", ["/api/v1/projects", "/v2/infer", "/ws/v2/camera", "/annotate/x",
                                  "/cvat/api", "/docs", "/openapi.json", "/redoc", "/a-route-nobody-listed",
                                  "/uix", "/assetsx/a.js"])
def test_everything_else_is_guarded(path):
    assert _is_guarded_path(path)


def test_of_every_route_the_app_has_only_these_are_open(client):
    """Read off the app, not off a list: every route it registered, the streams
    with them, is guarded but OPEN_ROUTES. A route added later is guarded from
    the start; one meant to be open has to be named here. The static files are
    mounts, served under /ui/ and /assets/ (test_what_the_ui_loads_first_is_open)."""
    from fastapi.routing import iter_route_contexts
    seen, opened = set(), set()
    for route in iter_route_contexts(app.routes):
        path = getattr(route, "path", None)
        if not path or isinstance(getattr(route, "original_route", route), Mount):
            continue
        seen.add(path)
        if not _is_guarded_path(path):
            opened.add(path)
    # The routers are included ones (fastapi 0.143): a walk that did not go into
    # them would see a handful of routes and find nothing open.
    assert len(seen) > 100 and "/api/v1/ws/train/{project_id}/{run_id}" in seen, len(seen)
    assert opened == OPEN_ROUTES


@pytest.mark.parametrize("path,root,want", [
    ("/x/api/v1/projects", "/x", "/api/v1/projects"),
    ("/x", "/x", "/"),
    ("/xy/api", "/x", "/xy/api"),
    ("/api/v1/projects", "", "/api/v1/projects"),
])
def test_the_route_path_drops_the_root_path(path, root, want):
    assert route_path({"path": path, "root_path": root}) == want


def test_a_root_path_does_not_open_the_api(client, monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "API_TOKEN", "secret")
    lan = TestClient(app, client=("192.168.1.50", 50000))
    assert lan.get("/api/v1/projects").status_code == 401
    behind = TestClient(app, client=("192.168.1.50", 50000), root_path="/x")
    assert behind.get("/x/api/v1/projects").status_code == 401
    assert behind.get("/x/api/v1/projects", headers={"X-API-Token": "secret"}).status_code == 200


def test_a_root_path_leaves_the_sign_in_open(client, monkeypatch):
    """Behind a proxy that mounts the app under a prefix, the version and the
    sign-in routes are reached under it with no credential yet: judged on the
    path with the prefix, they were guarded, and nobody could sign in."""
    import app.main as main
    import app.routers.auth as auth
    monkeypatch.setattr(main, "API_TOKEN", "secret")
    monkeypatch.setattr(auth, "API_TOKEN", "secret")
    behind = TestClient(app, client=("192.168.1.50", 50000), root_path="/x")
    status = behind.get("/x/api/v1/auth/status").json()
    assert status["token_required"] is True and status["authenticated"] is False, status
    assert behind.get("/x/version").status_code == 200
    signed = behind.post("/x/api/v1/auth/session", json={"token": "secret"})
    assert signed.status_code == 200 and signed.json()["authenticated"] is True


def test_a_lone_surrogate_is_a_wrong_token_not_an_error():
    assert secrets_equal("\ud800", "secret") is False
    assert secrets_equal("secret", "secret") is True


def test_another_site_cannot_sign_the_person_out(client):
    assert client.post("/api/v1/auth/logout", headers={"Origin": "http://elsewhere.example"}).status_code == 403
    assert client.post("/api/v1/auth/logout").status_code == 200


def test_the_annotation_proxy_forwards_no_preflight():
    from app.routers.root import _PROXY_METHODS
    assert "OPTIONS" not in _PROXY_METHODS


def _annotation(client, project_id, item_id):
    items = client.get(f"/api/v1/projects/{project_id}/datasets/annotate").json()
    items = items if isinstance(items, list) else items.get("items", [])
    return next(i for i in items if i["id"] == item_id)["annotation"]


def test_a_flag_an_agent_clears_leaves_the_mask_the_agents(client, project_with_image):
    project_id, item_id = project_with_image
    agent = {"X-Seg-Agent": "mcp/write"}
    route = f"/api/v1/projects/{project_id}/datasets/annotate/review"
    client.post(route, json={"image_ids": [item_id]}, headers=agent)
    assert client.post(route, json={"image_ids": [item_id], "review": False}, headers=agent).status_code == 200
    ann = _annotation(client, project_id, item_id)
    assert not ann.get("draft") and ann.get("by") == "mcp/write", ann


def test_a_flag_a_person_clears_is_theirs(client, project_with_image):
    project_id, item_id = project_with_image
    route = f"/api/v1/projects/{project_id}/datasets/annotate/review"
    client.post(route, json={"image_ids": [item_id]}, headers={"X-Seg-Agent": "mcp/write"})
    assert client.post(route, json={"image_ids": [item_id], "review": False}).status_code == 200
    ann = _annotation(client, project_id, item_id)
    assert not ann.get("draft") and not ann.get("by"), ann


def test_a_command_says_which_agent_sent_it(client, project_id, monkeypatch):
    import app.routers.assistant as assistant
    seen = {}
    monkeypatch.setattr(assistant, "run_assistant_command",
                        lambda pid, command, by=None: seen.update(by=by) or {"ok": True, "message": "done"})
    route = f"/api/v1/projects/{project_id}/assistant/command"
    assert client.post(route, json={"command": "/help"}, headers={"X-Seg-Agent": "mcp/write"}).status_code == 200
    assert seen["by"] == "mcp/write"
    client.post(route, json={"command": "/help"})
    assert seen["by"] is None


def _apply_a_recipe(client, project_with_image, monkeypatch, headers):
    """/recipe apply, painting every pixel class 1 (the recipe engine itself is not under test)."""
    import app.routers.assistant as assistant
    from app.core.paths import recipes_dir
    project_id, item_id = project_with_image
    monkeypatch.setattr(assistant, "apply_recipe_to_image", lambda img, recipe: np.ones(img.shape[:2], np.uint8))
    rdir = recipes_dir(project_id)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "r1.json").write_text(json.dumps({"name": "r1", "rules": []}), encoding="utf-8")
    (rdir / "active.json").write_text(json.dumps({"recipe_id": "r1"}), encoding="utf-8")
    got = client.post(f"/api/v1/projects/{project_id}/assistant/command",
                      json={"command": "/recipe apply"}, headers=headers)
    assert got.status_code == 200 and "recipe applied to 1 image" in json.dumps(got.json()), got.json()
    return _annotation(client, project_id, item_id)


def test_an_agents_recipe_apply_is_the_agents(client, project_with_image, monkeypatch):
    """The masks an agent's /recipe apply paints carry its name: with none, they
    read as a person's, and are teachers from then on."""
    ann = _apply_a_recipe(client, project_with_image, monkeypatch, {"X-Seg-Agent": "mcp/write"})
    assert ann.get("hasMask") and ann.get("by") == "mcp/write", ann


def test_a_persons_recipe_apply_is_theirs(client, project_with_image, monkeypatch):
    ann = _apply_a_recipe(client, project_with_image, monkeypatch, {})
    assert ann.get("hasMask") and not ann.get("by"), ann


class _Recorder(http.server.BaseHTTPRequestHandler):
    """One end of a redirect: sends the client on to `to`, or answers {} and keeps what it was sent."""
    to = None
    heard: list = []

    def do_GET(self):
        type(self).heard.append(dict(self.headers))
        if self.to:
            self.send_response(302)
            self.send_header("Location", self.to)
            self.end_headers()
            return
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_the_key_is_not_carried_on_a_redirect():
    """A model server that answers /models with a redirect: the key goes to it,
    and not on to the address it points at."""
    from app.core.vlm_agent.backends import _get
    landing = type("Landing", (_Recorder,), {"to": None, "heard": []})
    there = _serve(landing)
    asked = type("Asked", (_Recorder,), {"to": f"http://127.0.0.1:{there.server_port}/elsewhere", "heard": []})
    here = _serve(asked)
    try:
        assert _get(f"http://127.0.0.1:{here.server_port}/v1/models", {"Authorization": "Bearer k"}, 5) == {}
    finally:
        here.shutdown()
        there.shutdown()
    assert asked.heard[0].get("Authorization") == "Bearer k"
    assert len(landing.heard) == 1 and "Authorization" not in landing.heard[0], landing.heard


def test_the_key_is_never_the_trainers_own():
    from app.core.vlm_agent.backends import make_backend
    with pytest.raises(ValueError, match="trainer's own"):
        make_backend("openai", model="m", api_key_env="SEG_API_TOKEN")
