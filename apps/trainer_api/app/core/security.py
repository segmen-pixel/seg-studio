# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Segmen-Pixel and Seg-Studio contributors
from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path, PureWindowsPath
from urllib.parse import parse_qs

from fastapi import HTTPException, UploadFile

from .config import MAX_UPLOAD_BYTES


def _sanitize_filename(name: str) -> str:
    """Strip directory components and leading/trailing whitespace from a user-supplied filename."""
    # PureWindowsPath treats both `/` and `\` as separators on every platform;
    # Path on POSIX would let `..\..\` segments through untouched.
    return PureWindowsPath(name).name.strip()


def resolve_inside(root: Path | str, candidate: Path | str, detail: str = "invalid path") -> Path:
    """``candidate`` with its links followed, refused unless it is ``root`` or lies under it.

    The test is made twice, and both are kept on purpose. ``Path.is_relative_to``
    compares the two paths part by part, and is the test this code has always
    made. Before it the same is asked of the two strings: the resolved path
    begins with the resolved root and a separator. That is the form a static
    analyser follows. CodeQL's path-injection query reads ``os.path.realpath``
    and then ``str.startswith`` on its result as "this path was checked", and
    reads nothing into ``Path.resolve`` and ``is_relative_to``; with the second
    test alone it reports every path built from a request as unchecked, and one
    that really is unchecked cannot be told from the rest. So ``realpath``,
    ``startswith`` and the name they share (``full``) stay as they are, and
    tests/test_path_guards.py holds them to it.

    ``Path.resolve`` is ``os.path.realpath`` underneath, so what comes back is
    the path ``Path(candidate).resolve()`` gave. A NUL in the path is refused
    here: no file can have one in its name, and what ``realpath`` makes of it
    differs from one platform and one Python to the next.
    """
    if "\x00" in os.fspath(candidate):
        raise HTTPException(status_code=400, detail=detail)
    base = os.path.realpath(root)
    full = os.path.realpath(candidate)
    if full == base:
        return Path(base)
    prefix = base if base.endswith(os.sep) else base + os.sep
    if not full.startswith(prefix):
        raise HTTPException(status_code=400, detail=detail)
    resolved = Path(full)
    if not resolved.is_relative_to(base):
        raise HTTPException(status_code=400, detail=detail)
    return resolved


def named_inside(parent: Path | str, name: str, detail: str = "invalid path") -> Path:
    """``parent / name`` as it is written, refused unless that is a path under ``parent``.

    Reads nothing from the disk and follows no links: for a name that is to be
    a file or a folder of ``parent``, where the caller wants the very path it
    would have joined by hand. ``..``, an absolute path, a name that comes to
    ``parent`` itself and a name with a NUL in it are refused. Written with
    ``os.path.normpath`` and ``str.startswith`` for the reason
    ``resolve_inside`` gives.
    """
    if "\x00" in name:
        raise HTTPException(status_code=400, detail=detail)
    base = os.path.normpath(parent)
    full = os.path.normpath(os.path.join(base, name))
    prefix = base if base.endswith(os.sep) else base + os.sep
    if not full.startswith(prefix):
        raise HTTPException(status_code=400, detail=detail)
    return Path(full)


def _safe_child(parent: Path, child_name: str) -> Path:
    """Resolve child_name under parent and ensure it stays within parent."""
    return resolve_inside(parent, os.path.join(parent, child_name), "invalid path")


def _safe_dir(base: Path, user_path: str) -> Path:
    """Validate that user_path resolves inside base."""
    return resolve_inside(base, user_path, "invalid directory path")


async def _read_upload(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file with a streaming size cap to prevent DoS."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"file too large (max {max_bytes // (1024*1024)} MB)",
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _stream_upload_to_disk(file: UploadFile, dest: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> int:
    """Stream uploaded file directly to disk. Returns bytes written."""
    import os
    import tempfile
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(dest.parent), suffix=".tmp")
    total = 0
    try:
        while True:
            chunk = await file.read(262144)  # 256 KB chunks
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                os.close(tmp_fd)
                os.unlink(tmp_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"file too large (max {max_bytes // (1024*1024)} MB)",
                )
            os.write(tmp_fd, chunk)
        os.close(tmp_fd)
        Path(tmp_path).replace(dest)
    except HTTPException:
        raise
    except Exception:
        try:
            os.close(tmp_fd)
        except OSError:
            pass
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return total


# ---------------------------------------------------------------------------
# Archive-import safety: reject decompression bombs and path escapes before
# an archive is trusted. Defaults are generous for real dataset ZIPs (many
# thousands of images) yet bounded so one request cannot exhaust the host.
# ---------------------------------------------------------------------------
MAX_ZIP_UNCOMPRESSED_BYTES = 5 * 1024 * 1024 * 1024   # 5 GiB total expanded
MAX_ZIP_ENTRIES = 200_000                              # member count ceiling
MAX_ZIP_COMPRESSION_RATIO = 200                        # expanded / compressed


def _check_zip_bounds(
    zf,
    *,
    max_uncompressed: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_ratio: int = MAX_ZIP_COMPRESSION_RATIO,
) -> None:
    """Reject an archive whose central directory describes a bomb.

    Reads only the directory metadata (no member bytes), so it is cheap and
    runs before any extraction or per-member read. Callers that read members
    themselves (rather than extracting) should call this first.
    """
    infos = zf.infolist()
    if len(infos) > max_entries:
        raise HTTPException(
            status_code=400,
            detail=f"archive has too many entries ({len(infos)} > {max_entries})",
        )
    total_uncompressed = 0
    total_compressed = 0
    for info in infos:
        total_uncompressed += info.file_size
        total_compressed += info.compress_size
        if total_uncompressed > max_uncompressed:
            raise HTTPException(
                status_code=400,
                detail=(
                    "archive expands to more than "
                    f"{max_uncompressed // (1024*1024)} MB"
                ),
            )
        # Per-entry ratio guard catches a single hyper-compressed member even
        # when the total is modest.
        if info.compress_size > 0 and info.file_size / info.compress_size > max_ratio:
            raise HTTPException(
                status_code=400,
                detail=f"archive entry compression ratio exceeds {max_ratio}:1",
            )
    if total_compressed > 0 and total_uncompressed / total_compressed > max_ratio:
        raise HTTPException(
            status_code=400,
            detail=f"archive compression ratio exceeds {max_ratio}:1",
        )


def _safe_extract_zip(
    zf,
    dest_dir: Path,
    *,
    max_uncompressed: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_ratio: int = MAX_ZIP_COMPRESSION_RATIO,
) -> int:
    """Extract every member under dest_dir, enforcing size and path safety.

    Refuses path traversal, absolute paths and symlinks, and stops the moment
    the running total of extracted bytes would exceed the ceiling — so a bomb
    whose declared sizes lie is still bounded by what actually lands on disk.
    Returns the total bytes written.
    """
    import stat as _stat

    _check_zip_bounds(zf, max_uncompressed=max_uncompressed,
                       max_entries=max_entries, max_ratio=max_ratio)
    dest_resolved = dest_dir.resolve()
    written = 0
    for info in zf.infolist():
        # Symlinks in a zip are an escape primitive; refuse them outright.
        mode = info.external_attr >> 16
        if _stat.S_ISLNK(mode):
            raise HTTPException(status_code=400,
                                detail=f"archive contains a symlink: {info.filename}")
        target = (dest_dir / info.filename).resolve()
        if not target.is_relative_to(dest_resolved):
            raise HTTPException(status_code=400,
                                detail=f"unsafe archive entry: {info.filename}")
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, open(target, "wb") as dst:
            while True:
                chunk = src.read(262144)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_uncompressed:
                    dst.close()
                    target.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "archive expands to more than "
                            f"{max_uncompressed // (1024*1024)} MB"
                        ),
                    )
                dst.write(chunk)
    return written


# ---------------------------------------------------------------------------
# Public aliases — routers and other callers should use the un-underscored
# names. The underscored variants remain as the canonical definitions so
# in-module references and ``app.main.__getattr__`` lookups keep working.
# ---------------------------------------------------------------------------
sanitize_filename = _sanitize_filename
safe_child = _safe_child
safe_dir = _safe_dir
read_upload = _read_upload
stream_upload_to_disk = _stream_upload_to_disk
check_zip_bounds = _check_zip_bounds
safe_extract_zip = _safe_extract_zip
# evaluate_request_guard / is_allowed_host are already module-level.



# ---------------------------------------------------------------------------
# CSRF + DNS-rebinding guard. CORS restricts reading a response, not sending a
# request, so a tokenless loopback bind must still reject cross-origin state
# changes and rebound Host headers. Pure logic lives in evaluate_request_guard
# so the decision table is unit-testable without a server.
# ---------------------------------------------------------------------------
import hashlib as _hashlib
import hmac as _hmac
import os as _os
from urllib.parse import urlsplit as _urlsplit

_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", ""})
_MUTATING_METHODS = frozenset({"POST", "PUT", "DELETE", "PATCH"})

#: Name of the browser session cookie issued by POST /api/v1/auth/session.
SESSION_COOKIE_NAME = "seg_session"
_SESSION_DERIVATION = b"seg-studio session cookie v1"


#: Headers a proxy adds when it relays someone else's request. Their presence
#: means the loopback peer is a front door, not the user's own browser.
_FORWARDING_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")

_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def secrets_equal(supplied: str, expected: str) -> bool:
    """Constant-time comparison of two credentials.

    hmac.compare_digest refuses str arguments containing non-ASCII and raises
    TypeError, which in middleware turns a wrong password into a 500 instead of
    a 401 -- and tells the caller their guess was unusual. Comparing the UTF-8
    bytes keeps the timing property and treats every input as simply wrong.
    """
    # surrogatepass: JSON can carry a lone surrogate ("\ud800"), which plain
    # UTF-8 refuses to encode -- a 500 again, by way of /auth/session.
    return _hmac.compare_digest(supplied.encode("utf-8", "surrogatepass"),
                                expected.encode("utf-8", "surrogatepass"))


def route_path(scope) -> str:
    """The request path as the routes match it: without the root path in front.

    Started with --root-path (behind a proxy that mounts the app under a
    prefix), uvicorn puts the prefix in front of every path, and the router
    takes it off again before matching. Judged on the path with the prefix,
    /x/api/v1/projects started with no guarded prefix, and every route was
    reached with no token, no Origin check and no Host check.
    """
    path = scope.get("path", "") or ""
    prefix = scope.get("root_path", "") or ""
    if prefix and path.startswith(prefix) and (len(path) == len(prefix) or path[len(prefix)] == "/"):
        path = path[len(prefix):]
    return path or "/"


def is_same_origin(origin_header: str, host_header: str) -> bool:
    """True when a browser request did not come from another site.

    An absent Origin means a same-origin GET or a non-browser client; both are
    fine. A present one must be the exact origin being served -- host AND port.

    Deliberately stricter than the CSRF check in evaluate_request_guard, which
    also accepts anything named in SEG_ALLOWED_HOSTS and compares that entry by
    hostname only. That is the right latitude for "may this request change
    state", because the operator listed those names. It is the wrong latitude
    for handing out the shared secret: an allow-listed name matches on any
    port, so a page on a different port of the same machine would qualify, and
    whoever reads the token can then replay it as X-API-Token from anywhere on
    the network.
    """
    origin = (origin_header or "").strip()
    if not origin:
        return True
    origin_netloc = _urlsplit(origin).netloc.lower()
    return bool(origin_netloc) and origin_netloc == (host_header or "").strip().lower()


def is_local_peer(client_host: str | None, forwarding_headers: Iterable[str] = ()) -> bool:
    """True when the TCP peer is this machine and nothing relayed the request.

    Unlike the Host header, the peer address cannot be forged by the client, so
    this survives a bind to 0.0.0.0: a LAN caller claiming ``Host: localhost``
    still connects from its own address. Any forwarding header disqualifies the
    peer, because a reverse proxy on this host also connects from loopback and
    the request behind it is not local at all.
    """
    if not client_host:
        return False
    if any(h.lower() in _FORWARDING_HEADERS for h in forwarding_headers):
        return False
    return client_host.strip().strip("[]") in _LOOPBACK_PEERS


def session_cookie_value(configured_token: str) -> str:
    """The cookie value that proves knowledge of ``configured_token``.

    A hash rather than the token itself, so the secret never appears in a
    browser's cookie jar, a proxy log, or an HAR export. It is derived
    deterministically so sessions survive a server restart — there is no
    server-side session store to keep in sync.
    """
    if not configured_token:
        return ""
    return _hmac.new(_SESSION_DERIVATION, configured_token.encode("utf-8"), _hashlib.sha256).hexdigest()


def _hostname_only(netloc: str) -> str:
    """Lowercase hostname (no port) from a Host header or an Origin netloc."""
    s = (netloc or "").strip().lower()
    if "://" in s:
        s = _urlsplit(s).netloc
    if s.startswith("["):  # bracketed IPv6, e.g. [::1]:8002
        return s[: s.index("]") + 1] if "]" in s else s
    return s.rsplit(":", 1)[0] if ":" in s else s


def _extra_allowed_hosts() -> frozenset[str]:
    raw = _os.getenv("SEG_ALLOWED_HOSTS", "")
    return frozenset(h.strip().lower() for h in raw.split(",") if h.strip())


def is_allowed_host(host_header: str) -> bool:
    """True when the Host header is loopback or an explicitly allowed name.

    A DNS-rebinding request arrives with the attacker's domain in Host, which
    is neither loopback nor allow-listed, so it is rejected.
    """
    h = _hostname_only(host_header)
    return h in _LOOPBACK_HOSTNAMES or h in _extra_allowed_hosts()


def _origin_matches_host(origin_header: str, host_header: str) -> bool:
    """True when the request's Origin is the same origin as its Host (or allowed)."""
    origin_netloc = _urlsplit((origin_header or "").strip()).netloc.lower()
    if not origin_netloc:
        return False
    if origin_netloc == (host_header or "").strip().lower():
        return True
    return _hostname_only(origin_netloc) in _extra_allowed_hosts()


def evaluate_request_guard(
    *,
    method: str,
    host_header: str,
    origin_header: str,
    supplied_token: str,
    configured_token: str,
    supplied_cookie: str = "",
    local_peer: bool = False,
) -> tuple[str, str]:
    """Decide a guarded request: returns (verdict, reason).

    verdict is one of "allow", "unauthorized" (401), "forbidden" (403). The
    caller is responsible for only invoking this on guarded paths.
    """
    m = (method or "GET").upper()
    if m == "OPTIONS":
        return "allow", ""
    if configured_token:
        if supplied_token and secrets_equal(supplied_token, configured_token):
            return "allow", ""
        if supplied_cookie and secrets_equal(supplied_cookie, session_cookie_value(configured_token)):
            # A session cookie is an *ambient* credential: the browser attaches
            # it to any request aimed at this origin, including one triggered by
            # another site. So the CSRF check that guards the tokenless bind
            # applies here too. The DNS-rebinding host allowlist deliberately
            # does not: cookies are scoped to the hostname the user actually
            # browsed to, so a rebound attacker origin is never sent this cookie
            # to begin with, and requiring loopback here would break the LAN
            # deployment this cookie exists to serve.
            if m in _MUTATING_METHODS and origin_header and not _origin_matches_host(origin_header, host_header):
                return "forbidden", "Cross-origin request rejected (CSRF protection)."
            return "allow", ""
        if not local_peer:
            return "unauthorized", "Missing or invalid X-API-Token header."
        # A request from this machine itself. The token exists to authenticate
        # the *network*, and this peer is not on it: binding to 0.0.0.0 should
        # not make the operator's own browser log in to their own desktop app.
        # Falling through applies exactly the rules that protect the default
        # loopback install, so this is no weaker than a local-only deployment.
    # Tokenless (or a local peer on a token-protected server): only defensible
    # for a loopback, same-origin browser client.
    #
    # "Loopback" has to mean the peer, not the Host header. The header is
    # written by the caller, so a LAN client can send `Host: localhost` and
    # satisfy is_allowed_host from anywhere on the network. The startup gate
    # that is supposed to stop a tokenless off-box bind resolves the interface
    # from SEG_HOST and the persisted lan_access flag, so it never sees
    # `uvicorn --host 0.0.0.0` and does not fire for it. That left one
    # unauthenticated path onto the whole API, reachable by anything that could
    # open the port.
    #
    # Every deployment that legitimately serves the network already carries a
    # token: SEG_HOST and the lan_access flag both route through the startup
    # gate, which refuses to start without one. So a tokenless server reaching
    # this point is local-only by definition, and saying so costs nothing.
    if not local_peer:
        return "unauthorized", (
            "This server has no API token configured, so it serves only "
            "clients on the machine it runs on. Set SEG_API_TOKEN to allow "
            "access over the network."
        )
    if not is_allowed_host(host_header):
        return "forbidden", "Host header not allowed (possible DNS rebinding)."
    if m in _MUTATING_METHODS and origin_header and not _origin_matches_host(origin_header, host_header):
        return "forbidden", "Cross-origin request rejected (CSRF protection)."
    return "allow", ""


def _session_cookie_from_header(cookie_header: str) -> str:
    """Extract the session cookie from a raw ``Cookie:`` header value.

    Starlette parses cookies for HTTP requests, but a WebSocket handshake is
    judged in raw-ASGI territory where only the byte headers are available.
    """
    for part in (cookie_header or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == SESSION_COOKIE_NAME:
            return value.strip()
    return ""


class WebSocketTokenGate:
    """Reject unauthenticated WebSocket handshakes when a shared token is set.

    Starlette's ``@app.middleware("http")`` only sees HTTP scopes, so the
    ``X-API-Token`` check for the REST surface never fires for WebSocket
    connects. This pure-ASGI middleware closes guarded WebSocket handshakes
    with code 4401 unless the client supplies the token via an
    ``X-API-Token`` header or an ``api_token`` query parameter (browsers
    cannot set custom headers on WebSocket connections).
    """

    def __init__(self, app, token: str = "", guard: Callable[[str], bool] | None = None):
        self.app = app
        self.token = token
        self.guard = guard or (lambda _path: False)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket" and self.guard(route_path(scope)):
            headers = {k: v for k, v in (scope.get("headers") or [])}
            supplied = headers.get(b"x-api-token", b"").decode("latin-1")
            if not supplied:
                query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
                supplied = (query.get("api_token") or [""])[0]
            origin = headers.get(b"origin", b"").decode("latin-1")
            host = headers.get(b"host", b"").decode("latin-1")
            cookie = _session_cookie_from_header(headers.get(b"cookie", b"").decode("latin-1"))
            peer = (scope.get("client") or ("", 0))[0]
            local = is_local_peer(peer, [k.decode("latin-1") for k in headers])
            # A WS handshake changes/streams state, so judge it like a mutating
            # request: browsers always send Origin on WS, so the same-origin
            # check is reliable for the tokenless case.
            verdict, _reason = evaluate_request_guard(
                method="POST", host_header=host, origin_header=origin,
                supplied_token=supplied, configured_token=self.token,
                supplied_cookie=cookie, local_peer=local,
            )
            if verdict != "allow":
                await receive()  # consume the websocket.connect event
                await send({"type": "websocket.close", "code": 4401})
                return
        await self.app(scope, receive, send)
