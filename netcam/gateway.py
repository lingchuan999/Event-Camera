"""EventCamera Phase 5.0 gateway: the only externally reachable process.

Standard library only. Responsibilities (INTERFACE.md sections 1-7):

* terminate authentication and role checks (viewer / admin)
* reverse-proxy the loopback-only vision backend so no client can reach it directly
* relay the MJPEG stream with per-frame headers, enforcing device revocation mid-stream
* expose /api/v1/health and /api/v1/status with the agreed field names and clocks
* write access / auth / client-session / health JSON Lines logs with credentials redacted

The backend is expected to listen on 127.0.0.1 only; this process never opens a public
listener by itself and must be published through a controlled entry point (Tailscale
Serve or equivalent), never as a bare public port.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from netcam.registration import register
from netcam.auth import (  # noqa: E402
    ROLE_ADMIN,
    ROLE_VIEWER,
    JsonlLog,
    SessionStore,
    UserStore,
    mono_now,
    redact_query,
    redact_url,
    unix_now,
)
from netcam.logrotate import RotatingJsonlLog  # noqa: E402
from netcam.evidence import (  # noqa: E402
    MAX_BODY_BYTES,
    SCHEMA_REVISION,
    E2eImportStore,
    EvidenceIntake,
    Rejected,
    TerminalRegistry,
    new_clock_id,
    new_connection_id,
)

GATEWAY_VERSION = "5.0.0"
INTERFACE_VERSION = 1
SESSION_COOKIE = "ec_session"

# Backend paths the gateway is willing to proxy, mapped to the minimum role required.
# Anything not listed is refused, so a client cannot reach an unexpected backend route.
READ_ROUTES = {
    "/api/stats": ROLE_VIEWER,
    "/api/alerts": ROLE_VIEWER,
    "/api/object_tracks": ROLE_VIEWER,
    "/api/object_events": ROLE_VIEWER,
    "/snapshots/": ROLE_VIEWER,
    "/clips/": ROLE_VIEWER,
    "/stream": ROLE_VIEWER,
    "/evidence": ROLE_VIEWER,
}
WRITE_ROUTES = {
    "/api/config": ROLE_ADMIN,
}

# Frame headers relayed verbatim from the backend to the browser, as
# (lowercase incoming name, canonical outgoing name). Names are fixed by INTERFACE.md.
RELAYED_FRAME_HEADERS = (
    ("content-type", "Content-Type"),
    ("x-event", "X-Event"),
    ("x-shape", "X-Shape"),
    ("x-frame-seq", "X-Frame-Seq"),
    ("x-preview-seq", "X-Preview-Seq"),
    ("x-frame-unix", "X-Frame-Unix"),
    ("x-frame-mono", "X-Frame-Mono"),
    ("x-source-state", "X-Source-State"),
    ("x-ai-state", "X-AI-State"),
    ("x-frame-fresh", "X-Frame-Fresh"),
    # Phase 5.0-R4: tier and real output geometry from the same published snapshot.
    ("x-stream-tier", "X-Stream-Tier"),
    ("x-frame-width", "X-Frame-Width"),
    ("x-frame-height", "X-Frame-Height"),
    ("x-layout", "X-Layout"),
)

#: Gateway tier paths -> (tier label, loopback backend stream path). R3 clients
#: used /api/v1/stream/raw and /live; R4 adds /sd and keeps legacy /stream as live.
STREAM_PATH_MAP = {
    "/api/v1/stream/raw": ("raw", "/stream/raw"),
    "/api/v1/stream/sd": ("sd", "/stream/sd"),
    "/api/v1/stream/live": ("live", "/stream/live"),
    "/stream/raw": ("raw", "/stream/raw"),
    "/stream/sd": ("sd", "/stream/sd"),
    "/stream/live": ("live", "/stream/live"),
    "/stream": ("live", "/stream/live"),
}

SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def path_is_safe(path: str) -> bool:
    """Reject any traversal attempt before a path is matched or proxied.

    Checked on both the raw and the percent-decoded form, because a client can hide
    ".." behind %2e%2e%2f. The vision backend also validates its own file names, but the
    gateway must not forward a traversal path in the first place.
    """
    if not path or "\x00" in path or "\\" in path:
        return False
    for candidate in (path, urllib.parse.unquote(path)):
        if ".." in candidate:
            return False
        if candidate.startswith("//"):
            return False
    return True


def route_matches(path: str, prefix: str) -> bool:
    """Exact match, or a real sub-path; '/api/statsfoo' must not match '/api/stats'."""
    if path == prefix:
        return True
    if prefix.endswith("/"):
        return path.startswith(prefix)
    return path.startswith(prefix + "/")


class BackendUnavailable(RuntimeError):
    pass


class Backend:
    """Thin loopback HTTP client for the vision backend."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout

    def request(self, method: str, path: str, body: bytes | None = None,
                headers: dict | None = None, timeout: float | None = None):
        conn = http.client.HTTPConnection(self.host, self.port,
                                          timeout=timeout if timeout is not None else self.timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp, conn
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            raise BackendUnavailable(str(exc)) from exc

    def get_json(self, path: str, timeout: float | None = None) -> dict:
        resp, conn = self.request("GET", path, timeout=timeout)
        try:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
        finally:
            conn.close()

    def reachable(self) -> bool:
        try:
            self.get_json("/api/stats", timeout=1.5)
            return True
        except (BackendUnavailable, ValueError, OSError):
            return False


class GatewayState:
    def __init__(self, args):
        self.args = args
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # JSON Lines logs rotate at 64 MiB and keep 7 compressed generations
        # (INTERFACE.md section 6.1); the active file is never deleted.
        mk = lambda name: RotatingJsonlLog(self.log_dir / name)  # noqa: E731
        self.access_log = mk("access.jsonl")
        self.auth_log = mk("auth.jsonl")
        self.session_log = mk("client_sessions.jsonl")
        self.health_log = mk("health.jsonl")
        self.stream_log = mk("stream_events.jsonl")
        self.users = UserStore(Path(args.users))
        self.sessions = SessionStore(self.users, self.auth_log)
        self.backend = Backend(args.backend_host, args.backend_port)
        self.started_unix = unix_now()
        self.started_mono = mono_now()
        self.recording = None  # set by the recorder module when enabled
        self._health_lock = threading.Lock()
        self._stop = threading.Event()
        # Tracked so a state change is logged once, not on every poll.
        self._last_ai_state = None
        self._last_stream_state = None

        # Phase 5.0-R1 client evidence (INTERFACE-R1.md).
        # gateway_clock_id changes on every restart, which is what stops a verifier from
        # splicing records across a restart into one continuous run.
        self.run_id = args.run_id or ("run_" + secrets.token_hex(8))
        self.candidate_sha = args.candidate_sha or _git_commit()
        self.scenario = args.scenario
        self.gateway_clock_id = new_clock_id()
        self.registry_log = mk("test_registry.jsonl")
        # Client evidence shares client_sessions.jsonl with the proxy-side records
        # (INTERFACE-R1.md section 4.1). Reuse the same rotating logger object so two
        # handles cannot race on rotation of the same file.
        self.evidence_log = self.session_log
        self.reject_log = mk("test_rejects.jsonl")
        self.network_log = mk("test_network_evidence.jsonl")
        self.e2e_log = mk("test_e2e_import.jsonl")
        self.registry = TerminalRegistry(
            self.log_dir / "test_terminals.json", self.registry_log,
            self.run_id, self.candidate_sha, self.scenario, self.gateway_clock_id)
        self.intake = EvidenceIntake(
            self.registry, self.evidence_log, self.reject_log,
            self.run_id, self.candidate_sha, self.scenario, self.gateway_clock_id)
        self.e2e_store = E2eImportStore(
            self.e2e_log, self.reject_log,
            self.run_id, self.candidate_sha, self.scenario, self.gateway_clock_id)

    def stop(self):
        self._stop.set()

    # -- health snapshot ---------------------------------------------------
    def backend_stats(self) -> dict:
        try:
            return self.backend.get_json("/api/stats", timeout=2.0)
        except (BackendUnavailable, ValueError):
            return {}

    def snapshot(self) -> dict:
        stats = self.backend_stats()
        reachable = bool(stats)
        stream_state = stats.get("stream_state", "offline") if reachable else "offline"
        ai_state = ("online" if stats.get("ai_online") else "offline") if reachable else "offline"
        now_mono = mono_now()
        recording = self.recording.status() if self.recording else {
            "enabled": False, "state": "disabled", "segments": 0,
            "used_bytes": 0, "quota_bytes": 0, "retention_days": 0,
            # Disk headroom is still worth reporting even when recording is off, so a
            # health probe can spot a filling disk before recording is enabled.
            "free_bytes": _disk_free(self.log_dir), "low_space": False,
        }
        return {
            "now_unix": unix_now(),
            "now_mono": now_mono,
            "camera": {
                "source_kind": stats.get("source_kind", "none"),
                "protocol": stats.get("source_protocol", ""),
                "codec": "h264" if stats.get("source_kind") == "rtsp" else "",
                "width": stats.get("width", 0),
                "height": stats.get("height", 0),
                "source_fps": stats.get("source_fps", 0.0),
                "state": stream_state,
                "last_frame_unix": stats.get("last_source_frame_unix", 0.0),
                "last_frame_mono": stats.get("last_source_frame_mono", 0.0),
                "reconnect_attempts": stats.get("reconnect_attempts", 0),
                "reconnect_successes": stats.get("reconnect_successes", 0),
                "stream_uptime_mono": stats.get("stream_uptime_mono", 0.0),
            },
            "pipeline": {
                # Camera input, AI processing and web playback are reported separately;
                # a 25 FPS camera must never be used to claim a 30 FPS metric.
                "capture_fps": stats.get("capture_fps", 0.0),
                "process_fps": stats.get("fps", 0.0),
                "web_fps": stats.get("encoded_fps", 0.0),
                "decode_fails": stats.get("decode_fails", 0),
                "det_ms": stats.get("det_ms", 0.0),
                "ai_state": ai_state,
                "ai_last_ok_unix": 0.0,
            },
            "stream": {
                "frame_seq": stats.get("source_frame_seq", 0),
                "last_publish_unix": stats.get("last_source_frame_unix", 0.0),
                "last_publish_mono": stats.get("last_source_frame_mono", 0.0),
                "active_clients": sum(d.get("stream_connections", 0)
                                      for d in self.sessions.devices()),
                "encoded_fps": stats.get("encoded_fps", 0.0),
            },
            "recording": recording,
            "sessions": {
                "active": self.sessions.active_count(),
                "devices": self.sessions.devices(),
            },
            "_reachable": reachable,
            "_stream_state": stream_state,
            "_ai_state": ai_state,
        }

    def health(self) -> dict:
        snap = self.snapshot()
        reachable = snap.pop("_reachable")
        stream_state = snap.pop("_stream_state")
        ai_state = snap.pop("_ai_state")
        if not reachable:
            status = "degraded"
        elif stream_state != "online":
            status = "degraded"
        else:
            status = "ok"
        return {
            "status": status,
            "gateway_version": GATEWAY_VERSION,
            "interface_version": INTERFACE_VERSION,
            "now_unix": unix_now(),
            "uptime_mono": round(mono_now() - self.started_mono, 6),
            "backend_reachable": reachable,
            "stream_state": stream_state,
            "ai_state": ai_state,
        }

    def health_loop(self, interval_s: float):
        while not self._stop.wait(interval_s):
            try:
                snap = self.snapshot()
                stats = {}
                try:
                    with open("/proc/meminfo", encoding="utf-8") as f:
                        for line in f:
                            if line.startswith("MemTotal:"):
                                stats["ram_total_mib"] = int(line.split()[1]) // 1024
                            elif line.startswith("MemAvailable:"):
                                stats["ram_avail_mib"] = int(line.split()[1]) // 1024
                except OSError:
                    pass
                self.health_log.emit(
                    "health",
                    stream_state=snap["_stream_state"],
                    ai_state=snap["_ai_state"],
                    frame_seq=snap["stream"]["frame_seq"],
                    web_fps=snap["stream"]["encoded_fps"],
                    process_fps=snap["pipeline"]["process_fps"],
                    source_fps=snap["camera"]["source_fps"],
                    active_clients=snap["stream"]["active_clients"],
                    free_bytes=snap["recording"].get("free_bytes", 0),
                    used_bytes=snap["recording"].get("used_bytes", 0),
                    **stats,
                )
                self._emit_state_changes(snap)
            except Exception:
                continue

    def _emit_state_changes(self, snap: dict):
        """Publish ai_online / ai_offline transitions (INTERFACE.md section 4.2).

        A transition is logged once per change. Video keeps playing regardless, so the
        console must be able to show "AI offline" truthfully.
        """
        ai_state = snap["_ai_state"]
        if ai_state != self._last_ai_state:
            previous = self._last_ai_state
            self._last_ai_state = ai_state
            if previous is not None:
                event = "ai_online" if ai_state == "online" else "ai_offline"
                self.stream_log.emit(event, reason="state_change",
                                     previous=previous, current=ai_state)
        stream_state = snap["_stream_state"]
        if stream_state != self._last_stream_state:
            previous = self._last_stream_state
            self._last_stream_state = stream_state
            if previous is not None:
                self.stream_log.emit("gateway_stream_state", reason="state_change",
                                     previous=previous, current=stream_state)


def _disk_free(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def _git_commit() -> str:
    """Best-effort build identifier: git SHA, then the deploy manifest, else unknown."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL, timeout=3)
        sha = out.decode().strip()
        if sha:
            return sha
    except Exception:
        pass
    manifest = root / "deploy_manifest.json"
    if manifest.is_file():
        try:
            return str(json.loads(manifest.read_text(encoding="utf-8")).get("git_commit", "unknown"))
        except Exception:
            pass
    return "unknown"


def classify_client(user_agent: str) -> str:
    ua = (user_agent or "").lower()
    if any(k in ua for k in ("iphone", "android", "ipad", "mobile")):
        return "mobile"
    if ua:
        return "desktop"
    return "unknown"


def make_handler(state: GatewayState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"EventCameraGateway/{GATEWAY_VERSION}"

        # -- helpers -------------------------------------------------------
        def log_message(self, fmt, *args):  # silence stderr access logging
            return

        def _request_id(self) -> str:
            return "req_" + secrets.token_hex(6)

        def _send_json(self, status: int, payload: dict, extra_headers: dict | None = None):
            body = b"" if status == 204 else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            if status != 204:
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _error(self, status: int, code: str, message: str):
            self._send_json(status, {
                "error": code, "message": message, "status": status,
                "request_id": self._request_id(), "now_unix": unix_now(),
            })

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return b""
            if length > 1 << 20:
                raise ValueError("request body too large")
            return self.rfile.read(length)

        def _session_cookie(self) -> str:
            raw = self.headers.get("Cookie", "")
            for part in raw.split(";"):
                name, _, value = part.strip().partition("=")
                if name == SESSION_COOKIE:
                    return value
            return ""

        def _authenticate(self, *, page=False):
            """Return the session, or None after sending a 401.

            Only the HttpOnly cookie and an explicit Authorization header are accepted;
            a token in the query string is refused outright.
            """
            token = self._session_cookie()
            if not token:
                auth_header = self.headers.get("Authorization", "")
                if auth_header.lower().startswith("bearer "):
                    token = auth_header[7:].strip()
            if page and (not token or not state.sessions.resolve(token)):
                self.send_response(303)
                self.send_header("Location", "/login.html")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if not token:
                self._error(401, "unauthorized", "authentication required")
                return None
            session = state.sessions.resolve(token)
            if session is None:
                self._error(401, "unauthorized", "session expired or device revoked")
                return None
            session.client_kind = classify_client(self.headers.get("User-Agent", ""))
            return session

        def _audit(self, session, status: int, started_mono: float, bytes_out: int = 0):
            state.access_log.emit(
                "access",
                request_id=self._request_id(),
                method=self.command,
                path=redact_query(self.path),
                status=status,
                role=session.role if session else "anonymous",
                device_id=session.device_id if session else None,
                client_ip=self.client_address[0],
                duration_mono=round(mono_now() - started_mono, 6),
                bytes_out=bytes_out,
                user_agent_kind=classify_client(self.headers.get("User-Agent", "")),
            )

        def _require_role(self, session, role: str) -> bool:
            if role == ROLE_ADMIN and session.role != ROLE_ADMIN:
                self._error(403, "forbidden", "administrator role required")
                return False
            return True

        def _backend_path_allowed(self, path: str, write: bool) -> str | None:
            if not path_is_safe(path):
                return None
            table = WRITE_ROUTES if write else READ_ROUTES
            for prefix, role in table.items():
                if route_matches(path, prefix):
                    return role
            return None

        # -- routing -------------------------------------------------------
        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def _dispatch(self, method: str):
            started = mono_now()
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            session = None
            status = 200
            try:
                if not path_is_safe(path):
                    self._error(404, "not_found", "invalid path")
                    self._audit(None, 404, started)
                    return
                if path == "/api/v1/health" and method == "GET":
                    self._send_json(200, state.health())
                    self._audit(None, 200, started)
                    return
                if path == "/register.html" and method == "GET":
                    self._serve_page("register.html", started, require_auth=False)
                    return
                if path == "/api/v1/auth/register" and method == "POST":
                    self._register_viewer(started)
                    return
                if path == "/api/v1/auth/login" and method == "POST":
                    self._handle_login(started)
                    return
                if path == "/" or path == "/index.html":
                    self._serve_page("watch.html", started, require_auth=True)
                    return
                if path == "/accept.html":
                    self._serve_page("accept.html", started, require_auth=True)
                    return
                if path == "/login.html":
                    self._serve_page("login.html", started, require_auth=False)
                    return
                if path.startswith("/static/"):
                    self._serve_static(path[len("/static/"):], started)
                    return

                session = self._authenticate()
                if session is None:
                    status = 401
                    self._audit(None, status, started)
                    return

                if path == "/api/v1/status" and method == "GET":
                    snap = state.snapshot()
                    snap.pop("_reachable", None)
                    snap.pop("_stream_state", None)
                    snap.pop("_ai_state", None)
                    self._send_json(200, snap)
                    self._audit(session, 200, started)
                    return
                if path == "/api/v1/auth/logout" and method == "POST":
                    state.sessions.logout(session.session_id)
                    self._send_json(204, {}, {"Set-Cookie": self._clear_cookie()})
                    self._audit(session, 204, started)
                    return
                if path.startswith("/api/v1/test/"):
                    self._handle_test(path, method, session, started)
                    return
                if path in STREAM_PATH_MAP:
                    tier, backend_stream = STREAM_PATH_MAP[path]
                    self._proxy_stream(backend_stream, session, started, tier=tier)
                    return
                if path.startswith("/api/v1/alerts"):
                    self._proxy_json("/api/alerts", session, started)
                    return
                if path == "/api/v1/object_tracks" and method == "GET":
                    self._proxy_json("/api/object_tracks", session, started)
                    return
                if path == "/api/v1/object_events" and method == "GET":
                    self._proxy_json("/api/object_events", session, started)
                    return
                if path == "/api/v1/object_select" and method == "POST":
                    self._proxy_object_select(session, started)
                    return
                if path.startswith("/api/v1/admin/"):
                    if not self._require_role(session, ROLE_ADMIN):
                        self._audit(session, 403, started)
                        return
                    self._handle_admin(path, method, session, started)
                    return
                if path.startswith("/api/v1/"):
                    self._error(404, "not_found", "unknown endpoint")
                    self._audit(session, 404, started)
                    return

                # Backend proxy for the remaining legacy routes.
                backend_path = path
                role = self._backend_path_allowed(backend_path, write=False)
                if role is None:
                    self._error(404, "not_found", "unknown endpoint")
                    self._audit(session, 404, started)
                    return
                if not self._require_role(session, role):
                    self._audit(session, 403, started)
                    return
                if path in STREAM_PATH_MAP:
                    tier, backend_stream = STREAM_PATH_MAP[path]
                    self._proxy_stream(backend_stream, session, started, tier=tier)
                    return
                self._proxy_passthrough(backend_path, session, started)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:  # never leak internals to a client
                try:
                    self._error(500, "internal", "internal error")
                except Exception:
                    pass
                state.access_log.emit("gateway_error", path=redact_query(self.path),
                                      error=f"{type(exc).__name__}: {exc}")
                self._audit(session, 500, started)

        # -- handlers ------------------------------------------------------
        def _register_viewer(self, started):
            self.close_connection = True
            if (self.headers.get_content_type() != "application/json"
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"
                    or self.headers.get("Transfer-Encoding")):
                self._error(403, "forbidden", "请从监控注册页提交。")
                return
            try:
                if not 0 < int(self.headers.get("Content-Length", 0)) <= 4096:
                    raise ValueError
                body = json.loads(self._read_body())
            except (ValueError, RecursionError):
                self._error(400, "bad_request", "注册请求格式错误。")
                return
            try:
                register(state.users.path, body)
            except (ValueError, UnicodeError) as error:
                self._error(400, "registration_failed", str(error) if type(error) is ValueError
                            else "注册信息格式错误。")
                self._audit(None, 400, started)
                return
            self._send_json(201, {"registered": True})
            self._audit(None, 201, started)

        def _handle_login(self, started: float):
            try:
                body = json.loads(self._read_body() or b"{}")
            except (ValueError, UnicodeDecodeError):
                self._error(400, "bad_request", "invalid JSON body")
                self._audit(None, 400, started)
                return
            username = str(body.get("username", ""))
            password = str(body.get("password", ""))
            device_name = str(body.get("device_name", ""))[:64] or "unnamed-device"
            state.users.reload()  # The LAN and private gateways share an atomic user file.
            session = state.sessions.login(username, password, device_name,
                                           client_ip=self.client_address[0])
            if session is None:
                self._error(401, "unauthorized", "invalid credentials")
                self._audit(None, 401, started)
                return
            session.client_kind = classify_client(self.headers.get("User-Agent", ""))
            cookie = (f"{SESSION_COOKIE}={session.session_id}; HttpOnly; Secure; "
                      f"SameSite=Lax; Path=/; Max-Age={12 * 3600}")
            self._send_json(200, {
                "session_id": session.session_id,
                "device_id": session.device_id,
                "role": session.role,
                "expires_unix": round(unix_now() + 12 * 3600, 6),
            }, {"Set-Cookie": cookie})
            self._audit(session, 200, started)

        @staticmethod
        def _clear_cookie() -> str:
            return f"{SESSION_COOKIE}=; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=0"

        def _handle_admin(self, path: str, method: str, session, started: float):
            if path == "/api/v1/admin/devices" and method == "GET":
                self._send_json(200, {"devices": state.sessions.devices()})
                self._audit(session, 200, started)
                return
            m = re.fullmatch(r"/api/v1/admin/devices/([A-Za-z0-9_]+)/revoke", path)
            if m and method == "POST":
                device_id = m.group(1)
                state.sessions.revoke_device(device_id, by_username=session.username,
                                              reason="manual")
                self._send_json(204, {})
                self._audit(session, 204, started)
                return
            if path == "/api/v1/admin/config":
                if method == "GET":
                    stats = state.backend_stats()
                    self._send_json(200, {"config": stats})
                    self._audit(session, 200, started)
                    return
                if method == "POST":
                    self._proxy_config_write(session, started)
                    return
            if path == "/api/v1/admin/recording":
                if method == "GET":
                    rec = state.recording.status() if state.recording else {"enabled": False}
                    self._send_json(200, rec)
                    self._audit(session, 200, started)
                    return
            self._error(404, "not_found", "unknown admin endpoint")
            self._audit(session, 404, started)

        # -- Phase 5.0-R1 client evidence (INTERFACE-R1.md) -----------------
        def _read_json_body(self, started: float, session):
            try:
                raw = self._read_body()
            except ValueError:
                self._error(413, "payload_too_large", "request body too large")
                self._audit(session, 413, started)
                return None
            if len(raw) > MAX_BODY_BYTES:
                self._error(413, "payload_too_large", "request body too large")
                self._audit(session, 413, started)
                return None
            try:
                return json.loads(raw or b"{}")
            except (ValueError, UnicodeDecodeError):
                self._error(400, "bad_request", "invalid JSON body")
                self._audit(session, 400, started)
                return None

        def _handle_test(self, path: str, method: str, session, started: float):
            try:
                if path == "/api/v1/test/registry":
                    if method == "GET":
                        self._send_json(200, {"terminals": state.registry.list_public()})
                        self._audit(session, 200, started)
                        return
                    if not self._require_role(session, ROLE_ADMIN):
                        self._audit(session, 403, started)
                        return
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    result = state.registry.register(
                        str(body.get("terminal_id", "")),
                        str(body.get("expected_kind", "")),
                        str(body.get("expected_network", "")),
                        str(body.get("verification_method", "none")),
                        body.get("verification_ref"),
                        body.get("verified_unix"),
                        session.username)
                    self._send_json(200, result)
                    self._audit(session, 200, started)
                    return

                if path == "/api/v1/test/enroll" and method == "POST":
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    if session.terminal_id is not None:
                        self._error(409, "conflict", "session already enrolled a terminal")
                        self._audit(session, 409, started)
                        return
                    terminal_id = str(body.get("terminal_id", ""))
                    code = str(body.get("terminal_code", ""))
                    if not state.registry.verify_code(terminal_id, code):
                        # The code is never echoed back and never logged.
                        state.reject_log.emit("enroll_rejected", terminal_id=terminal_id,
                                              reason="bad_code")
                        self._error(403, "forbidden", "invalid terminal code")
                        self._audit(session, 403, started)
                        return
                    session.terminal_id = terminal_id
                    state.registry_log.emit(
                        "terminal_enrolled", schema_revision=SCHEMA_REVISION,
                        run_id=state.run_id, candidate_sha=state.candidate_sha,
                        scenario=state.scenario, gateway_clock_id=state.gateway_clock_id,
                        terminal_id=terminal_id, username=session.username)
                    self._send_json(200, {"terminal_id": terminal_id,
                                          "bound_unix": unix_now()})
                    self._audit(session, 200, started)
                    return

                if path == "/api/v1/test/report" and method == "POST":
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    if session.terminal_id is None:
                        self._error(409, "conflict", "session has not enrolled a terminal")
                        self._audit(session, 409, started)
                        return
                    accepted = state.intake.report(
                        session.session_id, session.terminal_id,
                        str(body.get("connection_id", "")),
                        str(body.get("terminal_id", "")),
                        body.get("records"))
                    self._send_json(200, {"accepted": accepted})
                    self._audit(session, 200, started)
                    return

                if path == "/api/v1/test/session-end" and method == "POST":
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    if session.terminal_id is None:
                        self._error(409, "conflict", "session has not enrolled a terminal")
                        self._audit(session, 409, started)
                        return
                    state.intake.session_end(
                        session.session_id, session.terminal_id,
                        str(body.get("connection_id", "")),
                        str(body.get("terminal_id", "")),
                        str(body.get("reason", "")),
                        body.get("displayed_frames"), body.get("stall_count"),
                        body.get("stall_ms"), body.get("duration_client_mono_ms"))
                    self._send_json(204, {})
                    self._audit(session, 204, started)
                    return

                if path == "/api/v1/test/clock-sync" and method == "POST":
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    recv_unix = unix_now()
                    recv_mono = mono_now()
                    self._send_json(200, {
                        "server_recv_unix": recv_unix,
                        "server_send_unix": unix_now(),
                        "server_mono": recv_mono,
                        "client_send_unix": body.get("client_send_unix"),
                        "client_send_mono_ms": body.get("client_send_mono_ms"),
                    })
                    self._audit(session, 200, started)
                    return

                if path == "/api/v1/test/network-evidence" and method == "POST":
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    method_value = str(body.get("method", "none"))
                    if method_value not in ("operator_photo", "gateway_ip_observation",
                                            "client_self_report", "none"):
                        self._error(400, "bad_request", "invalid evidence method")
                        self._audit(session, 400, started)
                        return
                    network_kind = str(body.get("network_kind", "unknown"))
                    if network_kind not in ("lan", "wifi", "cellular", "unknown"):
                        self._error(400, "bad_request", "invalid network_kind")
                        self._audit(session, 400, started)
                        return
                    # A self-reported label alone is never accepted as proof.
                    if method_value in ("none", "client_self_report") and \
                            network_kind != "unknown":
                        self._error(400, "bad_request",
                                    "network_kind requires independent evidence; "
                                    "use unknown when unverified")
                        self._audit(session, 400, started)
                        return
                    if session.terminal_id is None:
                        self._error(409, "conflict",
                                    "session has not enrolled a terminal")
                        self._audit(session, 409, started)
                        return
                    conn_id = str(body.get("connection_id") or "")
                    conn_state = state.intake.connection_state(conn_id) \
                        if conn_id else None
                    if conn_state is None or \
                            conn_state.get("session_id") != session.session_id:
                        self._error(409, "conflict",
                                    "network evidence requires a connection_id owned "
                                    "by this session")
                        self._audit(session, 409, started)
                        return
                    v_from = body.get("verified_from_unix")
                    v_to = body.get("verified_to_unix")
                    if (v_from is not None and not isinstance(v_from, (int, float))) or \
                            (v_to is not None and not isinstance(v_to, (int, float))):
                        self._error(400, "bad_request",
                                    "verified_from_unix/verified_to_unix must be numbers")
                        self._audit(session, 400, started)
                        return
                    if v_from is not None and v_to is not None and float(v_from) > float(v_to):
                        self._error(400, "bad_request",
                                    "verified_from_unix must not be after verified_to_unix")
                        self._audit(session, 400, started)
                        return
                    # R2 section 1: a network proof must be attributable to this exact run,
                    # clock instance and connection, otherwise it cannot be matched against
                    # the viewing window.
                    state.network_log.emit(
                        "network_evidence", schema_revision=SCHEMA_REVISION,
                        run_id=state.run_id, candidate_sha=state.candidate_sha,
                        scenario=state.scenario,
                        gateway_clock_id=state.gateway_clock_id,
                        terminal_id=session.terminal_id,
                        connection_id=conn_id,
                        network_kind=network_kind, method=method_value,
                        evidence_ref=body.get("evidence_ref"),
                        verified_from_unix=v_from,
                        verified_to_unix=v_to,
                        note=str(body.get("note", ""))[:160])
                    self._send_json(204, {})
                    self._audit(session, 204, started)
                    return

                if path == "/api/v1/test/e2e-import" and method == "POST":
                    if not self._require_role(session, ROLE_ADMIN):
                        self._audit(session, 403, started)
                        return
                    body = self._read_json_body(started, session)
                    if body is None:
                        return
                    result = state.e2e_store.import_batch(
                        state.intake,
                        str(body.get("connection_id", "")),
                        str(body.get("terminal_id", "")),
                        str(body.get("batch_id", "")),
                        str(body.get("method", "same_screen_video")),
                        body.get("evidence_ref"),
                        body.get("samples"),
                        session.username,
                        body.get("verified_unix"))
                    # Distinguish accepted / duplicate / rejected so a caller can tell a
                    # fresh import from an identical retry (R2 M1.3).
                    status = 200 if result["status"] == "accepted" else 208
                    self._send_json(status, result)
                    self._audit(session, status, started)
                    return

                self._error(404, "not_found", "unknown test endpoint")
                self._audit(session, 404, started)
            except Rejected as exc:
                self._error(exc.status, exc.code, exc.message)
                self._audit(session, exc.status, started)

        def _proxy_config_write(self, session, started: float):
            try:
                body = self._read_body()
            except ValueError:
                self._error(400, "bad_request", "invalid body")
                self._audit(session, 400, started)
                return
            if not body:
                self._error(400, "bad_request", "empty configuration body")
                self._audit(session, 400, started)
                return
            try:
                resp, conn = state.backend.request(
                    "POST", "/api/config", body=body,
                    headers={"Content-Type": "application/x-www-form-urlencoded",
                             "Content-Length": str(len(body))})
                try:
                    payload = resp.read()
                    status = resp.status
                finally:
                    conn.close()
            except BackendUnavailable:
                self._error(503, "backend_unavailable", "vision backend unreachable")
                self._audit(session, 503, started)
                return
            state.auth_log.emit("config_changed", username=session.username,
                                device_id=session.device_id, bytes_in=len(body))
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self._audit(session, status, started, bytes_out=len(payload))

        def _proxy_object_select(self, session, started: float):
            """Forward a viewer's object box/track selection to the backend."""
            try:
                body = self._read_body()
            except ValueError:
                self._error(400, "bad_request", "invalid body")
                self._audit(session, 400, started)
                return
            if not body or len(body) > 4096:
                self._error(400, "bad_request", "invalid selection body")
                self._audit(session, 400, started)
                return
            try:
                parsed = json.loads(body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("selection must be a JSON object")
            except (ValueError, UnicodeDecodeError):
                self._error(400, "bad_request", "invalid selection JSON")
                self._audit(session, 400, started)
                return
            try:
                resp, conn = state.backend.request(
                    "POST", "/api/object_select", body=body,
                    headers={"Content-Type": "application/json",
                             "Content-Length": str(len(body))}, timeout=4.0)
                try:
                    payload = resp.read()
                    status = resp.status
                finally:
                    conn.close()
            except BackendUnavailable:
                self._error(503, "backend_unavailable", "vision backend unreachable")
                self._audit(session, 503, started)
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self._audit(session, status, started, bytes_out=len(payload))

        def _proxy_json(self, backend_path: str, session, started: float):
            try:
                payload = state.backend.get_json(backend_path, timeout=4.0)
            except BackendUnavailable:
                self._error(503, "backend_unavailable", "vision backend unreachable")
                self._audit(session, 503, started)
                return
            except ValueError:
                self._error(502, "internal", "backend returned invalid JSON")
                self._audit(session, 502, started)
                return
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            self._audit(session, 200, started, bytes_out=len(body))

        def _proxy_passthrough(self, backend_path: str, session, started: float):
            name = backend_path.rsplit("/", 1)[-1]
            if backend_path.startswith("/snapshots/") or backend_path.startswith("/clips/"):
                if not SAFE_NAME.match(name) or ".." in name:
                    self._error(404, "not_found", "invalid resource name")
                    self._audit(session, 404, started)
                    return
            try:
                resp, conn = state.backend.request("GET", backend_path, timeout=10.0)
            except BackendUnavailable:
                self._error(503, "backend_unavailable", "vision backend unreachable")
                self._audit(session, 503, started)
                return
            try:
                payload = resp.read()
                ctype = resp.getheader("Content-Type", "application/octet-stream")
                status = resp.status
            finally:
                conn.close()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)
            self._audit(session, status, started, bytes_out=len(payload))

        def _proxy_stream(self, backend_path: str, session, started: float,
                          tier: str = "live"):
            """Relay one backend MJPEG tier, enforcing revocation while it runs."""
            connect_mono = mono_now()
            # Slow-client reclamation: a client that stops reading fills the socket
            # send buffer; the write then times out instead of holding this relay
            # (and a backend stream) open indefinitely.
            try:
                self.connection.settimeout(5.0)
            except OSError:
                pass
            # Phase 5.0-R1: the server issues the connection id, so a client can never
            # attribute its reports to somebody else's stream. An enrolled terminal may
            # hold only one active connection, which is what stops one device with three
            # tabs from posing as three devices.
            connection_id = ""
            try:
                connection_id = state.intake.open_connection(session.session_id,
                                                             session.terminal_id or "")
            except Rejected as exc:
                self._error(exc.status, exc.code, exc.message)
                self._audit(session, exc.status, started)
                return
            try:
                resp, conn = state.backend.request("GET", backend_path, timeout=10.0)
            except BackendUnavailable:
                state.intake.close_connection(connection_id)
                self._error(503, "backend_unavailable", "vision backend unreachable")
                self._audit(session, 503, started)
                return
            state.sessions.note_stream_open(session.session_id)
            # R4: a neutral gateway-side record of which tier this connection asked for,
            # tied to run/clock/connection/user-session identity (never a token).
            state.session_log.emit(
                "stream_open",
                schema_revision=SCHEMA_REVISION,
                run_id=state.run_id, candidate_sha=state.candidate_sha,
                scenario=state.scenario, gateway_clock_id=state.gateway_clock_id,
                terminal_id=session.terminal_id or "",
                connection_id=connection_id, device_id=session.device_id,
                username=session.username, role=session.role,
                client_kind=session.client_kind, tier=tier,
                path=redact_query(self.path), connect_mono=round(connect_mono, 6),
            )
            self.send_response(200)
            # WebKit may consume multipart responses before fetch() can read
            # the frame headers. The JS player parses the same wire bytes itself.
            raw_bytes = self.headers.get("Accept", "").strip() == "application/octet-stream"
            self.send_header("Vary", "Accept")
            self.send_header("Content-Type", "application/octet-stream" if raw_bytes
                             else "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Content-Type-Options", "nosniff")
            # INTERFACE-R1.md section 3.2
            self.send_header("X-Connection-Id", connection_id)
            self.send_header("X-Terminal-Id", session.terminal_id or "")
            self.send_header("X-Gateway-Clock-Id", state.gateway_clock_id)
            self.send_header("X-Run-Id", state.run_id)
            self.send_header("X-Schema-Revision", SCHEMA_REVISION)
            self.end_headers()

            frames = 0
            first_frame_mono = None
            last_seq = None
            stall_count = 0
            session_logged = False
            epoch = state.sessions.revocation_epoch
            bytes_out = 0
            try:
                while True:
                    # Revocation check on every iteration: a revoked device must stop
                    # receiving new frames within the 60-second requirement, and this
                    # closes the connection far sooner.
                    if state.sessions.revocation_epoch != epoch or \
                            state.sessions.is_device_revoked(session.device_id):
                        # R2 section 1: correlation is by connection_id. session_id is
                        # token-adjacent and must not appear in the evidence log.
                        state.session_log.emit("stream_cut",
                                               schema_revision=SCHEMA_REVISION,
                                               run_id=state.run_id,
                                               candidate_sha=state.candidate_sha,
                                               scenario=state.scenario,
                                               gateway_clock_id=state.gateway_clock_id,
                                               terminal_id=session.terminal_id or "",
                                               connection_id=connection_id,
                                               device_id=session.device_id,
                                               tier=tier,
                                               reason="revoked", frames=frames)
                        break
                    if not state.sessions.is_session_active(session.session_id):
                        # Logout or expiry must also stop an already-running relay, so a
                        # logged-out viewer cannot keep receiving frames until reconnect.
                        state.session_log.emit("stream_cut",
                                               schema_revision=SCHEMA_REVISION,
                                               run_id=state.run_id,
                                               candidate_sha=state.candidate_sha,
                                               scenario=state.scenario,
                                               gateway_clock_id=state.gateway_clock_id,
                                               terminal_id=session.terminal_id or "",
                                               connection_id=connection_id,
                                               device_id=session.device_id,
                                               tier=tier,
                                               reason="session_ended", frames=frames)
                        break
                    line = resp.fp.readline(65536)
                    if not line:
                        break
                    if not line.startswith(b"--frame"):
                        continue
                    headers = {}
                    while True:
                        hline = resp.fp.readline(65536)
                        if not hline or hline in (b"\r\n", b"\n"):
                            break
                        key, _, value = hline.decode("latin-1").partition(":")
                        headers[key.strip().lower()] = value.strip()
                    try:
                        length = int(headers.get("content-length", "0"))
                    except ValueError:
                        break
                    if length <= 0:
                        continue
                    payload = resp.fp.read(length)
                    if len(payload) != length:
                        break
                    seq = headers.get("x-frame-seq")
                    now = mono_now()
                    if first_frame_mono is None:
                        first_frame_mono = now
                        # INTERFACE-R1.md section 4.1: the proxy-side record is renamed
                        # so it can never be mistaken for the client's own first-display
                        # evidence, which is the only one that counts for the gate.
                        state.session_log.emit(
                            "proxy_first_frame",
                            schema_revision=SCHEMA_REVISION,
                            run_id=state.run_id, candidate_sha=state.candidate_sha,
                            scenario=state.scenario,
                            gateway_clock_id=state.gateway_clock_id,
                            terminal_id=session.terminal_id or "",
                            connection_id=connection_id,
                            device_id=session.device_id,
                            client_kind=session.client_kind,
                            transport=session.transport,
                            connect_mono=round(connect_mono, 6),
                            first_frame_mono=round(now, 6),
                            first_frame_latency_mono=round(now - connect_mono, 6),
                            frame_seq=int(seq) if seq and seq.isdigit() else None,
                        )
                        session_logged = True
                    # Relay-side latency. INTERFACE.md marks X-Client-Latency-Ms optional.
                    # It is deliberately NOT derived from the backend's X-Frame-Mono: that
                    # value comes from the backend's steady_clock, whose epoch differs from
                    # this process's time.monotonic(), so subtracting them produced a
                    # meaningless ~387 s figure. Only a same-process measurement is valid,
                    # so report null unless a same-clock timestamp is available.
                    latency_ms = None
                    if seq is not None and seq == last_seq:
                        stall_count += 1
                    last_seq = seq
                    frames += 1
                    header_blob = [b"--frame\r\n"]
                    # Explicit lowercase -> canonical mapping. INTERFACE.md fixes these
                    # names exactly (X-Frame-Seq, X-AI-State), so deriving them by case
                    # conversion is fragile and previously produced X-Frame-SEQ.
                    for key, canonical in RELAYED_FRAME_HEADERS:
                        if key in headers:
                            header_blob.append(
                                f"{canonical}: {headers[key]}\r\n".encode("latin-1"))
                    # Added by the gateway, not relayed: this relay's own delivery delay.
                    if latency_ms is not None:
                        header_blob.append(
                            f"X-Client-Latency-Ms: {latency_ms}\r\n".encode("latin-1"))
                    header_blob.append(f"Content-Length: {length}\r\n\r\n".encode("latin-1"))
                    self.wfile.write(b"".join(header_blob))
                    self.wfile.write(payload)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    bytes_out += length
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                conn.close()
                state.sessions.note_stream_close(session.session_id)
                state.intake.close_connection(connection_id)
                if session_logged:
                    # Proxy-side record, kept for troubleshooting only. INTERFACE-R1.md
                    # section 4.1: it is NOT the terminal state and must not be used to
                    # judge the session; the client must send session_end itself.
                    state.session_log.emit(
                        "proxy_stream_closed",
                        schema_revision=SCHEMA_REVISION,
                        run_id=state.run_id, candidate_sha=state.candidate_sha,
                        scenario=state.scenario, gateway_clock_id=state.gateway_clock_id,
                        terminal_id=session.terminal_id or "",
                        connection_id=connection_id,
                        device_id=session.device_id,
                        duration_mono=round(mono_now() - connect_mono, 6),
                        frames_received=frames,
                        stall_count=stall_count,
                        tier=tier,
                        reason="closed",
                    )
                self._audit(session, 200, started, bytes_out=bytes_out)

        def _serve_page(self, name: str, started: float, require_auth: bool):
            session = None
            if require_auth:
                redirect = name == "watch.html" and "text/html" in self.headers.get("Accept", "")
                session = self._authenticate(page=redirect)
                if session is None:
                    self._audit(None, 303 if redirect else 401, started)
                    return
            path = Path(state.args.web_root) / name
            if not path.is_file():
                self._error(404, "not_found", "page not found")
                self._audit(session, 404, started)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)
            self._audit(session, 200, started, bytes_out=len(body))

        def _serve_static(self, rel: str, started: float):
            session = self._authenticate()
            if session is None:
                self._audit(None, 401, started)
                return
            if not SAFE_NAME.match(rel) or ".." in rel:
                self._error(404, "not_found", "invalid asset name")
                self._audit(session, 404, started)
                return
            path = Path(state.args.web_root) / rel
            if not path.is_file():
                self._error(404, "not_found", "asset not found")
                self._audit(session, 404, started)
                return
            body = path.read_bytes()
            ctype = ("text/css" if rel.endswith(".css") else
                     "application/javascript" if rel.endswith(".js") else
                     "image/svg+xml" if rel.endswith(".svg") else
                     "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
            self._audit(session, 200, started, bytes_out=len(body))

    return Handler


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, state):
        super().__init__(addr, handler)
        self.state = state


def main():
    p = argparse.ArgumentParser(description="EventCamera Phase 5.0 gateway")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address. Keep this on a controlled interface; never a bare public port.")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--backend-host", default="127.0.0.1")
    p.add_argument("--backend-port", type=int, default=8080)
    p.add_argument("--users", required=True, help="Restricted user config (0600)")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--web-root", default=str(Path(__file__).resolve().parent / "web"))
    p.add_argument("--health-interval", type=float, default=10.0)
    p.add_argument("--tls-cert", default="", help="Optional PEM certificate for direct TLS")
    p.add_argument("--tls-key", default="", help="Optional PEM private key")
    # Phase 5.0-R1 evidence context (INTERFACE-R1.md section 1)
    p.add_argument("--run-id", default="",
                   help="Test run id; generated when omitted. Different runs must not be spliced.")
    p.add_argument("--candidate-sha", default="",
                   help="Candidate Git SHA recorded on every evidence record")
    p.add_argument("--scenario", default="simulated", choices=["real", "simulated"],
                   help="Simulated and real evidence must never be mixed")
    args = p.parse_args()

    state = GatewayState(args)
    handler = make_handler(state)
    server = GatewayServer((args.host, args.port), handler, state)

    if args.tls_cert and args.tls_key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(args.tls_cert, args.tls_key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)

    threading.Thread(target=state.health_loop, args=(args.health_interval,),
                     daemon=True).start()
    # INTERFACE.md section 4.2 requires pid / version / git_commit on the lifecycle events
    # so a report can be tied to the exact build that produced it.
    git_commit = _git_commit()
    state.stream_log.emit("service_start", pid=os.getpid(), version=GATEWAY_VERSION,
                          interface_version=INTERFACE_VERSION, git_commit=git_commit,
                          backend=f"{redact_url(args.backend_host)}:{args.backend_port}")
    print(f"[GATEWAY] listening on {args.host}:{args.port} "
          f"(backend {args.backend_host}:{args.backend_port})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.server_close()
        state.stream_log.emit("service_stop", pid=os.getpid(), version=GATEWAY_VERSION,
                              git_commit=git_commit)


if __name__ == "__main__":
    main()
