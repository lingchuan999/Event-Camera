"""本地模拟网关，用于权限负测与故障注入。

**仅绑定 127.0.0.1，仅用于模拟环境。**
实现 INTERFACE.md v1 的契约形状（§2 权限、§3 接口、§3.3 流帧头），
但**不代表真实产品行为**，不得据此声称产品权限已验收。

支持接口（全部前缀 /api/v1）：
  GET  /api/v1/health                        公开
  POST /api/v1/auth/login                    公开
  POST /api/v1/auth/logout                   需会话
  GET  /api/v1/status                        viewer+
  GET  /api/v1/stream/live|raw|det|alert     viewer+
  GET  /api/v1/alerts                        viewer+
  GET  /api/v1/snapshots/<id>                viewer+
  GET  /api/v1/recordings                    viewer+
  GET  /api/v1/recordings/<id>               viewer+
  GET  /api/v1/admin/devices                 admin
  POST /api/v1/admin/devices/<id>/revoke     admin
  GET  /api/v1/admin/config                  admin
  POST /api/v1/admin/config                  admin

可注入故障（反例）：
  revoke_not_enforced   撤销后仍放行
  segment_unprotected   分片/截图/录像不校验权限
  direct_backend_open   后端可无凭据直连
  readonly_can_write    viewer 可写配置
  stream_stall          HTTP 200 但 X-Frame-Seq 不变
  url_token_accepted    接受 ?token= 传凭据
  seq_regression        X-Frame-Seq 回退（重复旧帧）
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

BASE = "/api/v1"

#: 模拟会话令牌 -> (device_id, role)
DEFAULT_TOKENS: Dict[str, Tuple[str, str]] = {
    "tok-admin": ("dev_0000000000000001", "admin"),
    "tok-viewer": ("dev_0000000000000002", "viewer"),
    "tok-phone": ("dev_0000000000000003", "viewer"),
}

PUBLIC_PATHS = (f"{BASE}/health", f"{BASE}/auth/login")

PROTECTED_PREFIXES = (
    f"{BASE}/status",
    f"{BASE}/stream/",
    f"{BASE}/alerts",
    f"{BASE}/snapshots/",
    f"{BASE}/recordings",
)

ADMIN_PREFIXES = (
    f"{BASE}/admin/",
)

#: 撤销后仍可访问的资源（用于负测）
REVOKE_CHECK_PATHS = (
    f"{BASE}/stream/live",
    f"{BASE}/snapshots/snap_1",
    f"{BASE}/recordings/seg_1",
    f"{BASE}/alerts",
)


@dataclass
class MockState:
    """模拟网关的可变状态。"""

    tokens: Dict[str, Tuple[str, str]] = field(
        default_factory=lambda: dict(DEFAULT_TOKENS))
    revoked_devices: set = field(default_factory=set)
    config: Dict[str, Any] = field(default_factory=lambda: {"trigger_pct": 0.5})
    # 故障开关
    revoke_not_enforced: bool = False
    segment_unprotected: bool = False
    direct_backend_open: bool = False
    readonly_can_write: bool = False
    stream_stall: bool = False
    url_token_accepted: bool = False
    seq_regression: bool = False
    # 帧计数
    frame_seq: int = 0
    request_log: List[Dict[str, Any]] = field(default_factory=list)
    audit_log: List[Dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def resolve(self, token: Optional[str]) -> Optional[Tuple[str, str]]:
        if not token:
            return None
        return self.tokens.get(token)

    def is_revoked(self, device_id: str) -> bool:
        return device_id in self.revoked_devices

    def next_frame(self) -> Dict[str, Any]:
        with self.lock:
            if self.seq_regression and self.frame_seq > 5:
                # 反例：序号回退，模拟重复旧帧
                self.frame_seq -= 1
            else:
                self.frame_seq += 1
            return {
                "seq": self.frame_seq,
                "unix": round(time.time(), 6),
                "mono": round(time.monotonic(), 6),
            }


def _make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: D401
            return

        # ---- 工具 ----
        def _token(self, query: Dict[str, List[str]]) -> Optional[str]:
            auth = self.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            cookie = self.headers.get("Cookie") or ""
            for part in cookie.split(";"):
                part = part.strip()
                if part.startswith("ec_session="):
                    return part[len("ec_session="):].strip()
            if state.url_token_accepted:
                for k in ("token", "access_token", "api_key"):
                    if query.get(k):
                        return query[k][0]
            return None

        def _send_json(self, code: int, obj: Any,
                       extra_headers: Optional[Dict[str, str]] = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, body: bytes, ctype: str,
                        extra_headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, err: str, msg: str) -> None:
            self._send_json(code, {
                "error": err, "message": msg, "status": code,
                "request_id": "req_mock", "now_unix": round(time.time(), 6),
            })

        def _record(self, path: str, code: int, reason: str,
                    device: Optional[str], role: Optional[str]) -> None:
            with state.lock:
                state.request_log.append({
                    "ts_unix": round(time.time(), 6),
                    "method": self.command, "path": path, "status": code,
                    "reason": reason, "device_id": device, "role": role,
                })

        def _authorize(self, path: str, query: Dict[str, List[str]]
                       ) -> Tuple[bool, int, str, Optional[str], Optional[str]]:
            """返回 (allowed, status, reason, device, role)。"""
            if path in PUBLIC_PATHS:
                return True, 200, "public", None, None

            # 反例：后端可无凭据直连
            if state.direct_backend_open and path.startswith(f"{BASE}/"):
                return True, 200, "direct_backend_bypass", None, None

            # 反例：分片/截图/录像不校验权限
            if state.segment_unprotected and (
                    path.startswith(f"{BASE}/snapshots/")
                    or path.startswith(f"{BASE}/recordings")):
                return True, 200, "segment_unprotected_fault", None, None

            ident = state.resolve(self._token(query))
            if ident is None:
                return False, 401, "unauthorized", None, None
            device, role = ident

            if state.is_revoked(device):
                if state.revoke_not_enforced:
                    return True, 200, "revoke_not_enforced_fault", device, role
                return False, 401, "device_revoked", device, role

            is_admin_path = any(path.startswith(p) for p in ADMIN_PREFIXES)
            if is_admin_path and role != "admin":
                if state.readonly_can_write:
                    return True, 200, "readonly_can_write_fault", device, role
                return False, 403, "forbidden", device, role

            return True, 200, "ok", device, role

        # ---- 路由 ----
        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == f"{BASE}/health":
                self._send_json(200, {
                    "status": "ok", "gateway_version": "5.0.0-mock",
                    "interface_version": 1,
                    "now_unix": round(time.time(), 6),
                    "uptime_mono": round(time.monotonic(), 3),
                    "backend_reachable": True,
                    "stream_state": "online", "ai_state": "online",
                    "mock": True,
                })
                self._record(path, 200, "public", None, None)
                return

            allowed, code, reason, device, role = self._authorize(path, query)
            if not allowed:
                self._error(code, "unauthorized" if code == 401 else "forbidden",
                            "session expired or device revoked"
                            if code == 401 else "insufficient role")
                self._record(path, code, reason, device, role)
                return

            if path == f"{BASE}/status":
                self._send_json(200, {
                    "now_unix": round(time.time(), 6),
                    "now_mono": round(time.monotonic(), 6),
                    "camera": {"source_kind": "rtsp", "protocol": "rtsp/tcp",
                               "codec": "h264", "width": 1280, "height": 720,
                               "source_fps": 25.0, "state": "online"},
                    "pipeline": {"capture_fps": 24.8, "process_fps": 24.6,
                                 "web_fps": 24.1, "decode_fails": 0,
                                 "ai_state": "online"},
                    "stream": {"frame_seq": state.frame_seq,
                               "active_clients": 3, "encoded_fps": 24.1},
                    "recording": {"enabled": True, "state": "recording"},
                    "sessions": {"active": 3, "devices": []},
                    "mock": True,
                })
                self._record(path, 200, reason, device, role)
                return

            if path.startswith(f"{BASE}/stream/"):
                if state.stream_stall:
                    # 反例：HTTP 200 但序号不变（无新解码帧）。
                    # 关键：不推进 frame_seq，模拟「连接保持但不再出新帧」。
                    fr = {"seq": state.frame_seq,
                          "unix": round(time.time(), 6),
                          "mono": round(time.monotonic(), 6)}
                    self._send_json(200, {
                        "stream": "open", "new_frames": 0,
                        "frame_seq": fr["seq"],
                        "note": "stall_injected",
                    }, extra_headers={
                        "X-Frame-Seq": str(fr["seq"]),
                        "X-Frame-Unix": str(fr["unix"]),
                        "X-Frame-Mono": str(fr["mono"]),
                        "X-Source-State": "online",
                        "X-AI-State": "online",
                    })
                    self._record(path, 200, "stream_stall_fault", device, role)
                    return
                fr = state.next_frame()
                self._send_json(200, {
                    "stream": "open", "new_frames": 1, "frame": fr,
                }, extra_headers={
                    "X-Frame-Seq": str(fr["seq"]),
                    "X-Frame-Unix": str(fr["unix"]),
                    "X-Frame-Mono": str(fr["mono"]),
                    "X-Source-State": "online",
                    "X-AI-State": "online",
                    "X-Client-Latency-Ms": "120",
                })
                self._record(path, 200, reason, device, role)
                return

            if path == f"{BASE}/alerts":
                self._send_json(200, [])
                self._record(path, 200, reason, device, role)
                return

            if path.startswith(f"{BASE}/snapshots/"):
                self._send_bytes(200, b"\xff\xd8\xff\xe0MOCKJPEG", "image/jpeg")
                self._record(path, 200, reason, device, role)
                return

            if path == f"{BASE}/recordings":
                self._send_json(200, {"segments": []})
                self._record(path, 200, reason, device, role)
                return

            if path.startswith(f"{BASE}/recordings/"):
                self._send_bytes(200, b"MOCKCLIP", "video/x-motion-jpeg")
                self._record(path, 200, reason, device, role)
                return

            if path == f"{BASE}/admin/devices":
                self._send_json(200, {"devices": [
                    {"device_id": d, "role": r} for d, r in state.tokens.values()]})
                self._record(path, 200, reason, device, role)
                return

            if path == f"{BASE}/admin/config":
                self._send_json(200, dict(state.config))
                self._record(path, 200, reason, device, role)
                return

            self._error(404, "not_found", "no such endpoint")
            self._record(path, 404, "not_found", device, role)

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                payload = {}

            if path == f"{BASE}/auth/login":
                username = payload.get("username")
                password = payload.get("password")
                if not username or not password:
                    self._error(400, "bad_request", "username and password required")
                    self._record(path, 400, "bad_request", None, None)
                    return
                self._send_json(200, {
                    "session_id": "ses_mock", "device_id": "dev_0000000000000009",
                    "role": "viewer", "expires_unix": round(time.time() + 3600, 6),
                }, extra_headers={
                    "Set-Cookie": "ec_session=tok-viewer; HttpOnly; Secure; "
                                  "SameSite=Lax; Path=/"})
                self._record(path, 200, "login_success", None, None)
                return

            if path == f"{BASE}/auth/logout":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self._record(path, 204, "logout", None, None)
                return

            allowed, code, reason, device, role = self._authorize(path, query)
            if not allowed:
                self._error(code, "unauthorized" if code == 401 else "forbidden",
                            "session expired or device revoked"
                            if code == 401 else "insufficient role")
                self._record(path, code, reason, device, role)
                return

            # 撤销：POST /api/v1/admin/devices/<id>/revoke
            if path.startswith(f"{BASE}/admin/devices/") and path.endswith("/revoke"):
                target = path[len(f"{BASE}/admin/devices/"):-len("/revoke")]
                state.revoked_devices.add(target)
                with state.lock:
                    state.audit_log.append({
                        "ts_unix": round(time.time(), 6),
                        "event": "device_revoked", "device_id": target,
                        "by_username": "admin", "reason": "manual",
                    })
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                self._record(path, 204, "revoked", device, role)
                return

            if path == f"{BASE}/admin/config":
                state.config.update(payload)
                with state.lock:
                    state.audit_log.append({
                        "ts_unix": round(time.time(), 6),
                        "event": "config_changed", "device_id": device,
                        "changes": payload,
                    })
                self._send_json(200, {"updated": True, "config": dict(state.config)})
                self._record(path, 200, reason, device, role)
                return

            self._error(404, "not_found", "no such endpoint")
            self._record(path, 404, "not_found", device, role)

    return Handler


class MockServer:
    """127.0.0.1 上的模拟网关。用作上下文管理器。"""

    def __init__(self, state: Optional[MockState] = None, port: int = 0):
        self.state = state or MockState()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _make_handler(self.state))
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "MockServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=3.0)

    def __enter__(self) -> "MockServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
