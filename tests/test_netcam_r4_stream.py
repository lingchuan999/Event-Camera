"""Phase 5.0-R4 layered stream distribution product tests.

Stub backend on loopback only: verifies gateway tier routing
(/api/v1/stream/raw|sd|live -> /stream/raw|sd|live), relayed geometry headers,
viewer auth on every tier, stream_open tier logging, logout cutting a running
relay, and static structure of the formal watch page + shared player.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import ROLE_ADMIN, ROLE_VIEWER, hash_password  # noqa: E402

WATCH = ROOT / "netcam" / "web" / "watch.html"
PLAYER = ROOT / "netcam" / "web" / "player.js"

TIER_META = {
    "/stream/raw": ("raw", 1280, 720, "single;source=1280x720"),
    "/stream/sd": ("sd", 640, 360, "single;scale=0.5;source=1280x720;out=640x360"),
    "/stream/live": ("live", 1280, 360,
                     "side_by_side;color=640x360;event=640x360;total=1280x360"),
}


def unused_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TierBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requested_paths = []

    def log_message(self, *a):
        return

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            body = json.dumps({"fps": 25.0, "stream_state": "online", "ai_online": True,
                               "source_kind": "rtsp", "source_protocol": "rtsp/tcp",
                               "source_fps": 25.0, "encoded_fps": 25.0, "width": 1280,
                               "height": 720, "source_frame_seq": 77,
                               "last_source_frame_unix": time.time(),
                               "last_source_frame_mono": 10.0,
                               "reconnect_attempts": 0, "reconnect_successes": 0,
                               "stream_uptime_mono": 10.0, "decode_fails": 0,
                               "det_ms": 0.0, "capture_fps": 25.0,
                               "tier_subscribers": {"raw": 0, "sd": 0, "live": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path in TIER_META:
            TierBackend.requested_paths.append(self.path)
            tier, w, h, layout = TIER_META[self.path]
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            payload = b"\xff\xd8\xff\xd9"
            try:
                for i in range(400):
                    hdr = (
                        "--frame\r\nContent-Type: image/jpeg\r\n"
                        f"X-Frame-Seq: {77 + i}\r\nX-Preview-Seq: {i + 1}\r\n"
                        f"X-Source-State: online\r\nX-AI-State: online\r\nX-Frame-Fresh: 1\r\n"
                        f"X-Frame-Unix: {time.time():.6f}\r\n"
                        f"X-Stream-Tier: {tier}\r\nX-Frame-Width: {w}\r\n"
                        f"X-Frame-Height: {h}\r\nX-Layout: {layout}\r\n"
                        f"Content-Length: {len(payload)}\r\n\r\n"
                    ).encode()
                    self.wfile.write(hdr + payload + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


class R4GatewayHarness:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r4gw-")
        base = Path(self.tmp.name)
        self.log_dir = base / "logs"
        users = {"users": [
            {"username": "viewer1", "role": ROLE_VIEWER,
             "password_hash": hash_password("viewer-password-1")},
            {"username": "admin1", "role": ROLE_ADMIN,
             "password_hash": hash_password("admin-password-1")}]}
        self.users_path = base / "users.json"
        self.users_path.write_text(json.dumps(users), encoding="utf-8")
        os.chmod(self.users_path, 0o600)
        self.backend_port = unused_port()
        self.backend = ThreadingHTTPServer(("127.0.0.1", self.backend_port), TierBackend)
        self.backend.daemon_threads = True
        threading.Thread(target=self.backend.serve_forever, daemon=True).start()
        self.port = unused_port()
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "netcam" / "gateway.py"),
             "--host", "127.0.0.1", "--port", str(self.port),
             "--backend-host", "127.0.0.1", "--backend-port", str(self.backend_port),
             "--users", str(self.users_path), "--log-dir", str(self.log_dir),
             "--run-id", "run_0123456789abcdef", "--candidate-sha", "a" * 40,
             "--scenario", "simulated", "--health-interval", "30"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.base = f"http://127.0.0.1:{self.port}"
        deadline = time.time() + 12
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/api/v1/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("gateway did not start")

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self.backend.shutdown()
        self.backend.server_close()
        self.tmp.cleanup()

    def login(self, username="viewer1", password="viewer-password-1"):
        req = urllib.request.Request(
            self.base + "/api/v1/auth/login",
            data=json.dumps({"username": username, "password": password,
                             "device_name": "r4-test"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())["session_id"]

    def logs(self, name):
        p = self.log_dir / name
        if not p.is_file():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


class R4TierRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TierBackend.requested_paths = []
        cls.gw = R4GatewayHarness()

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def _open_stream(self, path, token=None):
        req = urllib.request.Request(self.gw.base + path)
        if token:
            req.add_header("Authorization", "Bearer " + token)
        r = urllib.request.urlopen(req, timeout=5)
        buf = b""
        while b"--frame" not in buf or b"Content-Length" not in buf:
            buf += r.read(4096)
        head_end = buf.find(b"\r\n\r\n")
        head = buf[:head_end].decode("latin-1")
        return r, head

    def test_each_tier_routes_to_its_backend_path_and_relays_geometry_headers(self):
        # raw is the default watch tier; sd/live tested through their gateway paths
        token = self.gw.login()
        expected = {
            "/api/v1/stream/raw": ("/stream/raw", "raw", "1280", "720", "single;source=1280x720"),
            "/api/v1/stream/sd": ("/stream/sd", "sd", "640", "360", "single;scale=0.5;"),
            "/api/v1/stream/live": ("/stream/live", "live", "1280", "360", "side_by_side;"),
        }
        for gw_path, (backend_path, tier, w, h, layout_prefix) in expected.items():
            r, head = self._open_stream(gw_path, token)
            try:
                self.assertIn(backend_path, TierBackend.requested_paths)
                self.assertIn("multipart/x-mixed-replace", r.headers.get("Content-Type", ""))
                self.assertTrue(r.headers.get("X-Connection-Id", "").startswith("con_"))
                self.assertIn("X-Frame-Width: " + w, head)
                self.assertIn("X-Frame-Height: " + h, head)
                self.assertIn("X-Stream-Tier: " + tier, head)
                self.assertIn("X-Layout: " + layout_prefix, head)
            finally:
                r.close()

    def test_anonymous_access_refused_for_every_tier(self):
        for path in ("/api/v1/stream/raw", "/api/v1/stream/sd", "/api/v1/stream/live"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(self.gw.base + path, timeout=3)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

    def test_stream_open_logged_with_tier_and_logout_cuts_relay(self):
        token = self.gw.login()
        req = urllib.request.Request(self.gw.base + "/api/v1/stream/sd")
        req.add_header("Authorization", "Bearer " + token)
        r = urllib.request.urlopen(req, timeout=5)
        r.read(1024)
        opens = [x for x in self.gw.logs("client_sessions.jsonl") if x.get("event") == "stream_open"]
        self.assertTrue(any(x.get("tier") == "sd" and x.get("role") == "viewer"
                            and x.get("username") == "viewer1" for x in opens), opens)
        # logout while the relay is still open: within one frame interval the gateway
        # must cut the stream instead of serving an already-logged-out session
        lo = urllib.request.Request(self.gw.base + "/api/v1/auth/logout", method="POST")
        lo.add_header("Authorization", "Bearer " + token)
        urllib.request.urlopen(lo, timeout=5).read()
        deadline = time.time() + 5
        closed = False
        while time.time() < deadline:
            blob = r.read(4096)
            if not blob:
                closed = True
                break
        r.close()
        self.assertTrue(closed, "logout must terminate an active relay")
        cuts = [x for x in self.gw.logs("client_sessions.jsonl") if x.get("event") == "stream_cut"]
        self.assertTrue(any(x.get("reason") == "session_ended" for x in cuts), cuts)

    def test_logs_never_contain_credentials_or_tokens(self):
        text = ""
        for name in ("access.jsonl", "auth.jsonl", "client_sessions.jsonl"):
            p = self.gw.log_dir / name
            if p.is_file():
                text += p.read_text(encoding="utf-8")
        for bad in ("viewer-password-1", "admin-password-1", "Bearer ", "ses_"):
            self.assertNotIn(bad, text)


class R4PageStaticTests(unittest.TestCase):
    def setUp(self):
        self.watch = WATCH.read_text(encoding="utf-8")
        self.player = PLAYER.read_text(encoding="utf-8")

    def test_watch_page_is_formal_player_page_not_img_stream(self):
        self.assertIn('data-page="watch"', self.watch)
        self.assertIn('/static/player.js', self.watch)
        self.assertIn('window.__netcamWatch', self.watch)
        self.assertIn("page: 'watch.html'", self.watch)
        self.assertNotIn('<img id="view"', self.watch)
        self.assertNotIn("accept.html", self.watch)
        self.assertNotIn("currentView", self.watch)

    def test_watch_has_required_controls_and_tiers(self):
        for token in ('id="tier-raw"', 'id="tier-sd"', 'id="tier-live"',
                      'id="fullscreen"', 'id="retry"', 'id="logout"',
                      'aria-pressed', '/api/v1/stream/raw', '/api/v1/stream/sd',
                      '/api/v1/stream/live'):
            self.assertIn(token, self.watch)
        self.assertIn("requestFullscreen", self.watch)
        self.assertIn("localStorage", self.watch)
        self.assertIn("min-height: 44px", self.watch)

    def test_player_verifies_geometry_and_stage_timestamps(self):
        for token in ("x-stream-tier", "x-frame-width", "x-frame-height", "x-layout",
                      "dimension_mismatch", "header_tier_mismatch", "requestAnimationFrame",
                      "renderCallbacks", "publish_to_draw_ms", "publish_to_raf_ms",
                      "draw_to_raf_ms", "clockProvider", "decode_error"):
            self.assertIn(token, self.player)
        # dimension check must happen before the canvas commit / counter increment
        self.assertLess(self.player.index("dimensionMismatch") if "dimensionMismatch" in self.player
                        else self.player.index("dimensionMismatches++"),
                        self.player.index("this.displayedFrames++"))

    def test_watch_handles_offline_overlay_reconnect_and_unauthorized_clear(self):
        for token in ("offlineOverlay", "lastValidUnix", "scheduleReconnect",
                      "clearCanvas", "unauthorized", "visibilitychange", "pagehide"):
            self.assertIn(token, self.watch)
        # overlay must only be cleared on a fresh frame path, never on HTTP open alone
        open_gate = self.watch.index("s.kind === 'open'")
        first_draw = self.watch.index("function handleFrame")
        self.assertLess(open_gate, first_draw)
        self.assertIn("hideOffline();", self.watch[first_draw:first_draw + 600])


if __name__ == "__main__":
    unittest.main()
