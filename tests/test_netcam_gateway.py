"""Gateway authentication, authorisation and revocation tests (INTERFACE.md section 5.3).

These run entirely against a stub backend on loopback; no camera, no Jetson and no
credentials from a real deployment are involved.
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

from netcam.auth import (  # noqa: E402
    ROLE_ADMIN,
    ROLE_VIEWER,
    hash_password,
    redact_query,
    redact_url,
    verify_password,
)


def unused_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubBackend(BaseHTTPRequestHandler):
    """Minimal stand-in for the vision backend."""

    protocol_version = "HTTP/1.1"
    config_writes = []

    def log_message(self, *args):
        return

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            body = json.dumps({"fps": 24.5, "stream_state": "online", "ai_online": True,
                               "source_kind": "rtsp", "source_protocol": "rtsp/tcp",
                               "source_fps": 25.0, "encoded_fps": 24.0, "width": 1280,
                               "height": 720, "source_frame_seq": 42,
                               "last_source_frame_unix": 1797600000.0,
                               "last_source_frame_mono": 100.0,
                               "reconnect_attempts": 0, "reconnect_successes": 0,
                               "stream_uptime_mono": 50.0, "decode_fails": 0,
                               "det_ms": 15.0, "capture_fps": 25.0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/api/alerts"):
            body = json.dumps([{"level": "alert", "target": "person", "text": "stub"}]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(1000):
                    payload = b"\xff\xd8\xff\xd9"  # not a real JPEG; only framing matters here
                    headers = (
                        f"--frame\r\nContent-Type: image/jpeg\r\n"
                        f"X-Frame-Seq: {i}\r\nX-Source-State: online\r\n"
                        f"X-AI-State: online\r\nX-Frame-Fresh: 1\r\n"
                        f"X-Frame-Unix: {time.time():.6f}\r\n"
                        f"X-Frame-Mono: {time.monotonic():.6f}\r\n"
                        f"Content-Length: {len(payload)}\r\n\r\n"
                    ).encode()
                    self.wfile.write(headers + payload + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        if self.path.startswith("/snapshots/"):
            body = b"stub-snapshot-bytes"
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path.startswith("/api/config"):
            StubBackend.config_writes.append(body.decode("utf-8", "replace"))
            payload = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


class GatewayHarness:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="netcam-test-")
        base = Path(self.tmp.name)
        self.log_dir = base / "logs"
        self.users_path = base / "users.json"
        users = {
            "users": [
                {"username": "viewer1", "role": ROLE_VIEWER,
                 "password_hash": hash_password("viewer-password-1")},
                {"username": "admin1", "role": ROLE_ADMIN,
                 "password_hash": hash_password("admin-password-1")},
            ]
        }
        self.users_path.write_text(json.dumps(users), encoding="utf-8")
        os.chmod(self.users_path, 0o600)

        self.backend_port = unused_port()
        self.backend = ThreadingHTTPServer(("127.0.0.1", self.backend_port), StubBackend)
        self.backend.daemon_threads = True
        threading.Thread(target=self.backend.serve_forever, daemon=True).start()

        self.port = unused_port()
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "netcam" / "gateway.py"),
             "--host", "127.0.0.1", "--port", str(self.port),
             "--backend-host", "127.0.0.1", "--backend-port", str(self.backend_port),
             "--users", str(self.users_path), "--log-dir", str(self.log_dir),
             "--web-root", str(ROOT / "netcam" / "web")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self._wait_ready()

    def _wait_ready(self):
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/v1/health",
                                            timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.2)
        out = self.proc.stdout.read() if self.proc.stdout else ""
        raise RuntimeError(f"gateway did not start: {out}")

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def request(self, path, method="GET", body=None, token=None, raw_token_query=False):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url(path), data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                payload = r.read()
                return r.status, payload, dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    def login(self, username, password, device="test-device"):
        status, payload, _ = self.request("/api/v1/auth/login", method="POST",
                                          body={"username": username, "password": password,
                                                "device_name": device})
        if status != 200:
            return None, None
        data = json.loads(payload)
        return data["session_id"], data

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(5)
        # The child's stdout pipe must be closed explicitly, otherwise the parent keeps a
        # file object open and -W always::ResourceWarning reports it after the run.
        if self.proc.stdout is not None:
            try:
                self.proc.stdout.close()
            except OSError:
                pass
        self.backend.shutdown()
        self.backend.server_close()
        self.tmp.cleanup()


class PasswordTests(unittest.TestCase):
    def test_hash_and_verify(self):
        rec = hash_password("correct horse battery", iterations=1000)
        self.assertTrue(verify_password("correct horse battery", rec))
        self.assertFalse(verify_password("wrong", rec))

    def test_hash_is_salted(self):
        a = hash_password("same-password", iterations=1000)
        b = hash_password("same-password", iterations=1000)
        self.assertNotEqual(a["salt_b64"], b["salt_b64"])
        self.assertNotEqual(a["hash_b64"], b["hash_b64"])

    def test_redaction(self):
        self.assertEqual(redact_url("rtsp://cam:s3cret@10.0.0.5:554/s1"),
                         "rtsp://***@10.0.0.5:554/s1")
        self.assertEqual(redact_query("/api/x?token=abc&limit=5"), "/api/x?token=***&limit=5")
        self.assertEqual(redact_query("/api/x?limit=5"), "/api/x?limit=5")


class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = GatewayHarness()

    @classmethod
    def tearDownClass(cls):
        cls.h.close()

    def setUp(self):
        StubBackend.config_writes = []

    # -- N1..N3: anonymous must not read anything ---------------------------
    def test_n1_anonymous_stream(self):
        status, payload, _ = self.h.request("/api/v1/stream/live")
        self.assertEqual(status, 401)
        self.assertNotIn(b"--frame", payload)

    def test_n2_anonymous_snapshot(self):
        status, _, _ = self.h.request("/snapshots/snap_1.jpg")
        self.assertEqual(status, 401)

    def test_n3_anonymous_recording_and_alerts(self):
        self.assertEqual(self.h.request("/api/v1/alerts")[0], 401)
        self.assertEqual(self.h.request("/clips/trig_1.mjpg")[0], 401)

    def test_health_is_public_but_reveals_nothing_sensitive(self):
        status, payload, _ = self.h.request("/api/v1/health")
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertIn(data["status"], ("ok", "degraded", "error"))
        self.assertNotIn("password", json.dumps(data).lower())

    # -- login --------------------------------------------------------------
    def test_login_rejects_bad_password(self):
        status, _, _ = self.h.request("/api/v1/auth/login", method="POST",
                                      body={"username": "viewer1", "password": "nope"})
        self.assertEqual(status, 401)

    def test_login_sets_httponly_secure_cookie(self):
        status, payload, headers = self.h.request(
            "/api/v1/auth/login", method="POST",
            body={"username": "viewer1", "password": "viewer-password-1"})
        self.assertEqual(status, 200)
        cookie = headers.get("Set-Cookie", "")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("Secure", cookie)
        self.assertIn("SameSite=Lax", cookie)
        data = json.loads(payload)
        self.assertEqual(data["role"], ROLE_VIEWER)
        self.assertTrue(data["device_id"].startswith("dev_"))

    # -- N4/N5: viewer must not write or administer -------------------------
    def test_n4_viewer_cannot_write_config(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request("/api/v1/admin/config", method="POST",
                                      body={"threshold": "0.3"}, token=token)
        self.assertEqual(status, 403)
        self.assertEqual(StubBackend.config_writes, [])

    def test_n5_viewer_cannot_revoke(self):
        token, data = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request(
            f"/api/v1/admin/devices/{data['device_id']}/revoke", method="POST", token=token)
        self.assertEqual(status, 403)

    def test_viewer_can_read(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        self.assertEqual(self.h.request("/api/v1/status", token=token)[0], 200)
        self.assertEqual(self.h.request("/api/v1/alerts", token=token)[0], 200)

    # -- admin --------------------------------------------------------------
    def test_admin_can_write_config(self):
        token, _ = self.h.login("admin1", "admin-password-1")
        status, _, _ = self.h.request("/api/v1/admin/config", method="POST",
                                      body={"threshold": "0.3"}, token=token)
        self.assertEqual(status, 200)
        self.assertEqual(len(StubBackend.config_writes), 1)

    # -- N6: revocation -----------------------------------------------------
    def test_n6_revoked_device_loses_access(self):
        vtoken, vdata = self.h.login("viewer1", "viewer-password-1", device="to-revoke")
        atoken, _ = self.h.login("admin1", "admin-password-1")
        self.assertEqual(self.h.request("/api/v1/status", token=vtoken)[0], 200)
        status, _, _ = self.h.request(
            f"/api/v1/admin/devices/{vdata['device_id']}/revoke", method="POST", token=atoken)
        self.assertEqual(status, 204)
        # Immediately rejected, well inside the 60-second requirement.
        self.assertEqual(self.h.request("/api/v1/status", token=vtoken)[0], 401)
        self.assertEqual(self.h.request("/api/v1/alerts", token=vtoken)[0], 401)
        self.assertEqual(self.h.request("/api/v1/stream/live", token=vtoken)[0], 401)

    def test_n6_revocation_cuts_live_stream(self):
        vtoken, vdata = self.h.login("viewer1", "viewer-password-1", device="stream-revoke")
        atoken, _ = self.h.login("admin1", "admin-password-1")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {vtoken}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            first = resp.readline()
            self.assertTrue(first.startswith(b"--frame"))
            self.h.request(f"/api/v1/admin/devices/{vdata['device_id']}/revoke",
                           method="POST", token=atoken)
            started = time.monotonic()
            # The relay checks revocation every frame, so the socket must close quickly.
            deadline = time.monotonic() + 30
            closed = False
            while time.monotonic() < deadline:
                line = resp.readline()
                if not line:
                    closed = True
                    break
            self.assertTrue(closed, "stream was not cut after revocation")
            self.assertLess(time.monotonic() - started, 60.0)
        finally:
            resp.close()

    # -- N8: URL token must be refused --------------------------------------
    def test_n8_url_token_rejected(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request(f"/api/v1/status?token={token}")
        self.assertEqual(status, 401)

    # -- path traversal -----------------------------------------------------
    def test_snapshot_path_traversal_blocked(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        for bad in ("/snapshots/..%2f..%2fetc%2fpasswd", "/snapshots/../users.json"):
            status, _, _ = self.h.request(bad, token=token)
            self.assertIn(status, (401, 404), bad)

    # -- N9: no credential leakage in logs ----------------------------------
    def test_n9_no_credentials_in_logs(self):
        self.h.request("/api/v1/auth/login", method="POST",
                       body={"username": "viewer1", "password": "viewer-password-1"})
        self.h.request("/api/v1/auth/login", method="POST",
                       body={"username": "viewer1", "password": "leaked-attempt"})
        time.sleep(0.5)
        for name in ("access.jsonl", "auth.jsonl"):
            path = self.h.log_dir / name
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("viewer-password-1", text)
            self.assertNotIn("leaked-attempt", text)

    # -- logout -------------------------------------------------------------
    def test_logout_invalidates_session(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        self.assertEqual(self.h.request("/api/v1/status", token=token)[0], 200)
        self.assertEqual(self.h.request("/api/v1/auth/logout", method="POST", token=token)[0], 204)
        self.assertEqual(self.h.request("/api/v1/status", token=token)[0], 401)

    # -- stream headers -----------------------------------------------------
    def test_webkit_fetch_receives_unmodified_frame_envelope(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/octet-stream")
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.headers.get_content_type(), "application/octet-stream")
            self.assertEqual(resp.headers.get("Vary"), "Accept")
            self.assertEqual(resp.readline().strip(), b"--frame")
            headers = b"".join(resp.readline() for _ in range(8))
            self.assertIn(b"Content-Length:", headers)
            self.assertIn(b"X-Frame-Seq:", headers)

    def test_stream_relays_frame_headers(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {token}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            self.assertIn("multipart/x-mixed-replace", resp.headers.get("Content-Type", ""))
            seen = b""
            for _ in range(12):
                line = resp.readline()
                if not line:
                    break
                seen += line
                if b"X-Frame-Seq" in seen and b"Content-Length" in seen:
                    break
            self.assertIn(b"X-Frame-Seq", seen)
            self.assertIn(b"X-Source-State", seen)
            self.assertIn(b"X-AI-State", seen)
        finally:
            resp.close()

    # -- client session log -------------------------------------------------
    def test_first_frame_is_logged(self):
        token, _ = self.h.login("viewer1", "viewer-password-1", device="log-check")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {token}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            resp.readline()
            time.sleep(0.5)
        finally:
            resp.close()
        time.sleep(0.8)
        path = self.h.log_dir / "client_sessions.jsonl"
        self.assertTrue(path.is_file(), "client_sessions.jsonl not written")
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        # R1 renamed the proxy-side record so it cannot be mistaken for client evidence.
        self.assertTrue(any(e.get("event") == "proxy_first_frame" for e in events))
        # It must carry the R1 correlation fields.
        first = [e for e in events if e.get("event") == "proxy_first_frame"][-1]
        for field in ("schema_revision", "run_id", "candidate_sha", "scenario",
                      "gateway_clock_id", "connection_id"):
            self.assertIn(field, first)


    def test_evidence_log_carries_no_session_identifier(self):
        """R2 section 1: correlation is by connection_id, never by session identifier."""
        token, _ = self.h.login("viewer1", "viewer-password-1", device="corr-check")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {token}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            resp.readline()
            time.sleep(0.4)
        finally:
            resp.close()
        time.sleep(0.8)
        path = self.h.log_dir / "client_sessions.jsonl"
        events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
        first = [e for e in events if e.get("event") == "proxy_first_frame"]
        self.assertTrue(first)
        row = first[-1]
        self.assertNotIn("session_id", row)
        self.assertIn("connection_id", row)
        self.assertTrue(row["connection_id"].startswith("con_"))
        # The session token itself must never appear anywhere in the evidence log.
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(token, text)

    def test_health_reports_disk_headroom(self):
        status, payload, _ = self.h.request("/api/v1/health")
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertIn("stream_state", data)
        # /api/v1/status carries the recording block with real disk numbers.
        token, _ = self.h.login("viewer1", "viewer-password-1")
        _s, body, _h = self.h.request("/api/v1/status", token=token)
        rec = json.loads(body)["recording"]
        self.assertIn("free_bytes", rec)
        self.assertGreater(rec["free_bytes"], 0)

    def test_status_separates_three_fps_columns(self):
        token, _ = self.h.login("viewer1", "viewer-password-1")
        _s, body, _h = self.h.request("/api/v1/status", token=token)
        d = json.loads(body)
        self.assertIn("source_fps", d["camera"])
        self.assertIn("process_fps", d["pipeline"])
        self.assertIn("encoded_fps", d["stream"])
        self.assertIn("web_fps", d["pipeline"])


    def test_stream_never_reports_a_cross_process_latency(self):
        """X-Client-Latency-Ms must be absent or null.

        The backend's X-Frame-Mono comes from its own steady_clock, whose epoch differs
        from the gateway's time.monotonic(). Subtracting the two produced a meaningless
        ~387 s value, so the gateway must not derive a latency from a foreign clock.
        """
        token, _ = self.h.login("viewer1", "viewer-password-1", device="latency-check")
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {token}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            seen = b""
            for _ in range(20):
                line = resp.readline()
                if not line:
                    break
                seen += line
                if b"Content-Length" in seen:
                    break
            if b"X-Client-Latency-Ms:" in seen:
                for raw in seen.split(b"\r\n"):
                    if raw.startswith(b"X-Client-Latency-Ms:"):
                        value = raw.split(b":", 1)[1].strip()
                        self.assertIn(value, (b"null", b""), f"unexpected latency {value!r}")
        finally:
            resp.close()

    def test_service_start_records_git_commit(self):
        path = self.h.log_dir / "stream_events.jsonl"
        self.assertTrue(path.is_file())
        events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
        starts = [e for e in events if e.get("event") == "service_start"]
        self.assertTrue(starts, "service_start not logged")
        self.assertIn("git_commit", starts[-1])
        self.assertIn("version", starts[-1])
        self.assertIn("pid", starts[-1])


    # -- Phase 5.0-R2 client evidence over HTTP ---------------------------
    def _register_terminal(self, tid="T01", kind="desktop", network="lan",
                           method="operator_photo_and_serial"):
        atoken, _ = self.h.login("admin1", "admin-password-1")
        status, payload, _ = self.h.request("/api/v1/test/registry", method="POST", token=atoken,
                                            body={"terminal_id": tid, "expected_kind": kind,
                                                  "expected_network": network,
                                                  "verification_method": method,
                                                  "verification_ref": f"evidence/{tid}.jpg",
                                                  "verified_unix": 1797609900.0})
        self.assertEqual(status, 200, payload)
        return json.loads(payload)

    def test_r2_registry_requires_admin(self):
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request("/api/v1/test/registry", method="POST", token=vtoken,
                                      body={"terminal_id": "T01", "expected_kind": "desktop",
                                            "expected_network": "lan",
                                            "verification_method": "none"})
        self.assertEqual(status, 403)

    def test_r2_registry_code_never_appears_in_logs(self):
        result = self._register_terminal("T01")
        code = result["terminal_code"]
        self.assertTrue(code)
        time.sleep(0.4)
        for name in ("test_registry.jsonl", "access.jsonl", "auth.jsonl"):
            path = self.h.log_dir / name
            if path.is_file():
                self.assertNotIn(code, path.read_text(encoding="utf-8"))

    def test_r2_enroll_and_report_round_trip(self):
        result = self._register_terminal("T02", "mobile", "cellular")
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                                      body={"terminal_id": "T02",
                                            "terminal_code": result["terminal_code"]})
        self.assertEqual(status, 200)

        # Open a stream to obtain a server-issued connection id.
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {vtoken}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            cid = resp.headers.get("X-Connection-Id")
            self.assertTrue(cid and cid.startswith("con_"))
            self.assertEqual(resp.headers.get("X-Terminal-Id"), "T02")
            self.assertEqual(resp.headers.get("X-Schema-Revision"), "p50r2")
            self.assertTrue(resp.headers.get("X-Gateway-Clock-Id", "").startswith("gwc_"))
            self.assertTrue(resp.headers.get("X-Run-Id", "").startswith("run_"))
            resp.readline()

            status, payload, _ = self.h.request(
                "/api/v1/test/report", method="POST", token=vtoken,
                body={"connection_id": cid, "terminal_id": "T02", "records": [
                    {"event": "client_first_display", "client_seq": 1,
                     "client_request_start_mono_ms": 100.0,
                     "client_first_display_mono_ms": 5000.0,
                     "first_display_latency_ms": 4900.0,
                     "source_frame_seq": 10, "frame_fresh": True, "visible": True}]})
            self.assertEqual(status, 200, payload)
            self.assertEqual(json.loads(payload)["accepted"], 1)
        finally:
            resp.close()

    def test_r2_report_without_enrollment_rejected(self):
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request("/api/v1/test/report", method="POST", token=vtoken,
                                      body={"connection_id": "con_" + "0" * 16,
                                            "terminal_id": "T01", "records": [
                                                {"event": "playback_heartbeat", "client_seq": 1,
                                                 "client_mono_ms": 1.0, "source_frame_seq": 1,
                                                 "visible": True, "frame_fresh": True,
                                                 "displayed_frames": 1, "stall_count": 0,
                                                 "stall_ms": 0}]})
        self.assertEqual(status, 409)

    def test_r2_enroll_wrong_code_rejected(self):
        self._register_terminal("T03")
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        status, _, _ = self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                                      body={"terminal_id": "T03", "terminal_code": "wrong"})
        self.assertEqual(status, 403)

    def test_r2_double_enroll_rejected(self):
        result = self._register_terminal("T04")
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        self.assertEqual(self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                                        body={"terminal_id": "T04",
                                              "terminal_code": result["terminal_code"]})[0], 200)
        status, _, _ = self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                                      body={"terminal_id": "T04",
                                            "terminal_code": result["terminal_code"]})
        self.assertEqual(status, 409)

    def test_r2_network_self_report_cannot_claim_cellular(self):
        """A self-declared label alone is never accepted as proof."""
        result = self._register_terminal("T06", "mobile", "cellular")
        vtoken, _ = self.h.login("viewer1", "viewer-password-1")
        self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                       body={"terminal_id": "T06",
                             "terminal_code": result["terminal_code"]})
        req = urllib.request.Request(self.h.url("/api/v1/stream/live"))
        req.add_header("Authorization", f"Bearer {vtoken}")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            cid = resp.headers.get("X-Connection-Id")
            resp.readline()
            status, _, _ = self.h.request("/api/v1/test/network-evidence", method="POST",
                                          token=vtoken,
                                          body={"connection_id": cid,
                                                "network_kind": "cellular",
                                                "method": "client_self_report"})
            self.assertEqual(status, 400)
            # unknown with no independent evidence is allowed, but still needs an owned
            # connection so the proof can be matched to a viewing window.
            status, _, _ = self.h.request("/api/v1/test/network-evidence", method="POST",
                                          token=vtoken,
                                          body={"connection_id": cid,
                                                "network_kind": "unknown", "method": "none"})
            self.assertEqual(status, 204)
            # Evidence naming a connection that does not exist is refused.
            status, _, _ = self.h.request("/api/v1/test/network-evidence", method="POST",
                                          token=vtoken,
                                          body={"connection_id": "con_" + "0" * 16,
                                                "network_kind": "cellular",
                                                "method": "operator_photo",
                                                "evidence_ref": "evidence/x.jpg"})
            self.assertEqual(status, 409)
        finally:
            resp.close()

    def test_r2_accept_page_requires_auth(self):
        self.assertEqual(self.h.request("/accept.html")[0], 401)

    def test_r2_revoked_session_cannot_report(self):
        result = self._register_terminal("T05")
        vtoken, vdata = self.h.login("viewer1", "viewer-password-1")
        atoken, _ = self.h.login("admin1", "admin-password-1")
        self.h.request("/api/v1/test/enroll", method="POST", token=vtoken,
                       body={"terminal_id": "T05",
                             "terminal_code": result["terminal_code"]})
        self.h.request(f"/api/v1/admin/devices/{vdata['device_id']}/revoke",
                       method="POST", token=atoken)
        status, _, _ = self.h.request("/api/v1/test/report", method="POST", token=vtoken,
                                      body={"connection_id": "con_" + "0" * 16,
                                            "terminal_id": "T05", "records": []})
        self.assertEqual(status, 401)


if __name__ == "__main__":
    unittest.main()
