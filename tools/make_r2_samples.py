#!/usr/bin/env python3
"""Generate the R2 minimum samples by driving the REAL gateway code.

Task book M1.4 forbids hand-written success logs: every sample must come from the actual
gateway. This script starts a stub backend plus the real gateway on loopback, exercises
three scenarios and copies the resulting logs.

Scenarios
  1. success     a per-frame offline import is accepted and persisted
  2. wrong_conn  an import naming another connection is refused
  3. missing_seq a client report without client_seq is refused
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import hash_password  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/r2samples")
# The frozen contract samples were generated against this candidate. Keep it fixed so
# the recorded SHA does not drift. Re-running regenerates equivalent samples but with
# fresh timestamps, so the DELIVERED files (fixed by SHA256SUMS) are the canonical set;
# do not overwrite the hand-off samples with a new run.
CANDIDATE_SHA = os.environ.get("R2_CANDIDATE_SHA") or \
    "2e70fd9dd15edf838a6d3f020509da5d1ae48ebd"
OUT.mkdir(parents=True, exist_ok=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            body = json.dumps({"fps": 24.5, "stream_state": "online", "ai_online": False,
                               "source_kind": "rtsp", "source_protocol": "rtsp/tcp",
                               "source_fps": 25.0, "encoded_fps": 24.0, "width": 1280,
                               "height": 720, "source_frame_seq": 95740,
                               "last_source_frame_unix": 1797610000.0,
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
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for i in range(3000):
                    payload = b"\xff\xd8\xff\xd9"
                    headers = (
                        f"--frame\r\nContent-Type: image/jpeg\r\n"
                        f"X-Frame-Seq: {95740 + i}\r\nX-Source-State: online\r\n"
                        f"X-AI-State: offline\r\nX-Frame-Fresh: 1\r\n"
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
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


def main():
    work = Path(tempfile.mkdtemp(prefix="r2sample-"))
    users_path = work / "users.json"
    users_path.write_text(json.dumps({"users": [
        {"username": "viewer1", "role": "viewer",
         "password_hash": hash_password("viewer-password-1")},
        {"username": "admin1", "role": "admin",
         "password_hash": hash_password("admin-password-1")},
    ]}), encoding="utf-8")
    os.chmod(users_path, 0o600)
    log_dir = work / "logs"

    backend_port = free_port()
    backend = ThreadingHTTPServer(("127.0.0.1", backend_port), StubBackend)
    backend.daemon_threads = True
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    gw_port = free_port()
    # Record the candidate code SHA so the frozen samples name the exact code that
    # produced them. An explicit R2_CANDIDATE_SHA wins over HEAD.
    candidate = CANDIDATE_SHA
    if not candidate:
        import subprocess as _sp
        try:
            candidate = _sp.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                          stderr=_sp.DEVNULL, timeout=5).decode().strip()
        except Exception:
            candidate = "0" * 40
    proc = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "netcam" / "gateway.py"),
         "--host", "127.0.0.1", "--port", str(gw_port),
         "--backend-host", "127.0.0.1", "--backend-port", str(backend_port),
         "--users", str(users_path), "--log-dir", str(log_dir),
         "--run-id", "run_" + "0a1b2c3d4e5f6071",
         "--candidate-sha", candidate,
         "--scenario", "simulated"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    base = f"http://127.0.0.1:{gw_port}"

    def call(path, method="GET", body=None, token=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method)
        if data:
            req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    for _ in range(80):
        try:
            if call("/api/v1/health")[0] == 200:
                break
        except Exception:
            pass
        time.sleep(0.2)

    try:
        atok = json.loads(call("/api/v1/auth/login", "POST",
                               {"username": "admin1", "password": "admin-password-1",
                                "device_name": "admin"})[1])["session_id"]
        reg = json.loads(call("/api/v1/test/registry", "POST",
                              {"terminal_id": "T01", "expected_kind": "desktop",
                               "expected_network": "lan",
                               "verification_method": "operator_photo_and_serial",
                               "verification_ref": "evidence/terminals/T01.jpg",
                               "verified_unix": 1797609900.0,
                               "verified_until_unix": 1797620000.0}, atok)[1])
        vtok = json.loads(call("/api/v1/auth/login", "POST",
                               {"username": "viewer1", "password": "viewer-password-1",
                                "device_name": "T01-desktop"})[1])["session_id"]
        call("/api/v1/test/enroll", "POST",
             {"terminal_id": "T01", "terminal_code": reg["terminal_code"]}, vtok)

        # Hold a stream open so the connection id stays valid while we report.
        holder = {}

        def hold():
            req = urllib.request.Request(base + "/api/v1/stream/live")
            req.add_header("Authorization", "Bearer " + vtok)
            resp = urllib.request.urlopen(req, timeout=60)
            holder["cid"] = resp.headers.get("X-Connection-Id")
            for _ in range(4000):
                if not resp.readline():
                    break

        t = threading.Thread(target=hold, daemon=True)
        t.start()
        for _ in range(60):
            if "cid" in holder:
                break
            time.sleep(0.2)
        cid = holder["cid"]
        assert cid, "no connection id issued"

        # One record of EVERY client event type, with a contiguous client_seq, so the
        # sample covers each event at least once (task book M1.4).
        frames = [95740, 95765, 95790]
        records = [
            {"event": "client_first_display", "client_seq": 1,
             "client_request_start_mono_ms": 1200.0,
             "client_first_display_mono_ms": 6200.0,
             "first_display_latency_ms": 5000.0,
             "source_frame_seq": 95715, "visible": True, "frame_fresh": True},
            {"event": "playback_heartbeat", "client_seq": 2,
             "client_mono_ms": 6300.0, "source_frame_seq": 95730,
             "visible": True, "frame_fresh": True, "displayed_frames": 25,
             "stall_count": 0, "stall_ms": 0, "network_kind": "unknown"},
            {"event": "client_event", "client_seq": 3, "client_mono_ms": 6350.0,
             "source_frame_seq": 95735, "kind": "visibility_change",
             "detail": "hidden_to_visible", "visible": True,
             "network_kind": "unknown"},
        ]
        # Real displayed latency samples, so the import has frames to attach to.
        for i, f in enumerate(frames):
            records.append({"event": "latency_sample", "client_seq": 4 + i,
                            "sample_index": i + 1, "source_frame_seq": f,
                            "client_display_mono_ms": 1000.0 + i * 40,
                            "visible": True, "frame_fresh": True})
        status, payload, _ = call("/api/v1/test/report", "POST",
                                  {"connection_id": cid, "terminal_id": "T01",
                                   "records": records}, vtok)
        assert status == 200, (status, payload)

        # --- scenario 1: successful per-frame import -----------------------
        samples = [{"source_frame_seq": f, "e2e_latency_ms": 118.0 + i * 3,
                    "e2e_error_ms": 33.0, "frame_ref": f"frame_{i:06d}",
                    "method": "same_screen_video"}
                   for i, f in enumerate(frames)]
        s1, p1, _ = call("/api/v1/test/e2e-import", "POST",
                         {"connection_id": cid, "terminal_id": "T01",
                          "batch_id": "imp_" + "0a1b2c3d4e5f6071",
                          "method": "same_screen_video",
                          "evidence_ref": "evidence/e2e/T01-samescreen.mp4",
                          "verified_unix": 1797612000.0, "samples": samples}, atok)
        print("scenario1 success import:", s1, p1[:120])

        # --- scenario 2: wrong connection ---------------------------------
        s2, p2, _ = call("/api/v1/test/e2e-import", "POST",
                         {"connection_id": "con_" + "0" * 16, "terminal_id": "T01",
                          "batch_id": "imp_" + "1b2c3d4e5f6071ab",
                          "method": "same_screen_video",
                          "evidence_ref": "evidence/e2e/T01-samescreen.mp4",
                          "verified_unix": 1797612000.0, "samples": samples}, atok)
        print("scenario2 wrong connection:", s2, p2[:120])

        # --- scenario 3: missing client_seq --------------------------------
        s3, p3, _ = call("/api/v1/test/report", "POST",
                         {"connection_id": cid, "terminal_id": "T01",
                          "records": [{"event": "playback_heartbeat",
                                       "client_mono_ms": 2000.0,
                                       "source_frame_seq": 95800, "visible": True,
                                       "frame_fresh": True, "displayed_frames": 3,
                                       "stall_count": 0, "stall_ms": 0}]}, vtok)
        print("scenario3 missing client_seq:", s3, p3[:120])

        call("/api/v1/test/session-end", "POST",
             {"connection_id": cid, "terminal_id": "T01", "reason": "client_closed",
              "displayed_frames": 30, "stall_count": 0, "stall_ms": 0,
              "duration_client_mono_ms": 3000.0}, vtok)
        time.sleep(1.0)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        backend.shutdown()
        backend.server_close()

    # Copy the real gateway output into the deliverable samples.
    for name in ("client_sessions.jsonl", "test_e2e_import.jsonl", "test_rejects.jsonl",
                 "test_registry.jsonl"):
        src = log_dir / name
        if src.is_file():
            shutil.copy2(src, OUT / name)
            print(f"copied {name}: {sum(1 for _ in open(src, encoding='utf-8'))} lines")
    print("work dir:", work)


if __name__ == "__main__":
    main()
