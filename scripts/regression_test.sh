#!/usr/bin/env bash
# Phase 3 P2 One-Click Regression Test (run on Jetson or CI host)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "=== 1. Terminology Audit ==="
if git grep -n -E "快系统|慢系统|快慢双系统|System 1|System 2" -- ':!.github/workflows/ci.yml' ':!scripts/regression_test.sh'; then
    echo "[FAIL] Forbidden legacy terms found!" >&2
    exit 1
fi
echo "[PASS] Zero forbidden terms."

echo "=== 2. Build & Unit Tests ==="
make -j2
make test

echo "=== 3. End-to-End Integration Test ==="
python3 tests/integration.py

echo "=== 4. Token Redaction & Health Check ==="
python3 - <<'EOF'
import os, socket, subprocess, tempfile, time, urllib.request, urllib.error, json
with tempfile.TemporaryDirectory() as td:
    env = os.environ.copy()
    env.update(EVENT_RUNTIME=td, EVENT_LOGS=td, EVENT_API_TOKEN="secret123")
    p = subprocess.Popen(["./build/event_sim", "--source", "synth", "--port", "18199", "--no-trt", "--no-export"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        with urllib.request.urlopen("http://127.0.0.1:18199/health", timeout=2) as r:
            assert json.load(r)["status"] == "ok"
        try:
            urllib.request.urlopen("http://127.0.0.1:18199/api/config?threshold=0.25", timeout=2)
            raise AssertionError("Expected 401 without token")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        try:
            urllib.request.urlopen("http://127.0.0.1:18199/api/config?threshold=0.25&token=secret123", timeout=2)
            raise AssertionError("Expected 401 for URL query token")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        try:
            req_get = urllib.request.Request("http://127.0.0.1:18199/api/config?threshold=0.25", headers={"Authorization": "Bearer secret123"})
            urllib.request.urlopen(req_get, timeout=2)
            raise AssertionError("Expected 405 for GET config write")
        except urllib.error.HTTPError as e:
            assert e.code == 405
        # Split-packet POST regression: headers and body sent as two TCP segments;
        # event_sim must keep reading until Content-Length bytes arrive before applying config.
        s = socket.create_connection(("127.0.0.1", 18199), timeout=3)
        s.sendall(b"POST /api/config HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret123\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 14\r\nConnection: close\r\n\r\n")
        time.sleep(0.1)
        s.sendall(b"threshold=0.25")
        resp = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            resp += chunk
        s.close()
        assert resp.startswith(b"HTTP/1.1 200 "), f"Split POST failed: {resp[:160]!r}"
        audit = open(os.path.join(td, "config_audit.log")).read()
        assert "secret123" not in audit and "threshold=0.25" in audit, f"Bad audit log after split POST: {audit}"
        req_post = urllib.request.Request(
            "http://127.0.0.1:18199/api/config",
            data=b"threshold=0.25",
            method="POST",
            headers={"Authorization": "Bearer secret123", "Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req_post, timeout=2) as r:
            assert r.status == 200
        audit = open(os.path.join(td, "config_audit.log")).read()
        assert "secret123" not in audit and "threshold=0.25" in audit, f"Bad audit log: {audit}"
        print("[PASS] Health check, 401/405 auth gates, POST Bearer write, and audit safety verified.")
    finally:
        p.terminate()
        p.wait(5)
EOF

echo "=== ALL REGRESSION CHECKS PASSED ==="
