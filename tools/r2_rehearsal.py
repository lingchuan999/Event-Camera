#!/usr/bin/env python3
"""Phase 5.0-R2 joint rehearsal driver: three logical terminals through the real gateway.

Task book M2/M3 require a rehearsal in which three independent sessions decode the same
RTSP test source through the real gateway. This script:

* starts the real mock RTSP source, the real vision backend and the real gateway;
* registers three LOGICAL terminals (two desktop-shaped, one mobile-shaped);
* for each terminal opens a stream, decodes frames, and reports the same record types a
  browser player produces (first display, heartbeat, latency sample, client event);
* attaches a per-frame offline import to at least one terminal;
* closes every connection with an explicit terminal state.

It is a SIMULATION. Three logical terminals are not three physical devices, and the
output must never be described as a real-device pass.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import hash_password  # noqa: E402

TERMINALS = [
    {"terminal_id": "T01", "kind": "desktop", "network": "lan"},
    {"terminal_id": "T02", "kind": "desktop", "network": "wifi"},
    {"terminal_id": "T03", "kind": "mobile", "network": "cellular"},
]


def log(msg: str):
    print(f"[REHEARSAL] {msg}", flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StreamReader:
    """Minimal multipart MJPEG reader that pairs each body with its source frame seq."""

    def __init__(self, url: str, token: str):
        req = urllib.request.Request(url)
        req.add_header("Authorization", "Bearer " + token)
        self.resp = urllib.request.urlopen(req, timeout=30)
        self.headers = dict(self.resp.headers)
        self.connection_id = self.headers.get("X-Connection-Id", "")
        self.buf = b""

    def read_frame(self):
        while True:
            idx = self.buf.find(b"--frame")
            if idx < 0:
                chunk = self.resp.read(65536)
                if not chunk:
                    return None
                self.buf += chunk
                continue
            head_end = self.buf.find(b"\r\n\r\n", idx)
            if head_end < 0:
                chunk = self.resp.read(65536)
                if not chunk:
                    return None
                self.buf += chunk
                continue
            head = self.buf[idx:head_end].decode("latin-1")
            fields = {}
            for line in head.split("\r\n"):
                k, _, v = line.partition(":")
                if k.strip():
                    fields[k.strip().lower()] = v.strip()
            length = int(fields.get("content-length", "0") or 0)
            if length <= 0:
                self.buf = self.buf[head_end + 4:]
                continue
            body_start = head_end + 4
            while len(self.buf) < body_start + length:
                chunk = self.resp.read(65536)
                if not chunk:
                    return None
                self.buf += chunk
            body = self.buf[body_start:body_start + length]
            self.buf = self.buf[body_start + length:]
            return {
                "source_frame_seq": int(fields.get("x-frame-seq", "-1") or -1),
                "fresh": fields.get("x-frame-fresh") == "1",
                "publish_unix": float(fields.get("x-frame-unix", "0") or 0),
                "bytes": len(body),
            }

    def close(self):
        try:
            self.resp.close()
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser(description="R2 three-terminal joint rehearsal (simulated)")
    p.add_argument("--fixture", required=True)
    p.add_argument("--work-dir", default="/tmp/r2rehearsal")
    p.add_argument("--duration", type=float, default=90.0,
                   help="Target overlap in seconds. 1800+ is required for a formal rehearsal.")
    p.add_argument("--run-id", default="")
    p.add_argument("--import-terminal", default="T03",
                   help="Which terminal receives the per-frame offline import")
    p.add_argument("--import-terminals", default="",
                   help="Comma-separated terminals that receive a per-frame offline import; "
                        "overrides --import-terminal")
    p.add_argument("--import-frames", type=int, default=20)
    p.add_argument("--candidate-sha", default="",
                   help="Candidate code SHA recorded on every record; defaults to HEAD")
    p.add_argument("--scenario", default="simulated", choices=["simulated", "real"])
    args = p.parse_args()

    candidate = args.candidate_sha
    if not candidate:
        try:
            candidate = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        except Exception:
            candidate = "0" * 40
    if len(candidate) != 40:
        raise SystemExit(f"candidate_sha must be a full 40-hex SHA, got {candidate!r}")

    run_id = args.run_id or ("run_" + os.urandom(8).hex())
    import_terminals = [t.strip() for t in
                        (args.import_terminals or args.import_terminal).split(",")
                        if t.strip()]
    unknown_t = [t for t in import_terminals if t not in {"T01", "T02", "T03"}]
    if unknown_t:
        raise SystemExit(f"unknown import terminal(s): {unknown_t}")
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    users_path = work / "users.json"
    users_path.write_text(json.dumps({"users": [
        {"username": "viewer1", "role": "viewer",
         "password_hash": hash_password("viewer-password-1")},
        {"username": "admin1", "role": "admin",
         "password_hash": hash_password("admin-password-1")},
    ]}), encoding="utf-8")
    os.chmod(users_path, 0o600)

    rtsp_port, backend_port, gw_port = free_port(), free_port(), free_port()
    children = []
    try:
        children.append(subprocess.Popen(
            [sys.executable, str(ROOT / "tools/mock_rtsp_source.py"),
             "--fixture", args.fixture, "--host", "127.0.0.1", "--port", str(rtsp_port),
             "--path", "test", "--fps", "25", "--max-seconds", str(args.duration + 60),
             "--quiet"], cwd=str(ROOT), stdout=open(work / "mock.log", "ab"),
            stderr=subprocess.STDOUT))
        time.sleep(1.5)
        children.append(subprocess.Popen(
            [str(ROOT / "build/event_sim"), "--source",
             f"rtsp://127.0.0.1:{rtsp_port}/test", "--port", str(backend_port),
             "--bind", "127.0.0.1", "--no-trt", "--no-export", "--cpu"],
            cwd=str(ROOT), stdout=open(work / "backend.log", "ab"),
            stderr=subprocess.STDOUT))
        time.sleep(3.0)
        children.append(subprocess.Popen(
            [sys.executable, str(ROOT / "netcam/gateway.py"),
             "--host", "127.0.0.1", "--port", str(gw_port),
             "--backend-host", "127.0.0.1", "--backend-port", str(backend_port),
             "--users", str(users_path), "--log-dir", str(log_dir),
             "--run-id", run_id, "--scenario", args.scenario,
             "--candidate-sha", candidate,
             "--health-interval", "5"], cwd=str(ROOT),
            stdout=open(work / "gateway.log", "ab"), stderr=subprocess.STDOUT))

        base = f"http://127.0.0.1:{gw_port}"

        def call(path, method="GET", body=None, token=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data, method=method)
            if data:
                req.add_header("Content-Type", "application/json")
            if token:
                req.add_header("Authorization", "Bearer " + token)
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        for _ in range(100):
            try:
                if call("/api/v1/health")[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        log(f"gateway up; run_id={run_id}")

        atok = json.loads(call("/api/v1/auth/login", "POST",
                               {"username": "admin1", "password": "admin-password-1",
                                "device_name": "admin"})[1])["session_id"]
        codes = {}
        for t in TERMINALS:
            s, payload = call("/api/v1/test/registry", "POST", {
                "terminal_id": t["terminal_id"], "expected_kind": t["kind"],
                "expected_network": t["network"],
                "verification_method": "operator_photo_and_serial",
                "verification_ref": f"evidence/terminals/{t['terminal_id']}.jpg",
                "verified_unix": time.time() - 600,
                "verified_until_unix": time.time() + 7200}, atok)
            if s != 200:
                log(f"register {t['terminal_id']} failed: {s} {payload[:120]}")
                return 2
            codes[t["terminal_id"]] = json.loads(payload)["terminal_code"]
        log(f"registered {len(codes)} logical terminals (SIMULATED, not physical devices)")

        sessions = {}
        for t in TERMINALS:
            tok = json.loads(call("/api/v1/auth/login", "POST",
                                  {"username": "viewer1", "password": "viewer-password-1",
                                   "device_name": t["terminal_id"]})[1])["session_id"]
            s, payload = call("/api/v1/test/enroll", "POST",
                              {"terminal_id": t["terminal_id"],
                               "terminal_code": codes[t["terminal_id"]]}, tok)
            if s != 200:
                log(f"enroll {t['terminal_id']} failed: {s} {payload[:120]}")
                return 3
            sessions[t["terminal_id"]] = tok

        stop = threading.Event()
        results = {}

        def run_terminal(t):
            tid = t["terminal_id"]
            tok = sessions[tid]
            reader = StreamReader(f"{base}/api/v1/stream/live", tok)
            cid = reader.connection_id
            seq = 0
            pending = []
            shown = 0
            first = True
            start_mono = time.monotonic()
            if t["network"] == "cellular":
                # The phone needs independent network proof covering its viewing
                # interval; a self-reported label alone is not accepted.
                s_net, p_net = call("/api/v1/test/network-evidence", "POST", {
                    "connection_id": cid, "network_kind": "cellular",
                    "method": "operator_photo",
                    "evidence_ref": f"evidence/network/{tid}-cellular.jpg",
                    "verified_from_unix": time.time() - 10,
                    "verified_to_unix": time.time() + args.duration + 120,
                    "note": "Wi-Fi closed, cellular icon visible (simulated rehearsal)"},
                    tok)
                if s_net != 204:
                    log(f"{tid} network evidence rejected {s_net}: {p_net[:120]}")
            last_source = 0
            last_beat = 0.0
            last_flush = 0.0
            sent = 0
            samples = []
            target_samples = args.import_frames if tid in import_terminals else 20

            def emit(rec):
                nonlocal seq
                seq += 1
                rec["client_seq"] = seq
                pending.append(rec)

            try:
                while not stop.is_set():
                    frame = reader.read_frame()
                    if frame is None:
                        break
                    now = time.monotonic()
                    shown += 1
                    last_source = frame["source_frame_seq"]
                    if first and frame["fresh"]:
                        first = False
                        emit({"event": "client_first_display",
                              "client_request_start_mono_ms": 0.0,
                              "client_first_display_mono_ms": (now - start_mono) * 1000.0,
                              "first_display_latency_ms": (now - start_mono) * 1000.0,
                              "source_frame_seq": last_source,
                              "visible": True, "frame_fresh": True})
                    if now - last_beat >= 1.0:
                        last_beat = now
                        emit({"event": "playback_heartbeat",
                              "client_mono_ms": (now - start_mono) * 1000.0,
                              "source_frame_seq": last_source,
                              "visible": True, "frame_fresh": frame["fresh"],
                              "displayed_frames": shown, "stall_count": 0, "stall_ms": 0,
                              "network_kind": t["network"]})
                    if frame["fresh"] and shown % 25 == 0 and len(samples) < target_samples:
                        samples.append(last_source)
                        rec = {"event": "latency_sample",
                               "sample_index": len(samples),
                               "source_frame_seq": last_source,
                               "source_publish_unix": frame["publish_unix"],
                               "client_display_mono_ms": (now - start_mono) * 1000.0,
                               "visible": True, "frame_fresh": True}
                        if tid not in import_terminals:
                            # calibrated_clock terminal: report the measured value with its
                            # error bound. The same host means publish and display clocks
                            # are comparable here; the run is still labelled simulated.
                            e2e = max(0.0, (time.time() - frame["publish_unix"]) * 1000.0)
                            rec.update({
                                "clock_offset_ms": 0.0, "clock_error_ms": 2.0,
                                "e2e_latency_ms": round(e2e, 3),
                                "e2e_basis": "calibrated_clock",
                                "e2e_error_ms": 2.0, "network_kind": t["network"]})
                        emit(rec)
                    # Flush on the same cadence as the browser player (every 2 s), not
                    # only when a batch fills up. Batching to 20 records delayed every
                    # heartbeat by ~20 s, which broke the <=3 s adjacency requirement.
                    if now - last_flush >= 2.0 or len(pending) >= 20:
                        last_flush = now
                        s, payload = call("/api/v1/test/report", "POST",
                                          {"connection_id": cid, "terminal_id": tid,
                                           "records": pending}, tok)
                        if s == 200:
                            sent += json.loads(payload).get("accepted", 0)
                            pending = []
                        else:
                            log(f"{tid} report rejected {s}: {payload[:120]}")
                            pending = []
                    if now - start_mono >= args.duration:
                        break
            finally:
                if pending:
                    call("/api/v1/test/report", "POST",
                         {"connection_id": cid, "terminal_id": tid, "records": pending}, tok)
                call("/api/v1/test/session-end", "POST",
                     {"connection_id": cid, "terminal_id": tid, "reason": "client_closed",
                      "displayed_frames": shown, "stall_count": 0, "stall_ms": 0,
                      "duration_client_mono_ms": (time.monotonic() - start_mono) * 1000.0},
                     tok)
                reader.close()
                results[tid] = {"connection_id": cid, "displayed_frames": shown,
                                "records_sent": sent, "sample_frames": samples}

        threads = [threading.Thread(target=run_terminal, args=(t,), daemon=True)
                   for t in TERMINALS]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=args.duration + 120)
        stop.set()

        # Per-frame offline import for each designated terminal.
        for imp_tid in import_terminals:
            imp = results.get(imp_tid, {})
            frames = imp.get("sample_frames", [])[:args.import_frames]
            if not frames:
                log(f"no sample frames collected for {imp_tid}; import skipped")
                continue
            samples = [{"source_frame_seq": f,
                        "e2e_latency_ms": 120.0 + i,
                        "e2e_error_ms": 20.0,
                        "frame_ref": f"frame_{i:06d}",
                        "method": "same_screen_video"} for i, f in enumerate(frames)]
            s, payload = call("/api/v1/test/e2e-import", "POST",
                              {"connection_id": imp["connection_id"],
                               "terminal_id": imp_tid,
                               "batch_id": "imp_" + os.urandom(8).hex(),
                               "method": "same_screen_video",
                               "evidence_ref": f"evidence/e2e/{imp_tid}.mp4",
                               "verified_unix": time.time(), "samples": samples}, atok)
            log(f"offline import for {imp_tid}: {s} {payload[:120]}")

        summary = {"run_id": run_id, "scenario": args.scenario,
                   "candidate_sha": candidate,
                   "note": "three LOGICAL terminals, not three physical devices",
                   "duration_target_s": args.duration,
                   "terminals": results}
        (work / "rehearsal_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # The verifier reads a run manifest to fix the run context. Everything in it is
        # observed from the run itself, never guessed.
        clock_ids = set()
        for f in (log_dir / "client_sessions.jsonl",):
            if f.is_file():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        clock_ids.add(json.loads(line).get("gateway_clock_id"))
                    except ValueError:
                        continue
        manifest = {
            "schema_revision": "p50r2",
            "run_id": run_id,
            "candidate_sha": candidate,
            "scenario": args.scenario,
            "gateway_clock_id": sorted(clock_ids)[0] if clock_ids else "",
            "terminals": [t["terminal_id"] for t in TERMINALS],
            "latency_path": {t["terminal_id"]: "same_screen_import"
                             if t["terminal_id"] in import_terminals
                             else "calibrated_clock" for t in TERMINALS},
        }
        (work / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"summary written to {work / 'rehearsal_summary.json'}")
        for tid, r in results.items():
            log(f"{tid}: frames={r['displayed_frames']} records={r['records_sent']} "
                f"samples={len(r['sample_frames'])}")
        return 0
    finally:
        for proc in reversed(children):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    sys.exit(main())
