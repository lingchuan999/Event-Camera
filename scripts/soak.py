#!/usr/bin/env python3
"""Run on Jetson from the project root. Uses independent ports, files and PIDs.
Supports --loop, --loop-reset-state, --web-clients, real monotonic trace CSV,
and full trigger_id reconciliation on exit.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import os
import re
import signal
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from frame_metrics import compute_windowed_fps, percentile
from trigger_reconcile import reconcile_trigger_log
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_config import (
    DEFAULT_CANDIDATE_ENGINE,
    DEFAULT_VLM_CTX,
    resolve_engine_path,
    write_runtime_manifest,
)

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=int, default=1800)
parser.add_argument("--source", default="synth", help="synth | /dev/video0 | tcp | video.mp4")
parser.add_argument("--img-dir", default="", help="Optional image directory playback source")
parser.add_argument("--source-fps", type=float, default=30.0)
parser.add_argument("--pace", default="source", choices=["unlimited", "source"])
parser.add_argument("--pace-mode", default="deadline", choices=["deadline", "relative"])
parser.add_argument("--pace-lead-ms", type=float, default=0.0)
parser.add_argument("--pace-trace-csv", default="", help="Optional per-frame pacing trace path")
parser.add_argument("--engine-hi", default="", help="Optional high-resolution TensorRT engine (E experiments)")
parser.add_argument("--hi-every", type=int, default=0, help="Every N-th full detection uses --engine-hi")
parser.add_argument("--vlm-response-mode", default="maxlen", choices=["current", "jsonschema", "maxlen"],
                    help="Structured-output constraint mode for the semantic judgement module "
                         "(maxlen = Phase 4.8 C fix: per-string maxLength)")
parser.add_argument("--vlm-max-attempts", type=int, default=2, choices=[1, 2],
                    help="At most one bounded retry on invalid structured output")
parser.add_argument("--loop", action="store_true", help="Explicitly loop image directory playback")
parser.add_argument("--loop-reset-state", type=int, default=1, help="Reset event/tracker state at loop wrap (1/0)")
parser.add_argument("--web-clients", type=int, default=1, help="Number of concurrent MJPEG preview clients")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--engine", default=DEFAULT_CANDIDATE_ENGINE)
parser.add_argument("--trigger-pct", type=float, default=0.5)
parser.add_argument("--vlm-max-tokens", type=int, default=160)
parser.add_argument("--vlm-poll-ms", type=float, default=20.0)
parser.add_argument("--out-dir", default="", help="Optional fixed output directory")
parser.add_argument("--no-vlm", action="store_true", help="Disable llama-server & vlm_worker (for L0 loop check)")
args = parser.parse_args()
if args.seconds < 1:
    parser.error("Duration must be positive")
try:
    resolved_engine = resolve_engine_path(args.engine, Path(__file__).resolve().parents[1])
except FileNotFoundError as exc:
    parser.error(str(exc))

ports_to_check = [18080] if args.no_vlm else [18080, 18081]
for port in ports_to_check:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", port))


def shutdown(*_):
    raise SystemExit(130)


signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGHUP, shutdown)
out = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="event-soak-"))
out.mkdir(parents=True, exist_ok=True)
print(out, flush=True)

input_type = (
    "img_dir_playback" if args.img_dir
    else ("v4l2_camera" if args.source.startswith("/dev/video")
          else ("synthetic" if args.source == "synth" else "video_or_tcp"))
)
meta = {
    "input_type": input_type,
    "source": args.img_dir or args.source,
    "source_fps": args.source_fps,
    "pace": args.pace,
    "loop": bool(args.loop),
    "loop_reset_state": int(args.loop_reset_state),
    "web_clients": args.web_clients,
    "vlm_enabled": not args.no_vlm,
    "width": args.width,
    "height": args.height,
    "engine": args.engine,
    "target_seconds": args.seconds,
    "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "soak_pid": os.getpid(),
}
(out / "soak_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
write_runtime_manifest(
    out / "runtime_manifest.json",
    root=Path(__file__).resolve().parents[1],
    entrypoint="scripts/soak.py",
    source=args.img_dir or args.source,
    engine_path=resolved_engine,
    schedule="adaptive",
    trigger_pct=args.trigger_pct,
    vlm_enabled=not args.no_vlm,
    vlm_ctx=DEFAULT_VLM_CTX,
    vlm_max_tokens=args.vlm_max_tokens,
    vlm_poll_ms=args.vlm_poll_ms,
    extra={"pace": args.pace, "source_fps": args.source_fps, "web_clients": args.web_clients,
           "pace_mode": args.pace_mode, "pace_lead_ms": args.pace_lead_ms,
           "engine_hi": args.engine_hi or None, "hi_every": args.hi_every,
           "vlm_response_mode": args.vlm_response_mode,
           "vlm_max_attempts": args.vlm_max_attempts},
)

os.environ.update(EVENT_RUNTIME=str(out / "run"), EVENT_LOGS=str(out / "logs"), EVENT_RUN_ID=out.name)
children: list[tuple[str, sp.Popen]] = []


def start(name, cmd):
    with (out / f"{name}.log").open("w") as log:
        p = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT)
        children.append((name, p))
        return p


def check():
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    if mem["MemAvailable"] < 460800 or mem["SwapFree"] < 850000:
        raise RuntimeError(f"Low memory cutoff: MemAvailable={mem['MemAvailable']}kB SwapFree={mem['SwapFree']}kB")
    for name, p in children:
        rc = p.poll()
        if rc is not None:
            raise RuntimeError(f"Child process '{name}' (pid={p.pid}) exited unexpectedly with code {rc}")


def read(url):
    with urllib.request.urlopen("http://127.0.0.1:" + url, timeout=3) as response:
        return json.load(response)


def mjpeg_client(url, stop_ev, counter):
    while not stop_ev.is_set():
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                buf = b""
                while not stop_ev.is_set():
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\xff\xd9" in buf:
                        idx = buf.index(b"\xff\xd9") + 2
                        buf = buf[idx:]
                        counter[0] += 1
        except Exception:
            time.sleep(0.2)


stop_clients = threading.Event()
client_threads = []
client_rx = []
trace_csv = out / "trace.csv"
elapsed_actual = 0.0
failure_reason = ""

try:
    start("stats", ["tegrastats", "--interval", "1000"])
    if not args.no_vlm:
        start("model", [
            str(Path.home() / "llama.cpp/build/bin/llama-server"),
            "-m", "models/vlm/Qwen3.5-2B-Q4_K_M.gguf",
            "--mmproj", "models/vlm/mmproj-Qwen3.5-2B-F16.gguf",
            "-ngl", "99", "-c", "1024",
            "--parallel", "1", "--cache-ram", "0", "--reasoning-budget", "0",
            "--port", "18081", "--host", "127.0.0.1",
        ])
        for _ in range(60):
            check()
            try:
                if read("18081/health")["status"] == "ok":
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("Model startup timeout")
        start("worker", [
            "python3", "src/vlm_worker.py",
            "--vlm-url", "http://127.0.0.1:18081",
            "--stream-port", "18080",
            "--max-tokens", str(args.vlm_max_tokens),
            "--poll-ms", str(args.vlm_poll_ms),
            "--response-mode", args.vlm_response_mode,
            "--max-attempts", str(args.vlm_max_attempts),
            "--runtime-dir", str(out / "run"),
            "--log-dir", str(out / "logs"),
        ])

    vision_cmd = [
        "build/event_sim", "--port", "18080", "--trigger-pct", str(args.trigger_pct),
        "--cuda", "--engine", args.engine,
        "--width", str(args.width), "--height", str(args.height),
        "--schedule", "adaptive", "--tracker-mode", "kalman", "--baf-mode", "adaptive",
        "--trace-csv", str(trace_csv),
        "--duration-sec", str(args.seconds + 30),
    ]
    if args.no_vlm:
        vision_cmd.append("--no-export")
    if args.img_dir:
        vision_cmd += ["--img-dir", args.img_dir, "--source-fps", str(args.source_fps), "--pace", args.pace,
                       "--pace-mode", args.pace_mode, "--pace-lead-ms", str(args.pace_lead_ms)]
        if args.pace_trace_csv:
            vision_cmd += ["--pace-trace-csv", args.pace_trace_csv]
        if args.engine_hi and args.hi_every > 0:
            vision_cmd += ["--engine-hi", args.engine_hi, "--hi-every", str(args.hi_every)]
        if args.loop:
            vision_cmd += ["--loop", "--loop-reset-state", str(args.loop_reset_state)]
    else:
        vision_cmd += ["--source", args.source, "--fps", str(int(args.source_fps))]
    start("vision", vision_cmd)

    # Save PIDs immediately
    (out / "pids.json").write_text(json.dumps({n: p.pid for n, p in children}, indent=2), encoding="utf-8")

    # Wait for HTTP server & first CUDA/TRT frame ready
    for _ in range(40):
        check()
        try:
            st0 = read("18080/api/stats")
            if st0.get("width", 0) > 0 and st0.get("trt_loaded"):
                break
        except OSError:
            pass
        time.sleep(0.5)

    for _ in range(args.web_clients):
        c = [0]
        client_rx.append(c)
        t = threading.Thread(target=mjpeg_client, args=("http://127.0.0.1:18080/stream", stop_clients, c), daemon=True)
        t.start()
        client_threads.append(t)

    begin = time.monotonic()
    with (out / "samples.jsonl").open("w") as f:
        while time.monotonic() - begin < args.seconds:
            check()
            stats = read("18080/api/stats")
            if not stats["trt_loaded"] or "CUDA" not in stats["backend"]:
                raise RuntimeError(f"Invalid backend/trt state: {stats}")
            f.write(json.dumps(dict(elapsed=round(time.monotonic() - begin, 2), **stats)) + "\n")
            f.flush()
            time.sleep(1)
    elapsed_actual = time.monotonic() - begin
    check()
    print(f"Completed {elapsed_actual:.2f}s", flush=True)
except Exception as exc:
    failure_reason = str(exc)
    print(f"[SOAK FAILED] {failure_reason}", file=sys.stderr, flush=True)
    raise
finally:
    stop_clients.set()
    for t in client_threads:
        t.join(timeout=2)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for _, child in reversed(children):
        child.terminate()
        try:
            child.wait(5)
        except sp.TimeoutExpired:
            child.kill()
            child.wait()

    # Summarize trace.csv, tegrastats, alerts, and trigger_accounting
    wall_ts_s, frame_lats, det_lats = [], [], []
    prev_ts = -1.0
    ts_regressions = 0
    loop_boundaries = 0
    boundary_false_triggers = 0
    max_loop_idx = 0
    last_row = {}
    if trace_csv.is_file():
        with open(trace_csv) as f:
            for row in csv.DictReader(f):
                last_row = row
                ts_ms = float(row["ts_ms"])
                if prev_ts >= 0.0 and ts_ms <= prev_ts:
                    ts_regressions += 1
                prev_ts = ts_ms
                wall_ts_s.append(float(row["wall_ts_ms"]) / 1000.0)
                frame_lats.append(float(row["frame_total_ms"]))
                if row["det_action"] in ("ALWAYS", "MOTION", "CRUISE"):
                    det_lats.append(float(row["det_total_ms"]))
                if int(row.get("is_loop_boundary", "0")) == 1:
                    loop_boundaries += 1
                    if int(row.get("triggered", "0")) == 1:
                        boundary_false_triggers += 1
                max_loop_idx = max(max_loop_idx, int(row.get("loop_idx", "0")))

    win_fps = compute_windowed_fps(wall_ts_s, frame_lats, trim_start_s=2.0, trim_end_s=1.0)
    # Tegrastats summary
    rams, swaps, pwrs, cpu_ts, gpu_ts = [], [], [], [], []
    if (out / "stats.log").is_file():
        for line in (out / "stats.log").read_text(errors="ignore").splitlines():
            m = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            if m: rams.append(int(m.group(1)))
            m = re.search(r"SWAP\s+(\d+)/(\d+)MB", line)
            if m: swaps.append(int(m.group(1)))
            m = re.search(r"VDD_IN\s+(\d+)mW", line)
            if m: pwrs.append(int(m.group(1)) / 1000.0)
            m = re.search(r"cpu@([0-9.]+)C", line)
            if m: cpu_ts.append(float(m.group(1)))
            m = re.search(r"gpu@([0-9.]+)C", line)
            if m: gpu_ts.append(float(m.group(1)))

    # Strict per-ID trigger accounting reconciliation (P0-1) + stage latency breakdown (P0-2)
    acct_file = out / "run" / "trigger_accounting.jsonl"
    reconciled = reconcile_trigger_log(acct_file)

    vlm_e2e = []
    stage_ms = {k: [] for k in ("wait_claim_ms", "prep_encode_ms", "http_roundtrip_ms", "parse_ms", "evidence_ms", "e2e_total_ms")}
    vlm_ok_cnt = 0
    vlm_err_cnt = 0
    alerts_file = out / "logs" / "alerts.jsonl"
    if alerts_file.is_file():
        for ln in alerts_file.read_text(errors="ignore").splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    if rec.get("vlm_succeeded", rec.get("level") != "error"):
                        vlm_ok_cnt += 1
                    else:
                        vlm_err_cnt += 1
                    if rec.get("end_to_end_s") is not None:
                        vlm_e2e.append(float(rec["end_to_end_s"]))
                    tm = rec.get("timings_ms") or {}
                    for k in stage_ms:
                        if tm.get(k) is not None:
                            stage_ms[k].append(float(tm[k]))
                except Exception:
                    pass

    stage_summary = {}
    for k, vals in stage_ms.items():
        if vals:
            stage_summary[k] = {
                "mean": round(statistics.mean(vals), 2),
                "p50": round(percentile(vals, 50), 2),
                "p95": round(percentile(vals, 95), 2),
                "p99": round(percentile(vals, 99), 2),
            }
    over_3s = sum(1 for x in vlm_e2e if x > 3.0)

    script_ok = (not failure_reason)
    vlm_p95 = round(percentile(vlm_e2e, 95), 3) if vlm_e2e else None
    yolo_p95 = round(percentile(det_lats, 95), 2) if det_lats else 0.0
    ram_max = max(rams) if rams else None
    criteria_checks = {
        "fps_mean_ge_30": win_fps["fps_window_mean"] >= 30.0,
        "sec_ge_30_at_least_95pct": (100.0 - win_fps["pct_seconds_below_30fps"]) >= 95.0,
        "yolo_p95_le_20ms": yolo_p95 <= 20.0,
        "vlm_p95_le_3s": (vlm_p95 <= 3.0) if (vlm_p95 is not None) else None,
        "ram_max_le_5632mib": (ram_max <= 5632) if (ram_max is not None) else None,
        "trigger_partition_valid": reconciled["partition_valid"],
    }
    all_criteria_pass = script_ok and all(v is True for v in criteria_checks.values() if v is not None)

    summary = {
        "script_status": "PASS" if script_ok else "FAIL",
        "criteria_passed": all_criteria_pass,
        "criteria_checks": criteria_checks,
        "status": "PASS" if script_ok else "FAIL",
        "failure_reason": failure_reason,
        "meta": meta,
        "actual_elapsed_s": round(elapsed_actual, 2),
        "total_frames": len(wall_ts_s),
        "overall_fps": round(len(wall_ts_s) / max(1e-6, (wall_ts_s[-1] - wall_ts_s[0])) if len(wall_ts_s) >= 2 else 0.0, 2),
        "steady_window_fps": win_fps,
        "loop_stats": {
            "completed_wraps": loop_boundaries,
            "max_loop_idx": max_loop_idx,
            "timestamp_regressions": ts_regressions,
            "boundary_false_triggers": boundary_false_triggers,
        },
        "yolo_det_p95_ms": yolo_p95,
        "preview_and_drops": {
            "device_seq_gap_pct": "N/A",
            "decode_fails": int(last_row.get("decode_fails", 0)) if last_row else 0,
            "preview_published": int(last_row.get("preview_published", 0)) if last_row else 0,
            "preview_overwrites": int(last_row.get("preview_overwrites", 0)) if last_row else 0,
            "client_rx_frames": [c[0] for c in client_rx],
        },
        "trigger_accounting": {
            **reconciled,
            "pending_left_at_exit": (out / "run" / "pending_trigger.json").is_file(),
            "vlm_succeeded_alerts": vlm_ok_cnt,
            "vlm_error_alerts": vlm_err_cnt,
            "vlm_over_3s_count": over_3s,
            "vlm_e2e_p50_s": round(percentile(vlm_e2e, 50), 3) if vlm_e2e else None,
            "vlm_e2e_p95_s": vlm_p95,
            "vlm_e2e_p99_s": round(percentile(vlm_e2e, 99), 3) if vlm_e2e else None,
            "stage_latency_ms": stage_summary,
            "overlap_note": "http_roundtrip_ms includes llama-server inference time; do NOT add server time separately.",
        },
        "hardware": {
            "ram_mib_max": ram_max,
            "ram_mib_first_10pct_mean": round(statistics.mean(rams[:max(1, len(rams)//10)]), 1) if rams else None,
            "ram_mib_last_10pct_mean": round(statistics.mean(rams[-max(1, len(rams)//10):]), 1) if rams else None,
            "swap_mib_max": max(swaps) if swaps else None,
            "power_w_mean": round(statistics.mean(pwrs), 2) if pwrs else None,
            "cpu_temp_max_c": max(cpu_ts) if cpu_ts else None,
            "gpu_temp_max_c": max(gpu_ts) if gpu_ts else None,
        },
    }
    (out / "soak_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[SOAK SUMMARY]", json.dumps({
        "status": summary["status"],
        "elapsed_s": summary["actual_elapsed_s"],
        "frames": summary["total_frames"],
        "wraps": loop_boundaries,
        "ts_reg": ts_regressions,
        "bnd_trig": boundary_false_triggers,
        "winFPS": win_fps["fps_window_mean"],
        "<30s%": win_fps["pct_seconds_below_30fps"],
        "ramMax": summary["hardware"]["ram_mib_max"],
        "vlmDone": len(vlm_e2e),
        "vlmP95": summary["trigger_accounting"]["vlm_e2e_p95_s"],
    }, ensure_ascii=False), flush=True)
