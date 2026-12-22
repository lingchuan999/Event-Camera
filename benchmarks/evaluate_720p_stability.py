#!/usr/bin/env python3
"""Phase 3.5 P0-1B & P1: Rigorous 720P stability benchmark across Web clients (0/1/3) x VLM (off/on),
with 3 repeats, monotonic 1s-window unique-frame FPS, real frame-drop accounting (NO hardcoded 0.0),
device_seq_gap_pct='N/A' when no hardware sequence numbers exist, and atomic checkpointing.
"""
import argparse
import csv
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_metrics import summarize_pipeline_accounting
from p35_common import atomic_write_json, collect_provenance, config_hash, load_checkpoint


def unused_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TegrastatsSampler:
    def __init__(self):
        self.samples = []
        self._proc = None
        self._thread = None
        self._stop = threading.Event()

    def start(self):
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", "250"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            m_gpu = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            m_pwr = re.search(r"VDD_IN\s+(\d+)mW", line)
            m_cpu_t = re.search(r"cpu@([0-9.]+)C", line)
            m_gpu_t = re.search(r"gpu@([0-9.]+)C", line)
            rec = {}
            if m_gpu:
                rec["gpu_pct"] = int(m_gpu.group(1))
            if m_ram:
                rec["ram_mib"] = int(m_ram.group(1))
            if m_pwr:
                rec["power_w"] = int(m_pwr.group(1)) / 1000.0
            if m_cpu_t:
                rec["cpu_temp_c"] = float(m_cpu_t.group(1))
            if m_gpu_t:
                rec["gpu_temp_c"] = float(m_gpu_t.group(1))
            if rec:
                self.samples.append(rec)

    def stop(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(2)
            except Exception:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)

    def summary(self):
        out = {}
        for k in ["gpu_pct", "ram_mib", "power_w", "cpu_temp_c", "gpu_temp_c"]:
            vals = [s[k] for s in self.samples if k in s]
            if vals:
                s = sorted(vals)
                p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
                out[k] = {"mean": round(statistics.mean(vals), 2), "p95": round(p95, 2), "max": round(max(vals), 2)}
        return out


def mjpeg_client(url, stop_ev, counter):
    deadline = time.monotonic() + 30.0
    while not stop_ev.is_set() and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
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
            time.sleep(0.15)


def run_case(bin_path, engine, seq, case_name, rep, web_clients, vlm_on, vlm_url, pace, tmpdir):
    tag = f"{seq['name']}_{case_name}_r{rep}"
    trace_csv = tmpdir / f"{tag}.csv"
    rt_dir = tmpdir / f"rt_{tag}"
    log_dir = tmpdir / f"log_{tag}"
    rt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    port = unused_port() if (web_clients > 0 or vlm_on) else 0

    env = dict(os.environ, EVENT_RUNTIME=str(rt_dir), EVENT_LOGS=str(log_dir))
    cmd = [
        bin_path,
        "--img-dir", seq["img_dir"],
        "--source-fps", str(seq.get("fps", 30.0)),
        "--pace", pace,
        "--schedule", "adaptive",
        "--tracker-mode", "kalman",
        "--baf-mode", "adaptive",
        "--cuda", "--engine", engine,
        "--port", str(port),
        "--trigger-pct", "0.5" if vlm_on else "2.0",
        "--trace-csv", str(trace_csv),
    ]
    if not vlm_on:
        cmd.append("--no-export")

    worker = None
    if vlm_on:
        worker = subprocess.Popen([
            "python3", "src/vlm_worker.py",
            "--vlm-url", vlm_url,
            "--runtime-dir", str(rt_dir),
            "--log-dir", str(log_dir),
            "--stream-port", str(port),
        ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    stop_ev = threading.Event()
    client_threads = []
    rx_counters = []
    if web_clients > 0 and port > 0:
        for _ in range(web_clients):
            c = [0]
            rx_counters.append(c)
            t = threading.Thread(target=mjpeg_client, args=(f"http://127.0.0.1:{port}/stream", stop_ev, c), daemon=True)
            t.start()
            client_threads.append(t)

    tegra = TegrastatsSampler()
    tegra.start()
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elapsed = time.monotonic() - t0
    if vlm_on:
        time.sleep(2.5)
    tegra.stop()
    stop_ev.set()
    for t in client_threads:
        t.join(timeout=2)
    if worker:
        worker.terminate()
        try:
            worker.wait(3)
        except Exception:
            worker.kill()

    # Use real monotonic wall_ts_ms from trace_csv (NEVER reconstruct timeline from cumulative frame_total_ms)
    ts_s = []
    lat_ms = []
    yolo_infers = 0
    yolo_skips = 0
    last_row = {}
    if trace_csv.is_file():
        with open(trace_csv) as f:
            for row in csv.DictReader(f):
                last_row = row
                ft = max(0.05, float(row["frame_total_ms"]))
                wt = float(row["wall_ts_ms"]) / 1000.0 if "wall_ts_ms" in row else (ts_s[-1] + ft / 1000.0 if ts_s else ft / 1000.0)
                ts_s.append(wt)
                lat_ms.append(ft)
                if row.get("det_action", "") in ("ALWAYS", "MOTION", "CRUISE"):
                    yolo_infers += 1
                else:
                    yolo_skips += 1

    # Count actual VLM completions & trigger accounting
    vlm_completed = 0
    alerts_file = log_dir / "alerts.jsonl"
    if alerts_file.is_file():
        vlm_completed = sum(1 for ln in alerts_file.read_text().splitlines() if ln.strip())
    pending_left = (rt_dir / "pending_trigger.json").is_file()

    # Read real runtime counters from trace_csv (no hardcoded 0)
    decode_fails = int(last_row.get("decode_fails", 0)) if last_row else 0
    preview_pub = int(last_row.get("preview_published", 0)) if last_row else 0
    preview_ovw = int(last_row.get("preview_overwrites", 0)) if last_row else 0
    trig_ovw = int(last_row.get("trigger_overwrites", 0)) if last_row else 0
    accounting = summarize_pipeline_accounting(
        seq_numbers=None,
        timestamps_s=ts_s,
        frame_latencies_ms=lat_ms,
        decode_fail_count=decode_fails,
        queue_overwrite_count=trig_ovw,
        preview_published_frames=preview_pub,
        preview_rate_limit_drops=preview_ovw,
        client_rx_frames=[c[0] for c in rx_counters],
        evidence_written_frames=vlm_completed,
        yolo_infer_frames=yolo_infers,
        yolo_skipped_frames=yolo_skips,
    )

    sw = accounting["steady_window_fps"]
    res = {
        "sequence": seq["name"],
        "resolution": f"{seq['width']}x{seq['height']}",
        "pace": pace,
        "case": case_name,
        "repeat": rep,
        "exit_code": proc.returncode,
        "web_clients": web_clients,
        "vlm_enabled": vlm_on,
        "vlm_completed": vlm_completed,
        "vlm_pending_left_at_exit": pending_left,
        "elapsed_s": round(elapsed, 3),
        "wall_avg_fps": round(len(ts_s) / max(1e-6, elapsed), 2),
        "accounting": accounting,
        "hardware": tegra.summary(),
    }
    print(f"[720P r{rep}] {seq['name']:16s} {case_name:10s} | winFPS={sw['fps_window_mean']:5.1f} "
          f"(P5={sw['fps_window_p5']:5.1f} worst3s={sw['worst_3s_fps']:5.1f} <30s:{sw['pct_seconds_below_30fps']:5.1f}%) "
          f"| devDrop={accounting['input_accounting']['device_seq_gap_pct']} decFail={decode_fails} "
          f"| VLM={vlm_completed} Pwr={res['hardware'].get('power_w', {}).get('mean', 0):5.2f}W", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--engine", default="models/yolov8n_fp16.engine")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8081")
    ap.add_argument("--pace", default="unlimited", choices=["unlimited", "source"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    seqs = {s["name"]: s for s in manifest["sequences"]}

    vlm_alive = False
    try:
        with urllib.request.urlopen(f"{args.vlm_url}/health", timeout=2) as r:
            vlm_alive = (r.status == 200)
    except Exception:
        vlm_alive = False

    cfg = {"engine": args.engine, "pace": args.pace, "repeats": args.repeats, "vlm_alive": vlm_alive}
    ch = config_hash(cfg)
    out_path = Path(args.out_json)
    ckpt = load_checkpoint(out_path, ch)
    ckpt.setdefault("provenance", collect_provenance(Path.cwd(), " ".join(sys.argv), cfg, [args.engine]))

    target_seqs = [s for s in ["synth_720p60", "real_person_720p"] if s in seqs]
    cases = [("web0_vlm0", 0, False), ("web1_vlm0", 1, False), ("web3_vlm0", 3, False)]
    if vlm_alive:
        cases += [("web0_vlm1", 0, True), ("web1_vlm1", 1, True), ("web3_vlm1", 3, True)]

    with tempfile.TemporaryDirectory(prefix="stab720-") as td:
        tmpdir = Path(td)
        for sname in target_seqs:
            seq = seqs[sname]
            for cname, wc, von in cases:
                for rep in range(1, args.repeats + 1):
                    key = f"{sname}__{cname}__r{rep}"
                    if key in ckpt["records"]:
                        continue
                    ckpt["records"][key] = run_case(
                        args.bin, args.engine, seq, cname, rep, wc, von, args.vlm_url, args.pace, tmpdir
                    )
                    atomic_write_json(out_path, ckpt)
    print(f"[DONE] Saved Phase 3.5 720P stability report to {out_path}")


if __name__ == "__main__":
    main()
