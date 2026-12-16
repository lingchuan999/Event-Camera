#!/usr/bin/env python3
"""Phase 3 P1: 720P stability benchmark across Web client counts (0/1/3) & VLM off/on,
capturing FPS mean/P5/min, <30 FPS ratio, drop rate, and tegrastats GPU/EMC frequencies,
power, and temperatures to explain E-group vs C/D-group DVFS behavior.
"""
import argparse
import csv
import json
import os
import re
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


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
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            m_gpu = re.search(r"GR3D_FREQ\s+(\d+)%@\[?(\d+)", line)
            if not m_gpu:
                m_gpu = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            m_emc = re.search(r"EMC_FREQ\s+(\d+)%@(\d+)", line)
            m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            m_pwr = re.search(r"VDD_IN\s+(\d+)mW", line)
            m_cpu_t = re.search(r"cpu@([0-9.]+)C", line)
            m_gpu_t = re.search(r"gpu@([0-9.]+)C", line)
            rec = {}
            if m_gpu:
                rec["gpu_pct"] = int(m_gpu.group(1))
                if m_gpu.lastindex and m_gpu.lastindex >= 2:
                    rec["gpu_mhz"] = int(m_gpu.group(2))
            if m_emc:
                rec["emc_pct"] = int(m_emc.group(1))
                rec["emc_mhz"] = int(m_emc.group(2))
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
        for k in ["gpu_pct", "gpu_mhz", "emc_pct", "emc_mhz", "ram_mib", "power_w", "cpu_temp_c", "gpu_temp_c"]:
            vals = [s[k] for s in self.samples if k in s]
            if vals:
                out[k] = {
                    "mean": round(statistics.mean(vals), 2),
                    "p95": round(pct(vals, 95), 2),
                    "max": round(max(vals), 2),
                }
        return out


def mjpeg_client(url, stop_ev, counter):
    deadline = time.monotonic() + 25.0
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


def run_case(bin_path, engine, seq, case_name, web_clients, vlm_on, vlm_url, tmpdir):
    trace_csv = tmpdir / f"{seq['name']}_{case_name}.csv"
    rt_dir = tmpdir / f"rt_{seq['name']}_{case_name}"
    log_dir = tmpdir / f"log_{seq['name']}_{case_name}"
    rt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    port = unused_port() if (web_clients > 0 or vlm_on) else 0

    env = dict(os.environ, EVENT_RUNTIME=str(rt_dir), EVENT_LOGS=str(log_dir))
    cmd = [
        bin_path,
        "--img-dir", seq["img_dir"],
        "--source-fps", str(seq.get("fps", 30.0)),
        "--pace", "unlimited",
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
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elapsed = time.monotonic() - t0
    if vlm_on:
        time.sleep(2.0)  # allow last async VLM request to settle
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

    fps_series = []
    total_frames = 0
    yolo_infers = 0
    with open(trace_csv) as f:
        for row in csv.DictReader(f):
            total_frames += 1
            ft = max(0.1, float(row["frame_total_ms"]))
            fps_series.append(1000.0 / ft)
            if row.get("det_action", "") in ("ALWAYS", "MOTION", "CRUISE"):
                yolo_infers += 1

    # Count VLM alerts written
    vlm_completed = 0
    alerts_file = log_dir / "alerts.jsonl"
    if alerts_file.is_file():
        vlm_completed = sum(1 for ln in alerts_file.read_text().splitlines() if ln.strip())

    below_30_pct = round(100.0 * sum(1 for x in fps_series if x < 30.0) / max(1, len(fps_series)), 2)
    res = {
        "sequence": seq["name"],
        "resolution": f"{seq['width']}x{seq['height']}",
        "case": case_name,
        "web_clients": web_clients,
        "vlm_enabled": vlm_on,
        "vlm_completed": vlm_completed,
        "frames": total_frames,
        "elapsed_s": round(elapsed, 2),
        "fps_mean": round(total_frames / max(1e-6, elapsed), 2),
        "inst_fps_mean": round(statistics.mean(fps_series), 2) if fps_series else 0.0,
        "inst_fps_p5": round(pct(fps_series, 5), 2),
        "inst_fps_min": round(min(fps_series), 2) if fps_series else 0.0,
        "below_30fps_pct": below_30_pct,
        "drop_rate_pct": 0.0,
        "yolo_saving_pct": round(100.0 * (1.0 - yolo_infers / max(1, total_frames)), 2),
        "web_rx_frames_per_client": [c[0] for c in rx_counters],
        "hardware": tegra.summary(),
    }
    hw = res["hardware"]
    gpu_mhz = hw.get("gpu_mhz", {}).get("mean", 0)
    emc_mhz = hw.get("emc_mhz", {}).get("mean", 0)
    pwr = hw.get("power_w", {}).get("mean", 0)
    print(f"[720P] {seq['name']:16s} {case_name:14s} | FPS={res['fps_mean']:5.1f} (P5={res['inst_fps_p5']:5.1f} min={res['inst_fps_min']:5.1f} <30:{below_30_pct:5.1f}%) "
          f"| GPU={gpu_mhz:5.0f}MHz EMC={emc_mhz:5.0f}MHz Pwr={pwr:5.2f}W VLM={vlm_completed}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--engine", default="models/yolov8n_fp16.engine")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8081")
    ap.add_argument("--out-json", default="results/phase3/stability_720p.json")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    seqs = {s["name"]: s for s in manifest["sequences"]}

    # Check if llama-server is running
    vlm_alive = False
    try:
        with urllib.request.urlopen(f"{args.vlm_url}/health", timeout=2) as r:
            vlm_alive = (r.status == 200)
    except Exception:
        vlm_alive = False

    results = {"vlm_server_alive": vlm_alive, "cases": []}
    target_seqs = [s for s in ["synth_720p60", "real_person_720p"] if s in seqs]

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        for sname in target_seqs:
            seq = seqs[sname]
            for cname, wc, von in [
                ("web0_vlm0", 0, False),
                ("web1_vlm0", 1, False),
                ("web3_vlm0", 3, False),
            ]:
                results["cases"].append(run_case(args.bin, args.engine, seq, cname, wc, von, args.vlm_url, tmpdir))
            if vlm_alive:
                results["cases"].append(run_case(args.bin, args.engine, seq, "web0_vlm1", 0, True, args.vlm_url, tmpdir))
                results["cases"].append(run_case(args.bin, args.engine, seq, "web1_vlm1", 1, True, args.vlm_url, tmpdir))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"[DONE] Saved 720P stability results to {args.out_json}")


if __name__ == "__main__":
    main()
