#!/usr/bin/env python3
"""
Run 3-group controlled A/B/C experiments on Jetson Orin Nano Super:
  Group A: Event scheduling OFF (always YOLO every frame), VLM OFF
  Group B: Event scheduling ON  (on-demand YOLO + 1/10 cruise), VLM OFF
  Group C: Event scheduling ON  (on-demand YOLO + 1/10 cruise), VLM ON (Qwen3.5-2B)

Each group is repeated N times (default 3) with identical hardware, input, model,
resolution, and thresholds. Simultaneously samples tegrastats (CPU/GPU utilization,
RAM, Swap, power, CPU/GPU temperature), Web MJPEG receiver FPS, and VLM latency.
"""

import argparse
import csv
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np


def pct_stats(arr: list[float]) -> dict:
    if not arr:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    a = np.array(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 3),
        "min": round(float(np.min(a)), 3),
        "max": round(float(np.max(a)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
    }


def parse_tegrastats_line(line: str) -> dict | None:
    # Example Jetson Orin Nano tegrastats line:
    # RAM 4620/7620MB ... SWAP 1032/3810MB ... CPU [15%@1728,12%@1728,...] ... GR3D_FREQ 76% ... cpu@59.5C ... gpu@58.2C ... tj@61.3C ... VDD_IN 14500mW/14500mW
    m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
    if not m_ram:
        return None
    rec = {
        "ram_mib": float(m_ram.group(1)),
        "ram_total_mib": float(m_ram.group(2)),
    }
    m_swap = re.search(r"SWAP\s+(\d+)/(\d+)MB", line)
    if m_swap:
        rec["swap_mib"] = float(m_swap.group(1))
    m_cpu = re.search(r"CPU\s+\[([^\]]+)\]", line)
    if m_cpu:
        loads = [float(x) for x in re.findall(r"(\d+)%@", m_cpu.group(1))]
        if loads:
            rec["cpu_pct"] = sum(loads) / len(loads)
    m_gpu = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    if m_gpu:
        rec["gpu_pct"] = float(m_gpu.group(1))
    m_cpu_t = re.search(r"cpu@([0-9.]+)C", line)
    if m_cpu_t:
        rec["cpu_temp_c"] = float(m_cpu_t.group(1))
    m_gpu_t = re.search(r"gpu@([0-9.]+)C", line)
    if m_gpu_t:
        rec["gpu_temp_c"] = float(m_gpu_t.group(1))
    m_tj = re.search(r"tj@([0-9.]+)C", line)
    if m_tj:
        rec["tj_temp_c"] = float(m_tj.group(1))
    m_pwr = re.search(r"VDD_IN\s+(\d+)mW", line)
    if m_pwr:
        rec["power_w"] = float(m_pwr.group(1)) / 1000.0
    return rec


class MjpegProbe(threading.Thread):
    """Connects to /stream to measure real Web MJPEG display FPS during the run."""

    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.url = f"http://127.0.0.1:{port}/stream"
        self.stop_event = threading.Event()
        self.timestamps = []
        self.bytes_list = []

    def run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self.stop_event.is_set():
            try:
                with opener.open(self.url, timeout=3) as resp:
                    while not self.stop_event.is_set():
                        line = resp.readline(256)
                        if not line:
                            break
                        if line.strip() == b"--frame":
                            cl = 0
                            while True:
                                h = resp.readline(256).strip()
                                if not h:
                                    break
                                if h.lower().startswith(b"content-length:"):
                                    cl = int(h.split(b":", 1)[1].strip())
                            if cl > 0:
                                data = resp.read(cl)
                                if len(data) == cl:
                                    self.timestamps.append(time.monotonic())
                                    self.bytes_list.append(cl)
            except Exception:
                time.sleep(0.2)


def start_llama_server(port: int, root: Path, log_path: Path):
    llama_bin = Path.home() / "llama.cpp/build/bin/llama-server"
    weights = root / "models/vlm/Qwen3.5-2B-Q4_K_M.gguf"
    mmproj = root / "models/vlm/mmproj-Qwen3.5-2B-F16.gguf"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(llama_bin),
            "-m", str(weights),
            "--mmproj", str(mmproj),
            "-ngl", "99",
            "-c", "1024",
            "--parallel", "1",
            "--cache-ram", "0",
            "--reasoning-budget", "0",
            "--port", str(port),
            "--host", "127.0.0.1",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(90):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited prematurely")
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if json.load(r).get("status") == "ok":
                    return proc, log_f
        except OSError:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("llama-server health timeout")


def run_single_trial(group: str, repeat_idx: int, seq: dict, bin_path: str, engine: str,
                     root: Path, port: int, vlm_port: int, pace: str, conf: float,
                     threshold: float, trigger_pct: float, warmup: int) -> dict:
    schedule = "always" if group == "A" else "event"
    enable_vlm = (group == "C")

    with tempfile.TemporaryDirectory(prefix=f"abc-{group}-{repeat_idx}-") as tmp:
        tmp_dir = Path(tmp)
        run_dir = tmp_dir / "run"
        log_dir = tmp_dir / "logs"
        trace_csv = tmp_dir / "trace.csv"
        ts_log = tmp_dir / "tegrastats.log"

        env = os.environ.copy()
        env["EVENT_RUNTIME"] = str(run_dir)
        env["EVENT_LOGS"] = str(log_dir)

        tegra_f = open(ts_log, "w")
        tegra_proc = subprocess.Popen(
            ["tegrastats", "--interval", "500"],
            stdout=tegra_f,
            stderr=subprocess.STDOUT,
        )

        worker_proc = None
        worker_f = None
        if enable_vlm:
            worker_f = open(tmp_dir / "worker.log", "w")
            worker_proc = subprocess.Popen(
                [
                    sys.executable, str(root / "src/vlm_worker.py"),
                    "--vlm-url", f"http://127.0.0.1:{vlm_port}",
                    "--runtime-dir", str(run_dir),
                    "--log-dir", str(log_dir),
                    "--stream-port", str(port),
                ],
                stdout=worker_f,
                stderr=subprocess.STDOUT,
                env=env,
            )

        probe = MjpegProbe(port)
        probe.start()

        cmd = [
            bin_path,
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", pace,
            "--schedule", schedule,
            "--engine", engine,
            "--conf", str(conf),
            "--threshold", str(threshold),
            "--trigger-pct", str(trigger_pct),
            "--warmup", str(warmup),
            "--port", str(port),
            "--cuda",
            "--trace-csv", str(trace_csv),
        ]
        if not enable_vlm:
            cmd.append("--no-export")

        t0 = time.monotonic()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        elapsed_s = time.monotonic() - t0

        # If VLM enabled, allow any in-flight VLM request to finish (up to 6s)
        if enable_vlm:
            time.sleep(3.5)

        probe.stop_event.set()
        probe.join(timeout=2)

        tegra_proc.terminate()
        try:
            tegra_proc.wait(3)
        except subprocess.TimeoutExpired:
            tegra_proc.kill()
        tegra_f.close()

        if worker_proc:
            worker_proc.terminate()
            try:
                worker_proc.wait(3)
            except subprocess.TimeoutExpired:
                worker_proc.kill()
            worker_f.close()

        # Parse trace CSV
        rows = list(csv.DictReader(open(trace_csv, "r", encoding="utf-8")))
        n_total = len(rows)
        n_infer = sum(1 for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS"))
        n_motion = sum(1 for r in rows if r["det_action"] == "MOTION")
        n_cruise = sum(1 for r in rows if r["det_action"] == "CRUISE")
        n_cache = sum(1 for r in rows if r["det_action"] == "CACHE")
        n_trig = sum(1 for r in rows if int(r["triggered"]) == 1)

        frm_ms = [float(r["frame_total_ms"]) for r in rows]
        ev_ms = [float(r["event_ms"]) for r in rows]
        det_ms = [float(r["det_total_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        pre_ms = [float(r["det_pre_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        inf_ms = [float(r["det_infer_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        post_ms = [float(r["det_post_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        trk_ms = [float(r["track_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]

        # Instantaneous FPS per frame (capped to avoid div-by-zero)
        inst_fps = [1000.0 / max(0.1, x) for x in frm_ms]
        mean_loop_fps = n_total / max(1e-6, elapsed_s)
        actual_infer_fps = n_infer / max(1e-6, elapsed_s)

        # Web MJPEG FPS
        web_fps = 0.0
        web_jpeg_kb = 0.0
        if len(probe.timestamps) >= 2:
            dt_web = probe.timestamps[-1] - probe.timestamps[0]
            if dt_web > 0:
                web_fps = (len(probe.timestamps) - 1) / dt_web
            web_jpeg_kb = float(np.mean(probe.bytes_list)) / 1024.0

        # Parse tegrastats
        hw_series = []
        for line in ts_log.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = parse_tegrastats_line(line)
            if p:
                hw_series.append(p)

        cpu_arr = [x["cpu_pct"] for x in hw_series if "cpu_pct" in x]
        gpu_arr = [x["gpu_pct"] for x in hw_series if "gpu_pct" in x]
        ram_arr = [x["ram_mib"] for x in hw_series if "ram_mib" in x]
        swap_arr = [x["swap_mib"] for x in hw_series if "swap_mib" in x]
        pwr_arr = [x["power_w"] for x in hw_series if "power_w" in x]
        ctmp_arr = [x["cpu_temp_c"] for x in hw_series if "cpu_temp_c" in x]
        gtmp_arr = [x["gpu_temp_c"] for x in hw_series if "gpu_temp_c" in x]

        # Parse VLM alerts
        vlm_records = []
        alerts_jsonl = log_dir / "alerts.jsonl"
        if alerts_jsonl.is_file():
            for line in alerts_jsonl.read_text(encoding="utf-8").splitlines():
                try:
                    vlm_records.append(json.loads(line))
                except ValueError:
                    pass
        vlm_lat = [float(r["latency_s"]) for r in vlm_records if r.get("latency_s") is not None]
        vlm_e2e = [float(r["end_to_end_s"]) for r in vlm_records if r.get("end_to_end_s") is not None]
        vlm_errors = sum(1 for r in vlm_records if r.get("level") == "error")

        return {
            "group": group,
            "repeat": repeat_idx,
            "sequence": seq["name"],
            "pace": pace,
            "elapsed_s": round(elapsed_s, 3),
            "total_frames": n_total,
            "yolo_infer_count": n_infer,
            "motion_infer_count": n_motion,
            "cruise_infer_count": n_cruise,
            "cache_reuse_count": n_cache,
            "yolo_call_rate": round(n_infer / max(1, n_total), 4),
            "saved_infer_ratio": round(n_cache / max(1, n_total), 4),
            "trigger_count": n_trig,
            "loop_fps_mean": round(mean_loop_fps, 2),
            "loop_fps_inst": pct_stats(inst_fps),
            "actual_infer_fps": round(actual_infer_fps, 2),
            "web_mjpeg_fps": round(web_fps, 2),
            "web_jpeg_kb": round(web_jpeg_kb, 1),
            "event_ms": pct_stats(ev_ms),
            "detect_total_ms": pct_stats(det_ms),
            "detect_pre_ms": pct_stats(pre_ms),
            "detect_infer_ms": pct_stats(inf_ms),
            "detect_post_ms": pct_stats(post_ms),
            "track_ms": pct_stats(trk_ms),
            "frame_total_ms": pct_stats(frm_ms),
            "cpu_pct": pct_stats(cpu_arr),
            "gpu_pct": pct_stats(gpu_arr),
            "ram_mib": pct_stats(ram_arr),
            "swap_mib": pct_stats(swap_arr),
            "power_w": pct_stats(pwr_arr),
            "cpu_temp_c": pct_stats(ctmp_arr),
            "gpu_temp_c": pct_stats(gtmp_arr),
            "vlm_completed": len(vlm_records),
            "vlm_errors": vlm_errors,
            "vlm_latency_s": pct_stats(vlm_lat),
            "vlm_e2e_s": pct_stats(vlm_e2e),
            "hw_timeseries": hw_series,
            "fps_timeseries": [round(x, 2) for x in inst_fps[::max(1, len(inst_fps) // 120)]],
        }


def main():
    parser = argparse.ArgumentParser(description="Run A/B/C controlled pipeline experiments on Jetson")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--sequences", default="MOT17-02-FRCNN,MOT17-04-FRCNN,KITTI-0000,synth_static,synth_720p60")
    parser.add_argument("--groups", default="A,B,C")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pace", default="unlimited", choices=["unlimited", "source"])
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--port", type=int, default=18088)
    parser.add_argument("--vlm-port", type=int, default=18089)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--trigger-pct", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--out", default="results/pipeline_abc.json")
    args = parser.parse_args()

    root = Path.cwd()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    seq_map = {s["name"]: s for s in manifest["sequences"]}
    target_seqs = [seq_map[name] for name in args.sequences.split(",") if name in seq_map]
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]

    all_trials = []
    llama_proc = None
    llama_log_f = None

    try:
        for group in groups:
            if group == "C" and llama_proc is None:
                print("[ABC] Starting local llama-server (Qwen3.5-2B) for Group C...", flush=True)
                llama_proc, llama_log_f = start_llama_server(args.vlm_port, root, Path("/tmp/abc_llama.log"))
                print("[ABC] llama-server is ready.", flush=True)

            for seq in target_seqs:
                for rep in range(1, args.repeats + 1):
                    print(
                        f"[ABC] Group={group} Seq={seq['name']} Pace={args.pace} Repeat={rep}/{args.repeats}",
                        flush=True,
                    )
                    trial = run_single_trial(
                        group, rep, seq, args.bin, args.engine, root,
                        args.port, args.vlm_port, args.pace, args.conf,
                        args.threshold, args.trigger_pct, args.warmup,
                    )
                    all_trials.append(trial)
                    print(
                        f"   loop={trial['loop_fps_mean']:.1f}FPS web={trial['web_mjpeg_fps']:.1f}FPS "
                        f"infer={trial['yolo_infer_count']}/{trial['total_frames']} "
                        f"detP95={trial['detect_total_ms']['p95']:.2f}ms "
                        f"pwr={trial['power_w']['mean']:.2f}W ramPeak={trial['ram_mib']['max']:.0f}MiB "
                        f"vlm={trial['vlm_completed']} (e2eP95={trial['vlm_e2e_s']['p95']:.2f}s)",
                        flush=True,
                    )
    finally:
        if llama_proc is not None:
            llama_proc.terminate()
            try:
                llama_proc.wait(5)
            except subprocess.TimeoutExpired:
                llama_proc.kill()
        if llama_log_f is not None:
            llama_log_f.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"config": vars(args), "trials": all_trials}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] Saved A/B/C trials to {out_path}", flush=True)


if __name__ == "__main__":
    main()
