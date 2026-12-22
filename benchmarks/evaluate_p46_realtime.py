#!/usr/bin/env python3
"""Phase 4.6 A1: Continuous 200ms telemetry DEED & EDDE investigation + source-pace tail-latency diagnosis."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_consistency import UniqueFrameProbe
from evaluate_pipeline import parse_tegrastats_line, pct_stats, start_llama_server


def parse_cpu_freqs_mhz(line: str) -> List[int]:
    return [int(m) for m in re.findall(r"@(\d+)", line)]


class TelemetrySampler(threading.Thread):
    """Continuous 200ms tegrastats + sysfs GPU/EMC clock sampler with overhead measurement."""
    def __init__(self, interval_ms: int = 200):
        super().__init__(daemon=True)
        self.interval_ms = interval_ms
        self.stop_ev = threading.Event()
        self.samples: List[Dict[str, Any]] = []
        self.emc_readable = False
        self.emc_reason = ""
        self.gpu_freq_path = Path("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq")
        self.emc_path = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")

    def run(self):
        try:
            _ = self.emc_path.read_text()
            self.emc_readable = True
        except Exception as exc:
            self.emc_readable = False
            self.emc_reason = f"{type(exc).__name__}: {exc}"

        p = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        try:
            for line in p.stdout:
                if self.stop_ev.is_set():
                    break
                t_now = time.monotonic()
                parsed = parse_tegrastats_line(line)
                if not parsed:
                    continue
                cpu_freqs = parse_cpu_freqs_mhz(line)
                gpu_mhz = None
                try:
                    gpu_mhz = round(int(self.gpu_freq_path.read_text().strip()) / 1e6, 1)
                except Exception:
                    pass
                emc_mhz = None
                if self.emc_readable:
                    try:
                        emc_mhz = round(int(self.emc_path.read_text().strip()) / 1e6, 1)
                    except Exception:
                        pass
                parsed["t_mono"] = round(t_now, 3)
                parsed["cpu_freq_mean_mhz"] = round(float(np.mean(cpu_freqs)), 1) if cpu_freqs else None
                parsed["cpu_freq_max_mhz"] = max(cpu_freqs) if cpu_freqs else None
                parsed["gpu_freq_mhz"] = gpu_mhz
                parsed["emc_freq_mhz"] = emc_mhz
                self.samples.append(parsed)
        finally:
            p.terminate()
            try:
                p.wait(3)
            except Exception:
                p.kill()


def run_one_de(group: str, seq: dict, engine: str, port: int, vlm_port: int, order_tag: str, step_idx: int) -> Dict[str, Any]:
    enable_vlm = (group == "E")
    with tempfile.TemporaryDirectory(prefix=f"p46-a1-{order_tag}-{group}-") as td:
        tp = Path(td)
        run_dir = tp / "run"
        log_dir = tp / "logs"
        trace_csv = tp / "trace.csv"
        env = os.environ.copy()
        env["EVENT_RUNTIME"] = str(run_dir)
        env["EVENT_LOGS"] = str(log_dir)

        sampler = TelemetrySampler(interval_ms=200)
        sampler.start()

        worker_p = None
        worker_f = None
        if enable_vlm:
            worker_f = open(tp / "worker.log", "w")
            worker_p = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "src/vlm_worker.py"),
                    "--vlm-url", f"http://127.0.0.1:{vlm_port}",
                    "--runtime-dir", str(run_dir),
                    "--log-dir", str(log_dir),
                    "--stream-port", str(port),
                    "--max-tokens", "160",
                    "--poll-ms", "20",
                ],
                stdout=worker_f, stderr=subprocess.STDOUT, env=env,
            )

        probe = UniqueFrameProbe(port)
        probe.start()

        cmd = [
            "build/event_sim",
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", "adaptive",
            "--tracker-mode", "kalman",
            "--baf-mode", "adaptive",
            "--engine", engine,
            "--conf", "0.35",
            "--threshold", "0.20",
            "--trigger-pct", "0.5",
            "--warmup", "20",
            "--port", str(port),
            "--cuda",
            "--trace-csv", str(trace_csv),
        ]
        if not enable_vlm:
            cmd.append("--no-export")

        t0 = time.monotonic()
        subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        elapsed_s = time.monotonic() - t0

        if enable_vlm:
            time.sleep(3.0)

        probe.stop_ev.set()
        probe.join(timeout=2)
        sampler.stop_ev.set()
        sampler.join(timeout=3)
        if worker_p:
            worker_p.terminate()
            try:
                worker_p.wait(3)
            except Exception:
                worker_p.kill()
            worker_f.close()

        rows = list(csv.DictReader(open(trace_csv, encoding="utf-8")))
        n_tot = len(rows)
        n_inf = sum(1 for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS"))
        cand_ev = int(sum(int(r.get("candidate_events", 0) or 0) for r in rows))
        raw_ev = int(sum(int(r.get("raw_events", 0) or 0) for r in rows))
        filt_ev = int(sum(int(r.get("filtered_events", 0) or 0) for r in rows))
        ev_ms = [float(r["event_ms"]) for r in rows]
        det_ms = [float(r["det_total_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        trk_ms = [float(r["track_ms"]) for r in rows]
        frm_ms = [float(r["frame_total_ms"]) for r in rows]
        # Non-event/det/track overhead = decode + preview handoff + IO
        other_ms = [max(0.0, float(r["frame_total_ms"]) - float(r["event_ms"]) - float(r["det_total_ms"]) - float(r["track_ms"])) for r in rows]

        vlm_recs = []
        aj = log_dir / "alerts.jsonl"
        if aj.is_file():
            for ln in aj.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    vlm_recs.append(json.loads(ln))

        s = sampler.samples
        return {
            "order": order_tag,
            "step": step_idx,
            "group": group,
            "sequence": seq["name"],
            "elapsed_s": round(elapsed_s, 3),
            "total_frames": n_tot,
            "yolo_infer_count": n_inf,
            "vlm_completed": len(vlm_recs),
            "loop_fps_mean": round(n_tot / max(1e-6, elapsed_s), 2),
            "events_totals": {
                "candidate": cand_ev,
                "raw": raw_ev,
                "filtered": filt_ev,
                "filter_pass_pct": round(100.0 * filt_ev / max(1, raw_ev), 2),
            },
            "stage_ms": {
                "event_p50": round(float(np.percentile(ev_ms, 50)), 2),
                "event_p95": round(float(np.percentile(ev_ms, 95)), 2),
                "det_p95": round(float(np.percentile(det_ms, 95)), 2) if det_ms else 0.0,
                "track_p95": round(float(np.percentile(trk_ms, 95)), 2),
                "decode_io_other_p50": round(float(np.percentile(other_ms, 50)), 2),
                "decode_io_other_p95": round(float(np.percentile(other_ms, 95)), 2),
                "frame_total_p50": round(float(np.percentile(frm_ms, 50)), 2),
                "frame_total_p95": round(float(np.percentile(frm_ms, 95)), 2),
            },
            "telemetry_200ms": {
                "n_samples": len(s),
                "emc_readable": sampler.emc_readable,
                "emc_reason": sampler.emc_reason,
                "cpu_freq_mean_mhz": pct_stats([x["cpu_freq_mean_mhz"] for x in s if x.get("cpu_freq_mean_mhz") is not None]),
                "cpu_freq_max_mhz": pct_stats([x["cpu_freq_max_mhz"] for x in s if x.get("cpu_freq_max_mhz") is not None]),
                "gpu_freq_mhz": pct_stats([x["gpu_freq_mhz"] for x in s if x.get("gpu_freq_mhz") is not None]),
                "gpu_pct": pct_stats([x["gpu_pct"] for x in s if "gpu_pct" in x]),
                "cpu_pct": pct_stats([x["cpu_pct"] for x in s if "cpu_pct" in x]),
                "power_w": pct_stats([x["power_w"] for x in s if "power_w" in x]),
                "ram_mib": pct_stats([x["ram_mib"] for x in s if "ram_mib" in x]),
                "swap_mib": pct_stats([x["swap_mib"] for x in s if "swap_mib" in x]),
                "gpu_temp_c": pct_stats([x["gpu_temp_c"] for x in s if "gpu_temp_c" in x]),
            },
        }


def diagnose_source_pace_tail(source_dir: Path) -> Dict[str, Any]:
    """Break down exact per-stage timings on slow frames (>33.33ms) and longest consecutive <30 FPS seconds."""
    reps_out = []
    for rep_d in sorted(source_dir.glob("rep*")):
        tr = rep_d / "trace.csv"
        if not tr.exists():
            continue
        rows = list(csv.DictReader(open(tr, encoding="utf-8")))[30:]
        w0 = float(rows[0]["wall_ts_ms"])
        # Bucket complete seconds
        buckets = {}
        slow_frames = []
        for r in rows:
            t_s = (float(r["wall_ts_ms"]) - w0) / 1000.0
            b = int(t_s)
            buckets[b] = buckets.get(b, 0) + 1
            ft = float(r["frame_total_ms"])
            if ft > 33.333:
                ev = float(r["event_ms"])
                dt = float(r["det_total_ms"])
                tk = float(r["track_ms"])
                slow_frames.append({
                    "frame_total_ms": ft,
                    "event_ms": ev,
                    "det_total_ms": dt,
                    "track_ms": tk,
                    "decode_other_ms": max(0.0, ft - ev - dt - tk),
                    "det_action": r["det_action"],
                })
        max_b = max(buckets.keys()) if buckets else 0
        seq_counts = [buckets.get(i, 0) for i in range(0, max_b)]
        # Longest consecutive <30 FPS seconds
        longest_streak = 0
        cur = 0
        for c in seq_counts:
            if c < 30:
                cur += 1
                longest_streak = max(longest_streak, cur)
            else:
                cur = 0
        reps_out.append({
            "rep": rep_d.name,
            "steady_frames": len(rows),
            "overrun_frames_gt_33_33ms": len(slow_frames),
            "overrun_pct": round(100.0 * len(slow_frames) / max(1, len(rows)), 2),
            "longest_consecutive_lt30_sec": longest_streak,
            "slow_frame_stage_means_ms": {
                "frame_total_ms": round(float(np.mean([x["frame_total_ms"] for x in slow_frames])), 2) if slow_frames else 0.0,
                "event_ms": round(float(np.mean([x["event_ms"] for x in slow_frames])), 2) if slow_frames else 0.0,
                "det_total_ms": round(float(np.mean([x["det_total_ms"] for x in slow_frames])), 2) if slow_frames else 0.0,
                "track_ms": round(float(np.mean([x["track_ms"] for x in slow_frames])), 2) if slow_frames else 0.0,
                "decode_other_ms": round(float(np.mean([x["decode_other_ms"] for x in slow_frames])), 2) if slow_frames else 0.0,
                "pct_slow_with_yolo_infer": round(100.0 * sum(1 for x in slow_frames if x["det_total_ms"] > 0) / max(1, len(slow_frames)), 1) if slow_frames else 0.0,
            },
        })
    return {"source_dir": str(source_dir), "reps": reps_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--engine", default="models/yolo11n_fp16.engine")
    ap.add_argument("--source-trace-dir", default="results/phase4_5/20261218_p45/a3_acceptance/source_5m_x3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    seq = next(s for s in m["sequences"] if s["name"] == "real_person_720p")

    llama_p, llama_f = start_llama_server(18095, ROOT, Path("/tmp/p46_a1_llama.log"))
    trials = []
    try:
        for order_tag in ("DEED", "EDDE"):
            for idx, grp in enumerate(order_tag, start=1):
                r = run_one_de(grp, seq, args.engine, 18094, 18095, order_tag, idx)
                trials.append(r)
                t2 = r["telemetry_200ms"]
                st = r["stage_ms"]
                print(
                    f"[A1 {order_tag}#{idx} {grp}] fps={r['loop_fps_mean']:5.2f} evP95={st['event_p95']:4.2f}ms "
                    f"detP95={st['det_p95']:5.2f}ms otherP95={st['decode_io_other_p95']:5.2f}ms "
                    f"cpuMHz={t2['cpu_freq_mean_mhz']['mean']} gpuMHz={t2['gpu_freq_mhz']['mean']} "
                    f"pwr={t2['power_w']['mean']}W vlm={r['vlm_completed']}",
                    flush=True,
                )
    finally:
        llama_p.terminate()
        try:
            llama_p.wait(5)
        except Exception:
            llama_p.kill()
        llama_f.close()

    tail = diagnose_source_pace_tail(Path(args.source_trace_dir))
    out = {
        "nvpmodel": subprocess.getoutput("nvpmodel -q 2>/dev/null | head -n 2").strip(),
        "trials": trials,
        "source_pace_tail_diagnosis": tail,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A1 telemetry & tail diagnosis to {args.out}")


if __name__ == "__main__":
    main()
