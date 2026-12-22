#!/usr/bin/env python3
"""
Evaluate the Event Generation & Filtering Module on Jetson (CUDA vs CPU)
across controlled scenarios (static, slow_motion, fast_motion, multi_motion,
light_change, 720p60_stress) and public datasets (MOT17, KITTI).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def pct_stats(arr: list[float]) -> dict:
    if not arr:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    a = np.array(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 4),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
    }


def run_event_seq(bin_path: str, seq: dict, backend: str, threshold: float, trigger_pct: float,
                  refractory_ms: float, baf_window_ms: float, enable_baf: bool = True) -> dict:
    with tempfile.TemporaryDirectory(prefix="ev-bench-") as tmp:
        trace_csv = Path(tmp) / "trace.csv"
        cmd = [
            bin_path,
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--no-trt",
            "--no-export",
            "--port", "0",
            "--threshold", str(threshold),
            "--trigger-pct", str(trigger_pct),
            "--refractory", str(refractory_ms),
            "--baf-window", str(baf_window_ms),
            "--trace-csv", str(trace_csv),
            "--cuda" if backend == "cuda" else "--cpu",
        ]
        if not enable_baf:
            cmd.append("--no-baf")

        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        rows = []
        with open(trace_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)

        # Frame 1 initializes reference log intensity; valid event frames are frame_idx >= 2
        valid = rows[1:] if len(rows) > 1 else []
        n_valid = len(valid)

        sum_cand = sum(int(r["candidate_events"]) for r in valid)
        sum_cand_on = sum(int(r["candidate_on"]) for r in valid)
        sum_cand_off = sum(int(r["candidate_off"]) for r in valid)
        sum_raw = sum(int(r["raw_events"]) for r in valid)
        sum_filt = sum(int(r["filtered_events"]) for r in valid)
        sum_on = sum(int(r["on_events"]) for r in valid)
        sum_off = sum(int(r["off_events"]) for r in valid)

        # Monotonicity invariant check: candidate >= raw >= filtered per frame
        invariant_ok = all(
            int(r["candidate_events"]) >= int(r["raw_events"]) >= int(r["filtered_events"])
            for r in valid
        )

        acts = [float(r["activity_pct"]) for r in valid]
        ev_ms = [float(r["event_ms"]) for r in valid]
        frame_ms = [float(r["frame_total_ms"]) for r in valid]

        sched_thresh = min(0.40, trigger_pct)
        sched_frames = sum(1 for a in acts if a >= sched_thresh)
        trig_frames = sum(1 for a in acts if a >= trigger_pct)

        duration_src_s = n_valid / max(1.0, float(seq["fps"]))
        wall_ev_s = sum(ev_ms) / 1000.0
        mevs_src = (sum_filt / duration_src_s / 1e6) if duration_src_s > 0 else 0.0
        raw_mevs_src = (sum_raw / duration_src_s / 1e6) if duration_src_s > 0 else 0.0

        refrac_pass = (sum_raw / sum_cand) if sum_cand > 0 else None
        baf_pass = (sum_filt / sum_raw) if sum_raw > 0 else None
        total_pass = (sum_filt / sum_cand) if sum_cand > 0 else None

        return {
            "sequence": seq["name"],
            "dataset": seq["dataset"],
            "scenario": seq["scenario"],
            "resolution": f"{seq['width']}x{seq['height']}",
            "source_fps": seq["fps"],
            "backend": backend,
            "baf_enabled": enable_baf,
            "total_frames": len(rows),
            "valid_frames": n_valid,
            "invariant_cand_ge_raw_ge_filt": invariant_ok,
            "candidate_events": sum_cand,
            "candidate_on": sum_cand_on,
            "candidate_off": sum_cand_off,
            "raw_events_after_refractory": sum_raw,
            "filtered_events_after_baf": sum_filt,
            "on_events": sum_on,
            "off_events": sum_off,
            "refractory_pass_rate": round(refrac_pass, 4) if refrac_pass is not None else None,
            "refractory_filter_rate": round(1.0 - refrac_pass, 4) if refrac_pass is not None else None,
            "baf_pass_rate": round(baf_pass, 4) if baf_pass is not None else None,
            "baf_filter_rate": round(1.0 - baf_pass, 4) if baf_pass is not None else None,
            "total_pass_rate": round(total_pass, 4) if total_pass is not None else None,
            "total_filter_rate": round(1.0 - total_pass, 4) if total_pass is not None else None,
            "mevs_source_time": round(mevs_src, 4),
            "raw_mevs_source_time": round(raw_mevs_src, 4),
            "activity_pct": pct_stats(acts),
            "sched_active_frames": sched_frames,
            "sched_active_ratio": round(sched_frames / max(1, n_valid), 4),
            "trigger_thresh_frames": trig_frames,
            "trigger_thresh_ratio": round(trig_frames / max(1, n_valid), 4),
            "event_ms": pct_stats(ev_ms),
            "event_processing_fps": round(n_valid / wall_ev_s, 2) if wall_ev_s > 0 else 0.0,
            "frame_total_ms": pct_stats(frame_ms),
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Event Generation & Filtering Module")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--out", default="results/event_eval.json")
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--trigger-pct", type=float, default=2.0)
    parser.add_argument("--refractory-ms", type=float, default=2.0)
    parser.add_argument("--baf-window-ms", type=float, default=25.0)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    results = []
    for seq in manifest["sequences"]:
        if not Path(seq["img_dir"]).is_dir() or seq["frames"] < 2:
            continue
        for backend in ("cuda", "cpu"):
            print(f"[EVENT] {seq['name']:18s} ({seq['width']}x{seq['height']}) backend={backend}", flush=True)
            r = run_event_seq(
                args.bin, seq, backend, args.threshold, args.trigger_pct,
                args.refractory_ms, args.baf_window_ms, enable_baf=True,
            )
            results.append(r)
            print(
                f"   cand={r['candidate_events']} raw={r['raw_events_after_refractory']} "
                f"filt={r['filtered_events_after_baf']} act={r['activity_pct']['mean']:.2f}% "
                f"ev_ms={r['event_ms']['mean']:.2f}ms ({r['event_processing_fps']:.1f} FPS)",
                flush=True,
            )

    # Also compute CUDA vs CPU speedup summary per sequence
    by_seq = {}
    for r in results:
        by_seq.setdefault(r["sequence"], {})[r["backend"]] = r
    speedups = []
    for seq_name, pair in by_seq.items():
        if "cuda" in pair and "cpu" in pair:
            c_ms = pair["cuda"]["event_ms"]["mean"]
            u_ms = pair["cpu"]["event_ms"]["mean"]
            speedups.append({
                "sequence": seq_name,
                "resolution": pair["cuda"]["resolution"],
                "cuda_mean_ms": c_ms,
                "cpu_mean_ms": u_ms,
                "cuda_p95_ms": pair["cuda"]["event_ms"]["p95"],
                "cpu_p95_ms": pair["cpu"]["event_ms"]["p95"],
                "speedup_cpu_over_cuda": round(u_ms / c_ms, 3) if c_ms > 0 else None,
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "threshold": args.threshold,
            "trigger_pct": args.trigger_pct,
            "refractory_ms": args.refractory_ms,
            "baf_window_ms": args.baf_window_ms,
        },
        "runs": results,
        "cuda_vs_cpu": speedups,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved event evaluation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
