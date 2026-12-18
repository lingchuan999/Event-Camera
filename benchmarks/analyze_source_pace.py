#!/usr/bin/env python3
"""Phase 4 P0-2: Analyze 30 FPS source-paced 5m x 3 trace.csv files.
Separates processing capacity from source-following lag and diagnoses
integer 1-second window 29/31 frame boundary quantization.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(vals, q)), 3)


def analyze_rep(rep_dir: Path, source_fps: float = 30.0) -> Dict[str, Any]:
    trace_p = rep_dir / "trace.csv"
    summary_p = rep_dir / "soak_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    wall_ms = []
    frame_ms = []
    det_ms = []
    idx_list = []
    with open(trace_p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx_list.append(int(row["frame_idx"]))
            wall_ms.append(float(row["wall_ts_ms"]))
            frame_ms.append(float(row["frame_total_ms"]))
            if row.get("det_action") in ("MOTION", "CRUISE", "ALWAYS", "ADAPT"):
                dm = float(row.get("det_total_ms", 0.0))
                if dm > 0:
                    det_ms.append(dm)

    # Exclude 1s warmup (first 30 frames) when enough frames exist
    start_idx = 30 if len(wall_ms) > 32 else 0
    steady_wall = wall_ms[start_idx:]
    steady_proc = frame_ms[start_idx:]
    n_steady = len(steady_wall)
    if n_steady < 2:
        return {
            "rep": rep_dir.name,
            "total_frames": len(wall_ms),
            "steady_frames": n_steady,
            "insufficient_samples": True,
            "overall_following_fps": None,
            "device_seq_gap_pct": "N/A",
            "note": "Insufficient samples (<2) for interval FPS calculation; frame timestamps are not hardware device sequence numbers.",
        }

    w0 = steady_wall[0]
    rel_s = [(w - w0) / 1000.0 for w in steady_wall]
    span_s = rel_s[-1] - rel_s[0]
    if span_s <= 0.0:
        return {
            "rep": rep_dir.name,
            "total_frames": len(wall_ms),
            "steady_frames": n_steady,
            "insufficient_samples": True,
            "non_positive_duration": True,
            "overall_following_fps": None,
            "device_seq_gap_pct": "N/A",
            "note": "Non-positive duration between first and last steady frame.",
        }

    # Exact fencepost formula: (N - 1) / (t_last - t_first)
    following_fps = (n_steady - 1) / span_s
    expected_s = [i / source_fps for i in range(n_steady)]
    lags_ms = [(a - e) * 1000.0 for a, e in zip(rel_s, expected_s)]
    ifi_ms = [(steady_wall[i] - steady_wall[i - 1]) for i in range(1, n_steady)]

    # Original complete 1-second integer buckets
    buckets: Dict[int, int] = Counter()
    for t in rel_s:
        if t >= 0:
            buckets[int(math.floor(t))] += 1
    max_b = max(buckets.keys()) if buckets else 0
    complete_counts = [buckets.get(b, 0) for b in range(0, max_b)]

    # Phase sensitivity across 0, 8.33, 16.67, 25.0 ms offsets (0, 1/4, 1/2, 3/4 of 30FPS frame)
    phase_sensitivity = {}
    for frac, label in ((0.0, "0ms"), (0.25, "8.33ms"), (0.5, "16.67ms"), (0.75, "25.0ms")):
        sb: Dict[int, int] = Counter()
        off_s = frac / source_fps
        for t in rel_s:
            ts = t + off_s
            if ts >= 0:
                sb[int(math.floor(ts))] += 1
        msb = max(sb.keys()) if sb else 0
        sc = [sb.get(b, 0) for b in range(0, msb)]
        lt30 = sum(1 for c in sc if c < 30)
        lt29 = sum(1 for c in sc if c < 29)
        phase_sensitivity[label] = {
            "complete_seconds": len(sc),
            "pct_ge_30": round(100.0 * (1.0 - lt30 / max(1, len(sc))), 2),
            "pct_lt_30": round(100.0 * lt30 / max(1, len(sc)), 2),
            "count_lt_29": lt29,
        }

    c_hist = Counter(complete_counts)
    n_lt30 = sum(1 for c in complete_counts if c < 30)
    n_eq29 = sum(1 for c in complete_counts if c == 29)
    n_eq31 = sum(1 for c in complete_counts if c == 31)
    n_lt29 = sum(1 for c in complete_counts if c < 29)

    proc_cap_fps = 1000.0 / float(np.mean(steady_proc)) if steady_proc and np.mean(steady_proc) > 0 else 0.0

    return {
        "rep": rep_dir.name,
        "total_frames": len(wall_ms),
        "steady_frames": n_steady,
        "insufficient_samples": False,
        "overall_following_fps": round(following_fps, 4),
        "processing_capacity_fps_mean": round(proc_cap_fps, 2),
        "frame_proc_ms": {"mean": round(float(np.mean(steady_proc)), 3), "p50": pct(steady_proc, 50), "p95": pct(steady_proc, 95), "p99": pct(steady_proc, 99), "max": round(max(steady_proc), 3)},
        "inter_frame_interval_ms": {"mean": round(float(np.mean(ifi_ms)), 3), "p50": pct(ifi_ms, 50), "p95": pct(ifi_ms, 95), "p99": pct(ifi_ms, 99), "max": round(max(ifi_ms), 3)},
        "cumulative_lag_ms": {"min": round(min(lags_ms), 3), "p50": pct(lags_ms, 50), "p95": pct(lags_ms, 95), "p99": pct(lags_ms, 99), "max": round(max(lags_ms), 3)},
        "window_1s_raw": {
            "complete_seconds": len(complete_counts),
            "mean_fps": round(float(np.mean(complete_counts)), 3) if complete_counts else 0.0,
            "pct_ge_30": round(100.0 * (1.0 - n_lt30 / max(1, len(complete_counts))), 2),
            "pct_lt_30": round(100.0 * n_lt30 / max(1, len(complete_counts)), 2),
            "count_eq_29": n_eq29,
            "count_eq_31": n_eq31,
            "count_lt_29": n_lt29,
            "histogram": {str(k): int(v) for k, v in sorted(c_hist.items())},
        },
        "window_1s_half_frame_shifted": phase_sensitivity["16.67ms"],
        "window_1s_phase_sensitivity": phase_sensitivity,
        "device_seq_gap_pct": "N/A",
        "device_seq_note": "Offline playback trace timestamps are not hardware device frame sequence numbers; device drop rate is strictly N/A.",
        "vlm_e2e_p95_s": summary.get("trigger_accounting", {}).get("vlm_e2e_p95_s"),
        "trigger_partition_valid": summary.get("trigger_accounting", {}).get("partition_valid"),
        "ram_mib_max": summary.get("hardware", {}).get("ram_mib_max"),
        "power_w_mean": summary.get("hardware", {}).get("power_w_mean"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--source-fps", type=float, default=30.0)
    args = ap.parse_args()

    base = Path(args.base_dir)
    reps = []
    for r in sorted(base.glob("rep*")):
        if (r / "trace.csv").exists():
            reps.append(analyze_rep(r, args.source_fps))

    agg = {
        "n_reps": len(reps),
        "following_fps_mean": round(float(np.mean([x["overall_following_fps"] for x in reps])), 3) if reps else 0.0,
        "processing_capacity_fps_mean": round(float(np.mean([x["processing_capacity_fps_mean"] for x in reps])), 2) if reps else 0.0,
        "raw_pct_ge_30_mean": round(float(np.mean([x["window_1s_raw"]["pct_ge_30"] for x in reps])), 2) if reps else 0.0,
        "shifted_pct_ge_30_mean": round(float(np.mean([x["window_1s_half_frame_shifted"]["pct_ge_30"] for x in reps])), 2) if reps else 0.0,
        "vlm_e2e_p95_s_mean": round(float(np.mean([x["vlm_e2e_p95_s"] for x in reps if x["vlm_e2e_p95_s"] is not None])), 3) if reps else 0.0,
    }
    out = {"aggregate": agg, "reps": reps}
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(agg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
