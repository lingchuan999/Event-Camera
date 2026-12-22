#!/usr/bin/env python3
"""Phase 4.8 task B: recompute source-paced complete-second statistics.

Single frozen definition (identical to the Phase 4.7/4.8 acceptance convention):
  * warmup = first 30 frames; steady frame #31 completion time is t = 0
  * complete seconds are left-closed / right-open [k, k+1) buckets of the
    per-frame output (wall) timestamp
  * the trailing incomplete second is excluded from the denominator
  * an empty bucket counts as zero
  * FPS = (N_steady - 1) / (t_last - t_first)
  * quantiles use linear interpolation

Reads raw per-frame CSV only. Never reads a summary table as input.

Two input shapes are supported:
  * ``trace.csv``      -> uses the ``wall_ts_ms`` column (Phase 4.7 runs)
  * ``pace_trace.csv`` -> uses the ``output_ms`` column (Phase 4.8 B runs)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pace_metrics import (  # noqa: E402
    WARMUP,
    analyze_pace_rows,
    complete_second_bins,
    interval_stats,
    longest_low_run,
    shifted_bins,
)


def read_wall_ts(csv_path: Path) -> List[float]:
    out: List[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = row.get("wall_ts_ms")
            if v is None or v == "":
                continue
            try:
                out.append(float(v))
            except ValueError:
                continue
    return out


def read_pace_rows(csv_path: Path) -> List[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize_bins(bins: Dict[str, Any]) -> Dict[str, Any]:
    b = bins.get("bins") or []
    return {
        "total_frames": bins.get("total_frames"),
        "steady_frames": bins.get("steady_frames"),
        "complete_seconds": bins.get("complete_seconds"),
        "ge30_seconds": bins.get("ge30_seconds"),
        "lt30_seconds": bins.get("count_lt30"),
        "pct_ge30": bins.get("pct_ge30"),
        "pct_lt30": bins.get("pct_lt30"),
        "fps_fencepost": None if bins.get("fps_fencepost") is None else round(bins["fps_fencepost"], 4),
        "window_mean": None if bins.get("window_mean") is None else round(bins["window_mean"], 4),
        "missing_seconds": bins.get("missing_seconds"),
        "count_eq29": bins.get("count_eq29"),
        "count_eq30": bins.get("count_eq30"),
        "count_eq31": bins.get("count_eq31"),
        "count_lt29": bins.get("count_lt29"),
        "trailing_incomplete_frames": bins.get("trailing_incomplete_frames"),
        "longest_consecutive_below30_seconds": longest_low_run(b),
        "histogram": bins.get("histogram"),
    }


def analyze_trace(csv_path: Path) -> Dict[str, Any]:
    wall = read_wall_ts(csv_path)
    bins = complete_second_bins(wall, warmup=WARMUP)
    intervals = [b - a for a, b in zip(wall[WARMUP:], wall[WARMUP + 1:])]
    res: Dict[str, Any] = {
        "input": str(csv_path),
        "input_kind": "trace.csv(wall_ts_ms)",
        "samples": len(wall),
        "output_interval_ms": interval_stats(intervals),
        "complete_second_bins": summarize_bins(bins),
    }
    # Diagnostic-only bucket-boundary shifts (never used for acceptance).
    res["diagnostic_shifted_bins"] = [
        {
            "shift_ms": s,
            "complete_seconds": shifted_bins(wall, s)["complete_seconds"],
            "pct_ge30": shifted_bins(wall, s)["pct_ge30"],
        }
        for s in (-500.0, -250.0, -100.0, 100.0, 250.0, 500.0)
    ]
    return res


def analyze_pace(csv_path: Path, source_fps: float) -> Dict[str, Any]:
    rows = read_pace_rows(csv_path)
    res = analyze_pace_rows(rows, source_fps=source_fps)
    res["input"] = str(csv_path)
    res["input_kind"] = "pace_trace.csv(output_ms)"
    res["complete_second_bins"] = summarize_bins(res.get("complete_second_bins") or {})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute source-paced pacing statistics from raw per-frame CSV.")
    ap.add_argument("--input", required=True, help="trace.csv or pace_trace.csv")
    ap.add_argument("--kind", choices=["auto", "trace", "pace"], default="auto")
    ap.add_argument("--source-fps", type=float, default=30.0)
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    p = Path(args.input)
    if not p.is_file():
        print(json.dumps({"error": f"missing input: {p}"}, ensure_ascii=False))
        return 2
    kind = args.kind
    if kind == "auto":
        head = p.open("r", encoding="utf-8").readline()
        kind = "pace" if "output_ms" in head else "trace"
    res = analyze_pace(p, args.source_fps) if kind == "pace" else analyze_trace(p)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
