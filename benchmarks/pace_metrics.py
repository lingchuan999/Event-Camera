#!/usr/bin/env python3
"""Reusable pacing metrics for source-paced playback (standard library + math only).

Definitions follow the Phase 4.7/4.8 acceptance convention:
  - first 30 frames are warmup;
  - steady frame 31 completion time is t=0;
  - complete seconds are left-closed/right-open [k, k+1) buckets of wall/output times;
  - trailing incomplete second is excluded from complete-second denominator;
  - FPS = (N_steady - 1) / (t_last - t_first);
  - quantiles are linear interpolation (numpy style) implemented without numpy.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

WARMUP = 30


def pct_linear(vals: Sequence[float], q: float) -> Optional[float]:
    a = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not a:
        return None
    if len(a) == 1:
        return a[0]
    idx = (len(a) - 1) * q / 100.0
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (idx - lo)


def complete_second_bins(wall_ts_ms: Iterable[float], warmup: int = WARMUP,
                         min_fps: float = 30.0) -> Dict[str, Any]:
    """Compute the frozen acceptance complete-second bucket statistics."""
    wall = [float(x) for x in wall_ts_ms]
    steady = wall[warmup:]
    out: Dict[str, Any] = {
        "total_frames": len(wall),
        "steady_frames": len(steady),
        "complete_seconds": 0,
        "bins": [],
        "missing_seconds": 0,
        "ge30_seconds": 0,
        "pct_ge30": None,
        "pct_lt30": None,
        "fps_fencepost": None,
        "window_mean": None,
        "trailing_incomplete_frames": 0,
        "histogram": {},
        "count_eq29": 0,
        "count_eq30": 0,
        "count_eq31": 0,
        "count_lt30": 0,
        "count_lt29": 0,
    }
    if len(steady) < 2:
        return out
    first = steady[0]
    rel = [(t - first) / 1000.0 for t in steady]
    last_rel = rel[-1]
    if last_rel <= 0.0:
        return out
    n_complete = int(math.floor(last_rel))
    bins = [0] * n_complete
    if n_complete > 0:
        for x in rel:
            k = int(math.floor(x))
            if 0 <= k < n_complete:
                bins[k] += 1
        out["complete_seconds"] = n_complete
        out["bins"] = bins
        out["missing_seconds"] = sum(1 for c in bins if c == 0)
        out["ge30_seconds"] = sum(1 for c in bins if c >= min_fps)
        out["pct_ge30"] = round(100.0 * out["ge30_seconds"] / n_complete, 4)
        out["pct_lt30"] = round(100.0 - out["pct_ge30"], 4)
        out["window_mean"] = sum(bins) / n_complete
        out["count_eq29"] = sum(1 for c in bins if c == 29)
        out["count_eq30"] = sum(1 for c in bins if c == 30)
        out["count_eq31"] = sum(1 for c in bins if c == 31)
        out["count_lt30"] = sum(1 for c in bins if c < min_fps)
        out["count_lt29"] = sum(1 for c in bins if c < 29)
        out["histogram"] = {str(k): int(v) for k, v in sorted(Counter(bins).items())}
        out["trailing_incomplete_frames"] = sum(1 for x in rel if int(math.floor(x)) >= n_complete)
    out["fps_fencepost"] = (len(steady) - 1) / last_rel
    return out


def longest_low_run(bins: Sequence[int], min_fps: float = 30.0) -> int:
    best = cur = 0
    for c in bins:
        if c < min_fps:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def shifted_bins(wall_ts_ms: Iterable[float], shift_ms: float, warmup: int = WARMUP,
                 min_fps: float = 30.0) -> Dict[str, Any]:
    """Diagnostic only: shift bucket boundaries by +/-shift_ms relative to the first steady
    frame (never used for acceptance). Equivalent to adding shift to relative time axis."""
    wall = [float(x) for x in wall_ts_ms]
    steady = wall[warmup:]
    out: Dict[str, Any] = {"shift_ms": shift_ms, "bins": [], "complete_seconds": 0}
    if len(steady) < 2:
        return out
    first = steady[0]
    rel = [(t - first) / 1000.0 + shift_ms / 1000.0 for t in steady]
    if rel[-1] <= 0:
        return out
    n_complete = int(math.floor(rel[-1]))
    bins = [0] * n_complete
    for x in rel:
        k = int(math.floor(x))
        if 0 <= k < n_complete:
            bins[k] += 1
    out.update({
        "complete_seconds": n_complete,
        "bins": bins,
        "missing_seconds": sum(1 for c in bins if c == 0),
        "ge30_seconds": sum(1 for c in bins if c >= min_fps),
        "pct_ge30": round(100.0 * sum(1 for c in bins if c >= min_fps) / n_complete, 4) if n_complete else None,
    })
    return out


def interval_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None, "min": None}
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 4),
        "p50": round(pct_linear(values, 50), 4),
        "p95": round(pct_linear(values, 95), 4),
        "p99": round(pct_linear(values, 99), 4),
        "max": round(max(values), 4),
        "min": round(min(values), 4),
    }


def analyze_pace_rows(rows: Sequence[Dict[str, Any]], source_fps: float = 30.0) -> Dict[str, Any]:
    """Analyze monotonic per-frame deadline/wake/read/process/output trace rows."""
    period_ms = 1000.0 / source_fps if source_fps > 0 else 0.0
    parsed: List[Dict[str, float]] = []
    for r in rows:
        if "wake_ms" not in r and "output_ms" not in r:
            continue
        try:
            parsed.append({
                "frame_idx": int(float(r.get("frame_idx", len(parsed) + 1))),
                "target_ms": float(r.get("target_ms", -1.0)),
                "wake_ms": float(r.get("wake_ms", 0.0)),
                "read_ms": float(r.get("read_ms", 0.0)),
                "proc_start_ms": float(r.get("proc_start_ms", 0.0)),
                "proc_end_ms": float(r.get("proc_end_ms", 0.0)),
                "output_ms": float(r.get("output_ms", r.get("proc_end_ms", 0.0))),
                "event_ms": float(r.get("event_ms", 0.0)),
                "is_loop_boundary": int(float(r.get("is_loop_boundary", 0))),
            })
        except (TypeError, ValueError):
            continue
    if not parsed:
        return {"samples": 0, "note": "no valid pace rows"}

    idxs = [p["frame_idx"] for p in parsed]
    idx_counter = Counter(idxs)
    duplicates = sum(1 for v in idx_counter.values() if v > 1)
    gaps: List[Dict[str, int]] = []
    missing_frames = 0
    for a, b in zip(idxs, idxs[1:]):
        if b > a + 1:
            gaps.append({"after": a, "before": b, "missing": b - a - 1})
            missing_frames += b - a - 1
    non_monotonic_idx = sum(1 for a, b in zip(idxs, idxs[1:]) if b <= a)

    wake = [p["wake_ms"] for p in parsed]
    out = [p["output_ms"] for p in parsed]
    latency = [p["proc_end_ms"] - p["wake_ms"] for p in parsed]
    read_latency = [p["read_ms"] - p["wake_ms"] for p in parsed]
    proc_busy = [p["proc_end_ms"] - p["proc_start_ms"] for p in parsed]
    out_intervals = [b - a for a, b in zip(out, out[1:])]
    wake_intervals = [b - a for a, b in zip(wake, wake[1:])]
    late_rows = [p for p in parsed if p["target_ms"] >= 0]
    lateness = [p["wake_ms"] - p["target_ms"] for p in late_rows]
    deadline_miss_1ms = sum(1 for x in lateness if x > 1.0)
    deadline_miss_5ms = sum(1 for x in lateness if x > 5.0)
    late_10ms = sum(1 for x in lateness if x > 10.0)

    bins = complete_second_bins(out, warmup=WARMUP)
    return {
        "samples": len(parsed),
        "source_fps": source_fps,
        "period_ms": round(period_ms, 4),
        "duplicate_frame_idx": duplicates,
        "non_monotonic_frame_idx": non_monotonic_idx,
        "missing_frame_count": missing_frames,
        "gaps": gaps[:20],
        "loop_boundary_count": sum(p["is_loop_boundary"] for p in parsed),
        "lateness_vs_deadline_ms": interval_stats(lateness),
        "deadline_miss_gt_1ms": deadline_miss_1ms,
        "deadline_miss_gt_5ms": deadline_miss_5ms,
        "deadline_miss_gt_10ms": late_10ms,
        "wake_interval_ms": interval_stats(wake_intervals),
        "output_interval_ms": interval_stats(out_intervals),
        "read_latency_ms": interval_stats(read_latency),
        "process_busy_ms": interval_stats(proc_busy),
        "frame_latency_ms": interval_stats(latency),
        "output_minus_target_ms": interval_stats([p["output_ms"] - p["target_ms"] for p in late_rows]),
        "complete_second_bins": bins,
        "longest_consecutive_below30_seconds": longest_low_run(bins["bins"]),
        "cumulative_wake_lag_drift_ms": round(wake[-1] - wake[0] - (len(parsed) - 1) * period_ms, 4) if len(parsed) > 1 else 0.0,
    }


def analyze_pace_trace(pace_trace_csv: Path, source_fps: float = 30.0) -> Dict[str, Any]:
    p = Path(pace_trace_csv)
    if not p.is_file():
        return {"samples": 0, "note": f"pace trace missing: {p}"}
    with p.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    res = analyze_pace_rows(rows, source_fps)
    res["path"] = str(p)
    return res
