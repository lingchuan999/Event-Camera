#!/usr/bin/env python3
"""Phase 4.8 J: independent recomputation of the Phase 4.8 I acceptance rounds.

Reads ONLY raw per-run evidence (trace.csv / pace_trace.csv / requests.csv or
trigger_accounting.jsonl / telemetry.csv or stats.log / runtime_manifest.json).
It never reads soak_summary.json as a recomputation input — the summary is only used
afterwards to cross-check that the independent numbers agree.

Emits, per run:
  * the seven inherited hard criteria, judged independently
  * the two-hour reliability targets (success rate, JSON final failures, clean exit)
  * per-5-minute temperature / memory / latency segments
  * module timing breakdown (event / detection pre-infer-post / tracking)
  * event raw / filtered / pass rate, YOLO call counts, HTTP requests and retries
  * pacing diagnostics (29/30/31 distribution, longest low run, deadline lateness)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import acceptance_check as check  # noqa: E402
from pace_metrics import analyze_pace_rows, complete_second_bins, interval_stats, longest_low_run  # noqa: E402

NA = "N/A"
WARMUP = 30


def pct_linear(vals, q):
    return check.pct_linear(vals, q)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def pf(v):
    return check.parse_float(v)


def pacing_from_run(run_dir: Path) -> Dict[str, Any]:
    """Pacing diagnostics from pace_trace.csv when present, else from trace.csv wall_ts_ms."""
    pace_csv = run_dir / "pace_trace.csv"
    if pace_csv.is_file():
        rows = read_csv(pace_csv)
        res = analyze_pace_rows(rows, source_fps=30.0)
        bins = res.get("complete_second_bins") or {}
        return {
            "source": "pace_trace.csv",
            "samples": res.get("samples"),
            "missing_frame_count": res.get("missing_frame_count"),
            "duplicate_frame_idx": res.get("duplicate_frame_idx"),
            "non_monotonic_frame_idx": res.get("non_monotonic_frame_idx"),
            "loop_boundary_count": res.get("loop_boundary_count"),
            "lateness_vs_deadline_ms": res.get("lateness_vs_deadline_ms"),
            "deadline_miss_gt_1ms": res.get("deadline_miss_gt_1ms"),
            "deadline_miss_gt_5ms": res.get("deadline_miss_gt_5ms"),
            "deadline_miss_gt_10ms": res.get("deadline_miss_gt_10ms"),
            "cumulative_wake_lag_drift_ms": res.get("cumulative_wake_lag_drift_ms"),
            "output_interval_ms": res.get("output_interval_ms"),
            "wake_interval_ms": res.get("wake_interval_ms"),
            "frame_latency_ms": res.get("frame_latency_ms"),
            "complete_seconds": bins.get("complete_seconds"),
            "ge30_seconds": bins.get("ge30_seconds"),
            "pct_ge30": bins.get("pct_ge30"),
            "count_eq29": bins.get("count_eq29"),
            "count_eq30": bins.get("count_eq30"),
            "count_eq31": bins.get("count_eq31"),
            "count_lt29": bins.get("count_lt29"),
            "missing_seconds": bins.get("missing_seconds"),
            "longest_consecutive_below30_seconds": longest_low_run(bins.get("bins") or []),
        }
    trace = run_dir / "trace.csv"
    rows = read_csv(trace)
    wall = [pf(r.get("wall_ts_ms")) for r in rows]
    wall = [w for w in wall if w is not None]
    if len(wall) < WARMUP + 2:
        return {"source": "trace.csv", "note": "insufficient frames"}
    bins = complete_second_bins(wall, warmup=WARMUP)
    intervals = [b - a for a, b in zip(wall[WARMUP:], wall[WARMUP + 1:])]
    return {
        "source": "trace.csv(wall_ts_ms)",
        "samples": len(wall),
        "output_interval_ms": interval_stats(intervals),
        "complete_seconds": bins.get("complete_seconds"),
        "ge30_seconds": bins.get("ge30_seconds"),
        "pct_ge30": bins.get("pct_ge30"),
        "count_eq29": bins.get("count_eq29"),
        "count_eq30": bins.get("count_eq30"),
        "count_eq31": bins.get("count_eq31"),
        "count_lt29": bins.get("count_lt29"),
        "missing_seconds": bins.get("missing_seconds"),
        "longest_consecutive_below30_seconds": longest_low_run(bins.get("bins") or []),
    }


def module_timings(run_dir: Path) -> Dict[str, Any]:
    rows = read_csv(run_dir / "trace.csv")
    if not rows:
        return {"note": "trace.csv missing"}

    def col(name, steady_only=True):
        out = []
        for i, r in enumerate(rows):
            if steady_only and i < WARMUP:
                continue
            v = pf(r.get(name))
            if v is not None:
                out.append(v)
        return out

    event = col("event_ms")
    det_total = [v for v in col("det_total_ms") if v > 0]
    det_pre = col("det_pre_ms")
    det_infer = col("det_infer_ms")
    det_post = col("det_post_ms")
    track = col("track_ms")
    frame_total = col("frame_total_ms")
    hi = [pf(r.get("hi_det_ms")) for r in rows[WARMUP:]]
    hi = [v for v in hi if v is not None and v > 0]

    def summarize(vals):
        if not vals:
            return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
        return {
            "n": len(vals),
            "mean": round(sum(vals) / len(vals), 4),
            "p50": round(pct_linear(vals, 50), 4),
            "p95": round(pct_linear(vals, 95), 4),
            "p99": round(pct_linear(vals, 99), 4),
            "max": round(max(vals), 4),
        }

    raw_events = sum(pf(r.get("raw_events")) or 0 for r in rows[WARMUP:])
    filtered = sum(pf(r.get("filtered_events")) or 0 for r in rows[WARMUP:])
    return {
        "event_module_ms": summarize(event),
        "detection_total_ms": summarize(det_total),
        "detection_pre_ms": summarize(det_pre),
        "detection_infer_ms": summarize(det_infer),
        "detection_post_ms": summarize(det_post),
        "tracking_ms": summarize(track),
        "frame_total_ms": summarize(frame_total),
        "hi_res_path_ms": summarize(hi),
        "event_raw_steady": raw_events,
        "event_filtered_steady": filtered,
        "event_pass_rate_pct": round(100.0 * filtered / raw_events, 4) if raw_events > 0 else NA,
        "note": "whole-device RAM and GPU utilisation are NOT attributed to any single module",
    }


def five_minute_segments(run_dir: Path, rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    if not rows:
        return []
    wall = [pf(r.get("wall_ts_ms")) for r in rows]
    if len(wall) < WARMUP + 2 or wall[WARMUP] is None:
        return []
    t0 = wall[WARMUP]
    segs: Dict[int, Dict[str, List[float]]] = {}
    for i, r in enumerate(rows):
        if i < WARMUP:
            continue
        w = pf(r.get("wall_ts_ms"))
        if w is None:
            continue
        k = int((w - t0) // 300000.0)
        s = segs.setdefault(k, {"event": [], "det": [], "frame": []})
        ev = pf(r.get("event_ms"))
        if ev is not None:
            s["event"].append(ev)
        dt = pf(r.get("det_total_ms"))
        if dt is not None and dt > 0:
            s["det"].append(dt)
        ft = pf(r.get("frame_total_ms"))
        if ft is not None:
            s["frame"].append(ft)
    tel = check.load_telemetry(run_dir) if hasattr(check, "load_telemetry") else {}
    samples = tel.get("samples") if isinstance(tel, dict) else None
    out = []
    for k in sorted(segs):
        s = segs[k]
        seg: Dict[str, Any] = {
            "segment_index": k,
            "window_s": [k * 300, (k + 1) * 300],
            "event_p95_ms": round(pct_linear(s["event"], 95), 4) if s["event"] else None,
            "detection_p95_ms": round(pct_linear(s["det"], 95), 4) if s["det"] else None,
            "frame_total_p95_ms": round(pct_linear(s["frame"], 95), 4) if s["frame"] else None,
        }
        if samples:
            chunk = samples[k * 300:(k + 1) * 300]
            rams = [x.get("ram_mib") for x in chunk if x.get("ram_mib") is not None]
            cts = [x.get("cpu_temp_c") for x in chunk if x.get("cpu_temp_c") is not None]
            gts = [x.get("gpu_temp_c") for x in chunk if x.get("gpu_temp_c") is not None]
            seg["ram_max_mib"] = max(rams) if rams else None
            seg["cpu_temp_max_c"] = max(cts) if cts else None
            seg["gpu_temp_max_c"] = max(gts) if gts else None
        out.append(seg)
    return out


def cross_check(row: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    """Compare independent recomputation against soak_summary.json (never used as input)."""
    out: Dict[str, Any] = {}
    pairs = [
        ("complete_seconds", row.get("complete_seconds"), (summary.get("steady_window_fps") or {}).get("complete_seconds")),
        ("fps_fencepost", row.get("fps_fencepost"), summary.get("overall_fps")),
        ("detection_p95_ms", row.get("detection_p95_ms"), summary.get("yolo_det_p95_ms")),
        ("vlm_e2e_p95_s", row.get("vlm_e2e_p95_s"), (summary.get("trigger_accounting") or {}).get("vlm_e2e_p95_s")),
        ("ram_mib_max", row.get("ram_mib_max"), summary.get("ram_max_mib")),
    ]
    for name, mine, theirs in pairs:
        if mine in (None, NA) or theirs in (None, NA):
            out[name] = {"independent": mine, "summary": theirs, "agree": None}
            continue
        try:
            a, b = float(mine), float(theirs)
            tol = max(abs(b) * 0.01, 0.01)
            out[name] = {"independent": a, "summary": b, "agree": abs(a - b) <= tol,
                         "abs_diff": round(abs(a - b), 6), "tolerance": round(tol, 6)}
        except (TypeError, ValueError):
            out[name] = {"independent": mine, "summary": theirs, "agree": None}
    return out


def analyze(run_dir: Path) -> Dict[str, Any]:
    run = run_dir.name
    row = check.finalize_row(check.analyze_run(run, run_dir), "raw_logs", "VERIFIED_RAW",
                            "Phase 4.8 J independent recomputation from raw logs")
    rows = read_csv(run_dir / "trace.csv")
    summary_p = run_dir / "soak_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}

    return {
        "run_id": run,
        "run_dir": str(run_dir),
        "git_commit": row.get("run_git_commit"),
        "git_dirty": row.get("run_git_dirty"),
        "engine_name": row.get("engine_name"),
        "engine_sha256": row.get("engine_sha256"),
        "engine_input_size": row.get("engine_input_size"),
        "seven_criteria": {
            "fps_mean_ge_30": row.get("criteria_fps_ge_30"),
            "complete_second_ge_30_ge_95pct": row.get("criteria_sec_ge_30_ge_95pct"),
            "event_p95_le_5ms": row.get("criteria_event_p95_le_5ms"),
            "detection_p95_le_20ms": row.get("criteria_det_p95_le_20ms"),
            "vlm_p95_le_3s": row.get("criteria_vlm_p95_le_3s"),
            "ram_le_5632mib": row.get("criteria_ram_le_5632mib"),
            "trigger_partition_valid": row.get("criteria_partition_valid"),
        },
        "criteria_passed": row.get("criteria_passed"),
        "reliability": {
            "success_rate_ge_99_9pct": row.get("criteria_success_rate_ge_99_9pct"),
            "json_final_failures_eq_0": row.get("criteria_json_final_failures_eq_0"),
            "program_exit_ok": row.get("criteria_program_exit_ok"),
            "reliability_criteria_passed": row.get("reliability_criteria_passed"),
            "request_success_rate": row.get("request_success_rate"),
            "json_final_parse_failure_count": row.get("json_final_parse_failure_count"),
            "program_exit_status": row.get("program_exit_status"),
        },
        "measurements": {
            "total_frames": row.get("total_frames"),
            "steady_frames": row.get("steady_frames"),
            "complete_seconds": row.get("complete_seconds"),
            "ge30_seconds": row.get("ge30_seconds"),
            "complete_second_ge30_pct": row.get("complete_second_ge30_pct"),
            "missing_seconds": row.get("missing_seconds"),
            "fps_fencepost": row.get("fps_fencepost"),
            "fps_window_mean": row.get("fps_window_mean"),
            "event_p95_ms": row.get("event_p95_ms"),
            "detection_p95_ms": row.get("detection_p95_ms"),
            "vlm_e2e_p95_s": row.get("vlm_e2e_p95_s"),
            "vlm_all_terminal_p95_s": row.get("vlm_all_terminal_p95_s"),
            "ram_mib_max": row.get("ram_mib_max"),
            "swap_mib_max": row.get("swap_mib_max"),
            "power_w_mean": row.get("power_w_mean"),
            "cpu_temp_max_c": row.get("cpu_temp_max_c"),
            "gpu_temp_max_c": row.get("gpu_temp_max_c"),
            "cpu_load_mean_pct": row.get("cpu_load_mean_pct"),
            "gpu_freq_mean_pct": row.get("gpu_freq_mean_pct"),
        },
        "triggers": {
            "unique_ids": row.get("trigger_unique_ids"),
            "success": row.get("trigger_success_count"),
            "failed": row.get("trigger_failed_count"),
            "overwritten": row.get("trigger_overwritten_count"),
            "incomplete": row.get("trigger_incomplete_count"),
            "partition_valid": row.get("partition_valid"),
            "duplicate_write": row.get("trigger_duplicate_write_count"),
            "missing_write": row.get("trigger_missing_write_count"),
            "multi_terminal": row.get("trigger_multi_terminal_count"),
            "duplicate_stage": row.get("trigger_duplicate_stage_count"),
            "http_request_count": row.get("http_request_count"),
            "retry_trigger_count": row.get("retry_trigger_count"),
            "retry_recovered_count": row.get("retry_recovered_count"),
            "first_attempt_success_count": row.get("first_attempt_success_count"),
        },
        "yolo": {
            "full_infer_count": row.get("yolo_full_infer_count"),
            "roi_infer_count": row.get("yolo_roi_infer_count"),
            "hi_infer_count": row.get("yolo_hi_infer_count"),
            "call_ratio_pct": row.get("yolo_call_ratio_pct"),
            "skip_rate_pct": row.get("yolo_skip_rate_pct"),
            "hi_det_p95_ms": row.get("hi_det_p95_ms"),
        },
        "events": {
            "raw_total": row.get("event_raw_total"),
            "filtered_total": row.get("event_filtered_total"),
            "pass_rate_pct": row.get("event_pass_rate_pct"),
            "raw_steady": row.get("event_raw_steady"),
            "filtered_steady": row.get("event_filtered_steady"),
            "pass_rate_steady_pct": row.get("event_pass_rate_steady_pct"),
        },
        "pacing": pacing_from_run(run_dir),
        "module_timings": module_timings(run_dir),
        "five_minute_segments": five_minute_segments(run_dir, rows),
        "summary_cross_check": cross_check(row, summary),
        "notes": row.get("notes"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-dir", required=True, help="Phase 4.8 I acceptance output directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.accept_dir)
    runs = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        if d.name in ("a1",):
            continue
        if not (d / "trace.csv").is_file() and not (d / "pace_trace.csv").is_file():
            continue
        runs.append(analyze(d))

    doc = {
        "tool": "tools/recompute_p48_acceptance.py",
        "input": "raw per-run evidence only; soak_summary.json is used for cross-check, never as input",
        "accept_dir": str(base),
        "run_count": len(runs),
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for r in runs:
        c = r["seven_criteria"]
        print(f"[J] {r['run_id']:14s} fps={r['measurements']['fps_fencepost']} "
              f"ge30={r['measurements']['complete_second_ge30_pct']}% "
              f"ev={r['measurements']['event_p95_ms']} det={r['measurements']['detection_p95_ms']} "
              f"vlm={r['measurements']['vlm_e2e_p95_s']} ram={r['measurements']['ram_mib_max']} "
              f"crit={r['criteria_passed']} rel={r['reliability']['reliability_criteria_passed']}")
    print(f"[J] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
