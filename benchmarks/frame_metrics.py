#!/usr/bin/env python3
"""Phase 3.5 P0-1B: Rigorous monotonic-clock frame rate and frame-drop accounting.

Separates:
  - device_seq_gap_pct (N/A when hardware sequence numbers are unavailable)
  - decode_fail_count / decode_fail_pct
  - queue_overwrite_count (application frame skips / drop-oldest overwrites)
  - preview_rate_limit_drops (async Web preview throttling)
  - yolo_skipped_frames (intentional event-driven inference skips - NEVER counted as drops)

Computes per-1s-window unique frame throughput over a steady-state monotonic window:
  mean, P5, worst_3s_window_fps, pct_seconds_below_30fps, plus frame latency P50/P95/P99.
"""
import math
import statistics
from typing import Any


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def analyze_sequence_drops(seq_numbers: list[int] | None) -> dict[str, Any]:
    """Analyze monotonic hardware/transport sequence numbers for gaps, duplicates, and out-of-order."""
    if not seq_numbers:
        return {
            "device_seq_available": False,
            "expected_frames": None,
            "unique_frames": 0,
            "seq_gap_count": None,
            "device_seq_gap_pct": "N/A",
            "duplicate_frames": 0,
            "out_of_order_frames": 0,
        }

    seen = set()
    duplicates = 0
    out_of_order = 0
    max_seq = seq_numbers[0]
    min_seq = seq_numbers[0]
    prev_seq = None

    for seq in seq_numbers:
        if seq in seen:
            duplicates += 1
        else:
            seen.add(seq)
        if prev_seq is not None and seq < prev_seq:
            out_of_order += 1
        if seq > max_seq:
            max_seq = seq
        if seq < min_seq:
            min_seq = seq
        prev_seq = seq

    expected = (max_seq - min_seq) + 1
    unique_cnt = len(seen)
    gaps = max(0, expected - unique_cnt)
    gap_pct = round(100.0 * gaps / max(1, expected), 4)
    return {
        "device_seq_available": True,
        "expected_frames": expected,
        "unique_frames": unique_cnt,
        "seq_gap_count": gaps,
        "device_seq_gap_pct": gap_pct,
        "duplicate_frames": duplicates,
        "out_of_order_frames": out_of_order,
    }


def compute_windowed_fps(
    timestamps_s: list[float],
    frame_latencies_ms: list[float] | None = None,
    trim_start_s: float = 0.0,
    trim_end_s: float = 0.0,
    target_fps: float = 30.0,
) -> dict[str, Any]:
    """Compute unique-frame FPS over complete 1-second monotonic windows."""
    if len(timestamps_s) < 2:
        return {
            "complete_seconds": 0,
            "fps_window_mean": 0.0,
            "fps_window_p5": 0.0,
            "fps_window_min": 0.0,
            "worst_3s_fps": 0.0,
            "pct_seconds_below_30fps": 0.0,
            "total_unique_frames": len(timestamps_s),
            "diag_inv_latency_fps_mean": 0.0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "p99": 0.0},
        }

    t0 = timestamps_s[0] + trim_start_s
    t_end = timestamps_s[-1] - trim_end_s
    if t_end <= t0:
        t0, t_end = timestamps_s[0], timestamps_s[-1]

    steady_ts = [t for t in timestamps_s if t0 <= t <= t_end]
    total_dur = max(1e-6, t_end - t0)
    n_complete = int(math.floor(total_dur))

    sec_counts = []
    if n_complete >= 1:
        bins = [0] * n_complete
        for t in steady_ts:
            b = int(math.floor(t - t0))
            if 0 <= b < n_complete:
                bins[b] += 1
        sec_counts = [float(c) for c in bins]
    else:
        sec_counts = [round(len(steady_ts) / total_dur, 2)]

    # Worst contiguous 3-second rolling average (or full span if <3s)
    if len(sec_counts) >= 3:
        worst_3s = min(
            statistics.mean(sec_counts[i:i + 3]) for i in range(len(sec_counts) - 2)
        )
    else:
        worst_3s = statistics.mean(sec_counts)

    below_30 = round(100.0 * sum(1 for c in sec_counts if c < target_fps) / max(1, len(sec_counts)), 2)

    lat_stats = {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    diag_inv = 0.0
    if frame_latencies_ms:
        lat_stats = {
            "p50": round(percentile(frame_latencies_ms, 50), 3),
            "p95": round(percentile(frame_latencies_ms, 95), 3),
            "p99": round(percentile(frame_latencies_ms, 99), 3),
        }
        diag_inv = round(statistics.mean(1000.0 / max(0.05, x) for x in frame_latencies_ms), 2)

    return {
        "complete_seconds": n_complete,
        "fps_window_mean": round(statistics.mean(sec_counts), 2),
        "fps_window_p5": round(percentile(sec_counts, 5), 2),
        "fps_window_min": round(min(sec_counts), 2),
        "worst_3s_fps": round(worst_3s, 2),
        "pct_seconds_below_30fps": below_30,
        "total_unique_frames": len(steady_ts),
        "diag_inv_latency_fps_mean": diag_inv,
        "latency_ms": lat_stats,
    }


def summarize_pipeline_accounting(
    *,
    seq_numbers: list[int] | None,
    timestamps_s: list[float],
    frame_latencies_ms: list[float],
    decode_fail_count: int = 0,
    queue_overwrite_count: int = 0,
    preview_published_frames: int = 0,
    preview_rate_limit_drops: int = 0,
    client_rx_frames: list[int] | None = None,
    evidence_written_frames: int = 0,
    yolo_infer_frames: int = 0,
    yolo_skipped_frames: int = 0,
) -> dict[str, Any]:
    """Produce unified Phase 3.5 frame & drop accounting without conflating skips with drops."""
    seq_stats = analyze_sequence_drops(seq_numbers)
    fps_stats = compute_windowed_fps(timestamps_s, frame_latencies_ms)
    processed = len(timestamps_s)
    total_attempted = processed + decode_fail_count
    decode_fail_pct = round(100.0 * decode_fail_count / max(1, total_attempted), 4)
    duration_s = max(1e-6, (timestamps_s[-1] - timestamps_s[0])) if len(timestamps_s) >= 2 else 0.0
    client_rx_fps = [round(c / duration_s, 2) for c in (client_rx_frames or [])] if duration_s > 0 else []

    return {
        "input_accounting": {
            **seq_stats,
            "decode_fail_count": decode_fail_count,
            "decode_fail_pct": decode_fail_pct,
        },
        "processing_accounting": {
            "processed_frames": processed,
            "queue_overwrite_count": queue_overwrite_count,
            "yolo_infer_frames": yolo_infer_frames,
            "yolo_skipped_frames": yolo_skipped_frames,
            "yolo_skip_ratio_pct": round(
                100.0 * yolo_skipped_frames / max(1, yolo_infer_frames + yolo_skipped_frames), 2
            ),
            "note_yolo_skip": "Intentional event-driven YOLO skips are NOT frame drops.",
        },
        "preview_and_evidence_accounting": {
            "preview_published_frames": preview_published_frames,
            "preview_rate_limit_drops": preview_rate_limit_drops,
            "client_rx_frames": client_rx_frames or [],
            "client_rx_fps": client_rx_fps,
            "browser_render_fps": "N/A (headless HTTP client measures RX FPS only)",
            "evidence_written_frames": evidence_written_frames,
        },
        "steady_window_fps": fps_stats,
    }
