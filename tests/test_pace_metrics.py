#!/usr/bin/env python3
"""Unit tests for source-paced scheduling statistics (Phase 4.8 B)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from pace_metrics import (
    analyze_pace_rows,
    complete_second_bins,
    interval_stats,
    longest_low_run,
    pct_linear,
    shifted_bins,
)


def ideal_grid(n_seconds=90, start_ms=1000.0, step_ms=1000.0 / 30.0, warmup=30):
    """Exact 30 FPS completion grid: warmup frames 1..30, then steady frames
    at t=0, step, ..., n_seconds*1000 ms (rounded to 3 decimals like trace.csv)."""
    wall = [round(start_ms - (warmup - i) * step_ms, 3) for i in range(warmup)]
    for k in range(n_seconds * 30 + 1):
        wall.append(round(start_ms + k * step_ms, 3))
    return wall


class PaceMetricsTests(unittest.TestCase):
    def test_ideal_30fps_all_seconds_satisfy_30(self):
        wall = ideal_grid(90, start_ms=1000.0)
        r = complete_second_bins(wall)
        self.assertEqual(r["steady_frames"], 2701)
        self.assertEqual(r["complete_seconds"], 90)
        self.assertEqual(r["count_eq30"], 90)
        self.assertEqual(r["ge30_seconds"], 90)
        self.assertEqual(r["pct_ge30"], 100.0)
        self.assertEqual(r["missing_seconds"], 0)
        self.assertAlmostEqual(r["fps_fencepost"], 30.0, places=6)
        self.assertEqual(r["trailing_incomplete_frames"], 1)

    def test_29_31_alternating_detected_as_boundary_quantization(self):
        # 30.000 FPS average: per-second counts alternate 29 and 31 because completion
        # jitter moves one frame across each integer-second boundary.
        step = 1000.0 / 30.0
        wall = [-i * step for i in range(30, 0, -1)]  # warmup frames 1..30
        for s in range(30):
            cnt = 29 if s % 2 == 0 else 31
            for i in range(cnt):
                wall.append(s * 1000.0 + 5.0 + i * (990.0 / (cnt - 1)))
        r = complete_second_bins(wall)
        self.assertEqual(r["complete_seconds"], 29)  # 30th second is trailing incomplete
        self.assertEqual(r["bins"], ([29, 31] * 15)[:29])
        self.assertEqual(r["count_eq29"], 15)
        self.assertEqual(r["count_eq31"], 14)
        self.assertEqual(r["ge30_seconds"], 14)
        self.assertAlmostEqual(r["pct_ge30"], round(100.0 * 14 / 29, 4), places=4)
        self.assertEqual(r["missing_seconds"], 0)
        self.assertAlmostEqual(r["fps_fencepost"], (len(wall) - 30 - 1) / ((wall[-1] - wall[30]) / 1000.0), places=6)

    def test_latency_spike_appears_as_deadline_lateness_and_low_second(self):
        # 61 steady frames ideal grid; one frame at 1.5s is delayed by 40ms (still < step)
        rows = []
        step = 1000.0 / 30.0
        for k in range(91):
            target = k * step
            wake = target
            spike = 0.0
            if k == 45:
                spike = 40.0
                wake = target + spike
            rows.append({
                "frame_idx": k + 1, "target_ms": target, "wake_ms": wake,
                "read_ms": wake + 4.0 + spike * 0.0, "proc_start_ms": wake + 4.0,
                "proc_end_ms": wake + 20.0, "output_ms": wake + 20.0,
                "event_ms": 3.0, "is_loop_boundary": 0,
            })
        r = analyze_pace_rows(rows, source_fps=30.0)
        self.assertEqual(r["samples"], 91)
        self.assertGreaterEqual(r["lateness_vs_deadline_ms"]["max"], 40.0)
        self.assertEqual(r["deadline_miss_gt_10ms"], 1)
        self.assertGreaterEqual(r["output_interval_ms"]["max"], step + 39.0)
        self.assertEqual(r["duplicate_frame_idx"], 0)
        self.assertEqual(r["missing_frame_count"], 0)

    def test_missing_frame_reported_and_bucket_short(self):
        rows = []
        step = 1000.0 / 30.0
        for k in range(271):
            if k == 50:
                continue  # one frame completely missing
            rows.append({
                "frame_idx": k + 1, "target_ms": k * step, "wake_ms": k * step,
                "read_ms": k * step + 4.0, "proc_start_ms": k * step + 4.0,
                "proc_end_ms": k * step + 20.0, "output_ms": k * step + 20.0,
                "event_ms": 3.0, "is_loop_boundary": 0,
            })
        r = analyze_pace_rows(rows, source_fps=30.0)
        self.assertEqual(r["missing_frame_count"], 1)
        self.assertEqual(r["gaps"][0]["missing"], 1)
        self.assertEqual(r["complete_second_bins"]["count_lt30"], 1)
        self.assertLess(r["complete_second_bins"]["pct_ge30"], 100.0)

    def test_empty_second_counted_as_zero(self):
        wall = [1000.0 - (29 - i) * (1000.0 / 30.0) for i in range(30)]
        # second 0: 30 frames; second 1: empty; second 2: 30 frames
        for k in range(30):
            wall.append(1000.0 + k * (1000.0 / 30.0))
        for k in range(30):
            wall.append(3000.0 + k * (1000.0 / 30.0))
        r = complete_second_bins(wall)
        self.assertEqual(r["complete_seconds"], 2)  # rel last = 2.9667 -> complete seconds [0,1) and [1,2)
        self.assertEqual(r["bins"], [30, 0])
        self.assertEqual(r["missing_seconds"], 1)
        self.assertEqual(r["ge30_seconds"], 1)
        self.assertEqual(r["pct_ge30"], 50.0)

    def test_trailing_incomplete_second_excluded(self):
        wall = ideal_grid(60)  # 60 complete seconds 0..59, then frames at 60.0 exactly -> boundary
        r = complete_second_bins(wall)
        self.assertEqual(r["complete_seconds"], 60)
        # add extra frames at 60.2, 60.5 seconds -> trailing partial second ignored in denominator
        wall_extra = wall + [1000.0 + 60.2 * 1000.0, 1000.0 + 60.5 * 1000.0]
        r2 = complete_second_bins(wall_extra)
        self.assertEqual(r2["complete_seconds"], 60)
        self.assertEqual(r2["trailing_incomplete_frames"], 3)
        self.assertEqual(r2["pct_ge30"], 100.0)

    def test_shift_diagnostic_changes_boundary_but_not_acceptance(self):
        # 59 frames per 2 seconds in 29/31 alternation: a half-frame shift flips which seconds fail.
        step = 1000.0 / 30.0
        wall = [-i * step for i in range(30, 0, -1)]
        for s in range(10):
            cnt = 29 if s % 2 == 0 else 31
            for i in range(cnt):
                wall.append(s * 1000.0 + 5.0 + i * (990.0 / (cnt - 1)))
        base = complete_second_bins(wall)
        sh = shifted_bins(wall, 500.0 / 30.0)
        self.assertEqual(base["bins"], ([29, 31] * 5)[:9])
        self.assertLess(base["pct_ge30"], 95.0)
        self.assertNotEqual(base["bins"], sh["bins"])

    def test_linear_quantile_and_longest_low_run(self):
        self.assertEqual(pct_linear([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(pct_linear([10], 95), 10)
        self.assertEqual(longest_low_run([30, 29, 30, 28, 29, 30, 27]), 2)
        self.assertEqual(interval_stats([33.333, 33.333])["p50"], 33.333)


if __name__ == "__main__":
    unittest.main(verbosity=2)
