#!/usr/bin/env python3
"""Phase 3.5 P0-1B unit tests: known sequence gaps (5/100 = 5%), duplicates,
out-of-order, reconnects, slow clients, N/A when no hw seq, and YOLO skips != drops.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from frame_metrics import (
    analyze_sequence_drops,
    compute_windowed_fps,
    summarize_pipeline_accounting,
)


class TestFrameMetrics(unittest.TestCase):
    def test_known_5_of_100_missing_is_exactly_5_pct(self):
        # Sequence 1..100 missing 5 frames: 10, 25, 50, 75, 90
        missing = {10, 25, 50, 75, 90}
        seqs = [i for i in range(1, 101) if i not in missing]
        res = analyze_sequence_drops(seqs)
        self.assertTrue(res["device_seq_available"])
        self.assertEqual(res["expected_frames"], 100)
        self.assertEqual(res["unique_frames"], 95)
        self.assertEqual(res["seq_gap_count"], 5)
        self.assertAlmostEqual(res["device_seq_gap_pct"], 5.0, places=4)
        self.assertEqual(res["duplicate_frames"], 0)
        self.assertEqual(res["out_of_order_frames"], 0)

    def test_duplicates_and_out_of_order(self):
        # 1..10 with duplicate 4, out-of-order 7 before 6, and missing 9
        seqs = [1, 2, 3, 4, 4, 5, 7, 6, 8, 10]
        res = analyze_sequence_drops(seqs)
        self.assertEqual(res["expected_frames"], 10)
        self.assertEqual(res["unique_frames"], 9)
        self.assertEqual(res["seq_gap_count"], 1)
        self.assertAlmostEqual(res["device_seq_gap_pct"], 10.0, places=4)
        self.assertEqual(res["duplicate_frames"], 1)
        self.assertEqual(res["out_of_order_frames"], 1)

    def test_unavailable_hw_seq_reports_na(self):
        res = analyze_sequence_drops(None)
        self.assertFalse(res["device_seq_available"])
        self.assertEqual(res["device_seq_gap_pct"], "N/A")

    def test_yolo_skips_do_not_increase_drop_rate(self):
        seqs = list(range(1, 101))
        ts = [i * (1.0 / 30.0) for i in range(100)]
        lats = [15.0] * 100
        acc = summarize_pipeline_accounting(
            seq_numbers=seqs,
            timestamps_s=ts,
            frame_latencies_ms=lats,
            yolo_infer_frames=50,
            yolo_skipped_frames=50,
            preview_published_frames=100,
            preview_rate_limit_drops=20,
            client_rx_frames=[80, 45],  # second client is slow
        )
        self.assertAlmostEqual(acc["input_accounting"]["device_seq_gap_pct"], 0.0, places=4)
        self.assertEqual(acc["input_accounting"]["decode_fail_count"], 0)
        self.assertEqual(acc["processing_accounting"]["yolo_skipped_frames"], 50)
        self.assertAlmostEqual(acc["processing_accounting"]["yolo_skip_ratio_pct"], 50.0, places=2)
        self.assertEqual(acc["preview_and_evidence_accounting"]["preview_rate_limit_drops"], 20)
        self.assertEqual(len(acc["preview_and_evidence_accounting"]["client_rx_fps"]), 2)
        self.assertIn("N/A", acc["preview_and_evidence_accounting"]["browser_render_fps"])

    def test_windowed_fps_and_below_30_pct(self):
        # 4 complete seconds: sec0=32f, sec1=25f (<30), sec2=31f, sec3=30f
        ts = []
        for s, cnt in enumerate([32, 25, 31, 30]):
            for k in range(cnt):
                ts.append(s + k / float(cnt))
        ts.append(4.01)  # close 4th complete second
        w = compute_windowed_fps(ts, [20.0] * len(ts))
        self.assertEqual(w["complete_seconds"], 4)
        self.assertAlmostEqual(w["fps_window_min"], 25.0, places=2)
        self.assertAlmostEqual(w["pct_seconds_below_30fps"], 25.0, places=2)
        self.assertLess(w["worst_3s_fps"], 30.0)


if __name__ == "__main__":
    unittest.main()
