#!/usr/bin/env python3
"""
Phase 3 P0.3 Automated Unit Tests for Detection & Tracking Evaluation Metrics.
Covers all 10 required edge cases:
 1. Perfect detection
 2. Complete miss (all FN)
 3. Duplicate detections on same GT
 4. Partial-frame inference (synchronized GT frame filtering)
 5. Empty scene false positives (FPPI & FDR)
 6. Ignore region suppression (MOT17 / KITTI DontCare)
 7. ID switch counting & IDF1 penalty
 8. Track fragmentation / interruption
 9. Missing target class (zero GT safety)
10. Mixed predicted & real detection frames
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from evaluate_yolo import compute_ap_at_iou
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_phase2_abcde import compute_hota


class TestEvaluationMetrics(unittest.TestCase):
    def test_01_perfect_detection_and_tracking(self):
        gt = {1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
              2: [{"id": 1, "box": (15, 10, 50, 100), "cls": "person"}]}
        dets = {1: [{"id": 7, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9}],
                2: [{"id": 7, "box": (15, 10, 50, 100), "cls": "person", "conf": 0.9}]}
        r = compute_ap_at_iou(dets, gt, {}, "person", 0.5)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 0))
        self.assertAlmostEqual(r["ap"], 1.0)
        m = evaluate_clear_mot_and_idf1(dets, gt, {}, "person", 0.5)
        self.assertAlmostEqual(m["mota"], 1.0)
        self.assertAlmostEqual(m["idf1"], 1.0)
        self.assertEqual(m["id_switch"], 0)
        h = compute_hota(dets, gt, {}, "person")
        self.assertAlmostEqual(h["hota"], 1.0)

    def test_02_all_missed(self):
        gt = {1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
              2: [{"id": 1, "box": (20, 10, 50, 100), "cls": "person"}]}
        r = compute_ap_at_iou({}, gt, {}, "person", 0.5)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 0, 2))
        self.assertAlmostEqual(r["recall"], 0.0)
        self.assertAlmostEqual(r["miss_rate"], 1.0)

    def test_03_duplicate_detection(self):
        gt = {1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}]}
        dets = {1: [
            {"id": 1, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.95},
            {"id": 2, "box": (11, 11, 50, 100), "cls": "person", "conf": 0.80},
        ]}
        r = compute_ap_at_iou(dets, gt, {}, "person", 0.5)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 1, 0))
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertAlmostEqual(r["false_discovery_rate"], 0.5)

    def test_04_partial_frame_inference_sync_gt(self):
        gt = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
            2: [{"id": 1, "box": (15, 10, 50, 100), "cls": "person"}],
            3: [{"id": 1, "box": (20, 10, 50, 100), "cls": "person"}],
        }
        # Only frames 1 and 3 ran inference
        dets = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9}],
            3: [{"id": 1, "box": (20, 10, 50, 100), "cls": "person", "conf": 0.9}],
        }
        r_sync = compute_ap_at_iou(dets, gt, {}, "person", 0.5, eval_frames={1, 3})
        self.assertEqual((r_sync["tp"], r_sync["fn"]), (2, 0))
        self.assertAlmostEqual(r_sync["recall"], 1.0)
        r_full = compute_ap_at_iou(dets, gt, {}, "person", 0.5, eval_frames={1, 2, 3})
        self.assertEqual((r_full["tp"], r_full["fn"]), (2, 1))

    def test_05_empty_scene_false_positives(self):
        dets = {
            1: [{"id": 1, "box": (10, 10, 40, 40), "cls": "person", "conf": 0.8}],
            2: [
                {"id": 1, "box": (10, 10, 40, 40), "cls": "person", "conf": 0.8},
                {"id": 2, "box": (80, 80, 40, 40), "cls": "person", "conf": 0.7},
            ],
        }
        r = compute_ap_at_iou(dets, {}, {}, "person", 0.5, eval_frames={1, 2})
        self.assertIsNone(r["ap"])
        self.assertEqual(r["fp"], 3)
        self.assertAlmostEqual(r["fp_per_frame"], 1.5)
        self.assertAlmostEqual(r["false_discovery_rate"], 1.0)

    def test_06_ignore_region_suppression(self):
        gt = {1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}]}
        ign = {1: [(200, 200, 100, 100)]}
        dets = {1: [
            {"id": 1, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9},
            {"id": 2, "box": (210, 210, 50, 50), "cls": "person", "conf": 0.7},  # inside ignore region
        ]}
        r = compute_ap_at_iou(dets, gt, ign, "person", 0.5)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 0, 0))
        m = evaluate_clear_mot_and_idf1(dets, gt, ign, "person", 0.5)
        self.assertEqual(m["fp"], 0)
        self.assertAlmostEqual(m["mota"], 1.0)

    def test_07_id_switch(self):
        gt = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
            2: [{"id": 1, "box": (15, 10, 50, 100), "cls": "person"}],
            3: [{"id": 1, "box": (20, 10, 50, 100), "cls": "person"}],
        }
        dets = {
            1: [{"id": 10, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9}],
            2: [{"id": 10, "box": (15, 10, 50, 100), "cls": "person", "conf": 0.9}],
            3: [{"id": 99, "box": (20, 10, 50, 100), "cls": "person", "conf": 0.9}],  # switched ID
        }
        m = evaluate_clear_mot_and_idf1(dets, gt, {}, "person", 0.5)
        self.assertEqual(m["id_switch"], 1)
        self.assertLess(m["idf1"], 1.0)
        self.assertAlmostEqual(m["idf1"], round(4.0 / 6.0, 4))

    def test_08_track_interruption(self):
        gt = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
            2: [{"id": 1, "box": (15, 10, 50, 100), "cls": "person"}],
            3: [{"id": 1, "box": (20, 10, 50, 100), "cls": "person"}],
        }
        dets = {
            1: [{"id": 5, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9}],
            3: [{"id": 5, "box": (20, 10, 50, 100), "cls": "person", "conf": 0.9}],
        }
        m = evaluate_clear_mot_and_idf1(dets, gt, {}, "person", 0.5)
        self.assertEqual((m["tp"], m["fn"], m["id_switch"]), (2, 1, 0))

    def test_09_missing_target_class(self):
        gt = {1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}]}
        r = compute_ap_at_iou({}, gt, {}, "car", 0.5)
        self.assertIsNone(r["ap"])
        self.assertIsNone(evaluate_clear_mot_and_idf1({}, gt, {}, "car", 0.5))

    def test_10_mixed_predicted_and_real_boxes(self):
        gt = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}],
            2: [{"id": 1, "box": (16, 10, 50, 100), "cls": "person"}],
        }
        dets = {
            1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person", "conf": 0.9, "is_predicted": False}],
            2: [{"id": 1, "box": (15, 10, 50, 100), "cls": "person", "conf": 0.9, "is_predicted": True}],
        }
        r_all = compute_ap_at_iou(dets, gt, {}, "person", 0.5)
        self.assertEqual((r_all["tp"], r_all["fp"], r_all["fn"]), (2, 0, 0))
        m = evaluate_clear_mot_and_idf1(dets, gt, {}, "person", 0.5)
        self.assertAlmostEqual(m["mota"], 1.0)


if __name__ == "__main__":
    unittest.main()
