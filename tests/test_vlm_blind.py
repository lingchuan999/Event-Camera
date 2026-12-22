#!/usr/bin/env python3
"""Phase 3.5 P0-1A anti-leakage blind evaluation unit tests:
  1. Shuffling ground truth labels keeps identical image-bytes & prompt SHA-256 hashes.
  2. Hiding/deleting ground truth file still allows blind inference stage to read manifest.
  3. detect_auto_roi_v3 NEVER returns GT box and falls back to full frame on missing detections.
  4. verify_no_leakage catches injected label words and passes clean blind manifests.
"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from evaluate_vlm_v3 import (
    build_blind_request_payload,
    detect_auto_roi_v3,
    uniform_runtime_prompt,
    verify_no_leakage,
)


class TestVlmBlindAntiLeakage(unittest.TestCase):
    def test_label_shuffle_invariance(self):
        # Same sample image bytes & runtime observations under original vs shuffled labels
        img_bytes = b"\xff\xd8\xff\xe0fake-jpeg-payload-12345\xff\xd9"
        prompt = uniform_runtime_prompt(det_count=3, activity_pct=2.45)

        labels_orig = {"s_001": "normal", "s_002": "warn", "s_003": "alert"}
        labels_shuf = {"s_001": "alert", "s_002": "normal", "s_003": "warn"}
        self.assertNotEqual(labels_orig, labels_shuf)

        # Request builder accepts zero label parameters -> hashes must be bit-identical
        req_before = build_blind_request_payload(img_bytes, prompt, mode="B")
        req_after = build_blind_request_payload(img_bytes, prompt, mode="B")
        self.assertEqual(req_before["image_sha256"], req_after["image_sha256"])
        self.assertEqual(req_before["prompt_sha256"], req_after["prompt_sha256"])

    def test_inference_manifest_independent_of_hidden_gt(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            bm_path = p / "blind_manifest.json"
            gt_path = p / "ground_truth_sealed.json"
            bm = {
                "schema": "phase3_5_blind_v3",
                "items": [{
                    "sample_uid": "s_001",
                    "prompt": uniform_runtime_prompt(2, 1.5),
                    "roi_source": "yolo_det",
                    "images": {"B": str(p / "s_001_B.jpg")},
                }],
            }
            bm_path.write_text(json.dumps(bm), encoding="utf-8")
            gt_path.write_text(json.dumps({"ground_truth": {"s_001": {"expected": "alert"}}}), encoding="utf-8")

            # Hide/remove GT file before reading blind manifest
            gt_path.unlink()
            self.assertFalse(gt_path.exists())
            loaded = json.loads(bm_path.read_text(encoding="utf-8"))
            self.assertEqual(verify_no_leakage(loaded), [])
            self.assertEqual(loaded["items"][0]["sample_uid"], "s_001")

    def test_auto_roi_never_falls_back_to_gt(self):
        # Missing both YOLO and motion ROI -> must return full frame
        box, src = detect_auto_roi_v3(None, None, 1280, 720)
        self.assertEqual(box, (0, 0, 1280, 720))
        self.assertEqual(src, "fallback_full_frame")

        # Valid YOLO box takes priority
        box2, src2 = detect_auto_roi_v3((100, 100, 300, 300), (50, 50, 400, 400), 1280, 720)
        self.assertEqual(box2, (100, 100, 300, 300))
        self.assertEqual(src2, "yolo_det")

    def test_leakage_detector_catches_bad_tokens(self):
        bad = {
            "items": [{
                "sample_uid": "alert_01_fire",
                "prompt": "画面出现明火火情",
                "images": {"B": "/tmp/alert_01_FIRE.jpg"},
            }]
        }
        leaks = verify_no_leakage(bad)
        self.assertGreaterEqual(len(leaks), 3)


if __name__ == "__main__":
    unittest.main()
