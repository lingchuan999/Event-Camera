#!/usr/bin/env python3
"""Phase 4.5 A1 experimental credibility unit tests."""
import argparse
import csv
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_source_pace as asp
import audit_alerts as aa
import evaluate_phase2_abcde as abcde
import run_jetson as rj
import runtime_config as rc


class TestPhase45Credibility(unittest.TestCase):
    def test_a1_1_source_pace_fencepost_and_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 31 frames spaced exactly 1000/30 ms apart => span = 1.000s => (31-1)/1.0 = 30.0000 FPS
            with open(d / "trace.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame_idx", "wall_ts_ms", "frame_total_ms", "det_action", "det_total_ms"])
                for i in range(31):
                    w.writerow([i + 1, i * (1000.0 / 30.0), 15.0, "CACHE", 0.0])
            res = asp.analyze_rep(d, source_fps=30.0)
            self.assertFalse(res["insufficient_samples"])
            self.assertAlmostEqual(res["overall_following_fps"], 30.0, places=3)
            self.assertEqual(res["device_seq_gap_pct"], "N/A")

            # Single frame (<2)
            with open(d / "trace.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame_idx", "wall_ts_ms", "frame_total_ms", "det_action", "det_total_ms"])
                w.writerow([1, 100.0, 15.0, "CACHE", 0.0])
            res1 = asp.analyze_rep(d, source_fps=30.0)
            self.assertTrue(res1["insufficient_samples"])
            self.assertIsNone(res1["overall_following_fps"])

            # Non-positive duration
            with open(d / "trace.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame_idx", "wall_ts_ms", "frame_total_ms", "det_action", "det_total_ms"])
                w.writerow([1, 100.0, 15.0, "CACHE", 0.0])
                w.writerow([2, 100.0, 15.0, "CACHE", 0.0])
            res0 = asp.analyze_rep(d, source_fps=30.0)
            self.assertTrue(res0["non_positive_duration"])
            self.assertIsNone(res0["overall_following_fps"])

    def test_a1_2_run_jetson_schedule_alignment_and_tracker_independence(self):
        self.assertEqual(rj.normalize_schedule("always"), "always")
        self.assertEqual(rj.normalize_schedule("event"), "event")
        self.assertEqual(rj.normalize_schedule("adaptive"), "adaptive")
        self.assertEqual(rj.normalize_schedule("legacy"), "event")
        with self.assertRaises(ValueError):
            rj.normalize_schedule("invalid_sched")

        ns = argparse.Namespace(
            source="c922", device="/dev/video0", width=1280, height=720, fps=60,
            port=8080, tcp_port=9000, schedule="legacy", tracker_mode="legacy",
            trigger_pct=None, no_vlm=False, targets="person",
        )
        cmd, trig, sched = rj.build_event_sim_cmd(ns, Path("/tmp/yolo11n_fp16.engine"))
        self.assertEqual(sched, "event")
        self.assertEqual(trig, 2.0)  # live deploy default != 0.5% playback soak
        self.assertEqual(cmd[cmd.index("--schedule") + 1], "event")
        self.assertEqual(cmd[cmd.index("--tracker-mode") + 1], "legacy")

    def test_a1_3_deploy_manifest_and_abcde_resume_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "deploy_manifest.json").write_text(
                json.dumps({"git_commit": "deadbeef12345678", "git_dirty": False}),
                encoding="utf-8",
            )
            self.assertEqual(rc.git_head_sha(root), "deadbeef12345678")
            self.assertFalse(rc.git_dirty_status(root))

            fp1 = abcde.compute_experiment_fingerprint(
                engine_sha256="aaa", bin_sha256="bbb", manifest_sha256="ccc",
                conf=0.35, threshold=0.20, trigger_pct=0.5, warmup=20,
                pace="unlimited", group_config={"A": ["always", "legacy", False]},
            )
            fp2 = abcde.compute_experiment_fingerprint(
                engine_sha256="aaa", bin_sha256="bbb", manifest_sha256="ccc",
                conf=0.35, threshold=0.20, trigger_pct=0.8, warmup=20,
                pace="unlimited", group_config={"A": ["always", "legacy", False]},
            )
            self.assertNotEqual(fp1, fp2)

            out_p = root / "trials.json"
            out_p.write_text(json.dumps({
                "config": {"experiment_fingerprint": fp1},
                "trials": [
                    {"group": "A", "sequence": "s1", "pace": "unlimited", "repeat": 1},
                    {"group": "A", "sequence": "s1", "pace": "unlimited", "repeat": 1},  # duplicate
                ],
            }), encoding="utf-8")
            # Matching fingerprint loads and deduplicates
            trials, keys = abcde.load_resumable_trials(out_p, fp1)
            self.assertEqual(len(trials), 1)
            self.assertEqual(len(keys), 1)
            # Changed config fingerprint MUST reject reuse
            with self.assertRaises(ValueError):
                abcde.load_resumable_trials(out_p, fp2)

    def test_a1_4_label_shuffle_invariance_and_negative_control(self):
        try:
            import cv2
            import numpy as np
            import prepare_p4_heldout_vlm as prep
        except ImportError:
            self.skipTest("OpenCV not installed in system python")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            for cls, name in (("alert", "fall-16"), ("hard_negative", "adl-16")):
                vdir = src / cls / name
                vdir.mkdir(parents=True)
                for i in range(14):
                    img = np.full((64, 64, 3), (i * 15) % 255, dtype=np.uint8)
                    cv2.circle(img, (10 + i * 3, 32), 6, (255, 255, 255), -1)
                    cv2.imwrite(str(vdir / f"frame_{i:03d}.png"), img)

            ok_res = prep.verify_label_shuffle_invariance(src, seed=7, inject_label_leak_for_test=False)
            self.assertEqual(ok_res["samples_checked"], 2)
            self.assertGreaterEqual(ok_res["labels_flipped"], 1)
            self.assertTrue(ok_res["byte_level_invariant"])

            # Negative control: deliberate label leak MUST fail invariance!
            leak_res = prep.verify_label_shuffle_invariance(src, seed=7, inject_label_leak_for_test=True)
            self.assertFalse(leak_res["byte_level_invariant"])
            self.assertGreaterEqual(len(leak_res["mismatched_samples"]), 1)

    def test_a1_5_real_jpeg_decode_distinguishes_preview_vs_event_plane(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV not installed in system python")

        with tempfile.TemporaryDirectory() as td:
            clips = Path(td)
            stem = "trig_real_1"
            # Preview JPEG is 1280x360 (dual-view), event polarity plane is 1280x720
            preview = np.zeros((360, 1280, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", preview)
            self.assertTrue(ok)
            jpg = buf.tobytes()
            (clips / f"{stem}.mjpg").write_bytes(jpg)
            ev_plane = zlib.compress(bytes(1280 * 720))
            (clips / f"{stem}.events").write_bytes(ev_plane)
            with open(clips / f"{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["relative_ms", "on", "off", "offset", "size", "width", "height", "seq", "event_offset", "event_size"])
                w.writerow([0, 100, 80, 0, len(jpg), 1280, 720, 1, 0, len(ev_plane)])

            res = aa.verify_clip_bundle(clips, stem, real_jpeg_decode=True)
            self.assertTrue(res["bundle_ok"])
            self.assertEqual(res["mjpg_decoded_shapes"], ["1280x360"])
            self.assertEqual(res["events_plane_shapes"], ["1280x720"])

            # Corrupt JPEG bytes with valid SOI/EOI markers MUST fail real decode
            corrupt = b"\xff\xd8\xff\xe0" + b"NOT_A_VALID_JPEG" + b"\xff\xd9"
            (clips / f"{stem}.mjpg").write_bytes(corrupt)
            with open(clips / f"{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["relative_ms", "on", "off", "offset", "size", "width", "height", "seq", "event_offset", "event_size"])
                w.writerow([0, 100, 80, 0, len(corrupt), 1280, 720, 1, 0, len(ev_plane)])
            res_bad = aa.verify_clip_bundle(clips, stem, real_jpeg_decode=True)
            self.assertFalse(res_bad["bundle_ok"])
            self.assertEqual(res_bad["mjpg_decode_errors"], 1)


if __name__ == "__main__":
    unittest.main()
