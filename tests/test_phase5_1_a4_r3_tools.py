#!/usr/bin/env python3
"""Phase 5.1-A4-R3 offline tests for the prepared real-device acceptance tools.

These tests never open a camera, microphone or network interface other than a
loopback mock server, and never store media.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class TestAudioSignalTool(unittest.TestCase):
    @unittest.skipUnless(np is not None, "numpy unavailable")
    def test_stereo_sine_passes_and_silence_fails(self):
        import phase5_1_a4_r3_audio_signal_check as tool

        rate, seconds = 32000, 1.0
        t = np.arange(int(rate * seconds)) / rate
        left = (0.30 * 32767 * np.sin(2 * math.pi * 440 * t)).astype("<i2")
        right = (0.25 * 32767 * np.sin(2 * math.pi * 880 * t)).astype("<i2")
        raw = np.stack([left, right], axis=1).astype("<i2").tobytes()
        good = tool.analyse(raw, rate, 2, seconds, "")
        status, reasons, gates = tool.verdict(good, rate, 2, seconds, 0)
        self.assertEqual(status, "PASS", reasons)
        self.assertTrue(gates["valid_signal_both_channels"])
        self.assertEqual(good["frames"], rate)
        self.assertFalse(good["channels_identical"])
        self.assertGreater(good["per_channel"][0]["rms_dbfs"], -25.0)
        self.assertGreater(good["per_channel"][1]["rms_dbfs"], -25.0)

        silence = np.zeros((rate, 2), dtype="<i2").tobytes()
        bad = tool.analyse(silence, rate, 2, seconds, "")
        status_bad, reasons_bad, _ = tool.verdict(bad, rate, 2, seconds, 0)
        self.assertEqual(status_bad, "FAIL")
        self.assertTrue(any("rms_too_low" in r for r in reasons_bad))

    @unittest.skipUnless(np is not None, "numpy unavailable")
    def test_clipping_and_missing_frames_are_reported(self):
        import phase5_1_a4_r3_audio_signal_check as tool

        rate, seconds = 32000, 1.0
        hot = np.full((rate, 2), 32767, dtype="<i2")
        raw = hot[: rate // 2].tobytes()  # half the duration lost
        res = tool.analyse(raw, rate, 2, seconds, "")
        self.assertEqual(res["lost_frames"], rate // 2)
        status, reasons, _ = tool.verdict(res, rate, 2, seconds, 0)
        self.assertEqual(status, "FAIL")
        self.assertTrue(any("clipping" in r for r in reasons))
        self.assertTrue(any("lost_frames" in r for r in reasons))

    def test_consent_gate_refuses_capture_without_flag(self):
        for script in ("phase5_1_a4_r3_audio_signal_check.py",
                       "phase5_1_a4_r3_av_joint_check.py"):
            res = subprocess.run(
                [sys.executable, str(ROOT / "tools" / script),
                 "--out", "/tmp/ec_r3_should_not_exist.json"],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 2, res.stderr)
            self.assertIn("consent", res.stderr)


class TestAvJointTool(unittest.TestCase):
    def test_gap_free_capture_passes_and_gap_fails(self):
        import phase5_1_a4_r3_av_joint_check as tool

        class V:
            open_error = ""
            negotiated = {"width": 1280, "height": 720, "fps_prop": 60.0}
            fail_times: list = []
            recoveries: list = []
            frame_times = [i / 60.0 for i in range(600)]  # 10 s at 60 fps

        class A:
            error = ""
            exit_code = 0
            chunk_bytes = [25600] * 50
            chunk_duration_s = 0.2
            chunk_times = [0.1 + i * 0.2 for i in range(50)]
            total_bytes = 32000 * 4 * 10
            stderr_text = ""

        v, a = V(), A()
        mem = [{"t_s": i, "rss_mb": 100 + i, "avail_mb": 4000} for i in range(11)]
        metrics = tool.analyse_joint(v, a, 10.0, 10.0, 60, 32000, 2, 10.0, mem)
        reasons, gates = tool.build_gates(metrics, 10.0, 10.0, tool.THRESHOLDS)
        self.assertEqual(reasons, [])
        # 600 frames over 599/60 s (first..last frame span) = 60.1 fps
        self.assertAlmostEqual(metrics["video"]["effective_fps"], 60.1, places=1)
        self.assertEqual(metrics["audio"]["gap_events"], 0)
        self.assertEqual(metrics["stream_drop_recovery"]["status"], "BLOCKED")
        self.assertEqual(metrics["memory"]["rss_max_mb"], 110)

        # Inject a 1 s audio gap and a 2 s video gap.
        a.chunk_times = [0.1 + i * 0.2 for i in range(25)] + \
            [6.0 + i * 0.2 for i in range(25)]
        v.frame_times = [i / 60.0 for i in range(240)] + \
            [7.0 + i / 60.0 for i in range(360)]
        bad = tool.analyse_joint(v, a, 10.0, 10.0, 60, 32000, 2, 10.0, mem)
        reasons_bad, gates_bad = tool.build_gates(bad, 10.0, 10.0, tool.THRESHOLDS)
        self.assertTrue(reasons_bad)
        self.assertFalse(gates_bad["no_long_frame_gaps"])
        self.assertFalse(gates_bad["audio_no_gaps"])
        self.assertEqual(bad["stream_drop_recovery"]["status"], "OBSERVED")


class TestObjectAcceptanceTool(unittest.TestCase):
    def test_offline_selftest_passes(self):
        res = subprocess.run(
            [sys.executable,
             str(ROOT / "tools/phase5_1_a4_r3_object_acceptance.py"),
             "selftest"], capture_output=True, text=True, timeout=90)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("SELFTEST OK", res.stdout)

    def test_record_requires_consent(self):
        res = subprocess.run(
            [sys.executable,
             str(ROOT / "tools/phase5_1_a4_r3_object_acceptance.py"),
             "record", "--seconds", "0.1", "--out",
             "/tmp/ec_r3_should_not_exist.json"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("consent", res.stderr)


if __name__ == "__main__":
    unittest.main()
