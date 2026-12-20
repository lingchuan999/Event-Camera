#!/usr/bin/env python3
"""Phase 5.1-A3 / C922: compiled regression for the USB source sequence policy.

Covers all-zero sequence, gaps, static new frames, duplicate old frames, stop
and recovery, and USB physical disconnect accounting. The test never invents
a frame or a sequence number.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestUsbFrameSequence(unittest.TestCase):
    def test_frame_sequence_policy_compiled(self):
        cxx = shutil.which("g++")
        if not cxx:
            self.skipTest("g++ is not installed")
        out = Path(tempfile.mkdtemp(prefix="ec_fseq_"))
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        binary = out / "test_frame_seq"
        build = subprocess.run(
            [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra",
             "-I", str(ROOT / "src"),
             str(ROOT / "tests" / "test_frame_seq.cpp"), "-o", str(binary)],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(build.returncode, 0, build.stderr)
        run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("frame_seq tests: PASS", run.stdout)

    def test_capture_reads_sequence_under_the_same_lock(self):
        text = (ROOT / "src" / "live_capture.h").read_text(encoding="utf-8")
        body = text[text.index("bool next("):]
        body = body[:body.index("\n    }") + len("\n    }")]
        self.assertIn("source_seq = read_.load();", body)
        self.assertIn("frame = std::move(latest_);", body)
        # Sequence and image must be taken under the same mutex as the producer.
        self.assertIn("std::unique_lock<std::mutex> lock(mutex_);", body)

    def test_sim_rejects_repeated_sequence_and_reports_offline(self):
        text = (ROOT / "src" / "event_sim.cpp").read_text(encoding="utf-8")
        self.assertTrue("FrameSequenceGate live_gate(1.5);" in text, "missing gate")
        self.assertTrue("if (!live_gate.accept(camera_seq, now_s))" in text, "missing sequence gate accept")
        self.assertTrue('telemetry.stream_state = live_gate.online() ? "online" : "offline"' in text, "missing offline state")
        self.assertIn('telemetry.source_protocol = "v4l2";', text)


if __name__ == "__main__":
    unittest.main()
