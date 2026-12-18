#!/usr/bin/env python3
"""Tests for Phase 4.7 takeover batch exporter v2 (full SHA, version check, atomic READY)."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "benchmarks" / "export_p47_batch.py"
BASE = "3e80f692934cafaa744d3e4f751cfdfe14bb6b82"
CAND = "5d5b8b4b9bef6ccaabe9ad857276a1f4fbbf7932"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_run(d: Path, git_commit: str, dirty=False, n=60):
    d.mkdir(parents=True, exist_ok=True)
    (d / "soak_summary.json").write_text(json.dumps({"status": "PASS", "criteria_passed": True}), encoding="utf-8")
    (d / "runtime_manifest.json").write_text(json.dumps({"git_commit": git_commit, "git_dirty": dirty}), encoding="utf-8")
    with open(d / "trace.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "wall_ts_ms", "frame_total_ms", "event_ms", "candidate_events", "raw_events",
                    "filtered_events", "det_action", "det_total_ms", "full_infers", "roi_infers"])
        t0 = 100000.0
        for i in range(30):
            w.writerow([i + 1, t0 - 1000 + i * 33.0, 10.0, 2.0, 0, 0, 0, "CACHE", 0.0, 0, 0])
        for i in range(n):
            w.writerow([31 + i, t0 + i * 1000.0 / 30.0, 10.0, 2.0, 100, 100, 50, "MOTION" if i % 3 == 0 else "CACHE",
                        10.0 if i % 3 == 0 else 0.0, 1 if i % 3 == 0 else 0, 0])
    rdir = d / "run"
    rdir.mkdir()
    with open(rdir / "trigger_accounting.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"ts_mono_ms": 1, "run_id": "r", "trigger_id": 1, "stage": "written"}) + "\n")
        f.write(json.dumps({"ts_mono_ms": 2, "run_id": "r", "trigger_id": 1, "stage": "vlm_succeeded"}) + "\n")
        f.write(json.dumps({"ts_mono_ms": 3, "run_id": "r", "trigger_id": 1, "stage": "evidence_written"}) + "\n")
    (d / "logs").mkdir()
    (d / "logs" / "alerts.jsonl").write_text(json.dumps({"run_id": "r", "id": 1, "end_to_end_s": 1.2}) + "\n", encoding="utf-8")
    (d / "stats.log").write_text("RAM 4000/7000 SWAP 700/1000 VDD_IN 6500mW cpu@55.0C gpu@54.0C\n", encoding="utf-8")


def run_export(*args):
    return subprocess.run([sys.executable, str(EXPORTER), *args], capture_output=True, text=True)


class ExportV2Tests(unittest.TestCase):
    def test_lab_export_fields_and_sums(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            (src / "a1").mkdir(parents=True)
            (src / "a2").mkdir(parents=True)
            for rel in ("a1/live_replay_diff.csv", "a1/tracking.csv", "a1/a1_summary.json",
                        "a2/detection.csv", "a2/vlm.csv", "a2/a2_summary.json"):
                (src / rel).write_text("ok\n", encoding="utf-8")
            cp = run_export("--batch", "lab", "--run-id", "lab_test", "--base-sha", BASE,
                            "--candidate-sha", CAND, "--out-root", str(root / "out"), "--src", str(src))
            self.assertEqual(cp.returncode, 0, cp.stderr)
            b = root / "out" / "lab" / "lab_test"
            m = json.loads((b / "manifest.json").read_text())
            self.assertEqual(m["base_sha"], BASE)
            self.assertEqual(m["candidate_sha"], CAND)
            self.assertIn("exporter_version", m)
            self.assertEqual(len(m["exporter_sha256"]), 64)
            self.assertNotIn("code_sha", m)
            self.assertNotIn("base_ref_sha", m)
            self.assertEqual(json.loads((b / "READY").read_text())["run_id"], "lab_test")
            for line in (b / "SHA256SUMS").read_text().splitlines():
                h, rel = line.split(None, 1)
                self.assertEqual(sha(b / rel), h)
                self.assertFalse(rel.startswith("/"))

    def test_short_rejects_mismatched_runtime_commit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            make_run(src / "short_60s", "a" * 40)
            cp = run_export("--batch", "short", "--run-id", "bad", "--candidate-sha", CAND,
                            "--out-root", str(root / "out"), "--src", str(src))
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("EXPORT-REFUSED", cp.stderr)
            self.assertFalse((root / "out" / "short" / "bad").exists())

    def test_short_rejects_dirty_worktree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            make_run(src / "short_60s", CAND, dirty=True)
            cp = run_export("--batch", "short", "--run-id", "dirty", "--candidate-sha", CAND,
                            "--out-root", str(root / "out"), "--src", str(src))
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("git_dirty", cp.stderr)

    def test_short_export_valid_with_supersedes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            make_run(src / "short_60s", CAND)
            cp = run_export("--batch", "short", "--run-id", "short_v2", "--candidate-sha", CAND,
                            "--supersedes", "short_v1", "--out-root", str(root / "out"), "--src", str(src))
            self.assertEqual(cp.returncode, 0, cp.stderr)
            b = root / "out" / "short" / "short_v2"
            m = json.loads((b / "manifest.json").read_text())
            self.assertEqual(m["supersedes"], "short_v1")
            self.assertEqual(m["candidate_sha"], CAND)
            self.assertTrue((b / "short_60s" / "frames.csv").is_file())
            self.assertTrue((b / "short_60s" / "telemetry.csv").is_file())
            self.assertEqual(m["runs"], [{"subdir": "short_60s", "compressed_frames": False}])

    def test_short_requires_full_40_hex(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            make_run(src / "short_60s", CAND)
            cp = run_export("--batch", "short", "--run-id", "shortsha", "--candidate-sha", "5d5b8b4",
                            "--out-root", str(root / "out"), "--src", str(src))
            self.assertNotEqual(cp.returncode, 0)
            self.assertIn("full 40-hex", cp.stderr)

    def test_overwrite_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            make_run(src / "short_60s", CAND)
            cp1 = run_export("--batch", "short", "--run-id", "same", "--candidate-sha", CAND,
                             "--out-root", str(root / "out"), "--src", str(src))
            self.assertEqual(cp1.returncode, 0, cp1.stderr)
            cp2 = run_export("--batch", "short", "--run-id", "same", "--candidate-sha", CAND,
                             "--out-root", str(root / "out"), "--src", str(src))
            self.assertNotEqual(cp2.returncode, 0)
            self.assertIn("refusing to overwrite", cp2.stderr)

    def test_long_gzip_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "p47_long_2h_raw"
            make_run(src, CAND)
            cp = run_export("--batch", "long", "--run-id", "long_test", "--candidate-sha", CAND,
                            "--out-root", str(root / "out"), "--src", str(src))
            self.assertEqual(cp.returncode, 0, cp.stderr)
            b = root / "out" / "long" / "long_test"
            self.assertTrue((b / "p47_long_2h_raw" / "frames.csv.gz").is_file())
            m = json.loads((b / "manifest.json").read_text())
            self.assertEqual(m["runs"][0]["compressed_frames"], True)


if __name__ == "__main__":
    unittest.main()
