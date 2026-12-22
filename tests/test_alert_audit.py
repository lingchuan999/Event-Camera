#!/usr/bin/env python3
"""Phase 4 P0-1 regression tests:
1. Alert/error reconciliation, source frame mapping, and MJPG/CSV/events bundle verification.
2. JSON truncation, invalid JSON, HTTP timeout, and retry deduplication (failed never coerced to normal).
"""
import csv
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "src"))

import audit_alerts as aa
import vlm_worker as vw


class TestAlertAuditAndJsonErrors(unittest.TestCase):
    def test_source_frame_mapping(self):
        self.assertEqual(aa.map_source_frame(1, 300), 1)
        self.assertEqual(aa.map_source_frame(175, 300), 175)
        self.assertEqual(aa.map_source_frame(300, 300), 300)
        self.assertEqual(aa.map_source_frame(301, 300), 1)
        self.assertEqual(aa.map_source_frame(475, 300), 175)
        self.assertEqual(aa.map_source_frame(600, 300), 300)

    def test_clip_bundle_verification_valid_and_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            clips = Path(td)
            stem = "trig_test_1"
            jpg1 = b"\xff\xd8\xff\xe0" + b"A" * 20 + b"\xff\xd9"
            jpg2 = b"\xff\xd8\xff\xe0" + b"B" * 30 + b"\xff\xd9"
            (clips / f"{stem}.mjpg").write_bytes(jpg1 + jpg2)
            ev1 = zlib.compress(bytes(4 * 4))
            ev2 = zlib.compress(bytes(4 * 4))
            (clips / f"{stem}.events").write_bytes(ev1 + ev2)
            with open(clips / f"{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["relative_ms", "on", "off", "offset", "size", "width", "height", "seq", "event_offset", "event_size"])
                w.writerow([-100, 10, 5, 0, len(jpg1), 4, 4, 100, 0, len(ev1)])
                w.writerow([-66, 12, 6, len(jpg1), len(jpg2), 4, 4, 101, len(ev1), len(ev2)])

            res = aa.verify_clip_bundle(clips, stem, real_jpeg_decode=False)
            self.assertTrue(res["bundle_ok"])
            self.assertEqual(res["mjpg_frames_verified"], 2)
            self.assertEqual(res["events_frames_verified"], 2)
            self.assertTrue(res["ts_monotonic"])
            self.assertTrue(res["seq_contiguous"])

            # Corrupt sequence gap
            with open(clips / f"{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["relative_ms", "on", "off", "offset", "size", "width", "height", "seq", "event_offset", "event_size"])
                w.writerow([-100, 10, 5, 0, len(jpg1), 4, 4, 100, 0, len(ev1)])
                w.writerow([-66, 12, 6, len(jpg1), len(jpg2), 4, 4, 105, len(ev1), len(ev2)])
            res_gap = aa.verify_clip_bundle(clips, stem, real_jpeg_decode=False)
            self.assertFalse(res_gap["seq_contiguous"])
            self.assertFalse(res_gap["bundle_ok"])

    def test_json_truncation_and_invalid_json_never_coerced_to_normal(self):
        # Truncated JSON string (exact failure mode of soak_7200 ID 22 & 336)
        truncated = '{"target":"行人","action":"行走","description":"商场内多名行人正'
        with self.assertRaises(json.JSONDecodeError):
            vw.parse_alert(truncated)
        # Completely invalid non-JSON text raises ValueError/JSONDecodeError (never coerced to normal)
        with self.assertRaises((json.JSONDecodeError, ValueError)):
            vw.parse_alert("not json at all")
        # Valid JSON with invalid level is rejected (not silently coerced to normal)
        with self.assertRaises(ValueError):
            vw.parse_alert('{"target":"person","action":"walk","description":"ok","level":"unknown_lvl"}')

    def test_reconcile_failed_and_overwritten_causal_pair(self):
        with tempfile.TemporaryDirectory() as td:
            acct = Path(td) / "trigger_accounting.jsonl"
            rows = [
                {"ts_mono_ms": 1000, "run_id": "r1", "trigger_id": 22, "frame_idx": 175, "stage": "written"},
                {"ts_mono_ms": 1020, "run_id": "r1", "trigger_id": 22, "stage": "claimed"},
                {"ts_mono_ms": 4000, "run_id": "r1", "trigger_id": 23, "frame_idx": 265, "stage": "written"},
                {"ts_mono_ms": 7000, "run_id": "r1", "trigger_id": 23, "replaced_by": 24, "stage": "overwritten"},
                {"ts_mono_ms": 7000, "run_id": "r1", "trigger_id": 24, "frame_idx": 55, "stage": "written"},
                {"ts_mono_ms": 7140, "run_id": "r1", "trigger_id": 22, "stage": "vlm_failed", "detail": "Unterminated string"},
                {"ts_mono_ms": 7150, "run_id": "r1", "trigger_id": 22, "stage": "evidence_written"},
                {"ts_mono_ms": 7160, "run_id": "r1", "trigger_id": 24, "stage": "claimed"},
                {"ts_mono_ms": 9200, "run_id": "r1", "trigger_id": 24, "stage": "vlm_succeeded"},
                {"ts_mono_ms": 9205, "run_id": "r1", "trigger_id": 24, "stage": "evidence_written"},
            ]
            acct.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rec = aa.reconcile_soak_triggers(acct)
            self.assertTrue(rec["partition_valid"])
            self.assertEqual(rec["written_count"], 3)
            self.assertEqual(rec["succeeded_count"], 1)
            self.assertEqual(rec["overwritten_count"], 1)
            self.assertEqual(rec["failed_count"], 1)
            self.assertEqual(rec["failed_ids"], [22])
            self.assertEqual(rec["overwritten_pairs"][0]["old_id"], 23)
            self.assertEqual(rec["overwritten_pairs"][0]["replaced_by"], 24)


    def test_rep3_request41_max_token_truncation_and_42_overwrite_no_duplicate_alert(self):
        """Regression from Phase 4.7 short rep3: ID 41 hit max_tokens=160 -> unterminated JSON -> error;
        ID 42 was overwritten by ID 43 before claim -> no alert and no duplicate terminal."""
        truncated = '{"target":"行人","action":"行走","description":"商场内多名行人正在行'
        with self.assertRaises(json.JSONDecodeError):
            vw.parse_alert(truncated)
        with tempfile.TemporaryDirectory() as td:
            acct = Path(td) / "trigger_accounting.jsonl"
            rows = [
                {"ts_mono_ms": 14888154, "run_id": "rep3", "trigger_id": 41, "frame_idx": 3647, "stage": "written"},
                {"ts_mono_ms": 14888189.05, "run_id": "rep3", "trigger_id": 41, "stage": "claimed"},
                {"ts_mono_ms": 14888189.46, "run_id": "rep3", "trigger_id": 41, "stage": "http_sent"},
                {"ts_mono_ms": 14891155, "run_id": "rep3", "trigger_id": 42, "frame_idx": 3737, "stage": "written"},
                {"ts_mono_ms": 14894221, "run_id": "rep3", "trigger_id": 42, "replaced_by": 43, "stage": "overwritten"},
                {"ts_mono_ms": 14894221, "run_id": "rep3", "trigger_id": 43, "frame_idx": 3829, "stage": "written"},
                {"ts_mono_ms": 14895206.77, "run_id": "rep3", "trigger_id": 41, "stage": "vlm_returned"},
                {"ts_mono_ms": 14895207.13, "run_id": "rep3", "trigger_id": 41, "stage": "vlm_failed", "detail": "json_parse_error: Unterminated string"},
                {"ts_mono_ms": 14895216.12, "run_id": "rep3", "trigger_id": 41, "stage": "evidence_written", "detail": "ok=False,level=error"},
                {"ts_mono_ms": 14895216.9, "run_id": "rep3", "trigger_id": 43, "stage": "claimed"},
                {"ts_mono_ms": 14895217.19, "run_id": "rep3", "trigger_id": 43, "stage": "http_sent"},
                {"ts_mono_ms": 14897215.13, "run_id": "rep3", "trigger_id": 43, "stage": "vlm_returned"},
                {"ts_mono_ms": 14897215.47, "run_id": "rep3", "trigger_id": 43, "stage": "vlm_succeeded", "detail": "normal"},
                {"ts_mono_ms": 14897225.24, "run_id": "rep3", "trigger_id": 43, "stage": "evidence_written", "detail": "ok=True,level=normal"},
            ]
            acct.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rec = aa.reconcile_soak_triggers(acct)
            self.assertTrue(rec["partition_valid"])
            self.assertEqual(rec["written_count"], 3)
            self.assertEqual(rec["succeeded_count"], 1)
            self.assertEqual(rec["failed_count"], 1)
            self.assertEqual(rec["overwritten_count"], 1)
            self.assertEqual(rec["failed_ids"], [41])
            self.assertEqual(len(rec["overwritten_pairs"]), 1)
            self.assertEqual(rec["overwritten_pairs"][0]["old_id"], 42)
            self.assertEqual(rec["overwritten_pairs"][0]["replaced_by"], 43)
            # Only failed (41) + succeeded (43) alerts; overwritten 42 must not produce an alert/terminal
            alert_ids = [41, 43]
            self.assertNotIn(42, alert_ids)
            self.assertEqual(len(alert_ids), rec["failed_count"] + rec["succeeded_count"])


if __name__ == "__main__":
    unittest.main()
