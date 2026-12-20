#!/usr/bin/env python3
"""Phase 5.1-A2 / D1: the continuous person-track stream consumer.

The point of this test is the *decoupling* the task asked for: the temporal
judge must run from the camera-cadence person-track stream, not from the
semantic trigger. No VLM answer is involved anywhere in this file.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fall_tracker import ContinuousFallJudge, PersonTrackReader, observations_from_track_row  # noqa: E402


def tick(t_ms, tracks, session="s1"):
    return {"ts_ms": t_ms, "mono_ms": t_ms, "session_id": session,
            "frame_w": 640, "frame_h": 480, "tracks": tracks}


def person(pid, cy, h, w, *, vx=0.0, vy=0.0):
    return {"id": pid, "cx": 0.5, "cy": cy, "w": w, "h": h, "vx": vx, "vy": vy}


class TestContinuousFallJudge(unittest.TestCase):
    def test_fall_is_published_without_any_semantic_answer(self):
        work = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "fall_stream_unit"
        work.mkdir(parents=True, exist_ok=True)
        path = work / "person_tracks.jsonl"
        path.write_text("", encoding="utf-8")
        judge = ContinuousFallJudge(work)
        emitted = []
        for t in (1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000):
            cy, h, w = (0.40, 0.62, 0.30) if t <= 1200 else (0.80, 0.15, 0.52)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(tick(t, [person(7, cy, h, w)])) + "\n")
            emitted.extend(judge.poll())
        self.assertTrue(emitted, "the continuous stream must publish the fall")
        first = emitted[0]
        self.assertEqual(first.person_id, "7")
        self.assertEqual(first.level, "alert")
        self.assertIsNotNone(first.landed_ms)
        self.assertIsNotNone(first.first_alert_ms)
        self.assertLessEqual(first.first_alert_ms - first.landed_ms, 3000.0)
        self.assertEqual(judge.session_id, "s1")
        self.assertGreaterEqual(judge.observations_seen, 10)

    def test_non_person_label_never_reaches_a_fall(self):
        obs = observations_from_track_row(
            tick(1000, [{"id": 9, "label": "cell phone", "cx": 0.5, "cy": 0.8,
                         "w": 0.5, "h": 0.15, "vx": 0, "vy": 0}]))
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0].label, "cell phone")

    def test_reader_survives_a_partial_tail_and_a_recreated_file(self):
        work = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "fall_stream_unit"
        work.mkdir(parents=True, exist_ok=True)
        path = work / "reader.jsonl"
        path.write_text("", encoding="utf-8")
        reader = PersonTrackReader(path)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(tick(1000, [person(1, 0.4, 0.6, 0.3)])) + "\n")
        self.assertEqual(len(reader.poll()), 1)
        # An incomplete line is held back, not parsed as a bogus row.
        with path.open("a", encoding="utf-8") as fh:
            fh.write('{"ts_ms": 1100, "tracks": [')
        self.assertEqual(reader.poll(), [])
        # Producer restarts: the file is shorter and has a new inode.
        path.write_text(json.dumps(tick(2000, [person(2, 0.4, 0.6, 0.3)])) + "\n",
                        encoding="utf-8")
        rows = reader.poll()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tracks"][0]["id"], 2)

    def test_missing_file_is_tolerated(self):
        work = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "fall_stream_unit"
        reader = PersonTrackReader(work / "does_not_exist.jsonl")
        self.assertEqual(reader.poll(), [])


if __name__ == "__main__":
    unittest.main()
