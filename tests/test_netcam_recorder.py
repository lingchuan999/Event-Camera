"""Recorder tests: dual retention limits, low-space protection, evidence safety."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import JsonlLog  # noqa: E402
from netcam.recorder import Recorder, SegmentStore  # noqa: E402


class SegmentStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rec-test-")
        self.root = Path(self.tmp.name) / "segments"
        self.log = JsonlLog(Path(self.tmp.name) / "recording.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def _make(self, **kw):
        params = dict(quota_bytes=10_000, retention_days=7, reserve_bytes=1 << 20,
                      allow_delete=False)
        params.update(kw)
        return SegmentStore(self.root, self.log, **params)

    def _write(self, store, segment_id, start_unix, size=1000):
        path = store.root / (segment_id + ".mjpg")
        path.write_bytes(b"x" * size)
        return store.register(segment_id, segment_id + ".mjpg", start_unix, 1.0, 10, 640, 360)

    def test_register_records_hash_and_size(self):
        store = self._make()
        entry = self._write(store, "seg_a", 1797600000.0, size=512)
        self.assertEqual(entry["bytes"], 512)
        self.assertEqual(len(entry["sha256"]), 64)
        self.assertEqual(store.used_bytes(), 512)

    def test_expiry_disabled_by_default_keeps_evidence(self):
        store = self._make(quota_bytes=100, retention_days=0)
        self._write(store, "seg_old", 1.0)
        self.assertEqual(store.expire(), [])
        self.assertEqual(len(store.segments()), 1)

    def test_expiry_requires_both_age_and_quota(self):
        store = self._make(quota_bytes=1000, retention_days=1, allow_delete=True)
        now = 1797600000.0
        self._write(store, "seg_recent", now, size=900)
        # Under quota: nothing is removed even though an old segment exists.
        self._write(store, "seg_old", now - 10 * 86400, size=50)
        self.assertEqual(store.expire(), [])
        self.assertEqual(len(store.segments()), 2)

    def test_expiry_removes_oldest_first(self):
        store = self._make(quota_bytes=1000, retention_days=1, allow_delete=True)
        now = 1797600000.0
        self._write(store, "seg_oldest", now - 30 * 86400, size=600)
        self._write(store, "seg_middle", now - 20 * 86400, size=600)
        self._write(store, "seg_newest", now - 2 * 86400, size=600)
        removed = store.expire()
        self.assertIn("seg_oldest", removed)
        remaining = {e["segment_id"] for e in store.segments()}
        self.assertIn("seg_newest", remaining)

    def test_expiry_never_removes_within_retention_window(self):
        store = self._make(quota_bytes=10, retention_days=7, allow_delete=True)
        now = 1797600000.0
        self._write(store, "seg_fresh", now - 3600, size=5000)
        self.assertEqual(store.expire(), [])
        self.assertEqual(len(store.segments()), 1)

    def test_low_space_detection(self):
        store = self._make(reserve_bytes=10 ** 18)
        self.assertTrue(store.low_space())
        store = self._make(reserve_bytes=1)
        self.assertFalse(store.low_space())

    def test_missing_file_is_dropped_from_inventory(self):
        store = self._make()
        self._write(store, "seg_gone", 1797600000.0)
        (store.root / "seg_gone.mjpg").unlink()
        self.assertEqual(store.segments(), [])


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rec-run-")
        base = Path(self.tmp.name)
        self.log = JsonlLog(base / "recording.jsonl")
        self.store = SegmentStore(base / "segments", self.log, quota_bytes=10 ** 9,
                                  retention_days=7, reserve_bytes=1, allow_delete=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_writes_a_segment(self):
        frames = [(b"\xff\xd8" + bytes([i % 256]) * 32, i, 640, 360) for i in range(5)]
        it = iter(frames)
        rec = Recorder(self.store, segment_seconds=0.05)
        rec._write_segment(lambda: next(it, None))
        segs = self.store.segments()
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["frames"], 5)
        self.assertTrue((self.store.root / segs[0]["file"]).is_file())

    def test_no_frames_writes_nothing(self):
        rec = Recorder(self.store, segment_seconds=0.05)
        rec._write_segment(lambda: None)
        self.assertEqual(self.store.segments(), [])
        self.assertEqual(list(self.store.root.glob("*.part")), [])

    def test_low_space_stops_new_recording_without_deleting(self):
        store = SegmentStore(self.store.root, self.log, quota_bytes=10 ** 9,
                             retention_days=7, reserve_bytes=10 ** 18, allow_delete=False)
        rec = Recorder(store, segment_seconds=0.05)
        rec._write_segment(lambda: (b"x" * 10, 1, 640, 360))
        # Low space must block new segments and leave existing evidence untouched.
        self.assertTrue(store.low_space())
        rec._write_segment(lambda: (b"y" * 10, 2, 640, 360))
        self.assertEqual(len(store.segments()), 0)
        self.assertEqual(list(store.root.glob("*.mjpg")), [])

    def test_status_reports_limits(self):
        status = self.store.status()
        for key in ("enabled", "state", "segments", "used_bytes", "quota_bytes",
                    "retention_days", "free_bytes", "low_space"):
            self.assertIn(key, status)

    def test_events_are_logged(self):
        rec = Recorder(self.store, segment_seconds=0.05)
        frames = iter([(b"z" * 16, i, 640, 360) for i in range(3)])
        rec._write_segment(lambda: next(frames, None))
        lines = (Path(self.tmp.name) / "recording.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line)["event"] for line in lines if line]
        self.assertIn("segment_written", events)


    def test_segment_boundary_events_are_paired(self):
        rec = Recorder(self.store, segment_seconds=0.05)
        frames = iter([(b"q" * 16, i, 640, 360) for i in range(3)])
        rec._write_segment(lambda: next(frames, None))
        lines = (Path(self.tmp.name) / "recording.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines if line]
        started = [e for e in events if e["event"] == "recording_started"]
        stopped = [e for e in events if e["event"] == "recording_stopped"]
        self.assertEqual(len(started), 1)
        self.assertEqual(len(stopped), 1)
        self.assertEqual(started[0]["segment_id"], stopped[0]["segment_id"])
        self.assertEqual(stopped[0]["reason"], "segment_closed")

    def test_empty_segment_still_emits_stop(self):
        rec = Recorder(self.store, segment_seconds=0.05)
        rec._write_segment(lambda: None)
        lines = (Path(self.tmp.name) / "recording.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines if line]
        stopped = [e for e in events if e["event"] == "recording_stopped"]
        self.assertEqual(len(stopped), 1)
        self.assertEqual(stopped[0]["reason"], "no_frames")


if __name__ == "__main__":
    unittest.main()
