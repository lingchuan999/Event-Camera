#!/usr/bin/env python3
"""Phase 5.1-A3: process-level integration tests for the alert chain.

These tests start the REAL ``src/vlm_worker.py`` as a child process, use a
temporary private runtime directory and a local mock model service. They do
not call ``ContinuousFallJudge.poll()`` or any worker helper from the test
process: the behaviour under test is what the worker process actually does.

Run:
  python -m unittest tests.test_phase5_1_a3_integration -v
"""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ANSWER = {"target": "人", "action": "静止", "description": "人员静止", "level": "normal"}


class MockModel(BaseHTTPRequestHandler):
    """A local stand-in for llama-server with a controllable delay."""
    delay_s = 0.0
    answer = DEFAULT_ANSWER
    invalid = False
    calls = 0

    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "local-vlm"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        MockModel.calls += 1
        if MockModel.delay_s:
            time.sleep(MockModel.delay_s)
        text = "not json" if MockModel.invalid else json.dumps(MockModel.answer, ensure_ascii=False)
        body = json.dumps({"choices": [{"message": {"content": text},
                                        "finish_reason": "stop"}]}, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


class QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WorkerHarness:
    def __init__(self, tmp: Path, *, fall_temporal=False, model_delay=0.0,
                 answer=None, invalid=False):
        self.tmp = tmp
        self.runtime = tmp / "runtime"
        self.logs = tmp / "logs"
        (self.runtime / "triggers").mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        MockModel.delay_s = model_delay
        MockModel.answer = answer or DEFAULT_ANSWER
        MockModel.invalid = invalid
        MockModel.calls = 0
        self.server = QuietHTTPServer(("127.0.0.1", 0), MockModel)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        cmd = [sys.executable, "-B", str(ROOT / "src" / "vlm_worker.py"),
               "--runtime-dir", str(self.runtime), "--log-dir", str(self.logs),
               "--vlm-url", f"http://127.0.0.1:{self.server.server_address[1]}",
               "--no-evidence", "--stream-port", "0",
               "--poll-ms", "10", "--max-attempts", "1", "--timeout", "20"]
        if fall_temporal:
            cmd.append("--fall-temporal")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, env=env)
        self.output = ""

    def wait_ready(self, timeout=5.0):
        """Wait until the worker has swept its private dir and started."""
        return self.wait(lambda: (self.runtime / "vlm_heartbeat.json").exists(), timeout)

    def write_tracks(self, rows: list[dict], *, append=True):
        path = self.runtime / "person_tracks.jsonl"
        mode = "a" if append else "w"
        with path.open(mode, encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        return time.monotonic()

    def write_trigger(self, *, pid: int, trigger_id: int, cy=0.4, h=0.6, w=0.3):
        image = self.runtime / "triggers" / f"t{trigger_id}.jpg"
        image.write_bytes(b"\xff\xd8\xff\xd9 fake jpeg")
        trig = {
            "run_id": "a3-test", "session_id": "s1", "trigger_id": trigger_id,
            "trigger_ms": time.monotonic() * 1000.0,
            "image_path": str(image), "center": [0.5, cy],
            "dets": f"#{pid} person dx=0 dy=0 px/s; ",
            "boxes": [{"id": pid, "label": "person", "cx": 0.5, "cy": cy, "w": w, "h": h}],
            "frame_w": 640, "frame_h": 480,
            "past_frames": 1, "hand_crop": {"valid": False},
        }
        pending = self.runtime / "pending_trigger.json"
        tmp = self.runtime / "pending_trigger.json.tmp"
        tmp.write_text(json.dumps(trig), encoding="utf-8")
        os.replace(tmp, pending)

    def alerts(self) -> list[dict]:
        path = self.runtime / "alerts.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return []

    def wait(self, pred, timeout=5.0, interval=0.05):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(interval)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        try:
            self.output = self.proc.stdout.read() if self.proc.stdout else ""
        finally:
            if self.proc.stdout:
                self.proc.stdout.close()
        self.server.shutdown()
        self.server.server_close()


def track_rows(start_ms=None):
    """The A2 stream's 11 observations, on the real monotonic clock.

    The trigger path uses ``time.monotonic() * 1000``, so the track stream
    must use the same clock or the judge would see a bogus multi-year gap.
    """
    base = time.monotonic() * 1000.0 if start_ms is None else start_ms
    rows = []
    for i in range(11):
        t = base + i * 100.0
        cy, h, w = (0.40, 0.62, 0.30) if i <= 2 else (0.80, 0.15, 0.52)
        rows.append({"ts_ms": t, "mono_ms": t, "session_id": "s1",
                     "frame_w": 640, "frame_h": 480,
                     "tracks": [{"id": 7, "cx": 0.5, "cy": cy, "w": w, "h": h,
                                 "vx": 0.0, "vy": 0.0}]})
    return rows


class TestA3ProcessIntegration(unittest.TestCase):
    def _tmp(self, name):
        # Private temporary directory per test: running the suite must never
        # overwrite archived evidence under results/.
        tmp = Path(tempfile.mkdtemp(prefix=f"ec_a3_{name}_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def test_continuous_track_publishes_without_semantic_trigger(self):
        h = WorkerHarness(self._tmp("continuous"), fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            written = h.write_tracks(track_rows())
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            alerts = h.alerts()
            self.assertEqual(len(alerts), 1,
                             "the worker process must publish exactly one fall alert "
                             f"within 3.5 s; got {len(alerts)}. output={h.output[-500:]}")
            self.assertEqual(alerts[0].get("level"), "alert")
            self.assertEqual(alerts[0].get("person_id"), "7")
            self.assertLessEqual(time.monotonic() - written, 3.5)
            self.assertIn("fall", alerts[0])
            self.assertIsNotNone(alerts[0]["fall"].get("landed_ms"))
        finally:
            h.stop()

    def test_track_publishes_while_model_is_blocked(self):
        h = WorkerHarness(self._tmp("blocked"), fall_temporal=True, model_delay=10.0)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            h.write_trigger(pid=1, trigger_id=1)
            # Give the main loop time to enter the blocking model call.
            h.wait(lambda: MockModel.calls > 0, timeout=3.0)
            written = h.write_tracks(track_rows())
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            alerts = h.alerts()
            self.assertTrue(alerts,
                            "a 10 s blocking model call must not stop the continuous "
                            f"track judge; output={h.output[-500:]}")
            self.assertLessEqual(time.monotonic() - written, 3.5)
        finally:
            h.stop()

    def test_default_config_publishes_two_different_people(self):
        h = WorkerHarness(self._tmp("dedup_default"), fall_temporal=False)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            h.write_trigger(pid=1, trigger_id=1)
            h.wait(lambda: len(h.alerts()) >= 1, timeout=5.0)
            time.sleep(1.0)
            h.write_trigger(pid=2, trigger_id=2)
            h.wait(lambda: len(h.alerts()) >= 2, timeout=5.0)
            alerts = h.alerts()
            self.assertEqual(len(alerts), 2,
                             "two different people must both be published in the "
                             f"default configuration; got {len(alerts)}")
            self.assertEqual({a.get("person_id") for a in alerts}, {"1", "2"})
        finally:
            h.stop()

    def test_restart_hides_suppressed_rows_but_keeps_audit(self):
        tmp = self._tmp("restart")
        journal = tmp / "logs" / "alerts.jsonl"
        journal.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"level": "normal", "target": "人", "action": "静止",
             "description": "hidden row", "announce": False,
             "session_id": "s1", "person_id": "1", "t_ms": 1000,
             "time": "2026-12-20 10:00:00"},
            {"level": "normal", "target": "人", "action": "静止",
             "description": "published row", "announce": True,
             "session_id": "s1", "person_id": "2", "t_ms": 1100,
             "time": "2026-12-20 10:00:01"},
        ]
        journal.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        h = WorkerHarness(tmp, fall_temporal=False)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            alerts = h.alerts()
            texts = [a.get("description") for a in alerts]
            self.assertNotIn("hidden row", texts,
                             "a suppressed row must not reappear on the page")
            self.assertIn("published row", texts)
            self.assertEqual(len(journal.read_text(encoding="utf-8").strip().splitlines()), 2,
                             "the raw audit log must be preserved")
        finally:
            h.stop()

    def test_old_tracks_are_not_replayed_after_restart(self):
        tmp = self._tmp("restart_tracks")
        h0 = WorkerHarness(tmp, fall_temporal=True)
        h0.stop()
        # A full fall sequence already existed before the worker started.
        existing = tmp / "runtime" / "person_tracks.jsonl"
        with existing.open("w", encoding="utf-8") as fh:
            for row in track_rows():
                fh.write(json.dumps(row) + "\n")
        h = WorkerHarness(tmp, fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            time.sleep(1.0)
            self.assertEqual(h.alerts(), [],
                             "an old fall must not be re-published after restart")
        finally:
            h.stop()

    def test_session_switch_does_not_carry_over_a_fall(self):
        h = WorkerHarness(self._tmp("session_switch"), fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            h.write_tracks(track_rows(), append=False)
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            before = len(h.alerts())
            # A new session starts with a fresh upright person.
            new_rows = []
            for i in range(6):
                t = time.monotonic() * 1000.0 + i * 100.0
                new_rows.append({"ts_ms": t, "mono_ms": t, "session_id": "s2",
                                 "frame_w": 640, "frame_h": 480,
                                 "tracks": [{"id": 7, "cx": 0.5, "cy": 0.4,
                                             "w": 0.3, "h": 0.6, "vx": 0, "vy": 0}]})
            h.write_tracks(new_rows)
            time.sleep(0.8)
            self.assertEqual(len(h.alerts()), before,
                             "a session switch must not replay the old fall")
            self.assertEqual({a.get("session_id") for a in h.alerts()}, {"s1"})
        finally:
            h.stop()

    def test_file_rotation_is_followed(self):
        h = WorkerHarness(self._tmp("rotation"), fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            h.write_tracks(track_rows()[:3], append=False)
            time.sleep(0.3)
            # The producer recreates the file with a new inode.
            h.write_tracks(track_rows(), append=False)
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            self.assertEqual(len(h.alerts()), 1,
                             "the reader must follow a recreated track file")
        finally:
            h.stop()

    def test_long_growing_stream_does_not_duplicate(self):
        h = WorkerHarness(self._tmp("growth"), fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            rows = track_rows()
            for _ in range(20):  # 220 lines, >64 KiB of JSONL
                h.write_tracks(rows)
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            time.sleep(0.5)
            falls = [a for a in h.alerts() if a.get("source") == "fall_track_stream"]
            self.assertEqual(len(falls), 1,
                             "a long stream must not duplicate one fall")
        finally:
            h.stop()

    def test_same_person_same_action_within_ten_seconds_is_once(self):
        h = WorkerHarness(self._tmp("same_person"), fall_temporal=False)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            for tid in (1, 2):
                h.write_trigger(pid=1, trigger_id=tid)
                h.wait(lambda: len(h.alerts()) >= tid, timeout=5.0)
            self.assertEqual(len(h.alerts()), 1,
                             "the same person and action must be published once")
            self.assertEqual(h.alerts()[0].get("dedup_reason"), "first_event")
        finally:
            h.stop()

    def test_upgraded_level_matches_visible_text_in_both_pages(self):
        h = WorkerHarness(self._tmp("text"), fall_temporal=True,
                          answer={"target": "人", "action": "静止",
                                  "description": "人员静止", "level": "normal"})
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            h.write_tracks(track_rows())
            h.wait(lambda: bool(h.alerts()), timeout=3.5)
            # The trigger must describe the same grounded geometry as the
            # fall track, otherwise the judge correctly withholds the upgrade.
            h.write_trigger(pid=7, trigger_id=1, cy=0.8, h=0.15, w=0.52)
            h.wait(lambda: any(a.get("source") == "vlm" for a in h.alerts()), timeout=5.0)
            vlm_records = [a for a in h.alerts() if a.get("source") == "vlm"]
            self.assertTrue(vlm_records, "no VLM record published")
            rec = vlm_records[0]
            self.assertEqual(rec.get("level"), "alert",
                             "the temporal judge must upgrade the level")
            self.assertEqual(rec.get("text"), rec.get("description"),
                             "the visible text must match the final level")
            self.assertIn("倒地", rec.get("description", ""))
            self.assertEqual(rec.get("raw_vlm", {}).get("level"), "normal",
                             "the original judgement must stay in raw_vlm")
        finally:
            h.stop()


if __name__ == "__main__":
    unittest.main()
