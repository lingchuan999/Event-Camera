#!/usr/bin/env python3
"""Phase 5.1-A2 / §3: --no-evidence must leave no image on disk.

The A1 code turned off the NVMe copy and the recorder, but the vision module
still wrote the trigger JPEG and the Python branch never deleted it. This
test covers every path the task names: success, failure, overwrite, exception
and process exit, using a restricted runtime directory.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_worker import cleanup_trigger_image, runtime_dir_on_tmpfs, sweep_trigger_images  # noqa: E402


class ModelHandler(BaseHTTPRequestHandler):
    failure = False

    def log_message(self, *_args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if ModelHandler.failure:
            body = json.dumps({"choices": [{"message": {"content": "not json"}}]}).encode()
        else:
            answer = {"target": "人", "action": "静止", "description": "人员静止", "level": "normal"}
            body = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestNoEvidenceCleanup(unittest.TestCase):
    def test_success_path_removes_the_trigger_image(self):
        root = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "no_evidence_unit"
        (root / "triggers").mkdir(parents=True, exist_ok=True)
        image = root / "triggers" / "trig_success.jpg"
        image.write_bytes(b"fake-jpeg")
        self.assertTrue(cleanup_trigger_image(image, root))
        self.assertFalse(image.exists())

    def test_failure_and_overwrite_paths_remove_the_trigger_image(self):
        root = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "no_evidence_unit"
        (root / "triggers").mkdir(parents=True, exist_ok=True)
        image = root / "triggers" / "trig_repeat.jpg"
        for attempt in range(3):  # the same path is overwritten by the producer
            image.write_bytes(b"fake-jpeg-" + str(attempt).encode())
            self.assertTrue(cleanup_trigger_image(str(image), root))
            self.assertFalse(image.exists())

    def test_exception_and_exit_sweep_removes_every_leftover(self):
        root = Path(__file__).resolve().parents[1] / "results" / "phase5_1_a2" / "no_evidence_unit"
        (root / "triggers").mkdir(parents=True, exist_ok=True)
        for name in ("a.jpg", "b.jpeg", "c.png", "keep.txt"):
            (root / "triggers" / name).write_bytes(b"x")
        removed = sweep_trigger_images(root)
        self.assertEqual(removed, 3)
        self.assertTrue((root / "triggers" / "keep.txt").exists())
        self.assertEqual(sweep_trigger_images(root), 0)
        # A broken path must not raise.
        self.assertFalse(cleanup_trigger_image(None, root))
        self.assertFalse(cleanup_trigger_image("/outside/not/a/trigger.jpg", root))

    def test_tmpfs_detection(self):
        self.assertTrue(runtime_dir_on_tmpfs(Path("/dev/shm/event_camera_a2")))
        self.assertFalse(runtime_dir_on_tmpfs(Path("/tmp/event_camera_a2")))

    def _run_worker(self, failure: bool) -> Path:
        """Run the real worker once in --no-evidence mode and inspect the dir."""
        import tempfile
        base = Path(tempfile.mkdtemp(prefix="a2_noev_"))
        runtime = base / "runtime"
        logs = base / "logs"
        (runtime / "triggers").mkdir(parents=True)
        logs.mkdir(parents=True)
        image = runtime / "triggers" / "trig_1.jpg"
        image.write_bytes(b"\xff\xd8\xff\xd9 fake jpeg")
        trig = {
            "run_id": "a2-test", "session_id": "s1", "trigger_id": 1,
            "trigger_ms": time.monotonic() * 1000.0,
            "image_path": str(image), "center": [0.5, 0.5],
            "dets": "#1 person dx=0 dy=0 px/s; ", "boxes": [],
            "past_frames": 1, "hand_crop": {"valid": False},
        }
        (runtime / "pending_trigger.json").write_text(json.dumps(trig), encoding="utf-8")

        ModelHandler.failure = failure
        server = QuietServer(("127.0.0.1", 0), ModelHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        cmd = [sys.executable, "-B", str(ROOT / "src" / "vlm_worker.py"),
               "--runtime-dir", str(runtime), "--log-dir", str(logs),
               "--vlm-url", f"http://127.0.0.1:{server.server_address[1]}",
               "--no-evidence", "--max-attempts", "1", "--poll-ms", "10",
               "--response-mode", "maxlen"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env)
        deadline = time.time() + 15
        while time.time() < deadline:
            if (logs / "alerts.jsonl").exists() and proc.poll() is None:
                time.sleep(0.2)
                break
            time.sleep(0.1)
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        server.shutdown()
        server.server_close()
        self.assertEqual(proc.returncode, 0)
        return runtime

    def test_worker_success_leaves_no_image(self):
        runtime = self._run_worker(failure=False)
        self.assertEqual(list((runtime / "triggers").glob("*.jpg")), [])

    def test_worker_failure_leaves_no_image(self):
        runtime = self._run_worker(failure=True)
        self.assertEqual(list((runtime / "triggers").glob("*.jpg")), [])


if __name__ == "__main__":
    unittest.main()
