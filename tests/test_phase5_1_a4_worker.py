#!/usr/bin/env python3
"""Phase 5.1-A4: process-level integration tests for object tracking + VLM review.

The REAL ``src/vlm_worker.py --object-tracking`` child process is started with
a private runtime directory and a local mock VLM. Synthetic candidate rows
mirror the vision module's ``object_candidates.jsonl`` format. No original
frame or review packet may be written to disk.

Run:
  python -m unittest tests.test_phase5_1_a4_worker -v
"""
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))

from test_phase5_1_a3_integration import QuietHTTPServer, track_rows  # noqa: E402
from test_phase5_1_a4_objects import draw_usb, draw_phone, jpeg_b64, context_img  # noqa: E402

WATCH = ROOT / "netcam" / "web" / "watch.html"
PLAYER_JS = ROOT / "netcam" / "web" / "player.js"


class MockObjectModel(BaseHTTPRequestHandler):
    """Stand-in llama-server answering held-object review requests."""
    delay_s = 0.0
    label = "U盘"
    calls = 0
    prompts: list[str] = []
    fail_status = 0

    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "local-vlm"}]}).encode()
        self._send(200, body)

    def _send(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        MockObjectModel.calls += 1
        try:
            payload = json.loads(raw.decode("utf-8"))
            text = ""
            for msg in payload.get("messages", []):
                content = msg.get("content")
                if isinstance(content, str):
                    text += content + "\n"
                elif isinstance(content, list):
                    for part in content:
                        if part.get("type") == "text":
                            text += part.get("text", "") + "\n"
            MockObjectModel.prompts.append(text)
        except Exception:
            text = ""
        if MockObjectModel.delay_s:
            time.sleep(MockObjectModel.delay_s)
        if MockObjectModel.fail_status:
            self._send(MockObjectModel.fail_status, b'{"error":"unavailable"}')
            return
        m = re.search(r"track_id=(\d+)", text)
        track_id = int(m.group(1)) if m else 1
        answer = {
            "track_id": track_id,
            "label": MockObjectModel.label,
            "visible_evidence": ["金属接头与长条外形可见", "多帧尺度一致"],
            "cannot_distinguish": False,
        }
        body = json.dumps({"choices": [{"message": {"content": json.dumps(answer, ensure_ascii=False)},
                                        "finish_reason": "stop"}]},
                          ensure_ascii=False).encode()
        self._send(200, body)


class ObjectIpcServer:
    """In-memory abstract-socket producer mirroring event_sim's ObjectCandidateSink."""

    def __init__(self, name: str):
        self.name = name
        self.clients: list[socket.socket] = []
        self.lock = threading.Lock()
        self.listen = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listen.bind("\0" + name)
        self.listen.listen(2)
        self.listen.settimeout(0.2)
        self._running = True
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

    def _accept_loop(self):
        while self._running:
            try:
                conn, _ = self.listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(1.0)
            with self.lock:
                self.clients.append(conn)

    def wait_client(self, timeout=3.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                if self.clients:
                    return True
            time.sleep(0.02)
        return False

    def send_payload(self, payload: bytes) -> bool:
        frame = struct.pack("!I", len(payload)) + payload
        with self.lock:
            clients = list(self.clients)
        ok = False
        for conn in clients:
            try:
                conn.sendall(frame)
                ok = True
            except OSError:
                with self.lock:
                    if conn in self.clients:
                        self.clients.remove(conn)
                try:
                    conn.close()
                except OSError:
                    pass
        return ok

    def close(self):
        self._running = False
        try:
            self.listen.close()
        except OSError:
            pass
        with self.lock:
            for conn in self.clients:
                try:
                    conn.close()
                except OSError:
                    pass
            self.clients = []


class ObjectWorkerHarness:
    def __init__(self, tmp: Path, *, fall_temporal=False, object_config=None,
                 vlm_url=None, model_delay=0.0, model_label="U盘",
                 file_mode: bool = False, no_source: bool = False):
        self.tmp = tmp
        self.runtime = tmp / "runtime"
        self.logs = tmp / "logs"
        (self.runtime / "triggers").mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.file_mode = file_mode
        self.ipc = None
        self.ipc_name = ""
        if not file_mode and not no_source:
            self.ipc_name = f"ectest-obj-{os.getpid()}-{int(time.time() * 1000) % 100000}"
            self.ipc = ObjectIpcServer(self.ipc_name)
        MockObjectModel.delay_s = model_delay
        MockObjectModel.label = model_label
        MockObjectModel.calls = 0
        MockObjectModel.prompts = []
        MockObjectModel.fail_status = 0
        self.server = QuietHTTPServer(("127.0.0.1", 0), MockObjectModel)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        if vlm_url is None:
            vlm_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        cmd = [sys.executable, "-B", str(ROOT / "src" / "vlm_worker.py"),
               "--runtime-dir", str(self.runtime), "--log-dir", str(self.logs),
               "--vlm-url", vlm_url,
               "--no-evidence", "--stream-port", "0",
               "--poll-ms", "10", "--max-attempts", "1", "--timeout", "20",
               "--object-tracking"]
        if fall_temporal:
            cmd.append("--fall-temporal")
        if self.ipc is not None:
            cmd += ["--object-ipc", self.ipc_name]
        elif file_mode:
            cmd += ["--object-candidates", str(self.runtime / "object_candidates.jsonl")]
        if object_config:
            cfg_path = tmp / "object_config.json"
            cfg_path.write_text(json.dumps(object_config), encoding="utf-8")
            cmd += ["--object-config", str(cfg_path)]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, env=env)
        self.output = ""

    def wait_ready(self, timeout=6.0):
        ok = self.wait(lambda: (self.runtime / "vlm_heartbeat.json").exists(), timeout)
        if ok and self.ipc is not None:
            ok = self.ipc.wait_client(timeout=3.0)
        return ok

    def wait(self, pred, timeout=5.0, interval=0.05):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(interval)
        return False

    def write_object_row(self, objects, *, persons=None, camera="cam0",
                         session="sess1", frame_w=1280, frame_h=720, ts_ms=None,
                         context_b64=None):
        ts = time.monotonic() * 1000.0 if ts_ms is None else ts_ms
        cands = []
        for i, obj in enumerate(objects):
            x, y, w, h = obj["box_px"]
            cand = {
                "source": obj.get("source", "hand_motion"),
                "box": {"x": x, "y": y, "w": w, "h": h},
                "frame_w": frame_w, "frame_h": frame_h,
                "label_hint": obj.get("hint", ""),
                "occluded": False, "occluded_reason": "",
                "background": False, "reflection": False,
                "sharpness": obj.get("sharpness", 48.0),
                "mean_saturation": obj.get("mean_saturation", 0.35),
                "crop_b64": jpeg_b64(obj["image"]),
            }
            if i == 0 and context_b64 is None:
                cand["context_b64"] = context_img()
            cands.append(cand)
        row = {
            "ts_ms": round(ts, 2), "mono_ms": round(ts, 3),
            "camera_id": camera, "session_id": session,
            "frame_w": frame_w, "frame_h": frame_h,
            "persons": persons or [],
            "candidates": cands,
        }
        if context_b64 is not None:
            row["context_b64"] = context_b64
        payload = json.dumps(row, ensure_ascii=False).encode("utf-8")
        if self.ipc is not None:
            if not self.ipc.wait_client(timeout=2.0):
                raise RuntimeError("worker did not connect to the object IPC socket")
            if not self.ipc.send_payload(payload):
                raise RuntimeError("object IPC send failed")
        elif self.file_mode:
            with (self.runtime / "object_candidates.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(payload.decode("utf-8") + "\n")
        return ts

    def feed(self, image, box_px, *, duration_s, interval_s=0.1, persons=None,
             hint="", source="hand_motion"):
        obj = {"box_px": box_px, "image": image, "hint": hint, "source": source}
        end = time.monotonic() + duration_s
        while time.monotonic() < end:
            self.write_object_row([obj], persons=persons)
            time.sleep(interval_s)

    def tracks(self) -> dict:
        path = self.runtime / "object_tracks.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def events(self) -> list[dict]:
        path = self.runtime / "object_events.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def alerts(self) -> list[dict]:
        path = self.runtime / "alerts.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=6)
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
        if self.ipc is not None:
            self.ipc.close()


def person(pid=1, cx=0.5, cy=0.45, w=0.26, h=0.6, vx=0.0, vy=0.0):
    return {"id": pid, "label": "person", "cx": cx, "cy": cy, "w": w, "h": h,
            "vx": vx, "vy": vy}


class TestA4WorkerProcess(unittest.TestCase):
    def _tmp(self, name):
        tmp = Path(tempfile.mkdtemp(prefix=f"ec_a4_{name}_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def test_real_worker_confirms_usb_once_and_keeps_memory_only(self):
        h = ObjectWorkerHarness(
            self._tmp("usb"),
            object_config={"min_track_age_s": 0.5, "cooldown_s": 1.0,
                           "publish_interval_ms": 100.0})
        try:
            self.assertTrue(h.wait_ready(), f"worker not ready: {h.output[-400:]}")
            frame = 0
            # Feed > 1.5 s of continuous native crops for one held track.
            end = time.monotonic() + 1.4
            while time.monotonic() < end:
                h.write_object_row(
                    [{"box_px": (500, 300, 64, 44), "image": draw_usb(frame % 3)}],
                    persons=[person()])
                frame += 1
                time.sleep(0.1)
            ok = h.wait(lambda: any(t.get("state") == "confirmed" and t.get("display_text") == "U盘"
                                    for t in h.tracks().get("tracks", [])), timeout=6.0)
            self.assertTrue(ok, f"track never confirmed as U盘: {h.tracks()} out={h.output[-600:]}")
            payload = h.tracks()
            tr = payload["tracks"][0]
            self.assertEqual(tr["label"], "U盘")
            self.assertEqual(tr["owner_person_id"], "1")
            self.assertEqual(tr["display_detail"], "")
            events = h.events()
            self.assertEqual(len(events), 1, f"expected one confirmed notification: {events}")
            self.assertEqual(events[0]["event"], "confirmed")
            self.assertEqual(events[0]["label"], "U盘")
            calls_after_first = MockObjectModel.calls
            # Same object, same conclusion: no repeated inference / announcement.
            end = time.monotonic() + 0.9
            while time.monotonic() < end:
                h.write_object_row(
                    [{"box_px": (502, 301, 64, 44), "image": draw_usb(1)}],
                    persons=[person()])
                time.sleep(0.1)
            time.sleep(0.4)
            self.assertEqual(len(h.events()), 1, "same track/conclusion must not re-announce")
            self.assertEqual(payload.get("stats", {}).get("notifications"), 1)
            self.assertLessEqual(MockObjectModel.calls, calls_after_first + 1)
            # Evidence stays in memory: no crop/image file is written by the worker.
            media = [p for p in h.runtime.rglob("*")
                     if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            self.assertEqual(media, [], f"worker wrote media files: {media}")
        finally:
            h.stop()

    def test_fall_alert_is_published_while_object_review_is_blocked(self):
        h = ObjectWorkerHarness(
            self._tmp("blocked"), fall_temporal=True, model_delay=6.0,
            object_config={"min_track_age_s": 0.3, "cooldown_s": 1.0,
                           "publish_interval_ms": 100.0})
        try:
            self.assertTrue(h.wait_ready(), f"worker not ready: {h.output[-400:]}")
            frame = 0
            end = time.monotonic() + 0.9
            while time.monotonic() < end:
                h.write_object_row([{"box_px": (500, 300, 64, 44), "image": draw_usb(frame % 3)}],
                                   persons=[person()])
                frame += 1
                time.sleep(0.1)
            self.assertTrue(h.wait(lambda: MockObjectModel.calls > 0, timeout=3.0),
                            "object review request was never dispatched")
            # The VLM call is now blocked for ~6 s; inject a continuous-track fall.
            rows = track_rows()
            with (h.runtime / "person_tracks.jsonl").open("a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            written = time.monotonic()
            ok = h.wait(lambda: any(a.get("source") == "fall_track_stream"
                                    for a in h.alerts()), timeout=3.5)
            self.assertTrue(ok, f"fall alert blocked by object review: {h.output[-600:]}")
            self.assertLessEqual(time.monotonic() - written, 3.5)
            # Object track is visibly identifying while its review waits.
            payload = h.tracks()
            self.assertTrue(payload.get("tracks"), "object track must still be published")
            self.assertTrue(any(t.get("state") == "identifying" for t in payload["tracks"]))
        finally:
            h.stop()

    def test_vlm_unavailable_marks_uncertain_and_worker_keeps_running(self):
        # Reserve an unused loopback port, then close it so the VLM is unreachable.
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        h = ObjectWorkerHarness(
            self._tmp("unavail"), vlm_url=f"http://127.0.0.1:{port}",
            object_config={"min_track_age_s": 0.3, "cooldown_s": 0.5,
                           "vlm_unavailable_cooldown_s": 0.5,
                           "publish_interval_ms": 100.0})
        try:
            self.assertTrue(h.wait_ready(), f"worker not ready: {h.output[-400:]}")
            frame = 0
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                h.write_object_row([{"box_px": (500, 300, 64, 44), "image": draw_usb(frame % 3)}],
                                   persons=[person()])
                frame += 1
                time.sleep(0.1)
            ok = h.wait(lambda: (h.tracks().get("vlm_available") is False and
                                 any(t.get("state") == "uncertain" and
                                     t.get("display_text") == "未确定"
                                     for t in h.tracks().get("tracks", []))), timeout=4.0)
            payload = h.tracks()
            self.assertTrue(ok, f"VLM outage not reflected: {payload} out={h.output[-500:]}")
            tr = payload["tracks"][0]
            self.assertEqual(tr["display_detail"], "手持物，类别不确定")
            self.assertGreaterEqual(payload.get("stats", {}).get("failed", 0), 1)
            self.assertIsNone(h.proc.poll(), "worker must stay alive when the VLM is down")
            self.assertFalse(h.events(), "an unavailable VLM must not emit a label")
        finally:
            h.stop()

    def test_stale_review_result_is_discarded(self):
        h = ObjectWorkerHarness(
            self._tmp("stale"), model_delay=1.6, model_label="U盘",
            object_config={"min_track_age_s": 0.3, "cooldown_s": 0.8,
                           "max_result_age_s": 0.4, "publish_interval_ms": 100.0})
        try:
            self.assertTrue(h.wait_ready(), f"worker not ready: {h.output[-400:]}")
            frame = 0
            end = time.monotonic() + 1.2
            while time.monotonic() < end:
                h.write_object_row([{"box_px": (500, 300, 64, 44), "image": draw_usb(frame % 3)}],
                                   persons=[person()])
                frame += 1
                time.sleep(0.1)
            # Longer feed on loaded hosts: distinct views are still required;
            # only the wall-clock budget is relaxed, not the assertion.
            self.assertTrue(h.wait(lambda: MockObjectModel.calls > 0, timeout=5.0),
                            "object review was never dispatched")
            ok = h.wait(lambda: h.tracks().get("stats", {}).get("discarded_stale", 0) >= 1,
                        timeout=4.0)
            payload = h.tracks()
            self.assertTrue(ok, f"stale result not discarded: {payload}")
            self.assertEqual(h.events(), [], "stale result must never confirm a label")
            self.assertFalse(any(t.get("display_text") == "U盘"
                                 for t in payload.get("tracks", [])),
                             "stale result must not be applied to the track")
        finally:
            h.stop()


class _ObjectFeedHandler(BaseHTTPRequestHandler):
    watch = WATCH.read_bytes()
    player = PLAYER_JS.read_bytes()
    payload: dict = {}
    events: list = []

    def log_message(self, *_args):
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, data, status=200):
        self._send(json.dumps(data, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8", status)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/v1/object_tracks":
            self._json(_ObjectFeedHandler.payload)
        elif path == "/api/v1/object_events":
            self._json(_ObjectFeedHandler.events)
        elif path in ("/api/v1/alerts", "/api/alerts"):
            self._json([])
        elif path == "/api/v1/status":
            self._json({"camera": {"width": 1280, "height": 720, "state": "online",
                                   "source_fps": 30, "source_kind": "usb"},
                        "pipeline": {"ai_state": "online"}})
        elif path.startswith("/api/v1/stream/") or path == "/stream":
            self._json({"error": "no stream in test harness"}, 503)
        elif path == "/static/player.js":
            self._send(self.player, "application/javascript; charset=utf-8")
        elif path in ("/", "/index.html"):
            self._send(self.watch, "text/html; charset=utf-8")
        else:
            self._json({}, 404)


class TestA4WatchPageOverlay(unittest.TestCase):
    def _start_feed(self):
        _ObjectFeedHandler.payload = {
            "updated_mono_ms": 1000.0, "vlm_available": True,
            "tracks": [
                {"track_key": "cam0|sess1|1|g1", "camera_id": "cam0",
                 "session_id": "sess1", "track_id": 1, "generation": 1,
                 "box": {"cx": 0.406, "cy": 0.447, "w": 0.05, "h": 0.061},
                 "box_px": [500, 300, 64, 44], "frame_w": 1280, "frame_h": 720,
                 "state": "confirmed", "label": "U盘", "display_text": "U盘",
                 "display_detail": "", "owner_person_id": "1"},
                {"track_key": "cam0|sess1|2|g1", "camera_id": "cam0",
                 "session_id": "sess1", "track_id": 2, "generation": 1,
                 "box": {"cx": 0.75, "cy": 0.5, "w": 0.06, "h": 0.08},
                 "box_px": [920, 330, 77, 58], "frame_w": 1280, "frame_h": 720,
                 "state": "uncertain", "label": "未知", "display_text": "未确定",
                 "display_detail": "手持物，类别不确定", "owner_person_id": "1"},
            ],
            "stats": {"requests": 1, "notifications": 1},
        }
        _ObjectFeedHandler.events = [
            {"event": "confirmed", "track_key": "cam0|sess1|1|g1", "generation": 1,
             "label": "U盘", "previous_label": None, "notified_ms": 900.0}
        ]
        server = QuietHTTPServer(("127.0.0.1", 0), _ObjectFeedHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_overlay_labels_toggle_unavailable_notice_and_dedup(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")
        base = self._start_feed()
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(base + "/", wait_until="domcontentloaded")
            page.wait_for_function("() => window.__netcamWatch && "
                                   "window.__netcamWatch.getState().object_tracks.length === 2",
                                   timeout=8000)
            st = page.evaluate("window.__netcamWatch.getState()")
            # Raw HD tier defaults to a clean picture (overlay off).
            self.assertEqual(st["tier_selected"], "raw")
            self.assertFalse(st["overlay_enabled"])
            # Explicit toggle turns the overlay on and boxes appear with labels.
            page.click("#overlayToggle")
            page.wait_for_function(
                "() => document.querySelectorAll('#trackLayer .track-box').length === 2",
                timeout=5000)
            box = page.evaluate("""() => {
                const b = document.querySelector('.track-box[data-track-key="cam0|sess1|1|g1"]');
                const u = document.querySelector('.track-box[data-state="uncertain"]');
                return {left: b.style.left, top: b.style.top,
                        label: b.querySelector('.track-label').textContent,
                        state: b.getAttribute('data-state'),
                        ulabel: u.querySelector('.track-label').textContent};
            }""")
            self.assertEqual(box["state"], "confirmed")
            self.assertEqual(box["label"], "U盘")
            self.assertIn("未确定", box["ulabel"])
            self.assertIn("手持物，类别不确定", box["ulabel"])
            self.assertAlmostEqual(float(box["left"].rstrip("%")), 500 / 1280 * 100, places=1)
            self.assertAlmostEqual(float(box["top"].rstrip("%")), 300 / 720 * 100, places=1)
            # A new confirmed event is announced once; a duplicate is ignored.
            _ObjectFeedHandler.events = _ObjectFeedHandler.events + [
                {"event": "changed", "track_key": "cam0|sess1|1|g1", "generation": 1,
                 "label": "手机", "previous_label": "U盘", "notified_ms": 1200.0}]
            page.wait_for_function(
                "() => window.__netcamWatch.getState().object_notifications.length === 1",
                timeout=5000)
            _ObjectFeedHandler.events = _ObjectFeedHandler.events + [
                {"event": "changed", "track_key": "cam0|sess1|1|g1", "generation": 1,
                 "label": "手机", "previous_label": "U盘", "notified_ms": 1200.0}]
            time.sleep(1.2)
            st = page.evaluate("window.__netcamWatch.getState()")
            self.assertEqual(len(st["object_notifications"]), 1)
            ev = st["object_notifications"][0]
            self.assertEqual(ev.get("label"), "手机")
            self.assertEqual(ev.get("previous_label"), "U盘")
            # VLM outage: video player stays alive and the page says recognition is unavailable.
            _ObjectFeedHandler.payload = dict(_ObjectFeedHandler.payload, vlm_available=False)
            page.wait_for_function(
                "() => window.__netcamWatch.getState().object_notice.includes('识别暂不可用')",
                timeout=5000)
            st = page.evaluate("window.__netcamWatch.getState()")
            self.assertIn("视频继续播放", st["object_notice"])
            self.assertTrue(st["ready"], "video player must remain mounted")
            browser.close()


class TestA4SourceWiring(unittest.TestCase):
    def test_sim_exports_native_memory_only_candidates(self):
        text = (ROOT / "src" / "event_sim.cpp").read_text(encoding="utf-8")
        for needle in ("object_ipc.h", "ObjectCandidateSink", "/api/object_tracks",
                       "/api/object_events", "/api/object_select",
                       "hand_motion", "motion_region", "context_small",
                       "image_sharpness_bgr", "cv::imencode", "base64_encode"):
            self.assertIn(needle, text)
        self.assertNotIn("object_candidates.jsonl", text)
        start = text.index("Phase 5.1-A4: held-object candidate stream")
        block = text[start:start + 18000]
        self.assertIn("cv::Mat crop = color_bgr(crop_rect).clone();", block)
        self.assertNotIn("cv::resize(crop", block,
                         "crops must stay native pixels; never resize/upscale them")
        self.assertNotIn("if (emitted > 0)", block,
                         "empty heartbeats must still be sent")

    def test_gateway_and_watch_wire_object_routes(self):
        gw = (ROOT / "netcam" / "gateway.py").read_text(encoding="utf-8")
        self.assertIn('"/api/object_tracks": ROLE_VIEWER', gw)
        self.assertIn('"/api/v1/object_tracks"', gw)
        self.assertIn('"/api/v1/object_events"', gw)
        self.assertIn('"/api/v1/object_select"', gw)
        html = (ROOT / "netcam" / "web" / "watch.html").read_text(encoding="utf-8")
        self.assertIn("id=\"trackLayer\"", html)
        self.assertIn("id=\"overlayToggle\"", html)
        self.assertIn("识别暂不可用（视频继续播放）", html)
        self.assertIn("/api/v1/object_tracks", html)
        self.assertIn("currentTier !== 'raw'", html)


if __name__ == "__main__":
    unittest.main()
