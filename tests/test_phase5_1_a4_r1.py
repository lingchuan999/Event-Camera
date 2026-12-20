#!/usr/bin/env python3
"""Phase 5.1-A4-R1: regression tests for the Codex review findings.

Covers:
  1. held-object expiry when the candidate stream stops / heartbeats are empty
     and static-object presence re-check via the context image;
  2. normal startup entry (scripts/run_jetson.py) object-tracking switches,
     manifest recording and disabled-path behaviour;
  3. image privacy: no base64 candidate JSONL on disk, bounded in-memory IPC;
  4. official page click / tap / box selection, overlay state field collision
     and stale-response handling.

All images are synthetic (PIL). No real camera/private scene is recorded.
Run: python -m unittest tests.test_phase5_1_a4_r1 -v
"""
import base64
import importlib.util
import inspect
import io
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from test_phase5_1_a4_objects import draw_usb, draw_phone, jpeg_b64, context_img, make_row  # noqa: E402
from test_phase5_1_a4_worker import ObjectWorkerHarness, MockObjectModel  # noqa: E402
from test_phase5_1_a3_integration import QuietHTTPServer  # noqa: E402
from object_review import (  # noqa: E402
    OBJECT_REVIEW_SCHEMA, OBJECT_REVIEW_SYSTEM, ObjectReviewService, ReviewConfig,
    call_vlm_bytes, parse_review_response,
)

def person(pid="1", cx=0.5, cy=0.45, w=0.26, h=0.6, vx=0.0, vy=0.0):
    return {"id": pid, "label": "person", "cx": cx, "cy": cy, "w": w, "h": h,
            "vx": vx, "vy": vy}


WATCH = ROOT / "netcam" / "web" / "watch.html"
PLAYER_JS = ROOT / "netcam" / "web" / "player.js"


def load_run_jetson():
    path = ROOT / "scripts" / "run_jetson.py"
    spec = importlib.util.spec_from_file_location("run_jetson_r1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeVlm:
    def __init__(self, label="U盘"):
        self.label = label
        self.calls = []

    def __call__(self, image, prompt, system, timeout):
        self.calls.append(prompt)
        import re
        m = re.search(r"track_id=(\d+)", prompt)
        tid = int(m.group(1)) if m else 1
        return json.dumps({"track_id": tid, "label": self.label,
                           "visible_evidence": ["ok"], "cannot_distinguish": False},
                          ensure_ascii=False)


def scene_context_with_usb(box_px, frame_w=1280, frame_h=720, size=(320, 180)):
    """Context image whose region at the normalized box contains the USB object."""
    ctx = Image.new("RGB", size, (30, 34, 44))
    d = ImageDraw.Draw(ctx)
    d.rectangle([0, 140, size[0], size[1]], fill=(44, 46, 52))  # static furniture
    x, y, w, h = box_px
    sx, sy = size[0] / frame_w, size[1] / frame_h
    rx, ry = max(1, int(round(x * sx))), max(1, int(round(y * sy)))
    rw, rh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
    ctx.paste(draw_usb(0).resize((rw, rh)), (rx, ry))
    buf = io.BytesIO()
    ctx.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def empty_context():
    ctx = Image.new("RGB", (320, 180), (30, 34, 44))
    d = ImageDraw.Draw(ctx)
    d.rectangle([0, 140, 320, 180], fill=(44, 46, 52))
    buf = io.BytesIO()
    ctx.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestTrackExpiryR1(unittest.TestCase):
    """Reproduce: after the candidate stream stops the old confirmed box stays forever."""

    def _tmp(self, name):
        tmp = Path(tempfile.mkdtemp(prefix=f"ec_a4r1_{name}_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def test_track_expires_within_two_seconds_after_candidates_stop(self):
        h = ObjectWorkerHarness(self._tmp("expire"))
        try:
            self.assertTrue(h.wait_ready())
            frame = 0
            end = time.monotonic() + 2.6
            while time.monotonic() < end:
                h.write_object_row([{"box_px": (500, 300, 64, 44),
                                     "image": draw_usb(frame % 3)}],
                                   persons=[person()])
                frame += 1
                time.sleep(0.2)
            tr = h.tracks().get("tracks", [])
            self.assertTrue(any(t.get("state") == "confirmed" for t in tr),
                            f"precondition: expected confirmed track, got {tr} {h.output[-300:]}")
            stopped = time.monotonic()
            ok = h.wait(lambda: h.tracks().get("tracks") == [], timeout=2.0)
            elapsed = time.monotonic() - stopped
            try:
                from test_phase5_1_a4_worker import MockObjectModel
                _ = MockObjectModel
            except Exception:
                pass
            self.assertTrue(ok, f"track remained after stream stop ({elapsed:.2f}s): "
                                f"{h.tracks().get('tracks')}")
            self.assertLessEqual(elapsed, 2.0)
            self.assertEqual(h.tracks().get("tracks"), [])
            # A track that later reappears at the same place must not inherit the old label.
            flow = time.monotonic()
            for i in range(12):
                h.write_object_row([{"box_px": (500, 300, 64, 44),
                                     "image": draw_usb(i % 3)}],
                                   persons=[person()])
                time.sleep(0.05)
            time.sleep(0.3)
            new_tracks = h.tracks().get("tracks", [])
            self.assertTrue(new_tracks, "re-appearing object should produce a new track")
            self.assertNotEqual(new_tracks[0].get("state"), "confirmed",
                                "old confirmed label must not be restored without new evidence")
            self.assertNotEqual(new_tracks[0].get("label"), "U盘")
            self.assertGreaterEqual(new_tracks[0].get("generation", 0), 2)
            self.assertLessEqual(time.monotonic() - flow, 3.0)
        finally:
            h.stop()

    def test_empty_heartbeat_retires_expired_track(self):
        h = ObjectWorkerHarness(
            self._tmp("heartbeat"),
            object_config={"min_track_age_s": 0.4, "cooldown_s": 1.0,
                           "publish_interval_ms": 50.0})
        try:
            self.assertTrue(h.wait_ready())
            frame = 0
            end = time.monotonic() + 1.2
            while time.monotonic() < end:
                h.write_object_row([{"box_px": (500, 300, 64, 44),
                                     "image": draw_usb(frame % 3)}],
                                   persons=[person()])
                frame += 1
                time.sleep(0.1)
            self.assertTrue(h.wait(lambda: any(t.get("state") == "confirmed"
                                               for t in h.tracks().get("tracks", [])),
                                   timeout=4.0))
            # Send empty-candidate heartbeats with a context that no longer holds the object.
            ctx = empty_context()
            end = time.monotonic() + 1.6
            while time.monotonic() < end:
                h.write_object_row([], context_b64=ctx)
                time.sleep(0.1)
            time.sleep(0.3)
            self.assertEqual(h.tracks().get("tracks"), [])
        finally:
            h.stop()


class TestStaticPresenceR1(unittest.TestCase):
    def test_static_object_is_kept_alive_by_context_presence_and_expires_on_removal(self):
        tmp = Path(tempfile.mkdtemp(prefix="ec_a4r1_presence_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        vlm = FakeVlm("U盘")
        svc = ObjectReviewService(
            config=ReviewConfig(min_track_age_s=0.4, cooldown_s=1.0,
                                publish_interval_ms=50.0),
            vlm_call=vlm, runtime_dir=tmp)
        t = 1000.0
        box = (500, 300, 64, 44)
        # 15 continuous observed frames so two strong native frames are available.
        for i in range(15):
            t += 100
            usb_row = make_row(t, [{"box_px": box, "image": draw_usb(i % 3)}],
                               persons=[person("1")], include_context=False)
            usb_row["context_b64"] = scene_context_with_usb(box)
            svc.process_row(usb_row)
        # Confirm the label first.
        req = svc.next_request(t + 10)
        self.assertIsNotNone(req)
        svc.finish_request("ok", FakeVlm("U盘")(None, req["prompt"], "", 1),
                           now_ms=t + 10)
        snap = svc.publish(t + 10, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        # Now the detector/motion source stops emitting boxes, but the object is
        # still physically there: context-only heartbeats must keep the track.
        ctx = scene_context_with_usb(box)
        end = t + 2600
        while t < end:
            t += 100
            row = {"ts_ms": t, "mono_ms": t, "camera_id": "cam0", "session_id": "sess1",
                   "frame_w": 1280, "frame_h": 720, "persons": [person("1")],
                   "candidates": [], "context_b64": ctx}
            svc.process_row(row)
        snap = svc.tick(t, force_publish=True) or svc.publish(t, force=True)
        tracks = snap.get("tracks", [])
        self.assertEqual(len(tracks), 1, f"static object lost: {tracks}")
        self.assertEqual(tracks[0].get("label"), "U盘")
        # Remove the object: context now shows only background -> retire within 2 s.
        gone = empty_context()
        removed_at = t
        while t < removed_at + 2200:
            t += 100
            row = {"ts_ms": t, "mono_ms": t, "camera_id": "cam0", "session_id": "sess1",
                   "frame_w": 1280, "frame_h": 720, "persons": [person("1")],
                   "candidates": [], "context_b64": gone}
            svc.process_row(row)
        snap = svc.tick(t, force_publish=True) or svc.publish(t, force=True)
        self.assertEqual(snap.get("tracks", []), [])


class TestRunJetsonR1(unittest.TestCase):
    def test_parser_exposes_object_tracking_and_object_config(self):
        rj = load_run_jetson()
        parser = rj.build_parser()
        args = parser.parse_args(["synth", "--object-tracking", "--object-config", "/tmp/o.json"])
        self.assertTrue(args.object_tracking)
        self.assertEqual(args.object_config, "/tmp/o.json")
        default = parser.parse_args(["synth"])
        self.assertFalse(default.object_tracking)

    def test_commands_and_manifest_enable_or_disable_object_pipeline(self):
        rj = load_run_jetson()
        parser = rj.build_parser()
        engine = Path(tempfile.mkdtemp(prefix="ec_a4r1_eng_"))
        self.addCleanup(shutil.rmtree, engine, ignore_errors=True)
        eng = engine / "yolo11n_fp16.engine"
        eng.write_bytes(b"engine-placeholder")
        # disabled: no extra encoding, explicit --no-object-export, no worker flag
        a_off = parser.parse_args(["synth", "--no-vlm", "--engine", str(eng), "--port", "18080"])
        cmd_off, _, _ = rj.build_event_sim_cmd(a_off, eng)
        self.assertIn("--no-object-export", cmd_off)
        self.assertNotIn("--object-export", cmd_off)
        w_off = rj.build_worker_cmd(a_off, Path("/tmp/rt"), Path("/tmp/lg"))
        self.assertNotIn("--object-tracking", w_off)
        self.assertNotIn("--object-ipc", w_off)
        # enabled: both producer and worker get the same IPC name; no file path
        a_on = parser.parse_args(["synth", "--object-tracking", "--engine", str(eng),
                                  "--port", "18081"])
        enabled, reason = rj.resolve_object_tracking(a_on)
        self.assertTrue(enabled, reason)
        cmd_on, _, _ = rj.build_event_sim_cmd(a_on, eng)
        self.assertIn("--object-export", cmd_on)
        self.assertIn("--object-ipc", cmd_on)
        ipc_name = cmd_on[cmd_on.index("--object-ipc") + 1]
        self.assertTrue(ipc_name)
        self.assertNotIn("object_candidates.jsonl", " ".join(cmd_on))
        w_on = rj.build_worker_cmd(a_on, Path("/tmp/rt"), Path("/tmp/lg"), ipc_name)
        self.assertIn("--object-tracking", w_on)
        self.assertEqual(w_on[w_on.index("--object-ipc") + 1], ipc_name)
        self.assertNotIn("object_candidates.jsonl", " ".join(w_on))
        # --no-vlm + --object-tracking is explicitly disabled (never silently on)
        a_conflict = parser.parse_args(["synth", "--no-vlm", "--object-tracking",
                                        "--engine", str(eng), "--port", "18082"])
        enabled2, reason2 = rj.resolve_object_tracking(a_conflict)
        self.assertFalse(enabled2)
        self.assertIn("vlm", reason2.lower())


class TestPrivacySourceR1(unittest.TestCase):
    def test_event_sim_uses_memory_ipc_and_never_writes_candidate_jsonl(self):
        text = (ROOT / "src" / "event_sim.cpp").read_text(encoding="utf-8")
        self.assertTrue("object_candidates.jsonl" not in text,
                        "base64 crops must not be written to a runtime JSONL file")
        self.assertTrue("object_ipc.h" in text, "IPC header include")
        self.assertTrue("ObjectCandidateSink" in text, "sink class")
        self.assertRegex(text, r"bool\s+object_export\s*=\s*false\s*;")
        self.assertTrue((ROOT / "src" / "object_ipc.h").is_file())
        # Heartbeat: the row is sent even when there are no candidates.
        start = text.index("Phase 5.1-A4: held-object candidate stream")
        block = text[start:start + 18000]
        self.assertNotIn("if (emitted > 0)", block)
        self.assertIn("object_sink.send_row", block)
        self.assertTrue(r'\"candidates\":' in block, "heartbeat row must serialise candidates")
        self.assertTrue("object_sink.send_row" in block, "rows must be sent over IPC")

    def test_worker_supports_ipc_and_never_writes_media(self):
        text = (ROOT / "src" / "vlm_worker.py").read_text(encoding="utf-8")
        self.assertIn("--object-ipc", text)
        self.assertNotIn("object_candidates.jsonl\").open", text)
        # tick/expiry loop exists independently from candidate rows
        svc = (ROOT / "src" / "object_review.py").read_text(encoding="utf-8")
        self.assertIn("def tick(", svc)


class TestOverlayStateFieldsR1(unittest.TestCase):
    def test_get_state_has_single_overlay_visible_and_separate_object_overlay(self):
        import re
        html = WATCH.read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"(?<!\w)overlay_visible:", html)), 1,
                         "overlay_visible must be defined once (offline mask)")
        self.assertEqual(len(re.findall(r"(?<!\w)object_overlay_visible:", html)), 1)
        self.assertIn("object_overlay_visible: trackLayer.style.display !== 'none'", html)


class TestSelectionServiceR1(unittest.TestCase):
    def _setup(self):
        tmp = Path(tempfile.mkdtemp(prefix="ec_a4r1_sel_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        vlm = FakeVlm("U盘")
        svc = ObjectReviewService(
            config=ReviewConfig(min_track_age_s=30.0, cooldown_s=1.0,
                                stationary_recheck_s=30.0, publish_interval_ms=50.0),
            vlm_call=vlm, runtime_dir=tmp)
        t = 1000.0
        b1, b2 = (200, 250, 64, 44), (900, 300, 64, 44)
        for i in range(16):
            t += 100
            svc.process_row(make_row(
                t, [{"box_px": b1, "image": draw_usb(0)},
                    {"box_px": b2, "image": draw_usb(1)}],
                persons=[person("1")], include_context=False))
        return svc, vlm, tmp, t, b1, b2

    def test_click_track_and_box_select_the_correct_track_without_rows(self):
        svc, vlm, tmp, t, b1, b2 = self._setup()
        key2 = "cam0|sess1|2|g1"
        # Click by track_key: consumed by the timer tick, no new row required.
        (tmp / "object_select.json").write_text(json.dumps({
            "type": "track", "track_key": key2, "camera_id": "cam0",
            "session_id": "sess1", "track_id": 2, "generation": 1,
            "rect": [b2[0], b2[1], b2[2], b2[3]], "frame_w": 1280, "frame_h": 720,
        }), encoding="utf-8")
        svc.tick(t + 50, force_publish=True)
        self.assertFalse((tmp / "object_select.json").exists())
        self.assertEqual(svc.stats(t + 60)["selection_applied"], 1)
        req = svc.next_request(t + 70)
        self.assertIsNotNone(req)
        self.assertEqual(req["track_id"], 2)
        svc.finish_request("ok", json.dumps({"track_id": 2, "label": "U盘",
                                             "visible_evidence": ["x"], "cannot_distinguish": False}),
                           now_ms=t + 80)
        # Keep the stream alive with continuous rows (gaps < 1 s so the tracks do
        # not expire), then box-drag over track 1.
        for i in range(40):
            svc.process_row(make_row(
                t + 100 + i * 50,
                [{"box_px": b1, "image": draw_usb(0)},
                 {"box_px": b2, "image": draw_usb(1)}],
                persons=[person("1")], include_context=False))
        (tmp / "object_select.json").write_text(json.dumps({
            "type": "rect", "camera_id": "cam0", "session_id": "sess1",
            "rect": [b1[0] - 5, b1[1] - 5, b1[2] + 10, b1[3] + 10],
            "frame_w": 1280, "frame_h": 720,
        }), encoding="utf-8")
        svc.tick(t + 2100, force_publish=True)
        self.assertEqual(svc.stats(t + 2110)["selection_applied"], 2)
        req2 = svc.next_request(t + 2120)
        self.assertIsNotNone(req2)
        self.assertEqual(req2["track_id"], 1)

    def test_selection_rejects_camera_session_stale_old_key_and_empty_area(self):
        svc, vlm, tmp, t, b1, b2 = self._setup()
        sel = tmp / "object_select.json"
        # Different camera -> rejected, nothing applied/queued.
        sel.write_text(json.dumps({"type": "track", "track_key": "cam0|sess1|1|g1",
                                   "camera_id": "camX", "session_id": "sess1",
                                   "rect": list(b1), "frame_w": 1280, "frame_h": 720}))
        svc.tick(t + 50, force_publish=True)
        self.assertEqual(svc.stats(t + 50)["selection_rejected"], 1)
        self.assertEqual(svc.stats(t + 50)["selection_reject_reason"], "camera_session_mismatch")
        self.assertEqual(svc.pending_requests(), 0)
        # Different session -> rejected.
        sel.write_text(json.dumps({"type": "track", "track_key": "cam0|sess1|1|g1",
                                   "camera_id": "cam0", "session_id": "other",
                                   "rect": list(b1), "frame_w": 1280, "frame_h": 720}))
        svc.tick(t + 60, force_publish=True)
        self.assertEqual(svc.stats(t + 60)["selection_rejected"], 2)
        # Stale key from an old generation / removed object -> no match.
        sel.write_text(json.dumps({"type": "track", "track_key": "cam0|sess1|1|g99",
                                   "camera_id": "cam0", "session_id": "sess1"}))
        svc.tick(t + 70, force_publish=True)
        self.assertEqual(svc.stats(t + 70)["selection_reject_reason"], "no_matching_track")
        # Stale file (older than 5 s) -> rejected even if it matches a track.
        sel.write_text(json.dumps({"type": "rect", "camera_id": "cam0", "session_id": "sess1",
                                   "rect": list(b1), "frame_w": 1280, "frame_h": 720}))
        old = time.time() - 20
        os.utime(sel, (old, old))
        svc.tick(t + 80, force_publish=True)
        self.assertEqual(svc.stats(t + 80)["selection_reject_reason"], "stale")
        # Click in empty area (no track overlap) -> rejected.
        sel.write_text(json.dumps({"type": "rect", "camera_id": "cam0", "session_id": "sess1",
                                   "rect": [10, 10, 30, 30], "frame_w": 1280, "frame_h": 720}))
        svc.tick(t + 90, force_publish=True)
        self.assertEqual(svc.stats(t + 90)["selection_reject_reason"], "no_matching_track")
        self.assertEqual(svc.pending_requests(), 0)

    def test_camera_switch_drops_old_tracks_and_rejects_old_selection(self):
        svc, vlm, tmp, t, b1, b2 = self._setup()
        # New session/camera: old tracks must be gone, old selection rejected.
        svc.process_row(make_row(t + 100, [{"box_px": b1, "image": draw_usb(0)}],
                                 persons=[person("1")], camera="cam1", session="sess2",
                                 include_context=False))
        self.assertEqual(svc.stats(t + 100)["candidates"], 32 + 1)
        self.assertTrue(all(tr.camera_id == "cam1" for tr in svc.manager.tracks.values()))
        (tmp / "object_select.json").write_text(json.dumps({
            "type": "track", "track_key": "cam0|sess1|1|g1",
            "camera_id": "cam0", "session_id": "sess1"}))
        svc.tick(t + 150, force_publish=True)
        self.assertEqual(svc.stats(t + 150)["selection_reject_reason"], "camera_session_mismatch")
        self.assertEqual(svc.pending_requests(), 0)


class _R1FeedHandler(BaseHTTPRequestHandler):
    watch = WATCH.read_bytes()
    player = PLAYER_JS.read_bytes()
    lock = threading.Lock()
    payload: dict = {}
    events: list = []
    posts: list = []
    fail_tracks = False
    fail_select = False
    delay_next_tracks = 0.0
    tracks_requests = 0
    stream_enabled = False
    _stream_jpeg = None

    def log_message(self, *_args):
        pass

    @classmethod
    def stream_jpeg(cls):
        if cls._stream_jpeg is None:
            img = Image.new("RGB", (1280, 720), (28, 32, 40))
            d = ImageDraw.Draw(img)
            d.rectangle([40, 40, 240, 200], fill=(70, 110, 170))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            cls._stream_jpeg = buf.getvalue()
        return cls._stream_jpeg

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
            with _R1FeedHandler.lock:
                _R1FeedHandler.tracks_requests += 1
                snap = _R1FeedHandler.payload
                fail = _R1FeedHandler.fail_tracks
                delay = _R1FeedHandler.delay_next_tracks
                _R1FeedHandler.delay_next_tracks = 0.0
            if delay > 0:
                time.sleep(delay)
            if fail:
                self._json({"error": "unavailable"}, 503)
            else:
                self._json(snap)
        elif path == "/api/v1/object_events":
            self._json(_R1FeedHandler.events)
        elif path in ("/api/v1/alerts", "/api/alerts"):
            self._json([])
        elif path == "/api/v1/status":
            self._json({"camera": {"width": 1280, "height": 720, "state": "online",
                                   "source_fps": 30, "source_kind": "usb"},
                        "pipeline": {"ai_state": "online"}})
        elif path.startswith("/api/v1/stream/") or path == "/stream":
            if not _R1FeedHandler.stream_enabled:
                self._json({"error": "no stream in test harness"}, 503)
                return
            jpg = _R1FeedHandler.stream_jpeg()
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Connection", "close")
            self.end_headers()
            frame = 0
            try:
                while _R1FeedHandler.stream_enabled:
                    frame += 1
                    hdr = (
                        "--frame\r\nContent-Type: image/jpeg\r\n"
                        f"X-Frame-Seq: {frame}\r\nX-Preview-Seq: {frame}\r\n"
                        f"X-Source-State: online\r\nX-AI-State: online\r\nX-Frame-Fresh: 1\r\n"
                        f"X-Frame-Unix: {time.time():.6f}\r\nX-Stream-Tier: raw\r\n"
                        f"X-Frame-Width: 1280\r\nX-Frame-Height: 720\r\n"
                        f"X-Layout: full\r\nX-Rotation: 0\r\n"
                        f"Content-Length: {len(jpg)}\r\n\r\n"
                    ).encode()
                    self.wfile.write(hdr + jpg + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        elif path == "/static/player.js":
            self._send(self.player, "application/javascript; charset=utf-8")
        elif path in ("/", "/index.html"):
            self._send(self.watch, "text/html; charset=utf-8")
        else:
            self._json({}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""
        if path == "/api/v1/object_select":
            if _R1FeedHandler.fail_select:
                self._json({"error": "down"}, 503)
                return
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return
            with _R1FeedHandler.lock:
                _R1FeedHandler.posts.append(data)
            self._json({"ok": True})
        else:
            self._json({}, 404)


def _feed_payload(tracks=None, vlm_available=True, updated_ms=1000.0):
    if tracks is None:
        tracks = [
            {"track_key": "cam0|sess1|1|g1", "camera_id": "cam0",
             "session_id": "sess1", "track_id": 1, "generation": 1,
             "box": {"cx": 0.406, "cy": 0.447, "w": 0.05, "h": 0.061},
             "box_px": [500, 300, 64, 44], "frame_w": 1280, "frame_h": 720,
             "state": "confirmed", "label": "U盘", "display_text": "U盘",
             "display_detail": "", "owner_person_id": "1",
             "last_seen_ms": updated_ms},
            {"track_key": "cam0|sess1|2|g1", "camera_id": "cam0",
             "session_id": "sess1", "track_id": 2, "generation": 1,
             "box": {"cx": 0.75, "cy": 0.5, "w": 0.06, "h": 0.08},
             "box_px": [920, 330, 77, 58], "frame_w": 1280, "frame_h": 720,
             "state": "uncertain", "label": "未知", "display_text": "未确定",
             "display_detail": "手持物，类别不确定", "owner_person_id": "1",
             "last_seen_ms": updated_ms},
        ]
    return {"updated_mono_ms": updated_ms, "camera_id": "cam0", "session_id": "sess1",
            "vlm_available": vlm_available, "tracks": tracks,
            "stats": {"requests": 0, "notifications": 0}}


class TestWatchPageSelectionR1(unittest.TestCase):
    def _start_feed(self, *, stream=False):
        with _R1FeedHandler.lock:
            _R1FeedHandler.payload = _feed_payload()
            _R1FeedHandler.events = [
                {"event": "confirmed", "track_key": "cam0|sess1|1|g1", "generation": 1,
                 "label": "U盘", "previous_label": None, "notified_ms": 900.0}]
            _R1FeedHandler.posts = []
            _R1FeedHandler.fail_tracks = False
            _R1FeedHandler.fail_select = False
            _R1FeedHandler.delay_next_tracks = 0.0
            _R1FeedHandler.tracks_requests = 0
            _R1FeedHandler.stream_enabled = stream
        server = QuietHTTPServer(("127.0.0.1", 0), _R1FeedHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def _open(self, base, *, mobile=False):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch()
        self.addCleanup(browser.close)
        ctx = (browser.new_context(viewport={"width": 390, "height": 844},
                                   has_touch=True, is_mobile=True)
               if mobile else browser.new_context(viewport={"width": 1280, "height": 800}))
        page = ctx.new_page()
        page.goto(base + "/", wait_until="domcontentloaded")
        page.wait_for_function(
            "() => window.__netcamWatch && window.__netcamWatch.getState().object_tracks.length === 2",
            timeout=8000)
        # Raw HD is clean by default; small screens default to sd where overlay is on.
        if not page.evaluate("window.__netcamWatch.getState().overlay_enabled"):
            page.click("#overlayToggle")
        page.wait_for_function(
            "() => window.__netcamWatch.getState().object_overlay_visible && "
            "document.querySelectorAll('#trackLayer .track-box').length === 2",
            timeout=5000)
        return page

    def test_click_box_submits_correct_track_and_repeat_is_throttled(self):
        base = self._start_feed()
        page = self._open(base)
        box = page.locator('.track-box[data-track-key="cam0|sess1|1|g1"]').bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("() => window.__netcamWatch.getState().object_selection_posts === 1",
                               timeout=5000)
        posts = _R1FeedHandler.posts
        self.assertEqual(len(posts), 1)
        p = posts[0]
        self.assertEqual(p["type"], "track")
        self.assertEqual(p["track_key"], "cam0|sess1|1|g1")
        self.assertEqual(p["camera_id"], "cam0")
        self.assertEqual(p["session_id"], "sess1")
        self.assertEqual(p["frame_w"], 1280)
        self.assertEqual(p["frame_h"], 720)
        for got, want in zip(p["rect"], [500, 300, 64, 44]):
            self.assertAlmostEqual(got, want, delta=1.0)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertTrue(st["object_selection_posts"] == 1)
        self.assertIn("已提交复核", page.locator("#toast").inner_text())
        # A rapid second click on the same box must not send a second POST.
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        time.sleep(0.4)
        self.assertEqual(len(_R1FeedHandler.posts), 1)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertTrue(any(e["type"] == "throttled" for e in st["object_selection_events"]))

    def test_click_empty_area_gives_feedback_and_drag_box_selects_region(self):
        base = self._start_feed()
        page = self._open(base)
        layer = page.locator("#trackLayer").bounding_box()
        # Empty corner: no track there.
        page.mouse.click(layer["x"] + 8, layer["y"] + 8)
        time.sleep(0.2)
        self.assertEqual(_R1FeedHandler.posts, [])
        self.assertIn("未选中物品", page.locator("#toast").inner_text())
        # Drag a rectangle over source region (300,150)-(700,500).
        x0 = layer["x"] + 300 / 1280 * layer["width"]
        y0 = layer["y"] + 150 / 720 * layer["height"]
        x1 = layer["x"] + 700 / 1280 * layer["width"]
        y1 = layer["y"] + 500 / 720 * layer["height"]
        page.mouse.move(x0, y0)
        page.mouse.down()
        page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
        page.mouse.move(x1, y1, steps=4)
        page.mouse.up()
        page.wait_for_function("() => window.__netcamWatch.getState().object_selection_posts === 1",
                               timeout=5000)
        p = _R1FeedHandler.posts[0]
        self.assertEqual(p["type"], "rect")
        self.assertNotIn("track_key", p)
        want = [300, 150, 400, 350]
        for got, exp in zip(p["rect"], want):
            self.assertAlmostEqual(got, exp, delta=18.0)
        self.assertEqual(p["frame_w"], 1280)

    def test_mobile_tap_selects_track(self):
        base = self._start_feed()
        page = self._open(base, mobile=True)
        box = page.locator('.track-box[data-track-key="cam0|sess1|1|g1"]').bounding_box()
        page.touchscreen.tap(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("() => window.__netcamWatch.getState().object_selection_posts === 1",
                               timeout=5000)
        self.assertEqual(_R1FeedHandler.posts[0]["track_key"], "cam0|sess1|1|g1")

    def test_offline_select_failure_feedback_and_video_stays_mounted(self):
        base = self._start_feed()
        _R1FeedHandler.fail_select = True
        page = self._open(base)
        box = page.locator('.track-box[data-track-key="cam0|sess1|1|g1"]').bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function(
            "() => window.__netcamWatch.getState().object_selection_events.some(e => e.type === 'failed')",
            timeout=5000)
        self.assertIn("复核请求失败", page.locator("#toast").inner_text())
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertTrue(st["ready"], "video player must stay mounted when selection fails")
        self.assertEqual(st["object_selection_posts"], 0)

    def test_coordinate_mapping_letterbox_rotation_resolution_and_mosaic(self):
        base = self._start_feed()
        page = self._open(base)
        # Letterboxed canvas (600x400 box holding 16:9 content -> 600x337.5, top=31.25).
        result = page.evaluate("""() => {
            const m = window.__netcamWatch.mapClientToSource;
            const rect = {left: 100, top: 50, width: 600, height: 400};
            const base = {canvasRect: rect, canvasW: 1280, canvasH: 720,
                          area: {x0: 0, y0: 0, w: 1, h: 1}, rotationDeg: 0};
            const out = {};
            out.tl = m(Object.assign({}, base, {clientX: 100, clientY: 50 + 31.25}));
            out.center = m(Object.assign({}, base, {clientX: 400, clientY: 50 + 31.25 + 337.5 / 2}));
            out.bar = m(Object.assign({}, base, {clientX: 400, clientY: 60}));
            // Side-by-side mosaic: colour image is the left half of the canvas.
            const mosaic = Object.assign({}, base, {area: {x0: 0, y0: 0, w: 0.5, h: 1}});
            out.leftHalf = m(Object.assign({}, mosaic, {clientX: 100 + 0.25 * 600, clientY: 50 + 31.25 + 0.5 * 337.5}));
            out.rightHalf = m(Object.assign({}, mosaic, {clientX: 100 + 0.75 * 600, clientY: 50 + 31.25 + 0.5 * 337.5}));
            // Rotations: source (.2,.3) is rendered at the rotated point.
            const sx = 0.2, sy = 0.3;
            const rendered = {0: [sx, sy], 90: [1 - sy, sx], 180: [1 - sx, 1 - sy], 270: [sy, 1 - sx]};
            out.rot = {};
            for (const deg of [0, 90, 180, 270]) {
                const [u, v] = rendered[deg];
                out.rot[deg] = m(Object.assign({}, base, {rotationDeg: deg,
                    clientX: 100 + u * 600, clientY: 50 + 31.25 + v * 337.5}));
            }
            // Other resolution: same normalized point, different source size.
            out.large = m(Object.assign({}, base, {canvasW: 1920, canvasH: 1080,
                clientX: 100 + 0.75 * 600, clientY: 50 + 31.25 + 0.25 * 337.5}));
            return out;
        }""")
        self.assertAlmostEqual(result["tl"]["u"], 0.0, places=3)
        self.assertAlmostEqual(result["tl"]["v"], 0.0, places=3)
        self.assertAlmostEqual(result["center"]["u"], 0.5, places=3)
        self.assertAlmostEqual(result["center"]["v"], 0.5, places=3)
        self.assertIsNone(result["bar"])
        self.assertAlmostEqual(result["leftHalf"]["u"], 0.5, places=2)
        self.assertAlmostEqual(result["leftHalf"]["v"], 0.5, places=2)
        self.assertIsNone(result["rightHalf"])
        for deg in (0, 90, 180, 270):
            self.assertAlmostEqual(result["rot"][str(deg)]["u"], 0.2, places=2, msg=f"deg {deg}")
            self.assertAlmostEqual(result["rot"][str(deg)]["v"], 0.3, places=2, msg=f"deg {deg}")
        self.assertAlmostEqual(result["large"]["u"], 0.75, places=2)
        self.assertAlmostEqual(result["large"]["v"], 0.25, places=2)

    def test_overlay_state_fields_four_combinations_with_real_canvas(self):
        base = self._start_feed(stream=True)
        page = self._open(base)
        page.wait_for_function(
            "() => window.__netcamWatch.getState().ready && !window.__netcamWatch.getState().overlay_visible",
            timeout=10000)
        st = page.evaluate("window.__netcamWatch.getState()")
        # combo 1: offline hidden, object overlay shown (we toggled it on)
        self.assertFalse(st["overlay_visible"])
        self.assertTrue(st["object_overlay_visible"])
        page.click("#overlayToggle")  # combo 2: hidden/hidden
        page.wait_for_function(
            "() => !window.__netcamWatch.getState().object_overlay_visible", timeout=3000)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertFalse(st["overlay_visible"])
        self.assertFalse(st["object_overlay_visible"])
        page.click("#overlayToggle")  # back on
        page.wait_for_function(
            "() => window.__netcamWatch.getState().object_overlay_visible", timeout=3000)
        # Stop the stream: offline mask appears; object overlay remains on (combo 3).
        _R1FeedHandler.stream_enabled = False
        page.wait_for_function(
            "() => window.__netcamWatch.getState().overlay_visible === true", timeout=10000)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertTrue(st["overlay_visible"])
        self.assertTrue(st["object_overlay_visible"])
        # combo 4: offline shown, object overlay off; offline field must stay true.
        page.click("#overlayToggle")
        page.wait_for_function(
            "() => !window.__netcamWatch.getState().object_overlay_visible", timeout=3000)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertTrue(st["overlay_visible"], "overlay_visible must remain the offline-mask field")
        self.assertFalse(st["object_overlay_visible"])

    def test_stale_poll_clears_boxes_and_old_response_is_ignored(self):
        base = self._start_feed()
        page = self._open(base)
        # 1) Poll failures: after the stale timeout the old boxes disappear.
        _R1FeedHandler.fail_tracks = True
        page.wait_for_function(
            "() => window.__netcamWatch.getState().object_tracks.length === 0 && "
            "window.__netcamWatch.getState().object_feed_stale",
            timeout=8000)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertFalse(st["object_overlay_visible"])
        self.assertIn("识别暂不可用", st["object_notice"])
        # Recover.
        _R1FeedHandler.fail_tracks = False
        page.wait_for_function(
            "() => window.__netcamWatch.getState().object_tracks.length === 2", timeout=5000)
        # 2) An older slow response must not overwrite a newer snapshot.
        old_payload = _feed_payload(
            tracks=[dict(_feed_payload()["tracks"][0], label="旧", display_text="旧")])
        new_payload = _feed_payload(
            tracks=[dict(_feed_payload()["tracks"][0], label="新", display_text="新")])
        with _R1FeedHandler.lock:
            _R1FeedHandler.payload = old_payload
        req_before = _R1FeedHandler.tracks_requests
        with _R1FeedHandler.lock:
            _R1FeedHandler.delay_next_tracks = 1.5
        end = time.monotonic() + 4
        while time.monotonic() < end:
            if _R1FeedHandler.tracks_requests > req_before:
                break
            time.sleep(0.05)
        with _R1FeedHandler.lock:
            _R1FeedHandler.payload = new_payload
        page.wait_for_function(
            "() => { const t = window.__netcamWatch.getState().object_tracks; "
            "return t.length === 1 && t[0].label === '新'; }", timeout=6000)
        time.sleep(1.8)  # let the delayed old response land
        st = page.evaluate("window.__netcamWatch.getState()")
        self.assertEqual(st["object_tracks"][0]["label"], "新",
                         "older response overwrote a newer snapshot")


class _R1GatewayBackend(BaseHTTPRequestHandler):
    runtime_dir: Path | None = None
    posts: list = []
    lock = threading.Lock()

    def log_message(self, *_args):
        pass

    def _json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/stats"):
            self._json({"fps": 24.5, "stream_state": "online", "ai_online": True,
                        "source_kind": "synth", "source_protocol": "", "source_fps": 25.0,
                        "encoded_fps": 24.0, "width": 1280, "height": 720,
                        "source_frame_seq": 42, "last_source_frame_unix": time.time(),
                        "last_source_frame_mono": 100.0, "reconnect_attempts": 0,
                        "reconnect_successes": 0, "stream_uptime_mono": 50.0,
                        "decode_fails": 0, "det_ms": 15.0, "capture_fps": 25.0,
                        "tier_subscribers": {"raw": 0, "sd": 0, "live": 0}})
        elif path == "/api/object_tracks":
            p = self.runtime_dir / "object_tracks.json"
            try:
                self._json(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                self._json({"updated_mono_ms": 0, "vlm_available": False, "tracks": [], "stats": {}})
        elif path == "/api/object_events":
            p = self.runtime_dir / "object_events.jsonl"
            out = []
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
            self._json(out)
        elif path.startswith("/api/alerts"):
            self._json([])
        else:
            self._json({}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if path != "/api/object_select":
            self._json({}, 404)
            return
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, UnicodeDecodeError):
            self._json({"ok": False, "error": "invalid json"}, 400)
            return
        with _R1GatewayBackend.lock:
            _R1GatewayBackend.posts.append(data)
            tmp = self.runtime_dir / "object_select.tmp"
            dst = self.runtime_dir / "object_select.json"
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, dst)
        self._json({"ok": True})


class TestGatewaySelectionAndClosedLoopR1(unittest.TestCase):
    def _start_gateway(self, runtime_dir: Path):
        from netcam.auth import ROLE_VIEWER, hash_password
        tmp = Path(tempfile.mkdtemp(prefix="ec_a4r1_gw_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        users = {"users": [{"username": "viewer1", "role": ROLE_VIEWER,
                            "password_hash": hash_password("viewer-password-1")}]}
        users_path = tmp / "users.json"
        users_path.write_text(json.dumps(users), encoding="utf-8")
        os.chmod(users_path, 0o600)
        _R1GatewayBackend.runtime_dir = runtime_dir
        _R1GatewayBackend.posts = []
        backend = QuietHTTPServer(("127.0.0.1", 0), _R1GatewayBackend)
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)
        # Find a free port for the gateway.
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        log_dir = tmp / "logs"
        proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "netcam" / "gateway.py"),
             "--host", "127.0.0.1", "--port", str(port),
             "--backend-host", "127.0.0.1", "--backend-port", str(backend.server_address[1]),
             "--users", str(users_path), "--log-dir", str(log_dir),
             "--web-root", str(ROOT / "netcam" / "web")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        def _stop():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(5)
            if proc.stdout:
                proc.stdout.close()
        self.addCleanup(_stop)
        base = f"http://127.0.0.1:{port}"
        end = time.time() + 12
        while time.time() < end:
            try:
                with urllib.request.urlopen(base + "/api/v1/health", timeout=1) as r:
                    if r.status == 200:
                        return base, log_dir
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("gateway did not start")

    def test_gateway_select_auth_rejects_anonymous_expired_oversize_and_bad_json(self):
        tmp = Path(tempfile.mkdtemp(prefix="ec_a4r1_gwauth_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        base, _log = self._start_gateway(tmp)

        def req(path, method="GET", body=None, token=None):
            data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
            r = urllib.request.Request(base + path, data=data, method=method)
            if data is not None:
                r.add_header("Content-Type", "application/json")
            if token:
                r.add_header("Authorization", f"Bearer {token}")
            try:
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        sel = {"type": "rect", "camera_id": "cam0", "session_id": "sess1",
               "rect": [10, 10, 50, 50], "frame_w": 1280, "frame_h": 720}
        self.assertEqual(req("/api/v1/object_select", "POST", sel)[0], 401)
        status, payload = req("/api/v1/auth/login", "POST",
                              {"username": "viewer1", "password": "viewer-password-1"})
        self.assertEqual(status, 200)
        token = json.loads(payload)["session_id"]
        self.assertEqual(req("/api/v1/object_select", "POST", sel, token=token)[0], 200)
        self.assertEqual(len(_R1GatewayBackend.posts), 1)
        self.assertEqual(req("/api/v1/object_select", "POST", b"{not json", token=token)[0], 400)
        self.assertEqual(req("/api/v1/object_select", "POST", b"[]", token=token)[0], 400)
        big = dict(sel, pad="x" * 5000)
        self.assertEqual(req("/api/v1/object_select", "POST", big, token=token)[0], 400)
        self.assertEqual(len(_R1GatewayBackend.posts), 1)
        # Expired/revoked session: logout then the old token is rejected.
        self.assertEqual(req("/api/v1/auth/logout", "POST", {}, token=token)[0], 204)
        self.assertEqual(req("/api/v1/object_select", "POST", sel, token=token)[0], 401)
        self.assertEqual(len(_R1GatewayBackend.posts), 1)

    def test_formal_login_gateway_click_review_page_visible_closed_loop(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")
        tmp = Path(tempfile.mkdtemp(prefix="ec_a4r1_loop_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        h = ObjectWorkerHarness(
            tmp, model_label="U盘",
            object_config={"min_track_age_s": 30.0, "cooldown_s": 1.0,
                           "publish_interval_ms": 100.0})
        try:
            self.assertTrue(h.wait_ready())
            base, _log = self._start_gateway(h.runtime)
            stop = threading.Event()

            def feed():
                frame = 0
                while not stop.is_set():
                    try:
                        h.write_object_row([{"box_px": (500, 300, 64, 44),
                                             "image": draw_usb(frame % 3)}],
                                           persons=[person()])
                    except Exception:
                        break
                    frame += 1
                    time.sleep(0.1)

            th = threading.Thread(target=feed, daemon=True)
            th.start()
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                page = ctx.new_page()
                page.goto(base + "/login.html", wait_until="domcontentloaded")
                page.fill("#username", "viewer1")
                page.fill("#password", "viewer-password-1")
                page.click("#submit")
                page.wait_for_url(base + "/", timeout=8000)
                page.wait_for_function(
                    "() => window.__netcamWatch && window.__netcamWatch.getState().object_tracks.length === 1",
                    timeout=10000)
                page.click("#overlayToggle")
                page.wait_for_function(
                    "() => document.querySelectorAll('#trackLayer .track-box').length === 1",
                    timeout=5000)
                st = page.evaluate("window.__netcamWatch.getState()")
                self.assertEqual(st["object_tracks"][0]["state"], "tracking")
                box = page.locator(".track-box").bounding_box()
                page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                page.wait_for_function(
                    "() => window.__netcamWatch.getState().object_tracks[0].state === 'confirmed' && "
                    "window.__netcamWatch.getState().object_tracks[0].label === 'U盘'",
                    timeout=8000)
                st = page.evaluate("window.__netcamWatch.getState()")
                self.assertEqual(st["object_tracks"][0]["display_text"], "U盘")
                self.assertEqual(len(_R1GatewayBackend.posts), 1)
                self.assertEqual(_R1GatewayBackend.posts[0]["track_key"], "cam0|sess1|1|g1")
                # No base64/image files were written anywhere in the runtime.
                for p in h.runtime.rglob("*"):
                    if p.is_file():
                        data = p.read_bytes()
                        self.assertNotIn(b"crop_b64", data, f"candidate crop leaked in {p}")
                browser.close()
            stop.set()
            th.join(timeout=2)
            self.assertFalse((h.runtime / "object_select.json").exists(),
                             "selection request must be consumed")
            self.assertGreaterEqual(MockObjectModel.calls, 1)
        finally:
            h.stop()


class TestRealQwenStructuredOutputR1(unittest.TestCase):
    """Real-model checks. The live case is skipped unless EC_R1_VLM_URL is set."""

    def test_bounded_schema_and_token_budget_are_production_defaults(self):
        item = OBJECT_REVIEW_SCHEMA["properties"]["visible_evidence"]
        self.assertLessEqual(item["items"]["maxLength"], 12)
        self.assertLessEqual(item["maxItems"], 2)
        default_tokens = inspect.signature(call_vlm_bytes).parameters["max_tokens"].default
        self.assertGreaterEqual(default_tokens, 640)
        source = (ROOT / "src" / "object_review.py").read_text(encoding="utf-8")
        self.assertIn('"type": "json_schema"', source)
        self.assertIn('"name": "object_review"', source)
        self.assertIn("isinstance(image_bytes, list)", source)

    @unittest.skipUnless(os.environ.get("EC_R1_VLM_URL"),
                         "set EC_R1_VLM_URL to a real llama-server endpoint")
    @unittest.skipUnless((ROOT / "results/phase5_1_a4_r1/public_samples_manifest.json").is_file(),
                         "public image probe manifest is missing")
    def test_real_qwen_multimodal_response_is_structured_not_preset(self):
        url = os.environ["EC_R1_VLM_URL"]
        manifest = json.loads((ROOT / "results/phase5_1_a4_r1/public_samples_manifest.json")
                              .read_text(encoding="utf-8"))
        rec = next(r for r in manifest["records"] if r["object_class"] == "usb")
        image = (ROOT / rec["file"]).read_bytes()
        prompt = ('任务：复核手持物类别。只输出JSON：'
                  '{"track_id": 1, "label": "手机|U盘|钥匙|遥控器|耳机盒|其他|未知", '
                  '"visible_evidence": ["依据1", "依据2"], "cannot_distinguish": false}')
        raw = call_vlm_bytes(url, image, prompt, OBJECT_REVIEW_SYSTEM, timeout=90.0)
        parsed = parse_review_response(raw, expected_track_id=1)
        self.assertIn(parsed["label"],
                      {"手机", "U盘", "钥匙", "遥控器", "耳机盒", "其他", "未知"})
        self.assertTrue(parsed["visible_evidence"], "real model must return visible evidence")
        self.assertIsInstance(parsed["cannot_distinguish"], bool)
        # The answer is not a MockObjectModel preset: it comes from the HTTP response.
        self.assertNotIn("MockObjectModel", raw)


if __name__ == "__main__":
    unittest.main()
