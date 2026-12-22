"""Phase 5.0-R4 real-browser player smoke tests (optional Playwright/Chrome).

Verifies, in a real headless Chrome:
  * decoded pixel size mismatch against X-Frame-Width/Height is rejected with a
    dimension_mismatch client event and never counted as a displayed frame;
  * a corrupted JPEG is recorded as decode_error and not counted;
  * live side-by-side layout with a frozen left (colour) half while the right
    (event) half keeps changing is treated as frozen (duplicate visual) and does
    not advance displayedFrames;
  * a legally static SD/full-frame scene whose newly encoded JPEG bytes differ
    (subtle sensor noise) keeps counting valid draws (not misclassified frozen).

Run in an environment with Playwright + Chrome:
  .venv-r3/bin/python -B -m unittest tests.test_r4_browser -v
CI installs Playwright and its Chromium before this module.
"""
import base64
import io
import json
import os
import shutil
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PLAYER_JS = ROOT / "netcam" / "web" / "player.js"


def _browser_available():
    try:
        import playwright  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception as exc:
        return False, f"optional browser test deps missing: {exc}"
    if not (os.environ.get("NETCAM_CHROME") or shutil.which("google-chrome")
            or shutil.which("chromium") or shutil.which("chromium-browser")):
        # Playwright's own downloaded chromium may still work; let launch decide
        pass
    return True, ""


def _solid_jpeg(w, h, color):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=82)
    return buf.getvalue()


def _run_player_case(frames_spec, *, tier, wait_ms=2300, launch_extra=None):
    """Serve player.js + a synthetic multipart stream and return the player state."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    player_js = PLAYER_JS.read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/player.js"):
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Content-Length", str(len(player_js)))
                self.end_headers()
                self.wfile.write(player_js)
                return
            if self.path.startswith("/test.html"):
                html = (
                    "<!doctype html><canvas id='stage'></canvas>"
                    "<script src='/player.js'></script><script>"
                    "window.__events=[]; window.__telem=[]; window.__first=null;"
                    "const p = new VerifiablePlayer({canvas: document.getElementById('stage'),"
                    " url: '/s', tier: '" + tier + "',"
                    " clockProvider: () => ({offset_ms: 0, error_ms: 2}),"
                    " onFirstDisplay: d => { window.__first = d; },"
                    " onFrame: f => { window.__events.push(f); },"
                    " onTelemetry: (k, v) => { window.__telem.push({k:k, v:v}); }});"
                    "window.__player = p; p.start();"
                    "</script>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path.startswith("/s"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("X-Connection-Id", "con_0123456789abcdef")
                self.send_header("X-Terminal-Id", "T01")
                self.end_headers()
                for spec in frames_spec:
                    body = spec["body"]
                    hdr = ("--frame\r\nContent-Type: image/jpeg\r\n"
                           f"X-Frame-Seq: {spec['seq']}\r\nX-Frame-Fresh: 1\r\n"
                           f"X-Frame-Unix: {time.time():.6f}\r\n"
                           f"X-Stream-Tier: {tier}\r\n")
                    for k, v in spec.get("headers", {}).items():
                        hdr += f"{k}: {v}\r\n"
                    hdr += f"Content-Length: {len(body)}\r\n\r\n"
                    try:
                        self.wfile.write(hdr.encode() + body + b"\r\n")
                        self.wfile.flush()
                    except Exception:
                        return
                    time.sleep(spec.get("sleep", 0.18))
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    pw = browser = None
    try:
        pw = sync_playwright().start()
        exe = os.environ.get("NETCAM_CHROME") or shutil.which("google-chrome") or \
            shutil.which("chromium") or shutil.which("chromium-browser")
        kw = {"headless": True, "args": ["--no-sandbox"] + list(launch_extra or [])}
        if exe:
            kw["executable_path"] = exe
        browser = pw.chromium.launch(**kw)
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{port}/test.html", wait_until="domcontentloaded")
        page.wait_for_timeout(wait_ms)
        return page.evaluate("""() => {
          const p = window.__player;
          return {displayed: p.displayedFrames, decoded: p.decodedFrames,
                  received: p.receivedFrames, decodeErrors: p.decodeErrors,
                  dimensionMismatches: p.dimensionMismatches,
                  stallCount: p.stallCount, renderCallbacks: p.renderCallbacks,
                  events: window.__events, telem: window.__telem, first: window.__first};
        }""")
    finally:
        try:
            if browser:
                browser.close()
        except Exception:
            pass
        try:
            if pw:
                pw.stop()
        except Exception:
            pass
        srv.shutdown()
        srv.server_close()


class R4BrowserSmoke(unittest.TestCase):
    def setUp(self):
        ok, why = _browser_available()
        if not ok:
            self.skipTest(why)

    def test_dimension_mismatch_rejected_and_not_counted(self):
        img = _solid_jpeg(640, 360, (80, 120, 160))
        frames = [{"seq": i + 1, "body": img,
                   "headers": {"X-Frame-Width": "1280", "X-Frame-Height": "720",
                               "X-Layout": "single;source=1280x720"}} for i in range(3)]
        out = _run_player_case(frames, tier="raw", wait_ms=1400)
        self.assertEqual(out["displayed"], 0)
        self.assertGreaterEqual(out["dimensionMismatches"], 2)
        mm = [e for e in out["telem"] if e["k"] == "event"
              and e["v"].get("kind") == "dimension_mismatch"]
        self.assertGreaterEqual(len(mm), 2)

    def test_corrupted_jpeg_recorded_not_counted(self):
        good = _solid_jpeg(640, 360, (90, 140, 60))
        hdr = {"X-Frame-Width": "640", "X-Frame-Height": "360",
               "X-Layout": "single;scale=0.5;source=1280x720;out=640x360"}
        frames = [{"seq": 1, "body": good, "headers": hdr},
                  {"seq": 2, "body": b"NOT_JPEG" * 80, "headers": hdr},
                  {"seq": 3, "body": _solid_jpeg(640, 360, (200, 120, 30)), "headers": hdr}]
        out = _run_player_case(frames, tier="sd")
        self.assertEqual(out["displayed"], 2)
        self.assertEqual(out["decodeErrors"], 1)
        dec = [e for e in out["telem"] if e["k"] == "event"
               and e["v"].get("kind") == "decode_error"]
        self.assertEqual(len(dec), 1)
        self.assertEqual(dec[0]["v"].get("source_frame_seq"), 2)

    def test_live_right_half_motion_with_frozen_left_is_stale(self):
        base_left = _solid_jpeg(640, 360, (60, 90, 120))
        frames = []
        for i in range(4):
            im = Image_new(1280, 360, (20, 30, 40))
            im.paste(PIL_open(base_left), (0, 0))
            right = Image_new(640, 360, (240 if i % 2 else 20, 30, 200))
            im.paste(right, (640, 0))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            frames.append({"seq": 10 + i, "body": buf.getvalue(),
                           "headers": {"X-Frame-Width": "1280", "X-Frame-Height": "360",
                                       "X-Layout": "side_by_side;color=640x360;event=640x360;total=1280x360"}})
        out = _run_player_case(frames, tier="live")
        self.assertEqual(out["displayed"], 1)
        stale = [e for e in out["telem"] if e["k"] == "stale"]
        self.assertGreaterEqual(len(stale), 2)

    def test_legally_static_sd_scene_counts_new_encodings(self):
        hdr = {"X-Frame-Width": "640", "X-Frame-Height": "360",
               "X-Layout": "single;scale=0.5;source=1280x720;out=640x360"}
        # visually static scene; newly encoded bytes differ by a tiny sensor-noise shift
        frames = [{"seq": i + 1, "body": _solid_jpeg(640, 360, (60 + i, 90 + i, 120)),
                   "headers": hdr} for i in range(4)]
        out = _run_player_case(frames, tier="sd")
        self.assertEqual(out["displayed"], 4)
        self.assertEqual(out["stallCount"], 0)
        self.assertGreaterEqual(out["renderCallbacks"], 4)


def Image_new(w, h, c):
    from PIL import Image
    return Image.new("RGB", (w, h), c)


def PIL_open(data):
    from PIL import Image
    return Image.open(io.BytesIO(data))


if __name__ == "__main__":
    unittest.main()
