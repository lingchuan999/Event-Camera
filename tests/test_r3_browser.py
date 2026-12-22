"""Phase 5.0-R3 browser smoke tests (static checks + optional real Chrome smoke).

The real-browser case needs Playwright + Pillow + google-chrome. Locally run with:
  .venv-r3/bin/python -m unittest tests.test_r3_browser -v
In environments without those optional browser-test dependencies (e.g. plain CI),
that case is skipped with an explicit dependency message; static checks always run.
"""
import base64
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLAYER_JS = ROOT / "netcam" / "web" / "player.js"
ACCEPT_HTML = ROOT / "netcam" / "web" / "accept.html"


class R3StaticChecks(unittest.TestCase):
    def setUp(self):
        self.src = PLAYER_JS.read_text(encoding="utf-8")
        self.page = ACCEPT_HTML.read_text(encoding="utf-8")

    def test_clock_calibration_is_real_round_trip(self):
        self.assertIn("/api/v1/test/clock-sync", self.page)
        self.assertIn("async function syncClock", self.page)
        self.assertIn("offset_ms", self.page)
        self.assertIn("server_recv_unix", self.page)
        self.assertIn("drift_rate_ms_per_s", self.page)
        # calibration is wired into samples via provider, not fixed numbers
        self.assertIn("clockProvider: clockProvider", self.page)
        self.assertIn("this._attachCalibratedE2e(rec)", self.src)

    def test_frozen_visual_detection_present(self):
        self.assertIn("_visualHash()", self.src)
        self.assertIn("duplicateVisual", self.src)
        self.assertIn("!duplicateVisual", self.src)
        self.assertIn("(!effectiveFresh)", self.src)
        self.assertIn("frame_fresh: recent", self.src)

    def test_explicit_sample_hook_for_pixel_evidence(self):
        self.assertIn("sampleNow()", self.src)
        self.assertIn("lastValidSourceSeq", self.src)

    def test_manual_refresh_not_emitted_on_initial_start(self):
        # clicking Start begins a run; it must not self-report a manual refresh
        self.assertNotIn("setTimeout(() => { if (player) player.noteManualRefresh", self.page)

    def test_reconnect_timers_reference_current_player(self):
        self.assertIn("reconnectTimer = setTimeout", self.page)
        self.assertIn("if (!player || player.stopped) return;", self.page)
        self.assertIn("if (player && !player.stopped) flushFor(player, null)", self.page)

    def test_pagehide_does_not_double_end_after_stop(self):
        self.assertIn("!player || !player.connectionId || player.stopped", self.page)


def _browser_deps():
    if not shutil.which("google-chrome"):
        return False, "google-chrome not installed"
    try:
        import playwright  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception as exc:
        return False, f"optional deps missing: {exc}"
    return True, ""


class R3RealBrowserSmoke(unittest.TestCase):
    def test_decode_draw_freeze_corrupt_and_calibrated_sample(self):
        ok, why = _browser_deps()
        if not ok:
            self.skipTest("real-browser smoke skipped: " + why)
        from PIL import Image
        from playwright.sync_api import sync_playwright

        def jpeg(color):
            im = Image.new("RGB", (640, 360), color)
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=80)
            return buf.getvalue()

        img_a, img_b = jpeg((200, 30, 30)), jpeg((30, 200, 30))
        frames = [
            (1, img_a, 1),                       # normal frame 1
            (2, img_a, 1),                       # repeated identical picture (frozen) -> not counted
            (3, b"BROKEN_JPEG" * 50, 1),         # corrupted image -> decode_error, not counted
            (4, img_b, 1),                       # normal frame 2
        ]

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                if self.path.startswith("/player.js"):
                    body = PLAYER_JS.read_bytes()
                    self.send_response(200); self.send_header("Content-Type", "application/javascript")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                if self.path.startswith("/smoke.html"):
                    body = b"""<!doctype html><canvas id="stage"></canvas><script src="/player.js"></script>
<script>
window.__first=null; window.__frames=[];
const p = new VerifiablePlayer({canvas: document.getElementById('stage'), url: '/stream',
  clockProvider: () => ({offset_ms: 0, error_ms: 5}),
  onFirstDisplay: d => { window.__first = d; },
  onFrame: f => { window.__frames.push(f); }});
window.__player = p; p.start();
</script>"""
                    self.send_response(200); self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("X-Connection-Id", "con_0123456789abcdef")
                    self.send_header("X-Terminal-Id", "T01")
                    self.end_headers()
                    for seq, body, fresh in frames:
                        head = (f"--frame\r\nContent-Type: image/jpeg\r\nX-Frame-Seq: {seq}\r\n"
                                f"X-Frame-Fresh: {fresh}\r\nX-Frame-Unix: {time.time():.6f}\r\n"
                                f"Content-Length: {len(body)}\r\n\r\n").encode()
                        try:
                            self.wfile.write(head + body + b"\r\n"); self.wfile.flush()
                        except Exception:
                            return
                        time.sleep(0.2)
                    return
                self.send_response(404); self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        pw = None
        browser = None
        try:
            pw = sync_playwright().start()
            browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome",
                                         headless=True, args=["--no-sandbox"])
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}/smoke.html", wait_until="domcontentloaded")
            page.wait_for_timeout(1800)
            out = page.evaluate("""() => { const rec = window.__player.sampleNow();
                return {shown: window.__player.displayedFrames, sampled: rec,
                        samples: window.__player.samples, pending: window.__player.pending,
                        first: window.__first, frames: window.__frames}; }""")
            self.assertEqual(out["shown"], 2, out)  # only seq 1 and seq 4 counted
            self.assertIsNotNone(out["first"])
            self.assertEqual(out["first"]["source_frame_seq"], 1)
            dec = [r for r in out["pending"] if r.get("event") == "client_event"
                   and r.get("kind") == "decode_error"]
            self.assertEqual(len(dec), 1, out["pending"])
            self.assertEqual(dec[0]["source_frame_seq"], 3)
            samples = [r for r in out["pending"] if r.get("event") == "latency_sample"]
            self.assertEqual(len(samples), 1, out)
            self.assertEqual(samples[0]["source_frame_seq"], 4)
            for s in samples:
                self.assertEqual(s.get("e2e_basis"), "calibrated_clock")
                self.assertEqual(s.get("e2e_error_ms"), 5)
                self.assertGreaterEqual(s.get("e2e_latency_ms"), 0)
        finally:
            try:
                if browser: browser.close()
            except Exception: pass
            try:
                if pw: pw.stop()
            except Exception: pass
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
