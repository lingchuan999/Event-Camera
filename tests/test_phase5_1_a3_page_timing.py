#!/usr/bin/env python3
"""Phase 5.1-A3: measure fall latency to alerts.json AND to the official page.

The formal product page is ``netcam/web/watch.html``. The legacy
``src/dashboard.html`` is still checked for wording consistency, but it may
never stand in for the official page.

Two timings are recorded separately: a fall that reaches the JSON file but
never reaches the page is not a visible alert.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_phase5_1_a3_integration import QuietHTTPServer, WorkerHarness, track_rows  # noqa: E402

WATCH = ROOT / "netcam" / "web" / "watch.html"
PLAYER_JS = ROOT / "netcam" / "web" / "player.js"
DASHBOARD = ROOT / "src" / "dashboard.html"


class FeedHandler(BaseHTTPRequestHandler):
    runtime: Path
    stats_polls = 0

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
        if path in ("/api/v1/alerts", "/api/alerts"):
            try:
                data = json.loads((self.runtime / "alerts.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = []
            self._json(data)
        elif path == "/api/stats":
            self._json({"online": True, "fps": 25.0})
        elif path == "/api/v1/status":
            self._json({"camera": {"width": 1280, "height": 720, "state": "online",
                                   "source_fps": 60, "source_kind": "usb"},
                        "pipeline": {"ai_state": "online"}})
        elif path.startswith("/api/v1/stream/") or path == "/stream":
            # No video backend in this page-timing harness; the page must still
            # load and show alerts while the stream is unavailable.
            self._json({"error": "no stream in test harness"}, 503)
        elif path == "/static/player.js":
            self._send(PLAYER_JS.read_bytes(), "application/javascript; charset=utf-8")
        elif path == "/":
            self._send(WATCH.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(DASHBOARD.read_bytes(), "text/html; charset=utf-8")


def _evidence_path() -> Path:
    override = os.environ.get("A3_PAGE_TIMING_OUT")
    if override:
        p = Path(override)
    else:
        p = ROOT / "results" / "phase5_1_a3" / "retest_final" / "page_timing.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


class TestPageVisibilityTiming(unittest.TestCase):
    def _tmp(self, name):
        tmp = Path(tempfile.mkdtemp(prefix=f"ec_a3_{name}_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def _start_feed(self, runtime: Path):
        FeedHandler.runtime = runtime
        server = QuietHTTPServer(("127.0.0.1", 0), FeedHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_fall_is_visible_on_official_watch_page_within_three_seconds(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")

        h = WorkerHarness(self._tmp("page_timing"), fall_temporal=True)
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            base = self._start_feed(h.runtime)
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.goto(base + "/", wait_until="domcontentloaded")
                page.wait_for_function(
                    "() => document.querySelector('#alerts') !== null", timeout=10000)
                self.assertEqual(page.evaluate("window.__netcamWatch.page"), "watch.html")
                written = h.write_tracks(track_rows())
                file_t = None
                end = written + 3.0
                while time.monotonic() < end and file_t is None:
                    if any(a.get("source") == "fall_track_stream" for a in h.alerts()):
                        file_t = time.monotonic()
                    else:
                        time.sleep(0.02)
                page_t = None
                row_text = ""
                end = written + 3.0
                while time.monotonic() < end and page_t is None:
                    try:
                        row_text = page.eval_on_selector(
                            "#alerts", "e => e.textContent || ''")
                    except Exception:
                        row_text = ""
                    if "倒地" in row_text and "告警" in row_text:
                        page_t = time.monotonic()
                    else:
                        time.sleep(0.05)
                browser.close()
            alerts = [a for a in h.alerts() if a.get("source") == "fall_track_stream"]
            self.assertIsNotNone(file_t, "alerts.json was never updated")
            self.assertIsNotNone(page_t,
                                 f"the official watch.html never showed the fall; row={row_text!r}")
            self.assertEqual(len(alerts), 1, "exactly one fall alert is required")
            self.assertIn("告警", row_text, "the visible level must be 告警")
            self.assertNotIn("正常", row_text, "the row must not keep the raw normal wording")
            self.assertLessEqual(file_t - written, 3.0)
            self.assertLessEqual(page_t - written, 3.0)
            evidence = {
                "page": "netcam/web/watch.html",
                "track_written_monotonic": round(written, 3),
                "alerts_json_updated_monotonic": round(file_t, 3),
                "page_visible_monotonic": round(page_t, 3),
                "to_file_ms": round((file_t - written) * 1000.0, 2),
                "to_page_ms": round((page_t - written) * 1000.0, 2),
                "alert_count": len(alerts),
                "visible_row": row_text,
            }
            _evidence_path().write_text(json.dumps(evidence, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
            print(json.dumps(evidence, ensure_ascii=False))
        finally:
            h.stop()

    def test_raw_normal_upgraded_alert_uses_final_wording_on_both_pages(self):
        """Regression: raw VLM normal + temporal upgrade must render as 告警/倒地.

        Checked on the official watch.html and on the legacy dashboard.html.
        The raw judgement must remain intact in the API record's raw_vlm.
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")

        h = WorkerHarness(self._tmp("page_text"), fall_temporal=True,
                          answer={"target": "人", "action": "静止",
                                  "description": "人员静止", "level": "normal"})
        try:
            self.assertTrue(h.wait_ready(), "worker never became ready")
            base = self._start_feed(h.runtime)
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 1280, "height": 800})
                page.goto(base + "/", wait_until="domcontentloaded")
                page.wait_for_function(
                    "() => document.querySelector('#alerts') !== null", timeout=10000)
                h.write_tracks(track_rows())
                h.wait(lambda: bool(h.alerts()), timeout=3.5)
                h.write_trigger(pid=7, trigger_id=1, cy=0.8, h=0.15, w=0.52)
                h.wait(lambda: any(a.get("source") == "vlm" for a in h.alerts()), timeout=5.0)
                recs = [a for a in h.alerts() if a.get("source") == "vlm"]
                self.assertTrue(recs, "no VLM record published")
                rec = recs[0]
                self.assertEqual(rec.get("level"), "alert")
                self.assertEqual(rec.get("text"), rec.get("description"))
                self.assertIn("倒地", rec.get("description", ""))
                self.assertEqual(rec.get("raw_vlm", {}).get("level"), "normal")

                # Official page renders the final alert wording and level.
                page.wait_for_function(
                    "() => (document.querySelector('#alerts')?.textContent || '').includes('倒地')",
                    timeout=4000)
                watch_text = page.eval_on_selector("#alerts", "e => e.textContent || ''")
                self.assertIn("倒地", watch_text)
                self.assertIn("告警", watch_text)
                watch_level = page.eval_on_selector(
                    "#alerts .lv-alert", "e => e.textContent || ''")
                self.assertEqual(watch_level.strip(), "告警")

                # Legacy dashboard page agrees.
                page.goto(base + "/dashboard.html", wait_until="domcontentloaded")
                page.wait_for_function(
                    "() => (document.querySelector('#feed')?.textContent || '').includes('倒地')",
                    timeout=4000)
                feed_text = page.eval_on_selector("#feed", "e => e.textContent || ''")
                self.assertIn("倒地", feed_text)
                self.assertIn("告警", feed_text)
                self.assertNotIn("人员静止", feed_text)
                browser.close()
        finally:
            h.stop()


if __name__ == "__main__":
    unittest.main()
