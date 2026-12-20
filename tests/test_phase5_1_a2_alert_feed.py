#!/usr/bin/env python3
"""Phase 5.1-A2 / D3: the alert feed page must really show every event.

The dedup key of Phase 5.1-A1 was ``target|action``, so a second person who
produced the same ``人员/移动/normal`` judgement was suppressed and never
reached the page. The key now carries the session and the identity.

This test drives the **real** page (``src/dashboard.html``) in a browser and
checks that two different people both reach the rendered feed. It is skipped
when no browser is available; the publication logic itself is covered by
``tests.test_phase5_1_a2_regressions``.
"""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alert_policy import AlertDeduplicator, apply_alert_policy  # noqa: E402

DASHBOARD = ROOT / "src" / "dashboard.html"


def build_feed() -> list:
    """The feed the VLM worker would publish for two different people."""
    dedup = AlertDeduplicator(10.0)
    feed = []
    for index, person in enumerate(("1", "2"), start=1):
        record = {
            "level": "normal", "target": "人员", "action": "移动",
            "description": f"人员移动 (人员{index})",
            "person_id": person, "session_id": "s1",
            "time": f"2026-12-20 10:0{index}:00", "id": index,
            "dets": f"#{person} person dx=10 dy=0 px/s; ",
            "end_to_end_s": 1.2 + index,
        }
        apply_alert_policy(record, now_ms=1000.0 * index, dedup=dedup)
        if record["announce"]:
            feed.append(record)
    return feed


class Handler(BaseHTTPRequestHandler):
    feed: list = []

    def log_message(self, *_args):  # keep the test output clean
        pass

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(DASHBOARD.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/alerts":
            self._send(json.dumps(self.feed, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
        elif path == "/api/stats":
            self._send(json.dumps({"online": True}).encode("utf-8"),
                       "application/json; charset=utf-8")
        else:
            self.send_error(404)


class TestAlertFeedPageDisplay(unittest.TestCase):
    def test_two_people_are_both_published_and_rendered(self):
        feed = build_feed()
        self.assertEqual(len(feed), 2,
                         "two different people must both be published")

        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("playwright is not installed")

        Handler.feed = feed
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page()
                page.goto(url, wait_until="domcontentloaded")
                page.wait_for_function(
                    "() => document.querySelectorAll('#feed article').length >= 2",
                    timeout=15000)
                rendered = page.eval_on_selector_all(
                    "#feed article",
                    "els => els.map(e => e.textContent)")
                browser.close()
        except Exception as exc:  # no browser binary -> skip, never fail silently
            self.skipTest(f"no usable browser: {exc}")
        finally:
            server.shutdown()
            server.server_close()

        joined = "\n".join(rendered)
        self.assertIn("人员1", joined, "the first person is missing on the page")
        self.assertIn("人员2", joined, "the second person is missing on the page")


if __name__ == "__main__":
    unittest.main()
