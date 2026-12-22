"""Phase 5.0-R2 browser-to-gateway link regression (task book M2).

The player and the acceptance page are plain JavaScript, so these tests drive the same
logic through a small Node-free harness: the record-building rules are re-implemented in
Python from the JS source and asserted against the gateway's R2 contract.

Covered: first display, visibility, decode failure, batch reporting, reconnect with a new
connection id, failed-retry retention, page exit and terminal state.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import JsonlLog  # noqa: E402
from netcam.evidence import EvidenceIntake, Rejected, TerminalRegistry  # noqa: E402

RUN = "run_0a1b2c3d4e5f6071"
SHA = "2e70fd9dd15edf838a6d3f020509da5d1ae48ebd"
GWC = "gwc_1122334455667788"

PLAYER_JS = ROOT / "netcam" / "web" / "player.js"
ACCEPT_HTML = ROOT / "netcam" / "web" / "accept.html"


class PlayerSourceTests(unittest.TestCase):
    """The JS must contain the behaviours the R2 contract depends on."""

    def setUp(self):
        self.src = PLAYER_JS.read_text(encoding="utf-8")
        self.page = ACCEPT_HTML.read_text(encoding="utf-8")

    def test_client_seq_is_incremented_not_reused(self):
        self.assertIn("++this.clientSeq", self.src)
        self.assertIn("++player.clientSeq", self.page)

    def test_frame_counts_only_after_canvas_commit(self):
        # drawImage must precede the displayedFrames increment.
        draw = self.src.index("ctx.drawImage(bitmap, 0, 0)")
        count = self.src.index("this.displayedFrames++")
        self.assertLess(draw, count, "a frame must be painted before it is counted")

    def test_frame_is_decoded_before_display(self):
        self.assertIn("createImageBitmap", self.src)
        decode = self.src.index("createImageBitmap(blob)")
        draw = self.src.index("ctx.drawImage(bitmap, 0, 0)")
        self.assertLess(decode, draw)

    def test_source_seq_is_read_from_the_frame_header(self):
        self.assertIn("x-frame-seq", self.src)
        self.assertIn("x-frame-fresh", self.src)

    def test_e2e_latency_is_not_fabricated(self):
        """R3/R4: e2e is filled only from a live clockProvider calibration, never a constant."""
        self.assertIn("clockProvider", self.src)
        self.assertIn("rec.e2e_latency_ms = e2e", self.src)
        self.assertIn("rec.client_display_unix + cal.offset_ms / 1000 -", self.src)
        self.assertNotIn("120.0 + i", self.src)
        # e2e fields stay absent when no calibration provider is configured.
        gate = self.src.index("if (!this.clockProvider || !Number.isFinite(rec.source_publish_unix)")
        assign = self.src.index("rec.e2e_latency_ms = e2e")
        self.assertLess(gate, assign)

    def test_unmeasurable_latency_is_dropped_not_clamped(self):
        """R4: a broken cross-machine reference must never be published as a 0 ms latency.

        Clamping a physically impossible negative publish->draw delta to 0 would
        contradict the raw timestamps the value is derived from, so such a sample
        is marked unusable and dropped by the telemetry instead.
        """
        self.assertIn("latency_usable = false", self.src)
        self.assertIn("clock_reference_negative_delta", self.src)
        self.assertNotIn("Math.max(0, e2e)", self.src)
        self.assertNotIn("Math.max(0, (gw(stage.draw_unix) - pub) * 1000)", self.src)

    def test_decode_failure_is_reported_not_swallowed(self):
        self.assertIn("decode_error", self.src)

    def test_visibility_is_tracked(self):
        self.assertIn("document.visibilityState", self.src)
        self.assertIn("visibility_change", self.page)

    def test_page_exit_sends_a_terminal_state(self):
        self.assertIn("pagehide", self.page)
        self.assertIn("sendBeacon", self.page)
        self.assertIn("page_unload", self.page)

    def test_failed_report_is_retained_for_retry(self):
        self.assertIn("player.pending = batch.concat(player.pending)", self.page)

    def test_manual_refresh_is_not_silently_absorbed(self):
        # The player must not hide a refresh; the gateway cuts the interval on it.
        self.assertIn("manual_refresh", self.src)

    def test_heartbeat_interval_is_one_second(self):
        self.assertIn("HEARTBEAT_INTERVAL_MS = 1000", self.src)


class BrowserLinkTests(unittest.TestCase):
    """Drive the gateway with records shaped exactly like the player's output."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r2link-")
        base = Path(self.tmp.name)
        self.log_path = base / "client_sessions.jsonl"
        self.registry = TerminalRegistry(base / "terminals.json",
                                         JsonlLog(base / "test_registry.jsonl"),
                                         RUN, SHA, "simulated", GWC)
        self.log = JsonlLog(self.log_path)
        self.reject_log = JsonlLog(base / "test_rejects.jsonl")
        self.intake = EvidenceIntake(self.registry, self.log, self.reject_log,
                                     RUN, SHA, "simulated", GWC)

    def tearDown(self):
        self.tmp.cleanup()

    def open_conn(self, tid="T01", session="ses_a"):
        return self.intake.open_connection(session, tid)

    def records(self):
        if not self.log_path.is_file():
            return []
        return [json.loads(l) for l in
                self.log_path.read_text(encoding="utf-8").splitlines() if l]

    # -- player-shaped record builders ------------------------------------
    @staticmethod
    def first_display(seq, source_seq, latency_ms=5000.0):
        return {"event": "client_first_display", "client_seq": seq,
                "client_request_start_mono_ms": 1200.0,
                "client_first_display_mono_ms": 1200.0 + latency_ms,
                "first_display_latency_ms": latency_ms,
                "source_frame_seq": source_seq, "frame_fresh": True, "visible": True}

    @staticmethod
    def heartbeat(seq, source_seq, shown, network="unknown", visible=True, fresh=True):
        return {"event": "playback_heartbeat", "client_seq": seq,
                "client_mono_ms": 1000.0 + seq * 1000.0,
                "source_frame_seq": source_seq, "visible": visible,
                "frame_fresh": fresh, "displayed_frames": shown,
                "stall_count": 0, "stall_ms": 0, "network_kind": network}

    @staticmethod
    def sample(seq, index, source_seq):
        return {"event": "latency_sample", "client_seq": seq, "sample_index": index,
                "source_frame_seq": source_seq, "client_display_mono_ms": 1000.0 + seq,
                "visible": True, "frame_fresh": True}

    @staticmethod
    def event(seq, kind, source_seq, detail=""):
        return {"event": "client_event", "client_seq": seq,
                "client_mono_ms": 1000.0 + seq, "source_frame_seq": source_seq,
                "kind": kind, "detail": detail, "visible": True,
                "network_kind": "unknown"}

    # -- tests -------------------------------------------------------------
    def test_first_display_is_linked_to_the_same_displayed_frame(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01",
                           [self.first_display(1, 95700),
                            self.heartbeat(2, 95700, 1)])
        rows = self.records()
        first = [r for r in rows if r["event"] == "client_first_display"][0]
        hb = [r for r in rows if r["event"] == "playback_heartbeat"][0]
        self.assertEqual(first["source_frame_seq"], hb["source_frame_seq"],
                         "the first-display record must point at the frame actually shown")
        self.assertEqual(first["connection_id"], hb["connection_id"])

    def test_visibility_change_cuts_the_evidence(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01", [
            self.heartbeat(1, 100, 1),
            self.event(2, "visibility_change", 110, "visible_to_hidden"),
            self.heartbeat(3, 120, 2, visible=False),
        ])
        rows = self.records()
        self.assertTrue(any(r["event"] == "client_event"
                            and r["kind"] == "visibility_change" for r in rows))
        hidden = [r for r in rows if r["event"] == "playback_heartbeat"
                  and r["visible"] is False]
        self.assertEqual(len(hidden), 1, "an invisible heartbeat must be recorded as such")

    def test_decode_failure_is_recorded(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01",
                           [self.event(1, "decode_error", 100, "bad jpeg")])
        row = self.records()[-1]
        self.assertEqual(row["kind"], "decode_error")

    def test_batch_reporting_keeps_sequence_across_batches(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01",
                           [self.heartbeat(1, 100, 1), self.heartbeat(2, 110, 2)])
        self.intake.report("ses_a", "T01", cid, "T01",
                           [self.heartbeat(3, 120, 3), self.heartbeat(4, 130, 4)])
        seqs = [r["client_seq"] for r in self.records()]
        self.assertEqual(seqs, [1, 2, 3, 4])

    def test_reconnect_uses_a_new_connection_and_restarts_the_sequence(self):
        first = self.open_conn()
        self.intake.report("ses_a", "T01", first, "T01", [self.heartbeat(1, 100, 1)])
        self.intake.close_connection(first)
        second = self.open_conn()
        self.assertNotEqual(first, second)
        # A new connection is a new evidence stream: the sequence starts at 1 again.
        self.intake.report("ses_a", "T01", second, "T01", [self.heartbeat(1, 200, 1)])
        rows = self.records()
        by_conn = {}
        for r in rows:
            by_conn.setdefault(r["connection_id"], []).append(r["client_seq"])
        self.assertEqual(by_conn[first], [1])
        self.assertEqual(by_conn[second], [1])

    def test_reconnect_cannot_continue_the_old_sequence(self):
        first = self.open_conn()
        self.intake.report("ses_a", "T01", first, "T01", [self.heartbeat(1, 100, 1)])
        self.intake.close_connection(first)
        second = self.open_conn()
        with self.assertRaises(Rejected):
            # Continuing the old numbering on a new connection would splice two runs.
            self.intake.report("ses_a", "T01", second, "T01", [self.heartbeat(2, 200, 2)])

    def test_stale_frame_after_offline_is_recorded(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01", [
            self.heartbeat(1, 500, 10, fresh=True),
            self.heartbeat(2, 500, 10, fresh=False),
        ])
        rows = self.records()
        self.assertEqual(rows[1]["source_frame_seq"], 500)
        self.assertFalse(rows[1]["frame_fresh"])

    def test_page_exit_terminal_state(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01", [self.heartbeat(1, 100, 1)])
        self.intake.session_end("ses_a", "T01", cid, "T01", "page_unload",
                                10, 0, 0, 5000.0)
        row = self.records()[-1]
        self.assertEqual(row["event"], "session_end")
        self.assertEqual(row["reason"], "page_unload")

    def test_missing_terminal_state_is_not_fabricated(self):
        cid = self.open_conn()
        self.intake.report("ses_a", "T01", cid, "T01", [self.heartbeat(1, 100, 1)])
        self.assertFalse(any(r["event"] == "session_end" for r in self.records()))
        state = self.intake.connection_state(cid)
        self.assertFalse(state["saw_end"], "a terminal state must not appear on its own")

    def test_latency_samples_are_spread_over_distinct_frames(self):
        cid = self.open_conn()
        batch = [self.first_display(1, 100)]
        for i in range(20):
            batch.append(self.sample(2 + i, i + 1, 200 + i * 25))
        self.intake.report("ses_a", "T01", cid, "T01", batch)
        rows = [r for r in self.records() if r["event"] == "latency_sample"]
        frames = [r["source_frame_seq"] for r in rows]
        self.assertEqual(len(frames), 20)
        self.assertEqual(len(set(frames)), 20, "each sample must use a distinct source frame")


if __name__ == "__main__":
    unittest.main()
