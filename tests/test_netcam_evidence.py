"""Phase 5.0-R1 client evidence tests (INTERFACE-R1.md).

Task book M2 item 4 requires coverage of: real field writes, re-login de-duplication,
unknown network, expired session, duplicate reports, offline stale frames, timing
anomalies and an authorisation regression.
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import JsonlLog  # noqa: E402
from netcam.evidence import (  # noqa: E402
    HEARTBEAT_MAX_GAP_MS,
    MAX_RECORDS_PER_BATCH,
    SCHEMA_REVISION,
    EvidenceIntake,
    Rejected,
    TerminalRegistry,
    new_clock_id,
)

RUN = "run_0a1b2c3d4e5f6071"
SHA = "f6349d5c07ccbafcae97c0e1c297acae3226a9d6"
GWC = "gwc_1122334455667788"


class EvidenceFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="evidence-")
        base = Path(self.tmp.name)
        self.log_path = base / "client_sessions.jsonl"
        self.reject_path = base / "test_rejects.jsonl"
        self.registry_log = JsonlLog(base / "test_registry.jsonl")
        self.log = JsonlLog(self.log_path)
        self.reject_log = JsonlLog(self.reject_path)
        self.registry = TerminalRegistry(base / "terminals.json", self.registry_log,
                                         RUN, SHA, "real", GWC)
        self.intake = EvidenceIntake(self.registry, self.log, self.reject_log,
                                     RUN, SHA, "real", GWC)

    def tearDown(self):
        self.tmp.cleanup()

    def register(self, tid="T01", kind="desktop", network="lan",
                 method="operator_photo_and_serial"):
        return self.registry.register(tid, kind, network, method,
                                      f"evidence/{tid}.jpg", 1797609900.0, "admin1")

    def enroll(self, tid="T01", session="ses_a"):
        code = self.register(tid)["terminal_code"]
        self.assertTrue(self.registry.verify_code(tid, code))
        return tid

    def open_conn(self, tid="T01", session="ses_a"):
        return self.intake.open_connection(session, tid)

    def records(self):
        if not self.log_path.is_file():
            return []
        return [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines() if l]

    def rejects(self):
        if not self.reject_path.is_file():
            return []
        return [json.loads(l) for l in
                self.reject_path.read_text(encoding="utf-8").splitlines() if l]


class RegistryTests(EvidenceFixture):
    def test_register_returns_code_once_and_never_logs_it(self):
        result = self.register()
        self.assertTrue(result["terminal_code"])
        text = (Path(self.tmp.name) / "test_registry.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(result["terminal_code"], text)

    def test_unverified_terminal_does_not_count_as_device(self):
        result = self.registry.register("T09", "mobile", "cellular", "none",
                                        None, None, "admin1")
        self.assertFalse(result["counts_as_device"])

    def test_verified_terminal_counts_as_device(self):
        self.assertTrue(self.register()["counts_as_device"])

    def test_registry_is_frozen_against_re_registration(self):
        self.register()
        with self.assertRaises(Rejected) as ctx:
            self.register()
        self.assertEqual(ctx.exception.status, 409)

    def test_invalid_terminal_id_rejected(self):
        with self.assertRaises(Rejected):
            self.registry.register("X01", "desktop", "lan", "none", None, None, "admin1")

    def test_verification_ref_must_be_null_when_unverified(self):
        with self.assertRaises(Rejected):
            self.registry.register("T05", "desktop", "lan", "none",
                                   "evidence/x.jpg", None, "admin1")

    def test_wrong_code_rejected(self):
        self.register()
        self.assertFalse(self.registry.verify_code("T01", "not-the-code"))

    def test_list_public_never_exposes_code_hash(self):
        self.register()
        for entry in self.registry.list_public():
            self.assertNotIn("code_hash", entry)


class RealFieldWriteTests(EvidenceFixture):
    def test_all_record_types_are_written_with_correlation_fields(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        batch = [
            {"event": "client_first_display", "client_seq": 1,
             "client_request_start_mono_ms": 1200.0,
             "client_first_display_mono_ms": 6200.0,
             "first_display_latency_ms": 5000.0,
             "source_frame_seq": 100, "frame_fresh": True, "visible": True},
            {"event": "playback_heartbeat", "client_seq": 2, "client_mono_ms": 6300.0,
             "source_frame_seq": 125, "visible": True, "frame_fresh": True,
             "displayed_frames": 25, "stall_count": 0, "stall_ms": 0,
             "network_kind": "cellular"},
            {"event": "latency_sample", "client_seq": 3, "sample_index": 1,
             "source_frame_seq": 130, "source_publish_unix": 1797610101.0,
             "client_display_mono_ms": 6410.0, "client_display_unix": 1797610101.1,
             "clock_offset_ms": -12.5, "clock_error_ms": 18.0,
             "proxy_latency_ms": 41.2, "e2e_latency_ms": 118.0,
             "e2e_basis": "calibrated_clock", "e2e_error_ms": 18.0,
             "visible": True, "frame_fresh": True, "network_kind": "cellular"},
            {"event": "client_event", "client_seq": 4, "client_mono_ms": 6500.0,
             "source_frame_seq": 135, "kind": "network_change",
             "detail": "wifi_to_cellular", "network_kind": "cellular", "visible": True},
        ]
        accepted = self.intake.report("ses_a", tid, cid, tid, batch)
        self.assertEqual(accepted, 4)
        rows = self.records()
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["schema_revision"], SCHEMA_REVISION)
            self.assertEqual(row["run_id"], RUN)
            self.assertEqual(row["candidate_sha"], SHA)
            self.assertEqual(row["scenario"], "real")
            self.assertEqual(row["gateway_clock_id"], GWC)
            self.assertEqual(row["terminal_id"], tid)
            self.assertEqual(row["connection_id"], cid)
            self.assertIn("ts_unix", row)
            self.assertIn("ts_mono", row)

    def test_client_cannot_override_server_owned_fields(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [
            {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
             "source_frame_seq": 1, "visible": True, "frame_fresh": True,
             "displayed_frames": 1, "stall_count": 0, "stall_ms": 0,
             "run_id": "run_attacker", "terminal_id": "T99",
             "connection_id": "con_0000000000000000",
             "schema_revision": "v1", "gateway_clock_id": "gwc_deadbeefdeadbeef"}])
        row = self.records()[-1]
        self.assertEqual(row["run_id"], RUN)
        self.assertEqual(row["terminal_id"], tid)
        self.assertEqual(row["connection_id"], cid)
        self.assertEqual(row["schema_revision"], SCHEMA_REVISION)
        self.assertEqual(row["gateway_clock_id"], GWC)

    def test_session_end_is_written(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.session_end("ses_a", tid, cid, tid, "client_closed",
                                44980, 3, 1450, 1800000.0)
        row = self.records()[-1]
        self.assertEqual(row["event"], "session_end")
        self.assertEqual(row["reason"], "client_closed")
        self.assertEqual(row["displayed_frames"], 44980)
        self.assertEqual(row["connection_id"], cid)


class AuthRegressionTests(EvidenceFixture):
    def test_unenrolled_session_cannot_report(self):
        cid = self.intake.open_connection("ses_a", "")
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", "", cid, "T01", [
                {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                 "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}])
        self.assertEqual(ctx.exception.status, 409)

    def test_cross_device_impersonation_rejected(self):
        """A session enrolled as T01 must not be able to speak for T02."""
        self.enroll("T01")
        self.register("T02", "desktop", "wifi")
        cid = self.open_conn("T01")
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", "T01", cid, "T02", [
                {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                 "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}])
        self.assertEqual(ctx.exception.status, 409)
        self.assertTrue(any(r["reason"] == "terminal_mismatch" for r in self.rejects()))

    def test_connection_of_another_session_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid, session="ses_a")
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_b", tid, cid, tid, [
                {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                 "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}])
        self.assertEqual(ctx.exception.status, 409)

    def test_unknown_connection_rejected(self):
        tid = self.enroll()
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, "con_" + "0" * 16, tid, [
                {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                 "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}])
        self.assertEqual(ctx.exception.status, 409)

    def test_report_after_connection_closed_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.close_connection(cid)
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, cid, tid, [
                {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                 "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}])
        self.assertEqual(ctx.exception.status, 410)

    def test_second_connection_for_same_terminal_rejected(self):
        """One device with three tabs must not pose as three devices."""
        tid = self.enroll()
        self.open_conn(tid)
        with self.assertRaises(Rejected) as ctx:
            self.open_conn(tid)
        self.assertEqual(ctx.exception.status, 409)

    def test_terminal_can_reconnect_after_close(self):
        tid = self.enroll()
        first = self.open_conn(tid)
        self.intake.close_connection(first)
        second = self.open_conn(tid)
        self.assertNotEqual(first, second)


class DuplicateAndOrderTests(EvidenceFixture):
    def _hb(self, seq, source_seq=1):
        return {"event": "playback_heartbeat", "client_seq": seq,
                "client_mono_ms": float(seq) * 1000.0, "source_frame_seq": source_seq,
                "visible": True, "frame_fresh": True, "displayed_frames": seq,
                "stall_count": 0, "stall_ms": 0}

    def test_duplicate_client_seq_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [self._hb(1)])
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, cid, tid, [self._hb(1)])
        self.assertEqual(ctx.exception.status, 400)
        self.assertTrue(any(r["reason"] == "client_seq_not_increasing"
                            for r in self.rejects()))

    def test_out_of_order_client_seq_rejected(self):
        """R2 requires a contiguous sequence, so both a rollback and a gap are refused."""
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [self._hb(1), self._hb(2),
                                                    self._hb(3), self._hb(4), self._hb(5)])
        for bad in (3, 4, 5, 7):
            with self.subTest(seq=bad):
                with self.assertRaises(Rejected):
                    self.intake.report("ses_a", tid, cid, tid, [self._hb(bad)])

    def test_whole_batch_rejected_on_one_bad_record(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(1), self._hb(2), self._hb(2)])
        # Nothing from the rejected batch may be written.
        self.assertEqual(self.records(), [])

    def test_contiguous_batches_accepted(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [self._hb(1), self._hb(2)])
        self.intake.report("ses_a", tid, cid, tid, [self._hb(3)])
        self.assertEqual(len(self.records()), 3)

    def test_batch_size_limit(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        batch = [self._hb(i + 1) for i in range(MAX_RECORDS_PER_BATCH + 1)]
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, cid, tid, batch)
        self.assertEqual(ctx.exception.status, 413)


class DataQualityTests(EvidenceFixture):
    def _hb(self, **kw):
        base = {"event": "playback_heartbeat", "client_seq": 1, "client_mono_ms": 1000.0,
                "source_frame_seq": 1, "visible": True, "frame_fresh": True,
                "displayed_frames": 1, "stall_count": 0, "stall_ms": 0}
        base.update(kw)
        return base

    def test_negative_source_frame_seq_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(source_frame_seq=-5)])
        self.assertEqual(ctx.exception.status, 400)

    def test_nan_value_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(client_mono_ms=float("nan"))])

    def test_infinite_value_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(stall_ms=float("inf"))])

    def test_negative_latency_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(proxy_latency_ms=-1.0)])

    def test_e2e_without_basis_rejected(self):
        """A latency with no stated basis cannot be attributed to a real measurement."""
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", tid, cid, tid, [{
                "event": "latency_sample", "client_seq": 1, "sample_index": 1,
                "source_frame_seq": 1, "client_display_mono_ms": 1.0,
                "visible": True, "frame_fresh": True,
                "e2e_latency_ms": 100.0, "e2e_basis": None}])
        self.assertEqual(ctx.exception.status, 400)

    def test_e2e_without_error_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid, [{
                "event": "latency_sample", "client_seq": 1, "sample_index": 1,
                "source_frame_seq": 1, "client_display_mono_ms": 1.0,
                "visible": True, "frame_fresh": True,
                "e2e_latency_ms": 100.0, "e2e_basis": "calibrated_clock"}])

    def test_e2e_may_be_absent(self):
        """No comparable source clock means the automatic field stays empty."""
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [{
            "event": "latency_sample", "client_seq": 1, "sample_index": 1,
            "source_frame_seq": 1, "client_display_mono_ms": 1.0,
            "proxy_latency_ms": 41.2, "visible": True, "frame_fresh": True}])
        row = self.records()[-1]
        self.assertNotIn("e2e_latency_ms", row)
        self.assertEqual(row["proxy_latency_ms"], 41.2)

    def test_first_display_requires_its_fields(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid, [
                {"event": "client_first_display", "client_seq": 1,
                 "source_frame_seq": 1, "visible": True, "frame_fresh": True}])

    def test_unknown_network_kind_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid,
                               [self._hb(network_kind="5g")])

    def test_unknown_network_is_allowed(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [self._hb(network_kind="unknown")])
        self.assertEqual(self.records()[-1]["network_kind"], "unknown")

    def test_invalid_client_event_kind_rejected(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", tid, cid, tid, [
                {"event": "client_event", "client_seq": 1, "client_mono_ms": 1.0,
                 "source_frame_seq": 1, "kind": "something_else"}])

    def test_manual_refresh_is_recorded(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [
            {"event": "client_event", "client_seq": 1, "client_mono_ms": 1.0,
             "source_frame_seq": 1, "kind": "manual_refresh", "visible": True}])
        self.assertEqual(self.records()[-1]["kind"], "manual_refresh")

    def test_offline_stale_frame_is_recorded_not_dropped(self):
        """A repeated old frame must be visible in the evidence, not silently dropped."""
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid, [
            self._hb(client_seq=1, source_frame_seq=500, frame_fresh=True),
            self._hb(client_seq=2, source_frame_seq=500, frame_fresh=False,
                     displayed_frames=1)])
        rows = self.records()
        self.assertEqual(rows[1]["source_frame_seq"], 500)
        self.assertFalse(rows[1]["frame_fresh"])

    def test_invisible_page_is_recorded(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        self.intake.report("ses_a", tid, cid, tid,
                           [self._hb(client_seq=1, visible=False)])
        self.assertFalse(self.records()[-1]["visible"])


class RateLimitTests(EvidenceFixture):
    def test_rate_limit_enforced(self):
        tid = self.enroll()
        cid = self.open_conn(tid)
        hits = 0
        with self.assertRaises(Rejected) as ctx:
            for i in range(60):
                batch = [{"event": "playback_heartbeat", "client_seq": i + 1,
                          "client_mono_ms": float(i), "source_frame_seq": i,
                          "visible": True, "frame_fresh": True, "displayed_frames": i,
                          "stall_count": 0, "stall_ms": 0}]
                self.intake.report("ses_a", tid, cid, tid, batch)
                hits += 1
        self.assertEqual(ctx.exception.status, 429)
        self.assertLessEqual(hits, 25)


class ConstantsTests(unittest.TestCase):
    def test_heartbeat_gap_is_the_documented_test_design_value(self):
        self.assertEqual(HEARTBEAT_MAX_GAP_MS, 3000.0)

    def test_schema_revision(self):
        self.assertEqual(SCHEMA_REVISION, "p50r2")

    def test_clock_id_changes_per_process(self):
        a, b = new_clock_id(), new_clock_id()
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("gwc_"))


if __name__ == "__main__":
    unittest.main()
