"""Phase 5.0-R2 regression: reproduce the two defects found by the Codex review.

Written BEFORE the fix, so each test must fail against the R1 code and pass after it.

D1  offline e2e import only recorded the sample COUNT
    `netcam/gateway.py` emitted `samples=len(samples)`, discarding every per-frame value,
    error bound, source frame sequence and evidence reference. A verifier could therefore
    never read an actual latency, and a "20 samples" claim was unfalsifiable.

D2  client_seq was optional
    `netcam/evidence.py` only validated client_seq when it was present, so a client could
    omit the sequence entirely and still produce records that looked continuous. The R2
    contract requires a strictly increasing positive integer on every client record.

D3  required correlation fields were not enforced on every record type
    A record could be written without the fields a verifier needs to attribute it.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import JsonlLog  # noqa: E402
from netcam.evidence import (  # noqa: E402
    EvidenceIntake,
    Rejected,
    TerminalRegistry,
)

RUN = "run_0a1b2c3d4e5f6071"
SHA = "2e70fd9dd15edf838a6d3f020509da5d1ae48ebd"
GWC = "gwc_1122334455667788"

CLIENT_EVENTS = ("client_first_display", "playback_heartbeat",
                 "latency_sample", "client_event")


class R2Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r2-")
        base = Path(self.tmp.name)
        self.log_path = base / "client_sessions.jsonl"
        self.reject_path = base / "test_rejects.jsonl"
        self.registry = TerminalRegistry(base / "terminals.json",
                                         JsonlLog(base / "test_registry.jsonl"),
                                         RUN, SHA, "simulated", GWC)
        self.log = JsonlLog(self.log_path)
        self.reject_log = JsonlLog(self.reject_path)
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

    def rejects(self):
        if not self.reject_path.is_file():
            return []
        return [json.loads(l) for l in
                self.reject_path.read_text(encoding="utf-8").splitlines() if l]

    @staticmethod
    def hb(seq, **kw):
        """Build a heartbeat. `seq` may be None when the test is about a missing sequence."""
        numeric = seq if isinstance(seq, int) and not isinstance(seq, bool) else 1
        base = {"event": "playback_heartbeat", "client_mono_ms": float(numeric) * 1000.0,
                "source_frame_seq": numeric * 10, "visible": True, "frame_fresh": True,
                "displayed_frames": numeric, "stall_count": 0, "stall_ms": 0}
        if seq is not None:
            base["client_seq"] = seq
        base.update(kw)
        return base


class D2ClientSeqMandatoryTests(R2Fixture):
    """client_seq must be present, a positive int, and strictly increasing."""

    def test_missing_client_seq_is_rejected(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected) as ctx:
            self.intake.report("ses_a", "T01", tid, "T01", [self.hb(None)])
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(self.records(), [])

    def test_missing_client_seq_rejected_for_every_client_event(self):
        for index, event in enumerate(CLIENT_EVENTS, start=1):
            with self.subTest(event=event):
                # A distinct terminal per sub-case: only one active connection is allowed
                # per terminal, which is itself part of the contract.
                tid = f"T{index:02d}"
                cid = self.open_conn(tid, session=f"ses_{event}")
                rec = {"event": event, "source_frame_seq": 1,
                       "client_mono_ms": 1.0, "visible": True, "frame_fresh": True}
                if event == "client_first_display":
                    rec.update({"client_request_start_mono_ms": 1.0,
                                "client_first_display_mono_ms": 2.0,
                                "first_display_latency_ms": 1.0})
                if event == "latency_sample":
                    rec.update({"sample_index": 1, "client_display_mono_ms": 1.0})
                if event == "client_event":
                    rec.update({"kind": "visibility_change"})
                with self.assertRaises(Rejected) as ctx:
                    self.intake.report(f"ses_{event}", tid, cid, tid, [rec])
                self.assertEqual(ctx.exception.status, 400, event)

    def test_null_client_seq_is_rejected(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01",
                               [self.hb(None, client_seq=None)])

    def test_boolean_client_seq_is_rejected(self):
        tid = self.open_conn()
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaises(Rejected):
                    self.intake.report("ses_a", "T01", tid, "T01",
                                       [self.hb(None, client_seq=value)])

    def test_float_client_seq_is_rejected(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01",
                               [self.hb(None, client_seq=1.0)])

    def test_string_client_seq_is_rejected(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01",
                               [self.hb(None, client_seq="1")])

    def test_zero_and_negative_client_seq_rejected(self):
        tid = self.open_conn()
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(Rejected):
                    self.intake.report("ses_a", "T01", tid, "T01",
                                       [self.hb(None, client_seq=value)])

    def test_gap_in_client_seq_is_rejected(self):
        """A missing sequence number must not be able to form continuous evidence."""
        tid = self.open_conn()
        self.intake.report("ses_a", "T01", tid, "T01", [self.hb(1)])
        with self.assertRaises(Rejected) as ctx:
            # 2 is skipped, so 3 must not be accepted as the next record.
            self.intake.report("ses_a", "T01", tid, "T01", [self.hb(3)])
        self.assertEqual(ctx.exception.status, 400)

    def test_sequence_must_start_at_one(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [self.hb(2)])

    def test_contiguous_sequence_is_accepted(self):
        tid = self.open_conn()
        self.intake.report("ses_a", "T01", tid, "T01", [self.hb(1), self.hb(2)])
        self.intake.report("ses_a", "T01", tid, "T01", [self.hb(3)])
        self.assertEqual(len(self.records()), 3)

    def test_missing_sequence_is_logged_as_a_rejection(self):
        tid = self.open_conn()
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [self.hb(None)])
        self.assertTrue(any("client_seq" in r.get("reason", "") for r in self.rejects()))

    def test_sequence_state_survives_across_batches(self):
        tid = self.open_conn()
        self.intake.report("ses_a", "T01", tid, "T01", [self.hb(1)])
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [self.hb(1)])


class D3RequiredFieldsTests(R2Fixture):
    """Every client record must carry the fields a verifier needs to attribute it."""

    def test_record_without_source_frame_seq_is_rejected(self):
        tid = self.open_conn()
        rec = self.hb(1)
        rec.pop("source_frame_seq")
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [rec])

    def test_heartbeat_requires_visibility(self):
        tid = self.open_conn()
        rec = self.hb(1)
        rec.pop("visible")
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [rec])

    def test_heartbeat_requires_freshness(self):
        tid = self.open_conn()
        rec = self.hb(1)
        rec.pop("frame_fresh")
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [rec])

    def test_heartbeat_requires_displayed_frames(self):
        tid = self.open_conn()
        rec = self.hb(1)
        rec.pop("displayed_frames")
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [rec])

    def test_latency_sample_requires_source_frame_seq(self):
        tid = self.open_conn()
        rec = {"event": "latency_sample", "client_seq": 1, "sample_index": 1,
               "client_display_mono_ms": 1.0, "visible": True, "frame_fresh": True}
        with self.assertRaises(Rejected):
            self.intake.report("ses_a", "T01", tid, "T01", [rec])

    def test_written_records_always_carry_the_full_key_set(self):
        tid = self.open_conn()
        self.intake.report("ses_a", "T01", tid, "T01", [self.hb(1)])
        row = self.records()[-1]
        for field in ("schema_revision", "run_id", "candidate_sha", "scenario",
                      "gateway_clock_id", "terminal_id", "connection_id",
                      "ts_unix", "ts_mono", "client_seq", "source_frame_seq"):
            self.assertIn(field, row, f"missing {field}")


if __name__ == "__main__":
    unittest.main()


class D1OfflineImportTests(R2Fixture):
    """The offline import must persist every per-frame value, not just a count."""

    def setUp(self):
        super().setUp()
        self.import_path = Path(self.tmp.name) / "test_e2e_import.jsonl"
        self.import_log = JsonlLog(self.import_path)
        from netcam.evidence import E2eImportStore
        self.store = E2eImportStore(self.import_log, self.reject_log,
                                    RUN, SHA, "simulated", GWC)

    def import_rows(self):
        if not self.import_path.is_file():
            return []
        return [json.loads(l) for l in
                self.import_path.read_text(encoding="utf-8").splitlines() if l]

    def _display(self, cid, frames, start_seq=1):
        """Record real latency_sample rows so an import has frames to attach to."""
        records = [{"event": "latency_sample", "client_seq": start_seq + i,
                    "sample_index": i + 1, "source_frame_seq": f,
                    "client_display_mono_ms": 1000.0 + i,
                    "visible": True, "frame_fresh": True}
                   for i, f in enumerate(frames)]
        self.intake.report("ses_a", "T01", cid, "T01", records)
        return start_seq + len(frames)

    def _samples(self, frames):
        return [{"source_frame_seq": f, "e2e_latency_ms": 100.0 + i,
                 "e2e_error_ms": 5.0, "frame_ref": f"frame_{i:06d}"}
                for i, f in enumerate(frames)]

    def test_import_persists_every_per_frame_value(self):
        cid = self.open_conn()
        frames = [11, 12, 13]
        self._display(cid, frames)
        result = self.store.import_batch(
            self.intake, cid, "T01", "imp_" + "a" * 16, "same_screen_video",
            "evidence/e2e/T01.mp4", self._samples(frames), "admin1", 1797612000.0)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["samples"], 3)

        rows = [r for r in self.import_rows() if r["event"] == "e2e_import_sample"]
        self.assertEqual(len(rows), 3, "every sample must be persisted, not just counted")
        for i, row in enumerate(rows):
            self.assertEqual(row["source_frame_seq"], frames[i])
            self.assertAlmostEqual(row["e2e_latency_ms"], 100.0 + i)
            self.assertAlmostEqual(row["e2e_error_ms"], 5.0)
            self.assertEqual(row["frame_ref"], f"frame_{i:06d}")
            self.assertEqual(row["method"], "same_screen_video")
            self.assertEqual(row["evidence_ref"], "evidence/e2e/T01.mp4")
            self.assertEqual(row["batch_id"], "imp_" + "a" * 16)
            self.assertEqual(row["e2e_basis"], "same_screen_import")

    def test_import_rows_carry_full_correlation_keys(self):
        cid = self.open_conn()
        self._display(cid, [21])
        self.store.import_batch(self.intake, cid, "T01", "imp_" + "b" * 16,
                                "same_screen_video", "evidence/x.mp4",
                                self._samples([21]), "admin1", 1.0)
        row = [r for r in self.import_rows() if r["event"] == "e2e_import_sample"][0]
        for field in ("schema_revision", "run_id", "candidate_sha", "scenario",
                      "gateway_clock_id", "terminal_id", "connection_id",
                      "batch_id", "batch_digest", "batch_size"):
            self.assertIn(field, row, f"missing {field}")

    def test_batch_summary_is_also_written(self):
        cid = self.open_conn()
        self._display(cid, [31, 32])
        self.store.import_batch(self.intake, cid, "T01", "imp_" + "c" * 16,
                                "same_screen_video", "evidence/x.mp4",
                                self._samples([31, 32]), "admin1", 1.0)
        summary = [r for r in self.import_rows() if r["event"] == "e2e_import_batch"]
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["samples"], 2)

    def test_unknown_source_frame_is_rejected(self):
        cid = self.open_conn()
        self._display(cid, [41])
        with self.assertRaises(Rejected) as ctx:
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "d" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    self._samples([999]), "admin1", 1.0)
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(self.import_rows(), [], "a rejected batch must write nothing")

    def test_identical_retry_is_deduplicated(self):
        cid = self.open_conn()
        self._display(cid, [51, 52])
        samples = self._samples([51, 52])
        first = self.store.import_batch(self.intake, cid, "T01", "imp_" + "e" * 16,
                                        "same_screen_video", "evidence/x.mp4",
                                        samples, "admin1", 1.0)
        second = self.store.import_batch(self.intake, cid, "T01", "imp_" + "e" * 16,
                                         "same_screen_video", "evidence/x.mp4",
                                         samples, "admin1", 1.0)
        self.assertEqual(first["status"], "accepted")
        self.assertEqual(second["status"], "duplicate")
        rows = [r for r in self.import_rows() if r["event"] == "e2e_import_sample"]
        self.assertEqual(len(rows), 2, "an identical retry must not be counted twice")

    def test_conflicting_retry_is_rejected(self):
        cid = self.open_conn()
        self._display(cid, [61, 62])
        self.store.import_batch(self.intake, cid, "T01", "imp_" + "f" * 16,
                                "same_screen_video", "evidence/x.mp4",
                                self._samples([61, 62]), "admin1", 1.0)
        changed = self._samples([61, 62])
        changed[0]["e2e_latency_ms"] = 999.0
        with self.assertRaises(Rejected) as ctx:
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "f" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    changed, "admin1", 1.0)
        self.assertEqual(ctx.exception.status, 409)

    def test_empty_batch_rejected(self):
        cid = self.open_conn()
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "0" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    [], "admin1", 1.0)

    def test_negative_value_rejected(self):
        cid = self.open_conn()
        self._display(cid, [71])
        bad = [{"source_frame_seq": 71, "e2e_latency_ms": -1.0,
                "e2e_error_ms": 5.0, "frame_ref": "f0"}]
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "1" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    bad, "admin1", 1.0)
        self.assertEqual(self.import_rows(), [])

    def test_non_finite_value_rejected(self):
        cid = self.open_conn()
        self._display(cid, [81])
        bad = [{"source_frame_seq": 81, "e2e_latency_ms": float("nan"),
                "e2e_error_ms": 5.0, "frame_ref": "f0"}]
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "2" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    bad, "admin1", 1.0)

    def test_missing_frame_ref_rejected(self):
        """Without a locating frame an imported value cannot be checked against anything."""
        cid = self.open_conn()
        self._display(cid, [91])
        bad = [{"source_frame_seq": 91, "e2e_latency_ms": 100.0, "e2e_error_ms": 5.0}]
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "3" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    bad, "admin1", 1.0)

    def test_missing_evidence_ref_rejected(self):
        cid = self.open_conn()
        self._display(cid, [101])
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "4" * 16,
                                    "same_screen_video", "",
                                    self._samples([101]), "admin1", 1.0)

    def test_duplicate_frame_within_batch_rejected(self):
        cid = self.open_conn()
        self._display(cid, [111, 112])
        dup = self._samples([111, 111])
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "5" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    dup, "admin1", 1.0)

    def test_bad_batch_id_rejected(self):
        cid = self.open_conn()
        self._display(cid, [121])
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "not-a-batch-id",
                                    "same_screen_video", "evidence/x.mp4",
                                    self._samples([121]), "admin1", 1.0)

    def test_wrong_terminal_rejected(self):
        cid = self.open_conn()
        self._display(cid, [131])
        with self.assertRaises(Rejected) as ctx:
            self.store.import_batch(self.intake, cid, "T99", "imp_" + "6" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    self._samples([131]), "admin1", 1.0)
        self.assertEqual(ctx.exception.status, 409)

    def test_unknown_connection_rejected(self):
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, "con_" + "0" * 16, "T01",
                                    "imp_" + "7" * 16, "same_screen_video",
                                    "evidence/x.mp4", [], "admin1", 1.0)

    def test_import_after_session_closed_still_allowed(self):
        """An authorised offline import may attach to a sealed connection."""
        cid = self.open_conn()
        self._display(cid, [141])
        self.intake.session_end("ses_a", "T01", cid, "T01", "client_closed",
                                10, 0, 0, 1000.0)
        result = self.store.import_batch(self.intake, cid, "T01", "imp_" + "8" * 16,
                                         "same_screen_video", "evidence/x.mp4",
                                         self._samples([141]), "admin1", 1.0)
        self.assertEqual(result["status"], "accepted")

    def test_rejected_batch_leaves_no_partial_rows(self):
        cid = self.open_conn()
        self._display(cid, [151, 152])
        mixed = self._samples([151, 152])
        mixed[1]["source_frame_seq"] = 999  # second sample is invalid
        with self.assertRaises(Rejected):
            self.store.import_batch(self.intake, cid, "T01", "imp_" + "9" * 16,
                                    "same_screen_video", "evidence/x.mp4",
                                    mixed, "admin1", 1.0)
        self.assertEqual(self.import_rows(), [],
                         "a batch that fails validation must not write a single row")
