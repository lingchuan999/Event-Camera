"""Phase 5.0-R3 product-side integrity tests: canonical digest and atomic batch write."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.auth import JsonlLog  # noqa: E402
from netcam.evidence import (  # noqa: E402
    E2eImportStore,
    EvidenceIntake,
    Rejected,
    TerminalRegistry,
    canonical_import_samples,
    import_batch_digest,
)

RUN = "run_0a1b2c3d4e5f6071"
SHA = "2e70fd9dd15edf838a6d3f020509da5d1ae48ebd"
GWC = "gwc_1122334455667788"


class R3ImportFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r3prod-")
        base = Path(self.tmp.name)
        self.log_path = base / "client_sessions.jsonl"
        self.import_path = base / "test_e2e_import.jsonl"
        self.reject_path = base / "test_rejects.jsonl"
        self.registry = TerminalRegistry(base / "terminals.json",
                                         JsonlLog(base / "test_registry.jsonl"),
                                         RUN, SHA, "simulated", GWC)
        self.log = JsonlLog(self.log_path)
        self.reject_log = JsonlLog(self.reject_path)
        self.intake = EvidenceIntake(self.registry, self.log, self.reject_log,
                                     RUN, SHA, "simulated", GWC)
        self.store = E2eImportStore(JsonlLog(self.import_path), self.reject_log,
                                    RUN, SHA, "simulated", GWC)
        code = self.registry.register("T01", "desktop", "lan",
                                      "operator_photo_and_serial",
                                      "evidence/T01.jpg", 1797609900.0,
                                      "admin1")["terminal_code"]
        self.assertTrue(self.registry.verify_code("T01", code))
        self.cid = self.intake.open_connection("ses_a", "T01")
        self.intake.report("ses_a", "T01", self.cid, "T01", [
            {"event": "latency_sample", "client_seq": i + 1,
             "sample_index": i + 1, "source_frame_seq": 10 + i,
             "client_display_mono_ms": 1000.0 + i,
             "visible": True, "frame_fresh": True}
            for i in range(3)])

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self):
        if not self.import_path.is_file():
            return []
        return [json.loads(l) for l in
                self.import_path.read_text(encoding="utf-8").splitlines() if l]

    @staticmethod
    def samples(frames):
        return [{"source_frame_seq": f, "e2e_latency_ms": 100.0 + i,
                 "e2e_error_ms": 5.0, "frame_ref": f"frame_{i:06d}",
                 "method": "same_screen_video"} for i, f in enumerate(frames)]


class CanonicalDigestTests(unittest.TestCase):
    def test_digest_is_sha256_of_sorted_compact_array(self):
        samples = [
            {"source_frame_seq": 1, "e2e_latency_ms": 120.0, "e2e_error_ms": 20.0,
             "frame_ref": "f0", "method": "same_screen_video"},
            {"source_frame_seq": 2, "e2e_latency_ms": 121.0, "e2e_error_ms": 20.0,
             "frame_ref": "f1", "method": "same_screen_video"},
        ]
        expected = hashlib.sha256(json.dumps(samples, sort_keys=True,
                                             ensure_ascii=False,
                                             separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(import_batch_digest(samples), expected)
        # only the five frozen fields participate, in original order
        extra = [dict(s, ts_mono=9.9, batch_digest="ignored") for s in samples]
        self.assertEqual(import_batch_digest(extra), expected)
        self.assertEqual(len(canonical_import_samples(extra)[0]), 5)
        # order changes the digest (never sort by frame id)
        self.assertNotEqual(import_batch_digest(list(reversed(samples))), expected)

    def test_digest_matches_persisted_rows_in_write_order(self):
        rows = [{"event": "e2e_import_sample", **s} for s in [
            {"source_frame_seq": 95740, "e2e_latency_ms": 118.0,
             "e2e_error_ms": 33.0, "frame_ref": "frame_000000",
             "method": "same_screen_video"},
            {"source_frame_seq": 95765, "e2e_latency_ms": 121.0,
             "e2e_error_ms": 33.0, "frame_ref": "frame_000001",
             "method": "same_screen_video"},
            {"source_frame_seq": 95790, "e2e_latency_ms": 124.0,
             "e2e_error_ms": 33.0, "frame_ref": "frame_000002",
             "method": "same_screen_video"}]]
        self.assertEqual(import_batch_digest(rows),
                         "941be3b2f319cea49e2cbf7d1d9d958ace4a2b251e5080c01beb507986a70c1b")


class ProductBatchIntegrityTests(R3ImportFixture):
    def test_batch_rows_then_summary_and_recomputable_digest(self):
        result = self.store.import_batch(
            self.intake, self.cid, "T01", "imp_" + "a" * 16,
            "same_screen_video", "evidence/T01.mp4",
            self.samples([10, 11, 12]), "admin1", 1797612000.0)
        self.assertEqual(result["status"], "accepted")
        rows = self.rows()
        self.assertEqual([r["event"] for r in rows],
                         ["e2e_import_sample"] * 3 + ["e2e_import_batch"])
        samples = [{k: r[k] for k in ("source_frame_seq", "e2e_latency_ms",
                                      "e2e_error_ms", "frame_ref", "method")}
                   for r in rows[:3]]
        digest = import_batch_digest(samples)
        self.assertEqual(result["digest"], digest)
        self.assertTrue(all(r["batch_digest"] == digest for r in rows))
        self.assertTrue(all(r["batch_size"] == 3 for r in rows[:3]))
        self.assertEqual(rows[-1]["samples"], 3)
        self.assertEqual(rows[-1]["batch_digest"], digest)

    def test_single_append_call_carries_whole_batch(self):
        calls = []
        original = self.store.log.emit_many
        def spy(entries):
            calls.append(list(entries))
            return original(entries)
        self.store.log.emit_many = spy
        self.store.import_batch(self.intake, self.cid, "T01", "imp_" + "b" * 16,
                                "same_screen_video", "evidence/T01.mp4",
                                self.samples([10, 11, 12]), "admin1", 1.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual([e[0] for e in calls[0]],
                         ["e2e_import_sample"] * 3 + ["e2e_import_batch"])
        self.assertEqual(len(self.rows()), 4)

    def test_write_failure_is_not_accepted_and_retry_can_complete(self):
        original = self.store.log.emit_many
        def boom(entries):
            raise OSError("simulated disk full")
        self.store.log.emit_many = boom
        with self.assertRaises(Rejected) as ctx:
            self.store.import_batch(self.intake, self.cid, "T01",
                                    "imp_" + "c" * 16, "same_screen_video",
                                    "evidence/T01.mp4",
                                    self.samples([10, 11, 12]), "admin1", 1.0)
        self.assertEqual(ctx.exception.status, 500)
        self.assertEqual(self.rows(), [], "failed write must not leave a countable batch")
        # state was not marked accepted: the same batch id can be retried cleanly.
        self.store.log.emit_many = original
        result = self.store.import_batch(
            self.intake, self.cid, "T01", "imp_" + "c" * 16,
            "same_screen_video", "evidence/T01.mp4",
            self.samples([10, 11, 12]), "admin1", 1.0)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(len(self.rows()), 4)
        # identical retry stays idempotent
        again = self.store.import_batch(
            self.intake, self.cid, "T01", "imp_" + "c" * 16,
            "same_screen_video", "evidence/T01.mp4",
            self.samples([10, 11, 12]), "admin1", 1.0)
        self.assertEqual(again["status"], "duplicate")
        self.assertEqual(len(self.rows()), 4)


if __name__ == "__main__":
    unittest.main()
