"""Phase 5.0-R3 P0: batch/file integrity regression (main + independent + preflight)."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
FROZEN = ROOT / "frozen_samples" / "p50r2-m4"
for p in (str(FIX), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_p50r1_fixtures as F  # noqa: E402
from evtest import a2, a2_ingest, independent, preflight  # noqa: E402
from evtest.contract import load_contract  # noqa: E402

BID = "imp_0000000000000001"


def import_case(**kw):
    c = F.positive_case(scenario=kw.pop("scenario", "real"))
    lp = {"T01": "same_screen_import", "T02": "calibrated_clock",
          "T03": "calibrated_clock"}
    c["manifest"] = F.make_manifest(scenario="real", latency_path=lp)
    disp = [r for r in c["rows"] if r.get("terminal_id") == "T01"
            and r.get("event") == "latency_sample"]
    for r in disp:
        r["e2e_latency_ms"] = None
        r["e2e_basis"] = None
        r["e2e_error_ms"] = None
    seqs = [r["source_frame_seq"] for r in disp]
    vals = [100.0 + (i % 5) for i in range(len(seqs))]
    errs = [5.0] * len(seqs)
    c["imports"] = F.import_rows("T01", source_frame_seqs=seqs, values=vals,
                                 errors=errs, batch_id=BID, scenario="real")
    c["declared"] = {"run_id": F.RUN_ID, "candidate_sha": F.SHA, "scenario": "real"}
    return c


def run_main(case):
    c = load_contract()
    with tempfile.TemporaryDirectory() as td:
        F.write_case(td, case)
        b = a2_ingest.load_bundle(td, c.log_files)
        return a2.judge_a2(b.records, registry=b.registry,
                           network_evidence=b.network_evidence,
                           imports=b.imports, manifest=b.manifest,
                           declared=case["declared"], environment_kind="real")


def run_ind(case):
    with tempfile.TemporaryDirectory() as td:
        F.write_case(td, case)
        return independent.recompute(td, environment_kind="real")


def write_seal(d):
    d = Path(d)
    entries = []
    for rel in ("run_manifest.json", "logs/client_sessions.jsonl",
                "logs/test_registry.jsonl", "logs/test_network_evidence.jsonl",
                "logs/test_e2e_import.jsonl"):
        fp = d / rel
        if fp.is_file():
            entries.append({"path": rel,
                            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
                            "bytes": fp.stat().st_size})
    (d / "input_manifest.json").write_text(
        json.dumps({"schema_revision": "p50r3-inputs", "files": entries},
                   indent=2), encoding="utf-8")


def assert_rejected(test, case, code_substr=None):
    """Both engines must reject a bad batch with matching frame sets and FAIL."""
    m = run_main(case)
    ind = run_ind(case)
    test.assertNotEqual(m.status, "PASS")
    test.assertEqual(m.algorithm_verdict, "FAIL")
    test.assertEqual(ind["algorithm_verdict"], "FAIL")
    test.assertEqual(ind["status"], "FAIL")
    test.assertTrue(ind.get("integrity_violations"),
                    "independent must report integrity violations")
    test.assertTrue((m.detail.get("import_integrity") or {}).get("violations"),
                    "main must report integrity violations")
    for tid in ("T01", "T02", "T03"):
        mf = (m.detail["latency"].get(tid) or {}).get("valid_frame_ids") or []
        inf = sorted(x["sf"] for x in (ind.get("latency") or {}).get(tid, {}).get("valid", []))
        test.assertEqual(mf, inf, f"frame set mismatch for {tid}")
    if code_substr:
        codes = json.dumps(m.detail.get("import_integrity", {}), ensure_ascii=False)
        test.assertIn(code_substr, codes)
    return m, ind


class R3DigestTests(unittest.TestCase):
    def test_canonical_digest_matches_frozen_real_gateway_sample(self):
        rows = [json.loads(l) for l in
                (FROZEN / "samples" / "r2_success_import.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
        samples = [r for r in rows if r["event"] == "e2e_import_sample"]
        stored = rows[0]["batch_digest"]
        rebuilt = a2._canonical_import_digest(
            a2_ingest.import_rows_from_rows(samples))
        self.assertEqual(rebuilt, stored)
        self.assertEqual(independent._canonical_digest_from_raw(samples), stored)

    def test_positive_import_case_still_passes(self):
        case = import_case()
        m = run_main(case)
        ind = run_ind(case)
        self.assertEqual(m.status, "PASS")
        self.assertEqual(m.algorithm_verdict, "PASS")
        self.assertEqual(ind["status"], "PASS")
        self.assertEqual(m.detail["latency"]["T01"]["valid_unique_in_window"], 20)
        lat_ind = ind["latency"]["T01"]
        lat_main = m.detail["latency"]["T01"]
        self.assertEqual(sorted(x["sf"] for x in lat_ind["valid"]),
                         lat_main["valid_frame_ids"])
        self.assertAlmostEqual(lat_ind["p95"]["mid"], lat_main["p95_ms"]["mid"])
        self.assertEqual(m.detail["import_integrity"]["violations"], [])


class R3BatchTamperMatrix(unittest.TestCase):
    # --- structure ---
    def test_missing_summary(self):
        c = import_case()
        c["imports"] = [r for r in c["imports"] if r["event"] != "e2e_import_batch"]
        m, _ = assert_rejected(self, c, "missing_batch_summary")
        self.assertIn("incomplete_batch", json.dumps(m.detail["import_integrity"]))

    def test_duplicate_summary(self):
        c = import_case()
        c["imports"].append(copy.deepcopy(c["imports"][-1]))
        assert_rejected(self, c, "summary_without_samples")

    def test_summary_before_rows(self):
        c = import_case()
        c["imports"] = [c["imports"][-1]] + c["imports"][:-1]
        assert_rejected(self, c, "summary_without_samples")

    def test_deleted_row(self):
        c = import_case()
        del c["imports"][3]
        m, _ = assert_rejected(self, c, "incomplete_batch")
        self.assertIn("count_mismatch", json.dumps(m.detail["import_integrity"]))

    def test_half_batch_truncated(self):
        c = import_case()
        c["imports"] = c["imports"][:10] + c["imports"][-1:]
        assert_rejected(self, c, "incomplete_batch")

    def test_inserted_duplicate_frame(self):
        c = import_case()
        dup = copy.deepcopy(c["imports"][2])
        c["imports"].insert(4, dup)
        F.rebind_import_digest([r for r in c["imports"]
                                if r.get("event") == "e2e_import_sample"])
        m, _ = assert_rejected(self, c, "duplicate_source_frame")
        self.assertIn("count_mismatch", json.dumps(m.detail["import_integrity"]))

    # --- single-field mutation with digest left untouched ---
    def _mutate(self, fn):
        c = import_case()
        fn(c["imports"])
        return c

    def test_latency_changed_without_digest_update(self):
        def mut(rows):
            rows[7]["e2e_latency_ms"] = 10.0  # non-P95 sample
        assert_rejected(self, self._mutate(mut), "digest_mismatch")

    def test_error_changed_without_digest_update(self):
        def mut(rows):
            rows[5]["e2e_error_ms"] = 1.0
        assert_rejected(self, self._mutate(mut), "digest_mismatch")

    def test_frame_seq_changed_without_digest_update(self):
        def mut(rows):
            rows[4]["source_frame_seq"] = 999999
        assert_rejected(self, self._mutate(mut), "digest_mismatch")

    def test_frame_ref_changed_without_digest_update(self):
        def mut(rows):
            rows[6]["frame_ref"] = "frame_999999"
        assert_rejected(self, self._mutate(mut), "digest_mismatch")

    def test_sample_method_changed_without_digest_update(self):
        def mut(rows):
            rows[8]["method"] = "calibrated_clock"
        assert_rejected(self, self._mutate(mut), "digest_mismatch")

    # --- all rows/summary share same wrong digest, wrong counts, cross-batch ---
    def test_all_rows_and_summary_share_wrong_digest(self):
        c = import_case()
        for r in c["imports"]:
            r["batch_digest"] = "0" * 64
        assert_rejected(self, c, "digest_mismatch")

    def test_wrong_summary_count(self):
        c = import_case()
        c["imports"][-1]["samples"] = 21
        assert_rejected(self, c, "incomplete_batch")

    def test_wrong_row_batch_size(self):
        c = import_case()
        for r in c["imports"]:
            if r["event"] == "e2e_import_sample":
                r["batch_size"] = 21
        assert_rejected(self, c, "batch_size_mismatch")

    def test_batch_id_mismatch_between_row_and_summary(self):
        c = import_case()
        c["imports"][-1]["batch_id"] = "imp_ffffffffffffffff"
        assert_rejected(self, c, "summary_batch_mismatch")

    def test_row_batch_id_split_rejected(self):
        c = import_case()
        c["imports"][3]["batch_id"] = "imp_ffffffffffffffff"
        assert_rejected(self, c, "missing_batch_summary")

    def test_cross_batch_interleave(self):
        c = import_case()
        extra_bid = "imp_0000000000000002"
        seqs = [r["source_frame_seq"] for r in c["imports"]
                if r.get("event") == "e2e_import_sample"]
        extra = F.import_rows("T01", source_frame_seqs=seqs[:5],
                              values=[101.0] * 5, errors=[5.0] * 5,
                              batch_id=extra_bid, scenario="real")
        a_rows = c["imports"][:-1]
        a_sum = [c["imports"][-1]]
        b_rows = [r for r in extra if r["event"] == "e2e_import_sample"]
        b_sum = [r for r in extra if r["event"] == "e2e_import_batch"]
        # A rows -> B rows -> A summary -> B summary (interleaved)
        c["imports"] = a_rows + b_rows + a_sum + b_sum
        assert_rejected(self, c, "summary_batch_mismatch")

    def test_unknown_frame_with_self_consistent_digest(self):
        c = import_case()
        c["imports"][0]["source_frame_seq"] = 999999
        F.rebind_import_digest(c["imports"])
        m, _ = assert_rejected(self, c, "no_display_record")
        self.assertEqual(m.detail["latency"]["T01"]["import"]["valid_bound"], 0)

    def test_failed_batch_not_masked_by_good_batch(self):
        c = import_case()
        bad = F.import_rows("T01", source_frame_seqs=[r["source_frame_seq"] for r in c["imports"]
                                                       if r.get("event") == "e2e_import_sample"][:5],
                            values=[50.0] * 5, errors=[1.0] * 5,
                            batch_id="imp_00000000000000ff", scenario="real")
        bad[0]["e2e_latency_ms"] = 999.0  # tamper one row without updating digest
        c["imports"] = c["imports"] + bad
        m, _ = assert_rejected(self, c, "digest_mismatch")
        self.assertNotEqual(m.status, "PASS")


class R3FileManifestLayer(unittest.TestCase):
    def _write(self, td, case):
        return F.write_case(td, case)

    def test_pristine_fixture_passes_seal(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 0)
            self.assertTrue(res["summary"]["files_ok"])
            self.assertTrue(res["summary"]["integrity_ok"])

    def test_modified_input_fails_file_layer_with_filename(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            p = Path(td) / "logs" / "test_e2e_import.jsonl"
            p.write_text(p.read_text(encoding="utf-8").replace("100.0", "10.0", 1),
                         encoding="utf-8")
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 23)
            self.assertFalse(res["summary"]["software_preflight_ok"])
            probs = res["summary"]["problems"]
            self.assertTrue(any(p["code"] == "input_file_mismatch"
                                and p.get("file") == "logs/test_e2e_import.jsonl"
                                for p in probs), probs)

    def test_modified_input_with_resigned_seal_fails_parser_layer(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            p = Path(td) / "logs" / "test_e2e_import.jsonl"
            rows = [json.loads(l) for l in p.read_text().splitlines() if l]
            rows[7]["e2e_latency_ms"] = 10.0
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                         encoding="utf-8")
            write_seal(td)  # attacker also refreshes the seal
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 23)
            self.assertFalse(res["summary"]["software_preflight_ok"])
            codes = [p["code"] for p in res["summary"]["problems"]]
            self.assertIn("evidence_integrity_violation", codes)

    def test_missing_manifest_rejected(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            (Path(td) / "input_manifest.json").unlink()
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 21)
            self.assertFalse(res["summary"]["software_preflight_ok"])
            self.assertTrue(any(p["code"] == "input_manifest_missing"
                                for p in res["summary"]["problems"]))

    def test_missing_key_file_reports_path(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            (Path(td) / "logs" / "client_sessions.jsonl").unlink()
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 21)
            self.assertFalse(res["summary"]["software_preflight_ok"])
            self.assertTrue(any(p.get("file") == "logs/client_sessions.jsonl"
                                for p in res["summary"]["problems"]))

    def test_legacy_r2_sha256sums_ignores_missing_outputs(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            d = Path(td)
            lines = []
            for rel in ("run_manifest.json", "logs/client_sessions.jsonl",
                        "logs/test_registry.jsonl", "logs/test_network_evidence.jsonl",
                        "logs/test_e2e_import.jsonl"):
                h = hashlib.sha256((d / rel).read_bytes()).hexdigest()
                lines.append(f"{h}  {rel}")
            lines.append("0" * 64 + "  preflight.json")  # legacy output not present
            (d / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (d / "input_manifest.json").unlink()
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 0, res["summary"])
            self.assertTrue(res["summary"]["files_ok"])
            self.assertEqual(res["file_integrity"]["manifest"], "SHA256SUMS(legacy)")

    def test_legacy_sha256sums_detects_modified_input(self):
        case = import_case()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            d = Path(td)
            lines = []
            for rel in ("run_manifest.json", "logs/client_sessions.jsonl",
                        "logs/test_registry.jsonl", "logs/test_network_evidence.jsonl",
                        "logs/test_e2e_import.jsonl"):
                h = hashlib.sha256((d / rel).read_bytes()).hexdigest()
                lines.append(f"{h}  {rel}")
            (d / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (d / "input_manifest.json").unlink()
            p = d / "logs" / "test_e2e_import.jsonl"
            p.write_text(p.read_text().replace("100.0", "10.0", 1))
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 23)
            self.assertFalse(res["summary"]["software_preflight_ok"])


if __name__ == "__main__":
    unittest.main()
