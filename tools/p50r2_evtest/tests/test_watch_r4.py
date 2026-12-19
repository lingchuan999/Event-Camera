"""Phase 5.0-R4 watch_r4 verifier regression tests (synthetic evidence trees).

Every case changes ONE factor on a synthetic valid tree (never a real run) and
asserts both the main verifier and the independent recomputation reject it with
the expected check id / reason. Both manifest-layer (file hash) and data-layer
(sealed content) tampering are exercised.
"""
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import r4_fixture_builder as B  # noqa: E402
from evtest import watch_r4, watch_r4_independent, preflight  # noqa: E402
from evtest import watch_r4_spec as S  # noqa: E402


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="r4fix-")
        cls.base = Path(cls._tmp.name) / "positive"
        B.build_r4_fixture(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def fresh(self) -> Path:
        td = tempfile.TemporaryDirectory(prefix="r4case-")
        self.addCleanup(td.cleanup)
        dst = Path(td.name) / "evidence"
        shutil.copytree(self.base, dst)
        return dst

    def judge(self, root):
        return watch_r4.judge_watch_r4(str(root), "simulated")

    def indep(self, root):
        return watch_r4_independent.recompute_watch_r4(str(root), "simulated")

    def pf(self, root, env="simulated", mode="watch_r4"):
        out = Path(root).parent / "out_pf"
        return preflight.run_preflight(str(root), str(out), environment_kind=env, mode=mode)

    def assert_rejected(self, root, check_substr=None, statuses=("FAIL", "BLOCKED")):
        m = self.judge(root)
        ind = self.indep(root)
        self.assertNotEqual(m["status"], "PASS", m["summary"])
        self.assertNotEqual(ind["status"], "PASS", ind["checks_statuses"])
        self.assertNotIn(m["formal_a2_status"], ("PASS",))
        if check_substr:
            blob = json.dumps(m, ensure_ascii=False)
            self.assertIn(check_substr, blob)
        return m, ind

    def mutate_json(self, root, rel, fn):
        p = Path(root) / rel
        d = json.loads(p.read_text(encoding="utf-8"))
        fn(d)
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    def drop_manifest_entries(self, root, prefixes):
        p = Path(root) / "input_manifest.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["files"] = [f for f in d["files"] if not any(f["path"].startswith(x) for x in prefixes)]
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


class PositiveAndThresholdTests(Base):
    def test_positive_simulated_passes_software_but_not_formal(self):
        res = self.pf(self.fresh())
        s = res["summary"]
        self.assertEqual(s["exit_code"], 10)
        self.assertEqual(s["status"], "PASS")
        self.assertTrue(s["software_preflight_ok"])
        self.assertTrue(s["evidence_complete"])
        self.assertTrue(s["browser_playback_ok"])
        self.assertTrue(s["latency_comparable_ok"])
        self.assertEqual(s["formal_a2_status"], "BLOCKED")
        self.assertTrue(s["diff_ok"])
        for cid, st in s["checks_statuses"].items():
            self.assertEqual(st, "PASS", cid)
        self.assertEqual(res["watch_r4"]["overlap_duration_s"], 1805.0)

    def test_positive_real_scenario_and_environment_can_formal_pass(self):
        root = Path(tempfile.mkdtemp(prefix="r4real-"))
        self.addCleanup(lambda: shutil.rmtree(root, ignore_errors=True))
        B.build_r4_fixture(root / "ev", scenario="real")
        res = preflight.run_preflight(str(root / "ev"), str(root / "out"),
                                      environment_kind="real", mode="watch_r4")
        self.assertEqual(res["summary"]["exit_code"], 0)
        self.assertEqual(res["summary"]["formal_a2_status"], "PASS")
        self.assertTrue(res["summary"]["diff_ok"])

    def test_manifest_threshold_override_rejected(self):
        root = self.fresh()
        self.mutate_json(root, "run_manifest.json",
                         lambda d: d["thresholds"].update({"overlap_s": 60.0}))
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.input_manifest"], "FAIL")
        self.assertIn("changed:overlap_s", json.dumps(m))

    def test_threshold_upper_bound_pass(self):
        root = self.fresh()
        _set_latency(root, 1975.0, 21.1, 36.0)
        m = self.judge(root)
        self.assertEqual(m["status"], "PASS")
        self.assertEqual(m["checks_statuses"]["R4.latency_measurement"], "PASS")
        p95 = m["terminals"]["T01"]
        self.assertLessEqual(p95["p95_upper_ms"], 2000.0)

    def test_threshold_straddle_is_blocked(self):
        root = self.fresh()
        _set_latency(root, 1990.0, 21.1, 36.0)
        m = self.judge(root)
        self.assertEqual(m["checks_statuses"]["R4.latency_measurement"], "BLOCKED")
        self.assertEqual(m["status"], "BLOCKED")
        self.assertEqual(m["formal_a2_status"], "BLOCKED")
        res = self.pf(root)
        self.assertNotEqual(res["summary"]["exit_code"], 0)
        self.assertNotEqual(res["summary"]["exit_code"], 10)

    def test_threshold_lower_exceeds_is_fail(self):
        root = self.fresh()
        _set_latency(root, 2030.0, 21.1, 36.0)
        m = self.judge(root)
        self.assertEqual(m["checks_statuses"]["R4.latency_measurement"], "FAIL")
        self.assertEqual(m["status"], "FAIL")
        self.assertEqual(self.pf(root)["summary"]["exit_code"], 23)


def _set_latency(root: Path, p2d: float, err: float, rtt: float):
    for tid in ("T01", "T02", "T03"):
        p = root / "browser" / "raw" / f"{tid}_samples.jsonl"

        def fn(rows):
            out = []
            for r in rows:
                gw = r["source_gateway_draw_unix"]
                client_draw = r["draw_unix"]
                r["source_publish_unix"] = gw - p2d / 1000.0
                r["publish_to_recv_ms"] = p2d - 3.0
                r["publish_to_decode_ms"] = p2d - 1.0
                r["publish_to_draw_ms"] = p2d
                r["publish_to_raf_ms"] = p2d + 2.0
                r["e2e_latency_ms"] = p2d
                r["e2e_error_ms"] = err
                r["clock_error_ms"] = err
                r["clock_rtt_ms"] = rtt
                r["clock_drift_ms_per_s"] = 0.1
                r["clock_updated_unix"] = client_draw - 1.0
                r["clock_age_ms"] = 1000.0
                r["source_gateway_recv_unix"] = gw - 0.003
                out.append(r)
            return out
        B.rewrite_jsonl(p, fn)
    B.reseal(root)


class FileAndEvidenceMissingTests(Base):
    def test_file_layer_tamper_without_reseal_rejected_exit23(self):
        root = self.fresh()
        p = root / "browser" / "raw" / "T01_buckets.jsonl"
        p.write_text(p.read_text(encoding="utf-8").replace('"valid_frames":25', '"valid_frames":24', 1),
                     encoding="utf-8")
        res = self.pf(root)
        self.assertFalse(res["summary"]["files_ok"])
        self.assertEqual(res["summary"]["exit_code"], 23)
        self.assertFalse(res["summary"]["software_preflight_ok"])
        probs = res["summary"]["problems"]
        self.assertTrue(any(p["code"] == "input_file_mismatch"
                            and p.get("file") == "browser/raw/T01_buckets.jsonl" for p in probs), probs)

    def test_remove_browser_dir_and_manifest_entries_rejected(self):
        """D3: removing browser/ plus its manifest entries must fail R4 with browser evidence missing."""
        root = self.fresh()
        shutil.rmtree(root / "browser")
        self.drop_manifest_entries(root, ["browser/"])
        res = self.pf(root)
        self.assertNotIn(res["summary"]["exit_code"], (0, 10))
        self.assertFalse(res["summary"]["software_preflight_ok"])
        self.assertFalse(res["summary"]["evidence_complete"])
        blob = json.dumps(res["watch_r4"], ensure_ascii=False)
        self.assertIn("browser_evidence_missing", blob)
        self.assertIn("R4.browser_summary", blob)

    def test_missing_terminal_probes_blocked(self):
        root = self.fresh()
        (root / "browser" / "raw" / "T02_probes.jsonl").unlink()
        self.drop_manifest_entries(root, ["browser/raw/T02_probes.jsonl"])
        m, ind = self.assert_rejected(root, "T02")
        self.assertEqual(m["checks_statuses"]["R4.terminal_probes"], "BLOCKED")
        self.assertFalse(m["evidence_complete"])
        res = self.pf(root)
        self.assertEqual(res["summary"]["exit_code"], 21)

    def test_missing_png_rejected_with_terminal_and_file(self):
        root = self.fresh()
        idx = json.loads((root / "browser" / "captures" / "captures_index.json").read_text())
        victim = idx["captures"][0]
        (root / victim["png"]).unlink()
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.captures_identity"], "FAIL")
        blob = json.dumps(m, ensure_ascii=False)
        self.assertIn(victim["terminal_id"] + ":capture_file_missing", blob)
        self.assertIn(victim["png"], blob)

    def test_corrupt_png_rejected_even_with_resigned_hash(self):
        root = self.fresh()
        idx_path = root / "browser" / "captures" / "captures_index.json"
        idx = json.loads(idx_path.read_text())
        victim = idx["captures"][1]
        bad = b"NOT_A_PNG" + b"\x00" * 40
        (root / victim["png"]).write_bytes(bad)
        victim["sha256"] = hashlib.sha256(bad).hexdigest()
        idx_path.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.captures_identity"], "FAIL")
        self.assertIn("capture_corrupt_png", json.dumps(m, ensure_ascii=False))

    def test_copied_single_terminal_probes_rejected(self):
        root = self.fresh()
        src = (root / "browser" / "raw" / "T01_probes.jsonl").read_text(encoding="utf-8")
        for tid in ("T02", "T03"):
            p = root / "browser" / "raw" / f"{tid}_probes.jsonl"
            rows = []
            for line in src.splitlines():
                r = json.loads(line)
                r["terminal_id"] = tid          # retagged copy to look like its own file
                rows.append(r)
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        blob = json.dumps(m, ensure_ascii=False)
        self.assertTrue("connection_id" in blob or "terminal_id" in blob)
        self.assertEqual(m["checks_statuses"]["R4.tier_dimensions"], "FAIL")

    def test_missing_quality_evidence_blocked(self):
        root = self.fresh()
        (root / "quality" / "b2_summary.json").unlink()
        self.drop_manifest_entries(root, ["quality/b2_summary.json"])
        m, _ = self.assert_rejected(root, "quality_evidence_missing")
        self.assertEqual(m["checks_statuses"]["R4.quality_b2"], "BLOCKED")
        res = self.pf(root)
        self.assertEqual(res["summary"]["exit_code"], 21)


class ContinuityAndCoverageTests(Base):
    def test_only_first_minute_blocks_overlap(self):
        root = self.fresh()
        for tid in ("T01", "T02", "T03"):
            for suf, keep in (("buckets", lambda r: r["gw_unix"] < B.BASE_UNIX + 60),
                              ("probes", lambda r: r["gw_unix"] < B.BASE_UNIX + 60),
                              ("heartbeats", lambda r: r["gw_unix"] < B.BASE_UNIX + 60),
                              ("samples", lambda r: r["source_gateway_draw_unix"] < B.BASE_UNIX + 60)):
                p = root / "browser" / "raw" / f"{tid}_{suf}.jsonl"
                B.rewrite_jsonl(p, lambda rows, keep=keep: [r for r in rows if keep(r)])
        # remove captures outside first minute (they are not required for this assertion)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.display_continuity"], "FAIL")
        self.assertLess(m["overlap_duration_s"], 1800.0)
        self.assertIn("overlap_", json.dumps(m, ensure_ascii=False))

    def test_hidden_period_splits_interval(self):
        root = self.fresh()
        for tid in ("T01", "T02", "T03"):
            p = root / "browser" / "raw" / f"{tid}_buckets.jsonl"

            def fn(rows):
                for r in rows:
                    if B.BASE_UNIX + 600 <= r["gw_unix"] < B.BASE_UNIX + 1100:
                        r["visible"] = False
                return rows
            B.rewrite_jsonl(p, fn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.display_continuity"], "FAIL")
        self.assertLess(m["overlap_duration_s"], 1800.0)

    def test_frozen_seconds_break_continuity(self):
        root = self.fresh()
        for tid in ("T01", "T02", "T03"):
            p = root / "browser" / "raw" / f"{tid}_buckets.jsonl"

            def fn(rows):
                for r in rows:
                    if B.BASE_UNIX + 300 <= r["gw_unix"] < B.BASE_UNIX + 900:
                        r["valid_frames"] = 0
                        r["distinct_frames"] = 0
                return rows
            B.rewrite_jsonl(p, fn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertLess(m["overlap_duration_s"], 1800.0)
        self.assertEqual(m["checks_statuses"]["R4.display_continuity"], "FAIL")

    def test_drawimage_only_without_render_callbacks_rejected(self):
        root = self.fresh()
        for tid in ("T01", "T02", "T03"):
            # probes: no render callbacks
            def fp(rows):
                for r in rows:
                    r["render_callbacks"] = 0
                return rows
            B.rewrite_jsonl(root / "browser" / "raw" / f"{tid}_probes.jsonl", fp)
            def fb(rows):
                for r in rows:
                    r["rendered_callbacks"] = 0
                return rows
            B.rewrite_jsonl(root / "browser" / "raw" / f"{tid}_buckets.jsonl", fb)
            def fs(rows):
                for r in rows:
                    r.pop("raf_unix", None)
                    r.pop("raf_mono_ms", None)
                    r.pop("draw_to_raf_ms", None)
                return rows
            B.rewrite_jsonl(root / "browser" / "raw" / f"{tid}_samples.jsonl", fs)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.render_evidence"], "FAIL")
        self.assertEqual(m["checks_statuses"]["R4.latency_measurement"], "FAIL")


class PageTierAndQualityTests(Base):
    def test_accept_page_instead_of_watch_rejected(self):
        root = self.fresh()
        def fn(d):
            d["page"] = "accept.html"
            d["used_accept_page"] = True
            for t in d["terminals"].values():
                t["page_marker"] = "accept.html"
        self.mutate_json(root, "browser/browser_summary.json", fn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.browser_summary"], "FAIL")
        self.assertIn("used_accept_page", json.dumps(m))

    def test_hd_label_but_sd_decoded_rejected(self):
        root = self.fresh()
        for suf in ("buckets", "probes"):
            p = root / "browser" / "raw" / f"T01_{suf}.jsonl"

            def fn(rows):
                for r in rows:
                    r["decoded_width"], r["decoded_height"] = 640, 360
                    r["header_width"], r["header_height"] = 640, 360
                    r["canvas_width"], r["canvas_height"] = 640, 360
                return rows
            B.rewrite_jsonl(p, fn)
        p = root / "browser" / "raw" / "T01_samples.jsonl"
        def fs(rows):
            for r in rows:
                r["decoded_width"], r["decoded_height"] = 640, 360
                r["header_width"], r["header_height"] = 640, 360
                r["canvas_width"], r["canvas_height"] = 640, 360
            return rows
        B.rewrite_jsonl(p, fs)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.tier_dimensions"], "FAIL")
        self.assertIn("T01:", json.dumps(m, ensure_ascii=False))

    def test_fake_720p_header_but_360_decoded_rejected(self):
        root = self.fresh()
        for suf in ("buckets", "probes"):
            p = root / "browser" / "raw" / f"T02_{suf}.jsonl"
            def fn(rows):
                for r in rows:
                    r["decoded_width"], r["decoded_height"] = 640, 360
                return rows
            B.rewrite_jsonl(p, fn)
        p = root / "browser" / "raw" / "T02_samples.jsonl"
        def fs(rows):
            for r in rows:
                r["decoded_width"], r["decoded_height"] = 640, 360
            return rows
        B.rewrite_jsonl(p, fs)
        # also make the captured PNG a 640x360 image but keep index pretending 720p
        idx_path = root / "browser" / "captures" / "captures_index.json"
        idx = json.loads(idx_path.read_text())
        small = B.solid_png(640, 360)
        for rec in idx["captures"]:
            if rec["terminal_id"] == "T02" and rec["segment"] == 0:
                (root / rec["png"]).write_bytes(small)
                rec["sha256"] = hashlib.sha256(small).hexdigest()
        idx_path.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.tier_dimensions"], "FAIL")
        self.assertEqual(m["checks_statuses"]["R4.captures_identity"], "FAIL")
        self.assertIn("capture_dims", json.dumps(m, ensure_ascii=False))

    def test_raw_with_event_composite_or_overlay_rejected(self):
        root = self.fresh()
        p = root / "browser" / "raw" / "T01_buckets.jsonl"
        B.rewrite_jsonl(p, lambda rows: [dict(r, layout="side_by_side;color=640x360;event=640x360;total=1280x360") for r in rows])
        # quality evidence honestly reports the raw overlay/composite failure
        def qfn(q):
            q["fov"]["raw_has_overlay"] = True
            q["fov"]["passed"] = False
        self.mutate_json(root, "quality/b2_summary.json", qfn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.tier_dimensions"], "FAIL")
        self.assertEqual(m["checks_statuses"]["R4.quality_b2"], "FAIL")

    def test_ocr_frame_timecode_and_loop_offset_conflict_rejected(self):
        root = self.fresh()
        p = root / "browser" / "raw" / "T02_probes.jsonl"
        def fn(rows):
            for i, r in enumerate(rows):
                if i == 50:
                    r["ocr"]["frame"] = (r["ocr"]["frame"] + 3) % B.FIXTURE_FRAMES
            return rows
        B.rewrite_jsonl(p, fn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.ocr_identity"], "FAIL")
        self.assertIn("timecode_mismatch", json.dumps(m))


class MeasurementProvenanceTests(Base):
    def test_copied_auto_value_as_independent_same_screen_rejected(self):
        root = self.fresh()
        s = B.read_jsonl(root / "browser" / "raw" / "T01_samples.jsonl")[0]
        idx = json.loads((root / "browser" / "captures" / "captures_index.json").read_text())
        cap = next(c for c in idx["captures"] if c["terminal_id"] == "T01")
        rec = {
            "event": "independent_measurement", "terminal_id": "T01",
            "source_frame_seq": s["source_frame_seq"], "latency_ms": 10.5,
            "method": "external_same_screen", "external_observer": "operator_phone",
            "independent_wall_unix": B.BASE_UNIX + 20.0,
            "capture_ref": cap["png"].replace("browser/", "", 1),
            "capture_sha256": cap["sha256"],
        }
        B.write_jsonl(root / "browser" / "independent_measurements.jsonl", [rec])
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.measurement_provenance"], "FAIL")
        self.assertIn("independent_value_copies_automatic", json.dumps(m))

    def test_cross_machine_uncalibrated_subtraction_rejected(self):
        root = self.fresh()
        p = root / "browser" / "raw" / "T02_samples.jsonl"
        def fn(rows):
            r = rows[0]
            # subtract client wall clock from gateway publish time without offset
            r["clock_offset_ms"] = 0.0
            gw_pub = r["source_publish_unix"]
            draw_client = r["draw_unix"]
            raw = max(0.0, (draw_client - gw_pub) * 1000.0)
            r["publish_to_draw_ms"] = raw
            r["e2e_latency_ms"] = raw
            r["publish_to_raf_ms"] = raw + 2.0
            return rows
        B.rewrite_jsonl(p, fn)
        B.reseal(root)
        m, _ = self.assert_rejected(root)
        self.assertEqual(m["checks_statuses"]["R4.latency_measurement"], "FAIL")


class LegacyCompatibilityTests(Base):
    def test_watch_r4_rejects_r3_style_manifest_without_browser(self):
        root = self.fresh()
        shutil.rmtree(root / "browser")
        self.drop_manifest_entries(root, ["browser/"])
        def fn(d):
            d["schema_revision"] = "p50r2"
            d["mode"] = "legacy"
        self.mutate_json(root, "run_manifest.json", fn)
        m = self.judge(root)
        self.assertNotEqual(m["status"], "PASS")
        self.assertNotIn(m["formal_a2_status"], ("PASS",))
        self.assertEqual(m["checks_statuses"]["R4.input_manifest"], "FAIL")
        self.assertFalse(m["evidence_complete"])

    def test_legacy_preflight_mode_does_not_accept_watch_r4_without_browser(self):
        root = self.fresh()
        try:
            res = self.pf(root, mode="legacy")
        except Exception:
            # Legacy R2 loader refuses an R4 manifest (terminals are objects, not ids).
            return
        self.assertNotEqual(res["summary"]["exit_code"], 0)
        self.assertNotIn(res["summary"]["exit_code"], (10,))
        self.assertFalse(res["summary"]["software_preflight_ok"])


if __name__ == "__main__":
    unittest.main()
