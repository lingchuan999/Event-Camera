"""独立复算器与一键预检的专项测试（D3）。"""
import ast
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
FROZEN = ROOT / "frozen_samples" / "p50r2-m4"
for p in (str(FIX), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_p50r1_fixtures as F  # noqa: E402
from evtest import a2, a2_ingest, independent, preflight  # noqa: E402
from evtest.contract import load_contract  # noqa: E402


class TestIndependentIsolation(unittest.TestCase):
    def test_independent_does_not_import_evtest(self):
        """独立复算器不得 import 主包或相对导入。"""
        src = (ROOT / "evtest" / "independent.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("evtest"),
                                     f"independent 导入了主包: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "independent 不得使用相对导入")
                if node.module:
                    self.assertFalse(node.module.startswith("evtest"))
                    self.assertNotIn(node.module, ("a2", "a2_ingest", "numstat",
                                                   "contract", "acceptance"))
        for forbidden in ("judge_a2", "load_bundle", "p95_linear", "numstat"):
            self.assertNotIn(f"import {forbidden}", src)

    def test_different_algorithm_declared(self):
        res = independent.recompute(str(ROOT / "out" / "short_sample_evidence"))
        self.assertEqual(res["algorithm"], "time-boundary-sweep")


class TestP95Boundaries(unittest.TestCase):
    def test_pct95_hand_computed(self):
        # [10,20,30,40] -> idx 2.85 -> 30 + 0.85*10 = 38.5
        self.assertAlmostEqual(independent.pct95([10, 20, 30, 40]), 38.5)
        # 20 个相等值 -> 自身
        self.assertEqual(independent.pct95([7.0] * 20), 7.0)
        # 单值
        self.assertEqual(independent.pct95([5.0]), 5.0)
        # 主算法同口径（R2 允许两套独立实现数值一致）
        self.assertAlmostEqual(a2.p95_linear([10, 20, 30, 40]), 38.5)

    def test_error_bound_three_series(self):
        r = a2.error_bound_p95([2000.0] * 20, [0.0] * 20, 2000.0)
        self.assertEqual(r["status"], "PASS")
        r = a2.error_bound_p95([2000.001] * 20, [0.0] * 20, 2000.0)
        self.assertEqual(r["status"], "FAIL")
        r = a2.error_bound_p95([1995.0] * 20, [10.0] * 20, 2000.0)
        self.assertEqual(r["status"], "BLOCKED")
        self.assertAlmostEqual(r["lower"], 1985.0)
        self.assertAlmostEqual(r["mid"], 1995.0)
        self.assertAlmostEqual(r["upper"], 2005.0)

    def test_three_series_sorted_independently(self):
        # 误差不同导致 lower/upper 排序与 v 不同：验证三者分别求 P95
        vals = [1990.0, 2100.0] + [100.0] * 18
        errs = [0.0, 0.0] + [50.0] * 18
        r = a2.error_bound_p95(vals, errs, 2000.0)
        # mid P95 约为 1990 + ...
        self.assertIsNotNone(r["lower"])
        self.assertIsNotNone(r["mid"])
        self.assertIsNotNone(r["upper"])
        self.assertGreaterEqual(r["upper"], r["mid"])
        self.assertGreaterEqual(r["mid"], r["lower"])


class TestSweepIntersection(unittest.TestCase):
    def test_sweep_matches_known_values(self):
        # A 两段，B/C 长段 -> 最长公共 50（两段各 50）
        per = {
            "A": [{"start": 0.0, "end": 100.0, "connection": "a1"},
                  {"start": 200.0, "end": 300.0, "connection": "a2"}],
            "B": [{"start": 50.0, "end": 250.0, "connection": "b1"}],
            "C": [{"start": 0.0, "end": 300.0, "connection": "c1"}],
        }
        res = independent.longest_common_by_sweep(per)
        self.assertAlmostEqual(res["duration_s"], 50.0)
        self.assertEqual(res["connections"]["A"], "a1")

    def test_sweep_no_common(self):
        per = {
            "A": [{"start": 0.0, "end": 10.0, "connection": "a"}],
            "B": [{"start": 20.0, "end": 30.0, "connection": "b"}],
            "C": [{"start": 0.0, "end": 30.0, "connection": "c"}],
        }
        self.assertIsNone(independent.longest_common_by_sweep(per))

    def test_sweep_does_not_merge_across_connections(self):
        # A 同终端两连接相邻 [0,100] [100,200]，不得合并为 200
        per = {
            "A": [{"start": 0.0, "end": 100.0, "connection": "a1"},
                  {"start": 100.0, "end": 200.0, "connection": "a2"}],
            "B": [{"start": 0.0, "end": 200.0, "connection": "b1"}],
            "C": [{"start": 0.0, "end": 200.0, "connection": "c1"}],
        }
        res = independent.longest_common_by_sweep(per)
        self.assertLessEqual(res["duration_s"], 100.0)

    def test_sweep_matches_product_on_case(self):
        # [0,1800],[600,2400],[1200,3000] -> 最长 600（三端交集 [1200,1800]）
        per = {
            "T01": [{"start": 0.0, "end": 1800.0, "connection": "c1"}],
            "T02": [{"start": 600.0, "end": 2400.0, "connection": "c2"}],
            "T03": [{"start": 1200.0, "end": 3000.0, "connection": "c3"}],
        }
        res = independent.longest_common_by_sweep(per)
        self.assertAlmostEqual(res["duration_s"], 600.0)


class TestHandComputableSmallCase(unittest.TestCase):
    def _case(self):
        rows = []
        # T01 [0,60], T02 [10,70], T03 [20,80] -> 公共 [20,60] = 40 秒
        rows += F.build_session("T01", start=0.0, duration=60.0, scenario="real",
                                n_samples=20, e2e_ms=100.0, e2e_error_ms=0.0)
        rows += F.build_session("T02", start=10.0, duration=60.0, scenario="real",
                                n_samples=20, e2e_ms=200.0, e2e_error_ms=0.0)
        rows += F.build_session("T03", start=20.0, duration=60.0, scenario="real",
                                n_samples=20, e2e_ms=300.0, e2e_error_ms=0.0,
                                network="cellular")
        return {"rows": rows, "registry": F.registry_rows(scenario="real"),
                "network": F.network_evidence_rows("T03", from_mono=10.0,
                                                   to_mono=90.0, scenario="real"),
                "manifest": F.make_manifest(scenario="real"), "imports": [],
                "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}

    def test_small_case_overlap_40s(self):
        case = self._case()
        with tempfile.TemporaryDirectory() as td:
            F.write_case(td, case)
            ind = independent.recompute(td, environment_kind="real")
            self.assertAlmostEqual(ind["overlap_duration_s"], 40.0, places=6)
            self.assertEqual(ind["status"], "FAIL")   # 40 < 1800
            b = a2_ingest.load_bundle(td, load_contract().log_files)
            out = a2.judge_a2(b.records, registry=b.registry,
                              network_evidence=b.network_evidence,
                              imports=b.imports, manifest=b.manifest,
                              declared=case["declared"], environment_kind="real")
            self.assertAlmostEqual(out.detail["overlap_duration_s"], 40.0, places=6)
            diff = independent.diff_with_main(ind, {
                "status": out.status, "observed": {
                    "algorithm_verdict": out.algorithm_verdict,
                    "overlap": out.detail.get("overlap"),
                    "latency": out.detail.get("latency")}})
            self.assertTrue(diff["ok"], diff["items"])


class TestPreflightExitCodes(unittest.TestCase):
    def _write(self, td, case):
        return F.write_case(td, case)

    def test_contract_hash_mismatch_exit_20(self):
        case = F.positive_case(scenario="real")
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            raw = json.loads((ROOT / "contract" / "interface_contract.json").read_text(encoding="utf-8"))
            raw["interface_r2"]["sha256"] = "0" * 64
            cpath = Path(td) / "bad_contract.json"
            cpath.write_text(json.dumps(raw), encoding="utf-8")
            res = preflight.run_preflight(
                td, str(Path(td) / "pf"), contract_path=str(cpath),
                declared_path=files["declared.json"], environment_kind="real",
                interface_path=str(FROZEN / "INTERFACE-R2.md"))
            self.assertEqual(res["summary"]["exit_code"], 20)
            self.assertFalse(res["summary"]["contract_ok"])

    def test_missing_evidence_exit_21(self):
        with tempfile.TemporaryDirectory() as td:
            declared = Path(td) / "declared.json"
            declared.write_text("{}", encoding="utf-8")
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=str(declared),
                                          environment_kind="simulated")
            self.assertEqual(res["summary"]["exit_code"], 21)
            self.assertFalse(res["summary"]["evidence_ok"])
            codes = [p["code"] for p in res["summary"]["problems"]]
            self.assertIn("required_evidence_missing", codes)

    def test_diff_mismatch_exit_22(self):
        case = F.positive_case(scenario="real")
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            with mock.patch.object(independent, "diff_with_main",
                                   return_value={"ok": False, "items": [], "per_terminal": {}}):
                res = preflight.run_preflight(
                    td, str(Path(td) / "pf"),
                    declared_path=files["declared.json"], environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 22)
            self.assertFalse(res["summary"]["diff_ok"])

    def test_simulated_positive_exit_10(self):
        case = F.positive_case(scenario="simulated")
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="simulated")
            self.assertEqual(res["summary"]["exit_code"], 10)
            self.assertTrue(res["summary"]["software_preflight_ok"])
            self.assertEqual(res["summary"]["formal_a2_status"], "BLOCKED")
            self.assertEqual(res["summary"]["formal_a2_algorithm_verdict"], "PASS")

    def test_preflight_markdown_rendered(self):
        case = F.positive_case(scenario="real")
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            md = preflight.render_markdown(res)
            self.assertIn("Preflight 报告", md)
            self.assertIn("退出码", md)


if __name__ == "__main__":
    unittest.main()
