"""Phase 5.0-R2 必测矩阵 A–J（DeepSeek-Flash-R2.md D4）。

每行多个独立变体；固定其余证据有效，只改一个因素，断言具体失败原因。
保留 R1 的 13 类（tests/test_a2_r1.py）并继续通过。
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"
FROZEN = ROOT / "frozen_samples" / "p50r2-m4" / "samples"
for p in (str(FIX), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_p50r1_fixtures as F  # noqa: E402
from evtest import a2, a2_ingest, independent, preflight  # noqa: E402
from evtest.contract import load_contract  # noqa: E402


# --------------------------------------------------------------------------
# 通用辅助
# --------------------------------------------------------------------------

def run(case, env="real"):
    recs = a2_ingest.records_from_rows(case["rows"], "client_sessions.jsonl")
    entries = a2_ingest.registry_from_rows(case.get("registry", []))
    net = a2_ingest.network_evidence_from_rows(case.get("network", []))
    imps = a2_ingest.import_rows_from_rows(case.get("imports", []))
    man = a2_ingest.manifest_from_obj(case["manifest"]) if case.get("manifest") else None
    return a2.judge_a2(recs, registry=entries, network_evidence=net, imports=imps,
                       manifest=man, declared=case.get("declared", {}),
                       environment_kind=env)


def check_map(out):
    return {c.check_id: c for c in out.checks}


def st(out, cid):
    c = check_map(out).get(cid)
    return c.status if c else None


def all_notes(out):
    return " | ".join(";".join(c.notes) for c in out.checks if c.notes)


def base_real():
    return F.positive_case(scenario="real")


def import_case(*, values=100.0, errors=5.0, n=20, batch_id="imp_0000000000000001",
                scenario="real", include_auto_e2e=False,
                path="same_screen_import", batch_total="auto",
                extra_imports=None, terminal="T01"):
    c = F.positive_case(scenario=scenario)
    lp = {"T01": "calibrated_clock", "T02": "calibrated_clock",
          "T03": "calibrated_clock"}
    lp[terminal] = path
    c["manifest"] = F.make_manifest(scenario=scenario, latency_path=lp)
    disp = [r for r in c["rows"] if r.get("terminal_id") == terminal
            and r.get("event") == "latency_sample"]
    if not include_auto_e2e:
        for r in disp:
            r["e2e_latency_ms"] = None
            r["e2e_basis"] = None
            r["e2e_error_ms"] = None
    seqs = [r["source_frame_seq"] for r in disp][:n]
    vals = values if isinstance(values, list) else [values] * len(seqs)
    errs = errors if isinstance(errors, list) else [errors] * len(seqs)
    total = len(seqs) if batch_total == "auto" else batch_total
    imps = F.import_rows(terminal, source_frame_seqs=seqs, values=vals, errors=errs,
                         batch_id=batch_id, batch_total=total, batch_complete=True,
                         scenario=scenario)
    c["imports"] = imps + list(extra_imports or [])
    return c


def hb(case, terminal="T01", i=0):
    rows = [r for r in case["rows"] if r.get("terminal_id") == terminal
            and r.get("event") == "playback_heartbeat"]
    return rows[i]


# ==========================================================================
# A 运行关联
# ==========================================================================

class TestR2_A_RunAssociation(unittest.TestCase):
    REG_FIELDS = ("run_id", "candidate_sha", "scenario", "gateway_clock_id")

    def test_registry_field_mismatch(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = base_real()
                bad = "run_ffffffffffffffff" if f == "run_id" else (
                    "0" * 40 if f == "candidate_sha" else (
                        "simulated" if f == "scenario" else "gwc_ffffffffffffffff"))
                for r in c["registry"]:
                    r[f] = bad
                out = run(c)
                self.assertEqual(st(out, "A2.device_registry"), "FAIL", f)
                self.assertNotEqual(out.status, "PASS")

    def test_registry_field_missing(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = base_real()
                for r in c["registry"]:
                    r.pop(f, None)
                out = run(c)
                self.assertNotEqual(st(out, "A2.device_registry"), "PASS")
                self.assertNotEqual(out.status, "PASS")

    def test_network_field_mismatch(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = base_real()
                bad = "run_ffffffffffffffff" if f == "run_id" else (
                    "0" * 40 if f == "candidate_sha" else (
                        "simulated" if f == "scenario" else "gwc_ffffffffffffffff"))
                for r in c["network"]:
                    r[f] = bad
                out = run(c)
                self.assertEqual(st(out, "A2.T03.network"), "FAIL", f)

    def test_network_field_missing(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = base_real()
                for r in c["network"]:
                    r.pop(f, None)
                out = run(c)
                self.assertNotEqual(st(out, "A2.T03.network"), "PASS")

    def test_import_field_mismatch(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = import_case()
                bad = "run_ffffffffffffffff" if f == "run_id" else (
                    "0" * 40 if f == "candidate_sha" else (
                        "simulated" if f == "scenario" else "gwc_ffffffffffffffff"))
                for r in c["imports"]:
                    r[f] = bad
                out = run(c)
                self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL", f)
                self.assertNotEqual(out.status, "PASS")

    def test_session_record_field_mismatch(self):
        for f in self.REG_FIELDS:
            with self.subTest(field=f):
                c = base_real()
                bad = "run_ffffffffffffffff" if f == "run_id" else (
                    "0" * 40 if f == "candidate_sha" else (
                        "simulated" if f == "scenario" else "gwc_ffffffffffffffff"))
                hb(c, "T01", 5)[f] = bad
                out = run(c)
                self.assertEqual(st(out, "A2.provenance"), "FAIL", f)

    def test_session_record_assoc_missing(self):
        for f in ("run_id", "candidate_sha", "scenario", "gateway_clock_id"):
            with self.subTest(field=f):
                c = base_real()
                hb(c, "T01", 5).pop(f, None)
                out = run(c)
                self.assertEqual(st(out, "A2.association_fields"), "BLOCKED", f)


# ==========================================================================
# B 连接归属
# ==========================================================================

class TestR2_B_ConnectionOwnership(unittest.TestCase):
    def test_network_evidence_on_other_connection_of_same_terminal(self):
        """T03 有第二个连接；网络证明只对第二个连接，未覆盖合格连接 -> FAIL。"""
        c = base_real()
        c["rows"] += F.build_session(
            "T03", connection_id="con_3030303030303033", start=1800.0,
            duration=100.0, scenario="real", network="cellular",
            client_seq_start=1, frame_start=900000)
        # 网络佐证改为第二个连接（覆盖第二个连接区间）
        c["network"] = F.network_evidence_rows(
            "T03", from_mono=1790.0, to_mono=1910.0,
            connection_id="con_3030303030303033", scenario="real")
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_network_evidence_wrong_terminal(self):
        c = base_real()
        for r in c["network"]:
            r["terminal_id"] = "T02"
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "BLOCKED")

    def test_network_evidence_validity_partial_window(self):
        c = base_real()
        c["network"] = F.network_evidence_rows(
            "T03", from_mono=-60.0, to_mono=900.0, scenario="real")
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "FAIL")

    def test_network_evidence_missing_for_connection(self):
        c = base_real()
        c["network"] = []
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "BLOCKED")

    def test_reconnect_switches_network(self):
        """T03 900s 时重连换连接并切到 wifi：区间切断且网络违规。"""
        c = base_real()
        # 去掉 T03 后半段心跳；追加第二连接（wifi）
        c["rows"] = [r for r in c["rows"] if not (
            r.get("terminal_id") == "T03" and r.get("event") in (
                "playback_heartbeat", "latency_sample") and
            float(r.get("ts_mono") or 0) > 900.0)]
        c["rows"] += F.build_session(
            "T03", connection_id="con_3131313131313133", start=900.0,
            duration=900.0, scenario="real", network="wifi",
            client_seq_start=1, frame_start=800000)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertLess(out.detail["overlap_duration_s"], 1800.0)

    def test_network_evidence_conflicting_kinds(self):
        c = base_real()
        c["network"] += F.network_evidence_rows(
            "T03", from_mono=-60.0, to_mono=1900.0, network_kind="wifi",
            evidence_ref="evidence/network/T03-wifi.jpg", scenario="real")
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")


# ==========================================================================
# C 序号（client_seq）
# ==========================================================================

class TestR2_C_ClientSeq(unittest.TestCase):
    def _set(self, case, terminal, event_index, value, *, event=None):
        rows = [r for r in case["rows"] if r.get("terminal_id") == terminal
                and (event is None or r.get("event") == event)
                and r.get("event") in a2.CLIENT_EVENT_TYPES]
        rows[event_index]["client_seq"] = value

    def test_column_missing(self):
        c = base_real()
        for r in c["rows"]:
            r.pop("client_seq", None)
        out = run(c)
        self.assertEqual(st(out, "A2.T01.client_seq"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_single_missing(self):
        c = base_real()
        hb(c, "T01", 10).pop("client_seq")
        out = run(c)
        self.assertEqual(st(out, "A2.T01.client_seq"), "FAIL")

    def test_null(self):
        c = base_real()
        hb(c, "T01", 10)["client_seq"] = None
        self.assertEqual(st(run(c), "A2.T01.client_seq"), "FAIL")

    def test_zero_and_negative(self):
        for bad in (0, -1):
            with self.subTest(v=bad):
                c = base_real()
                hb(c, "T01", 10)["client_seq"] = bad
                self.assertEqual(st(run(c), "A2.T01.client_seq"), "FAIL")

    def test_bad_types(self):
        for bad in (True, 5.0, "5"):
            with self.subTest(v=bad):
                c = base_real()
                hb(c, "T01", 10)["client_seq"] = bad
                out = run(c)
                self.assertEqual(st(out, "A2.T01.client_seq"), "FAIL")
                self.assertEqual(st(out, "A2.data_quality"), "FAIL")

    def test_duplicate(self):
        c = base_real()
        hbs = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "playback_heartbeat"]
        hbs[10]["client_seq"] = hbs[9]["client_seq"]
        self.assertEqual(st(run(c), "A2.T01.client_seq"), "FAIL")

    def test_regress(self):
        c = base_real()
        hbs = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "playback_heartbeat"]
        hbs[10]["client_seq"] = hbs[9]["client_seq"] - 1
        self.assertEqual(st(run(c), "A2.T01.client_seq"), "FAIL")

    def test_gap(self):
        c = base_real()
        hbs = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "playback_heartbeat"]
        hbs[10]["client_seq"] = hbs[9]["client_seq"] + 2
        out = run(c)
        self.assertEqual(st(out, "A2.T01.client_seq"), "FAIL")
        issues = out.detail["client_seq"]["T01"]
        self.assertTrue(any(it.get("reason") == "client_seq_gap_or_start"
                            for rep in issues.values() for it in rep["issues"]))

    def test_duplicate_across_client_event_types(self):
        c = base_real()
        hbs = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "playback_heartbeat"]
        samples = [r for r in c["rows"] if r.get("terminal_id") == "T01"
                   and r.get("event") == "latency_sample"]
        samples[5]["client_seq"] = hbs[5]["client_seq"]
        self.assertEqual(st(run(c), "A2.T01.client_seq"), "FAIL")

    def test_new_connection_starts_at_one_is_valid(self):
        c = base_real()
        # 在 1800 之后加第二连接，client_seq 从 1 重新开始（合法）
        c["rows"] += F.build_session(
            "T03", connection_id="con_3030303030303033", start=1800.0,
            duration=100.0, scenario="real", network="cellular",
            client_seq_start=1, frame_start=900000)
        out = run(c)
        self.assertEqual(st(out, "A2.T03.client_seq"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")


# ==========================================================================
# D 身份
# ==========================================================================

class TestR2_D_Identity(unittest.TestCase):
    def test_same_device_multiple_logins_not_extra_device(self):
        c = base_real()
        c["rows"] += F.build_session(
            "T01", connection_id="con_1111111111111111", start=1800.0,
            duration=100.0, scenario="real", network="lan",
            client_seq_start=1, frame_start=700000)
        out = run(c)
        self.assertEqual(st(out, "A2.all_devices_present"), "PASS")
        self.assertEqual(st(out, "A2.device_registry"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")

    def test_single_mobile_only(self):
        c = base_real()
        c["rows"] = [r for r in c["rows"] if r.get("terminal_id") == "T03"]
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.all_devices_present"), "BLOCKED")

    def test_no_independent_proof(self):
        c = base_real()
        for r in c["registry"]:
            r["verification_method"] = "none"
            r["verification_ref"] = None
            r["verified_unix"] = None
        out = run(c)
        self.assertEqual(st(out, "A2.device_registry"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_same_photo_for_three_terminals(self):
        c = base_real()
        for r in c["registry"]:
            r["verification_ref"] = "evidence/terminals/shared-photo.jpg"
        out = run(c)
        self.assertEqual(st(out, "A2.device_registry"), "BLOCKED")
        self.assertIn("复用", all_notes(out))
        self.assertNotEqual(out.status, "PASS")

    def test_three_desktops_no_mobile(self):
        c = base_real()
        for r in c["registry"]:
            r["expected_kind"] = "desktop"
            r["expected_network"] = "lan"
        for r in c["rows"]:
            if r.get("terminal_id") == "T03":
                r["network_kind"] = "lan"
        out = run(c)
        self.assertEqual(st(out, "A2.device_registry"), "BLOCKED")
        self.assertIn("缺少手机", all_notes(out))


# ==========================================================================
# E 导入
# ==========================================================================

class TestR2_E_OfflineImport(unittest.TestCase):
    def test_complete_import_passes_and_values_used(self):
        c = import_case(values=120.0, errors=10.0)
        out = run(c)
        self.assertEqual(out.status, "PASS")
        lat = out.detail["latency"]["T01"]
        self.assertEqual(lat["path"], "same_screen_import")
        self.assertEqual(lat["valid_unique_in_window"], 20)
        self.assertEqual(lat["p95_ms"]["mid"], 120.0)
        self.assertEqual(lat["p95_ms"]["upper"], 130.0)
        self.assertEqual(lat["import"]["reasons"].get("summary_only_row", 0), 0)

    def test_count_only_batch_not_counted(self):
        c = import_case()
        c["imports"] = [{
            "schema_revision": F.SCHEMA, "run_id": F.RUN_ID,
            "candidate_sha": F.SHA, "scenario": "real",
            "gateway_clock_id": F.GWC, "terminal_id": "T01",
            "connection_id": F.CONN["T01"], "event": "e2e_import_batch",
            "batch_id": "imp_batch_only_0001", "method": "same_screen_video",
            "evidence_ref": "evidence/e2e/T01.mp4", "samples": 20,
            "batch_digest": "deadbeef", "operator": "admin1",
            "verified_unix": F.BASE_UNIX + 10.0,
        }]
        out = run(c)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        self.assertEqual(out.detail["latency"]["T01"]["import"]["valid_bound"], 0)
        self.assertGreaterEqual(out.detail["latency"]["T01"]["import"]["summary_rows"], 1)
        self.assertNotEqual(out.status, "PASS")

    def test_truncated_batch_not_counted(self):
        c = import_case(batch_total=25)   # 只有 20 行，声明 25 → 不完整
        out = run(c)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        reasons = out.detail["latency"]["T01"]["import"]["reasons"]
        self.assertGreaterEqual(reasons.get("incomplete_batch", 0), 1)
        self.assertNotEqual(out.status, "PASS")

    def test_missing_error_basis(self):
        c = import_case(errors=None)
        for r in c["imports"]:
            r.pop("e2e_error_ms", None)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        reasons = out.detail["latency"]["T01"]["import"]["reasons"]
        self.assertGreater(reasons.get("missing_error_basis", 0), 0)

    def test_missing_frame_ref(self):
        c = import_case()
        for r in c["imports"]:
            r.pop("frame_ref", None)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        reasons = out.detail["latency"]["T01"]["import"]["reasons"]
        self.assertGreater(reasons.get("missing_frame_ref", 0), 0)

    def test_conflicting_batch_isolated(self):
        """R3: a conflicting/duplicate append is an integrity violation, not PASS."""
        c = import_case()
        conflict = copy.deepcopy(c["imports"][:20])
        for r in conflict:
            r["e2e_latency_ms"] = 99.0  # 同批不同内容
            r["batch_digest"] = "a" * 64
        c["imports"] = c["imports"] + conflict
        out = run(c)
        self.assertEqual(st(out, "A2.import_integrity"), "FAIL")
        batches = out.detail["latency"]["T01"]["import"]["batches"]
        self.assertTrue(any(b["status"] in ("conflict", "incomplete") for b in batches))
        self.assertEqual(out.status, "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_import_for_undisplayed_frame(self):
        c = import_case()
        # 把一条导入的源帧改成 T01 从未显示过的序号，并保持摘要自洽（测绑定层）
        c["imports"][0]["source_frame_seq"] = 999999
        F.rebind_import_digest(c["imports"])
        out = run(c)
        reasons = out.detail["latency"]["T01"]["import"]["reasons"]
        self.assertGreater(reasons.get("no_display_record", 0), 0)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        self.assertEqual(st(out, "A2.import_integrity"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_import_field_missing_connection(self):
        c = import_case()
        for r in c["imports"]:
            r.pop("connection_id", None)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")

    def test_import_value_missing(self):
        c = import_case()
        for r in c["imports"]:
            r["e2e_latency_ms"] = None
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(out.detail["latency"]["T01"]["valid_unique_in_window"], 0)


# ==========================================================================
# F 双来源
# ==========================================================================

class TestR2_F_DualSource(unittest.TestCase):
    def test_calibrated_path_ignores_import_even_if_faster(self):
        c = import_case(include_auto_e2e=True, path="calibrated_clock",
                        values=5.0, errors=0.0)  # 导入更快
        out = run(c)
        lat = out.detail["latency"]["T01"]
        self.assertEqual(lat["path"], "calibrated_clock")
        # 采用自动值 100.0，而不是导入的 5.0
        self.assertEqual(lat["p95_ms"]["mid"], 100.0)
        self.assertEqual(lat["import"]["valid_bound"], 20)  # 原始导入仍保留

    def test_import_path_ignores_auto_even_if_faster(self):
        c = import_case(include_auto_e2e=True, path="same_screen_import",
                        values=300.0, errors=0.0)  # 导入更慢
        out = run(c)
        lat = out.detail["latency"]["T01"]
        self.assertEqual(lat["path"], "same_screen_import")
        self.assertEqual(lat["p95_ms"]["mid"], 300.0)
        self.assertEqual(lat["valid_unique_in_window"], 20)

    def test_import_row_order_does_not_change_result(self):
        """R3: reordering log rows changes canonical order/summary position -> reject."""
        c1 = import_case()
        c2 = import_case()
        # 保持摘要仍在末尾，只把样本行倒序：顺序改变必须使摘要失配。
        c2["imports"] = list(reversed(c2["imports"][:-1])) + [c2["imports"][-1]]
        o1, o2 = run(c1), run(c2)
        self.assertEqual(o1.status, "PASS")
        self.assertEqual(st(o2, "A2.import_integrity"), "FAIL")
        self.assertNotEqual(o2.status, "PASS")
        imp2 = o2.detail["latency"]["T01"]["import"]
        self.assertEqual(imp2["valid_bound"], 0)
        self.assertIn("digest_mismatch", imp2["reasons"])
        # 整段倒序（摘要前置）也必须被拦截。
        c3 = import_case()
        c3["imports"] = list(reversed(c3["imports"]))
        o3 = run(c3)
        self.assertEqual(st(o3, "A2.import_integrity"), "FAIL")
        self.assertNotEqual(o3.status, "PASS")

    def test_duplicate_import_batch_retry_counts_once(self):
        """R3: duplicated log block (second summary) is rejected; gateway retries stay idempotent."""
        c = import_case()
        c["imports"] = c["imports"] + copy.deepcopy(c["imports"])
        out = run(c)
        self.assertEqual(st(out, "A2.import_integrity"), "FAIL")
        self.assertEqual(out.status, "FAIL")
        self.assertNotEqual(out.status, "PASS")


# ==========================================================================
# G 采样与时长
# ==========================================================================

class TestR2_G_SamplingAndDuration(unittest.TestCase):
    def test_19_samples_fail_20_pass(self):
        o19 = run(F.positive_case(scenario="real", n_samples=19))
        self.assertEqual(st(o19, "A2.T01.latency_samples"), "FAIL")
        self.assertNotEqual(o19.status, "PASS")
        o20 = run(F.positive_case(scenario="real", n_samples=20))
        self.assertEqual(st(o20, "A2.T01.latency_samples"), "PASS")
        self.assertEqual(o20.algorithm_verdict, "PASS")

    def test_overlap_boundary(self):
        self.assertEqual(st(run(F.positive_case(scenario="real", overlap_s=1799.999)),
                             "A2.overlap"), "FAIL")
        self.assertEqual(st(run(F.positive_case(scenario="real", overlap_s=1800.0)),
                             "A2.overlap"), "PASS")
        self.assertEqual(st(run(F.positive_case(scenario="real", overlap_s=1800.001)),
                             "A2.overlap"), "PASS")

    def test_heartbeat_interval_3s_ok_3001_ms_breaks(self):
        rows = []
        for tid in ("T01", "T02", "T03"):
            rows += F.build_session(
                tid, duration=1800.0, interval=3.0, scenario="real",
                n_samples=20, network="cellular" if tid == "T03" else None)
        c = {"rows": rows, "registry": F.registry_rows(scenario="real"),
             "network": F.network_evidence_rows("T03", scenario="real"),
             "manifest": F.make_manifest(scenario="real"),
             "imports": [], "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        c2 = copy.deepcopy(c)
        # 3.001s 间隔
        rows2 = []
        for tid in ("T01", "T02", "T03"):
            rows2 += F.build_session(
                tid, duration=1800.0, interval=3.001, scenario="real",
                n_samples=20, network="cellular" if tid == "T03" else None)
        c2["rows"] = rows2
        o1 = run(c)
        self.assertEqual(st(o1, "A2.overlap"), "PASS")
        self.assertEqual(o1.algorithm_verdict, "PASS")
        o2 = run(c2)
        self.assertEqual(st(o2, "A2.overlap"), "FAIL")
        self.assertNotEqual(o2.status, "PASS")

    def test_first_frame_boundary(self):
        self.assertEqual(st(run(F.positive_case(scenario="real", first_latency_ms=8000.0)),
                             "A2.T01.first_frame"), "PASS")
        self.assertEqual(st(run(F.positive_case(scenario="real", first_latency_ms=8000.001)),
                             "A2.T01.first_frame"), "FAIL")

    def test_out_of_window_samples_rejected(self):
        c = base_real()
        t01 = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "latency_sample"]
        for r in t01[:3]:
            r["ts_mono"] = -5.0
            r["ts_unix"] = F.BASE_UNIX - 5.0
        out = run(c)
        self.assertEqual(out.detail["latency"]["T01"]["out_of_window"], 3)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")

    def test_freeze_offline_refresh_multi_segment(self):
        # 冻结（frame_fresh false）
        c = base_real()
        hb(c, "T01", 900)["frame_fresh"] = False
        self.assertEqual(st(run(c), "A2.overlap"), "FAIL")
        # 掉线
        c2 = base_real()
        c2["rows"].append(F.client_event("T01", ts_mono=900.0,
                                         kind="stream_disconnect", scenario="real"))
        self.assertEqual(st(run(c2), "A2.overlap"), "FAIL")
        # 人工刷新
        c3 = base_real()
        c3["rows"].append(F.client_event("T01", ts_mono=900.0,
                                         kind="manual_refresh", scenario="real"))
        o3 = run(c3)
        self.assertEqual(st(o3, "A2.no_refresh"), "FAIL")
        self.assertEqual(st(o3, "A2.overlap"), "FAIL")
        # 多段相加（中段 100s 缺失 -> 两段各 <1800）
        c4 = base_real()
        c4["rows"] = [r for r in c4["rows"] if not (
            r.get("terminal_id") == "T01" and r.get("event") == "playback_heartbeat"
            and 900.0 < float(r.get("ts_mono") or 0) < 1000.0)]
        o4 = run(c4)
        self.assertLess(o4.detail["overlap_duration_s"], 1800.0)
        self.assertEqual(st(o4, "A2.overlap"), "FAIL")


# ==========================================================================
# H 误差边界
# ==========================================================================

class TestR2_H_ErrorBoundaries(unittest.TestCase):
    def test_exact_threshold_zero_error_passes(self):
        # 电脑 2000ms 恰好达标；手机 5000ms 恰好达标
        for tid, val, limit in (("T01", 2000.0, 2000.0), ("T03", 5000.0, 5000.0)):
            with self.subTest(tid=tid):
                rows = F.build_session(tid, duration=1800.0, scenario="real",
                                       e2e_ms=val, e2e_error_ms=0.0,
                                       network="cellular" if tid == "T03" else None)
                c = {"rows": rows, "registry": F.registry_rows(scenario="real"),
                     "network": F.network_evidence_rows("T03", scenario="real"),
                     "manifest": F.make_manifest(scenario="real"), "imports": [],
                     "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
                out = run(c)
                self.assertEqual(st(out, f"A2.{tid}.latency_p95"), "PASS")

    def test_over_by_0_001_fails(self):
        for tid, val in (("T01", 2000.001), ("T03", 5000.001)):
            with self.subTest(tid=tid):
                rows = F.build_session(tid, duration=1800.0, scenario="real",
                                       e2e_ms=val, e2e_error_ms=0.0,
                                       network="cellular" if tid == "T03" else None)
                c = {"rows": rows, "registry": F.registry_rows(scenario="real"),
                     "network": F.network_evidence_rows("T03", scenario="real"),
                     "manifest": F.make_manifest(scenario="real"), "imports": [],
                     "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
                out = run(c)
                self.assertEqual(st(out, f"A2.{tid}.latency_p95"), "FAIL")

    def test_upper_crossing_blocked(self):
        # 桌面 v=1995 e=10：lower 1985 <= 2000 < upper 2005 -> BLOCKED
        c = F.positive_case(scenario="real", e2e_ms=1995.0, e2e_error_ms=10.0)
        out = run(c)
        self.assertEqual(st(out, "A2.T01.latency_p95"), "BLOCKED")
        # 手机 4995 ± 10 -> lower 4985, upper 5005 -> BLOCKED
        rows = F.build_session("T03", duration=1800.0, scenario="real",
                               e2e_ms=4995.0, e2e_error_ms=10.0,
                               network="cellular")
        c2 = {"rows": rows, "registry": F.registry_rows(scenario="real"),
              "network": F.network_evidence_rows("T03", scenario="real"),
              "manifest": F.make_manifest(scenario="real"), "imports": [],
              "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        self.assertEqual(st(run(c2), "A2.T03.latency_p95"), "BLOCKED")

    def test_lower_over_limit_fails(self):
        c = F.positive_case(scenario="real", e2e_ms=2005.0, e2e_error_ms=0.0)
        self.assertEqual(st(run(c), "A2.T01.latency_p95"), "FAIL")

    def test_nan_inf_negative_detected(self):
        for bad in (float("nan"), float("inf"), -5.0):
            with self.subTest(v=repr(bad)):
                c = base_real()
                t01 = [r for r in c["rows"] if r.get("terminal_id") == "T01"
                       and r.get("event") == "latency_sample"]
                t01[0]["e2e_latency_ms"] = bad
                out = run(c)
                self.assertNotEqual(out.status, "PASS")
                self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")


# ==========================================================================
# I 来源（模拟/实机）
# ==========================================================================

class TestR2_I_Provenance(unittest.TestCase):
    def test_simulated_algorithm_pass_formal_blocked(self):
        out = run(F.positive_case(scenario="simulated"), env="simulated")
        self.assertEqual(out.algorithm_verdict, "PASS")
        self.assertEqual(out.status, "BLOCKED")

    def test_real_full_pass(self):
        out = run(base_real(), env="real")
        self.assertEqual(out.algorithm_verdict, "PASS")
        self.assertEqual(out.status, "PASS")

    def test_mixed_legacy_record_not_upgraded(self):
        c = base_real()
        hb(c, "T01", 5)["schema_revision"] = "p50r1"
        out = run(c)
        self.assertEqual(st(out, "A2.schema_revision"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_only_change_real_label_in_declared(self):
        c = F.positive_case(scenario="simulated")
        c["declared"]["scenario"] = "real"
        out = run(c, env="real")
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.run_manifest"), "FAIL")

    def test_only_change_manifest_real_label(self):
        c = F.positive_case(scenario="simulated")
        c["manifest"]["scenario"] = "real"
        c["declared"]["scenario"] = "real"
        out = run(c, env="real")
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.provenance"), "FAIL")

    def test_missing_verification_list(self):
        c = base_real()
        c["registry"] = []
        out = run(c)
        self.assertEqual(st(out, "A2.device_registry"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")


# ==========================================================================
# J 联合入口：短例、完整正例、删改定位（CLI/API/独立复算）
# ==========================================================================

class TestR2_J_JointEntry(unittest.TestCase):
    def test_gateway_short_samples_parse_with_expected_gaps(self):
        if not FROZEN.is_dir():
            self.fail(f"缺少冻结样例目录: {FROZEN}")
        c = load_contract()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "logs").mkdir()
            (d / "logs" / "test_registry.jsonl").write_bytes(
                (FROZEN / "r2_registry.jsonl").read_bytes())
            (d / "logs" / "client_sessions.jsonl").write_bytes(
                (FROZEN / "r2_client_sessions.jsonl").read_bytes())
            (d / "logs" / "test_e2e_import.jsonl").write_bytes(
                (FROZEN / "r2_success_import.jsonl").read_bytes())
            b = a2_ingest.load_bundle(td, c.log_files)
            self.assertEqual(b.errors, [])
            self.assertEqual(len(b.records), 8)
            self.assertEqual(len(b.registry), 1)
            self.assertEqual(len(b.imports), 4)
            self.assertEqual(
                sorted({r.event for r in b.records}),
                ["client_event", "client_first_display", "latency_sample",
                 "playback_heartbeat", "proxy_first_frame", "session_end"])
            out = a2.judge_a2(b.records, registry=b.registry,
                              network_evidence=b.network_evidence,
                              imports=b.imports, manifest=b.manifest,
                              declared={}, environment_kind="simulated")
            cm = check_map(out)
            self.assertEqual(cm["A2.schema_revision"].status, "PASS")
            self.assertEqual(cm["A2.T01.client_seq"].status, "PASS")
            self.assertEqual(cm["A2.T01.required_fields"].status, "PASS")
            self.assertEqual(cm["A2.run_manifest"].status, "BLOCKED")
            self.assertEqual(cm["A2.all_devices_present"].status, "BLOCKED")
            self.assertEqual(cm["A2.T01.coverage"].status, "BLOCKED")
            self.assertEqual(cm["A2.T01.first_frame"].status, "PASS")
            self.assertEqual(cm["A2.T01.terminal_state"].status, "PASS")
            self.assertNotEqual(out.status, "PASS")
            self.assertNotEqual(out.algorithm_verdict, "PASS")

    def _write(self, td, case):
        files = F.write_case(td, case)
        return files

    def test_complete_auto_positive_via_cli_api_independent_preflight(self):
        case = base_real()
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            out_pf = str(Path(td) / "pf")
            res = preflight.run_preflight(td, out_pf,
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 0)
            self.assertEqual(res["summary"]["formal_a2_status"], "PASS")
            self.assertTrue(res["diff"]["ok"])
            self.assertEqual(res["independent"]["algorithm_verdict"], "PASS")
            self.assertEqual(res["independent"]["status"], "PASS")
            api = run(case)
            self.assertEqual(api.status, res["summary"]["formal_a2_status"])

    def test_complete_import_positive_via_preflight(self):
        case = import_case(values=120.0, errors=10.0)
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["exit_code"], 0)
            self.assertEqual(res["summary"]["formal_a2_status"], "PASS")
            self.assertTrue(res["diff"]["ok"])
            ind_t01 = res["independent"]["latency"]["T01"]
            self.assertEqual(ind_t01["n"], 20)
            self.assertEqual(ind_t01["p95"]["mid"], 120.0)

    def test_tampered_copy_detected_by_cli_api_independent(self):
        case = base_real()
        with tempfile.TemporaryDirectory() as td:
            # 删掉全部 client_seq（副本篡改）
            for r in case["rows"]:
                r.pop("client_seq", None)
            files = self._write(td, case)
            out_dir = str(Path(td) / "out")
            cmd = [sys.executable, "-B", "-m", "evtest", "acceptance",
                   "--evidence-root", td, "--run-id", "tamper",
                   "--declared", files["declared.json"],
                   "--environment", "real", "--out", out_dir]
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-1500:])
            doc = json.loads((Path(out_dir) / "acceptance.json").read_text(encoding="utf-8"))
            a2c = [c for c in doc["checks"] if c["id"] == "A2_multi_client"][0]
            self.assertNotEqual(a2c["status"], "PASS")
            self.assertEqual(
                (a2c["observed"]["sub_check_statuses"] or {}).get("A2.T01.client_seq"),
                "BLOCKED")
            api = run(case)
            self.assertNotEqual(api.status, "PASS")
            self.assertEqual(api.status, a2c["status"])
            ind = independent.recompute(td, environment_kind="real")
            self.assertNotEqual(ind["algorithm_verdict"], "PASS")
            self.assertNotEqual(ind["status"], "PASS")
            self.assertTrue(any("client_seq" in r for r in
                                (ind["fatal_reasons"] + ind["blocked_reasons"])))

    def test_tampered_network_run_id_detected_everywhere(self):
        case = base_real()
        for r in case["network"]:
            r["run_id"] = "run_ffffffffffffffff"
        with tempfile.TemporaryDirectory() as td:
            files = self._write(td, case)
            api = run(case)
            self.assertEqual(api.status, "FAIL")
            ind = independent.recompute(td, environment_kind="real")
            self.assertNotEqual(ind["status"], "PASS")
            res = preflight.run_preflight(td, str(Path(td) / "pf"),
                                          declared_path=files["declared.json"],
                                          environment_kind="real")
            self.assertEqual(res["summary"]["formal_a2_status"], "FAIL")
            self.assertEqual(res["summary"]["exit_code"], 10)


if __name__ == "__main__":
    unittest.main()
