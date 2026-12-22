"""Phase 5.0-R1 A2 回归矩阵（13 类，对应 R1 任务书 D3）。

每类都是独立用例：负例只改一个关键条件，断言对应原因，
避免因为共同缺字段而「碰巧全部失败」。
全部使用虚拟时间夹具，不等待真实 30 分钟。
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
for p in (str(FIX), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_p50r1_fixtures as F  # noqa: E402
from evtest import a2, a2_ingest  # noqa: E402


# --------------------------------------------------------------------------
# 通用辅助
# --------------------------------------------------------------------------

def run(case, env="simulated"):
    recs = a2_ingest.records_from_rows(case["rows"], "client_sessions.jsonl")
    reg = a2_ingest.registry_from_rows(case.get("registry", []))
    net = a2_ingest.network_evidence_from_rows(case.get("network", []))
    imps = a2_ingest.import_rows_from_rows(case.get("imports", []))
    man = (a2_ingest.manifest_from_obj(case["manifest"])
           if case.get("manifest") else None)
    return a2.judge_a2(recs, registry=reg, network_evidence=net, imports=imps,
                       manifest=man, declared=case.get("declared", {}),
                       environment_kind=env)


def sub(out, cid):
    return {c.check_id: c for c in out.checks}.get(cid)


def st(out, cid):
    c = sub(out, cid)
    return c.status if c is not None else None


def all_notes(out):
    return " | ".join(";".join(c.notes) for c in out.checks if c.notes)


def drop(rows, pred):
    return [r for r in rows if not pred(r)]


def base():
    return F.positive_case()


# --------------------------------------------------------------------------
# 1 原始误判：仅手机 + 声明 1800 秒
# --------------------------------------------------------------------------

class TestR1_01_OriginalMisjudgment(unittest.TestCase):
    def _legacy_phone_rows(self):
        dev = "dev_0000000000000003"
        rows = [{
            "event": "first_frame", "session_id": "ses_0003",
            "device_id": dev, "client_kind": "mobile",
            "transport": "cellular", "first_frame_latency_mono": 3.0,
        }]
        for i in range(25):
            rows.append({
                "event": "latency_sample", "session_id": "ses_0003",
                "device_id": dev, "latency_mono": 0.4,
                "frame_seq": i, "transport": "cellular",
            })
        return rows

    def test_phone_only_declared_1800_not_pass(self):
        case = {
            "rows": self._legacy_phone_rows(),
            "registry": [],
            "network": [],
            "declared": {"multi_client_overlap_s": 1800.0},
        }
        out = run(case)
        self.assertNotEqual(out.status, "PASS")
        self.assertNotEqual(out.algorithm_verdict, "PASS")
        # 旧 v1 记录不是 p50r1
        self.assertEqual(st(out, "A2.schema_revision"), "BLOCKED")
        # 缺两台电脑
        self.assertEqual(st(out, "A2.all_devices_present"), "BLOCKED")
        self.assertIn("1 台", all_notes(out))
        # 缺终态与并发证据
        self.assertEqual(st(out, "A2.T03" if False else
                            "A2.dev_0000000000000003.terminal_state"), "BLOCKED")
        self.assertEqual(st(out, "A2.dev_0000000000000003.coverage"), "BLOCKED")
        # 声明不能替代证据：overlap 不是 PASS
        self.assertNotEqual(st(out, "A2.overlap"), "PASS")

    def test_declared_overlap_never_scores(self):
        """声明 1800 但证据缺失时，A2.overlap 不得因声明而 PASS。"""
        case = {"rows": [], "registry": F.registry_rows(),
                "network": F.network_evidence_rows(),
                "manifest": F.make_manifest(),
                "declared": {"multi_client_overlap_s": 1800.0,
                             "run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        out = run(case)
        self.assertNotEqual(st(out, "A2.overlap"), "PASS")
        self.assertNotEqual(out.status, "PASS")


# --------------------------------------------------------------------------
# 2 设备组合
# --------------------------------------------------------------------------

class TestR1_02_DeviceCombinations(unittest.TestCase):
    def _case(self, tids, registry):
        rows = []
        for t in tids:
            rows += F.build_session(t, duration=1800.0)
        net = (F.network_evidence_rows("T03") if "T03" in tids else [])
        tids_in_reg = [r["terminal_id"] for r in registry]
        return {"rows": rows, "registry": registry, "network": net,
                "manifest": F.make_manifest(terminals=tids_in_reg),
                "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}

    def test_one_desktop_plus_phone(self):
        out = run(self._case(["T01", "T03"], F.registry_rows(["T01", "T03"])))
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.device_registry"), "BLOCKED")
        self.assertIn("缺少第二台电脑", all_notes(out))

    def test_two_desktops_no_phone(self):
        out = run(self._case(["T01", "T02"], F.registry_rows(["T01", "T02"])))
        self.assertNotEqual(out.status, "PASS")
        self.assertIn("缺少手机", all_notes(out))

    def test_three_desktops_only(self):
        reg = F.registry_rows(["T01", "T02"]) + [
            F.registry_row("T04", kind="desktop", network="lan")]
        out = run(self._case(["T01", "T02", "T04"], reg))
        self.assertNotEqual(out.status, "PASS")
        self.assertIn("缺少手机", all_notes(out))


# --------------------------------------------------------------------------
# 3 重复身份
# --------------------------------------------------------------------------

class TestR1_03_DuplicateIdentity(unittest.TestCase):
    def test_same_device_two_tabs_cannot_complement(self):
        """同机两个标签页各覆盖一半，不得拼接成 1800 秒。"""
        c = base()
        rows = drop(c["rows"], lambda r: r.get("terminal_id") == "T01")
        rows += F.build_session("T01", connection_id="con_a" * 8,
                                start=0.0, duration=900.0, client_seq_start=1)
        rows += F.build_session("T01", connection_id="con_b" * 8,
                                start=900.0, duration=900.0, client_seq_start=1000)
        c["rows"] = rows
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertLess(out.detail["overlap"] and out.detail["overlap"]["duration_s"] or 0,
                        1800.0)

    def test_relogin_new_terminal_id_not_registered(self):
        c = base()
        # 同机重登产生新 ID（未在冻结清单里）
        extra = F.build_session("T09", connection_id="con_9999999999999999",
                                duration=1800.0, n_samples=20)
        c["rows"] = c["rows"] + extra
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.device_identity"), "FAIL")
        self.assertIn("未登记终端", all_notes(out))

    def test_spoof_other_terminal_id(self):
        """冒用其他设备编号：同一 connection_id 出现两个 terminal_id。"""
        c = base()
        mutated = False
        for r in c["rows"]:
            if r.get("terminal_id") == "T02" and r.get("event") == "playback_heartbeat":
                r["terminal_id"] = "T03"
                mutated = True
                break
        self.assertTrue(mutated)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertEqual(st(out, "A2.device_identity"), "FAIL")


# --------------------------------------------------------------------------
# 4 时长边界
# --------------------------------------------------------------------------

class TestR1_04_DurationBoundary(unittest.TestCase):
    def test_1799_999_fails(self):
        out = run(F.positive_case(overlap_s=1799.999))
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertNotEqual(out.status, "PASS")
        self.assertNotEqual(out.algorithm_verdict, "PASS")

    def test_1800_000_algorithm_pass(self):
        out = run(F.positive_case(overlap_s=1800.0))
        self.assertEqual(st(out, "A2.overlap"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")

    def test_1800_001_algorithm_pass(self):
        out = run(F.positive_case(overlap_s=1800.001))
        self.assertEqual(st(out, "A2.overlap"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")


# --------------------------------------------------------------------------
# 5 错峰
# --------------------------------------------------------------------------

class TestR1_05_Staggered(unittest.TestCase):
    def test_no_common_interval(self):
        rows = (F.build_session("T01", start=0.0, duration=1800.0) +
                F.build_session("T02", start=2000.0, duration=1800.0) +
                F.build_session("T03", start=4000.0, duration=1800.0,
                                network="cellular"))
        c = {"rows": rows, "registry": F.registry_rows(),
             "network": F.network_evidence_rows("T03", from_mono=3900.0,
                                                to_mono=5900.0),
             "manifest": F.make_manifest(),
             "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        out = run(c)
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_two_segments_900_not_summed(self):
        c = base()
        c["rows"] = drop(c["rows"], lambda r: r.get("event") == "playback_heartbeat"
                         and 900.0 < (r.get("ts_mono") or 0) < 1000.0)
        out = run(c)
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertNotEqual(out.status, "PASS")
        ov = out.detail["overlap"]
        self.assertIsNotNone(ov)
        self.assertAlmostEqual(ov["duration_s"], 900.0, places=3)

    def test_pairwise_overlap_only(self):
        """T01[0,1800] T02[600,2400] T03[1200,3000]：两两 1200，三端交集仅 600。"""
        rows = (F.build_session("T01", start=0.0, duration=1800.0) +
                F.build_session("T02", start=600.0, duration=1800.0) +
                F.build_session("T03", start=1200.0, duration=1800.0,
                                network="cellular"))
        c = {"rows": rows, "registry": F.registry_rows(),
             "network": F.network_evidence_rows("T03", from_mono=1100.0,
                                                to_mono=3100.0),
             "manifest": F.make_manifest(),
             "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        out = run(c)
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        ov = out.detail["overlap"]
        self.assertAlmostEqual(ov["duration_s"], 600.0, places=3)


# --------------------------------------------------------------------------
# 6 断点
# --------------------------------------------------------------------------

class TestR1_06_Breaks(unittest.TestCase):
    def _assert_broken(self, out, expected_reason_fragment=None):
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertNotEqual(out.status, "PASS")
        self.assertLess(out.detail["overlap"]["duration_s"], 1800.0)

    def test_stream_disconnect(self):
        c = base()
        c["rows"].append(F.client_event("T01", ts_mono=900.0,
                                        kind="stream_disconnect"))
        out = run(c)
        self._assert_broken(out)
        self.assertIn("stream_disconnect",
                      json.dumps(out.detail["device_coverage"], ensure_ascii=False))

    def test_stream_reconnect(self):
        c = base()
        c["rows"].append(F.client_event("T01", ts_mono=900.0,
                                        kind="stream_reconnect"))
        self._assert_broken(run(c))

    def test_manual_refresh(self):
        c = base()
        c["rows"].append(F.client_event("T01", ts_mono=900.0,
                                        kind="manual_refresh"))
        out = run(c)
        self._assert_broken(out)
        self.assertEqual(st(out, "A2.no_refresh"), "FAIL")

    def test_background_invisible(self):
        c = base()

        def mut(hb, i):
            if abs(hb["ts_mono"] - 900.0) < 1e-6:
                hb["visible"] = False

        rows = []
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat":
                mut(r, 0)
            rows.append(r)
        c["rows"] = rows
        out = run(c)
        self._assert_broken(out)
        self.assertIn("not_visible",
                      json.dumps(out.detail["device_coverage"], ensure_ascii=False))

    def test_long_stale_frame(self):
        c = base()
        rows = []
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat" and 900.0 <= (r.get("ts_mono") or 0) <= 1100.0:
                r["source_frame_seq"] = 1000 + 900 * 25  # 冻结为同一旧帧
                r["frame_fresh"] = False
            rows.append(r)
        c["rows"] = rows
        out = run(c)
        self._assert_broken(out)

    def test_heartbeat_gap_over_3s(self):
        c = base()
        c["rows"] = drop(c["rows"], lambda r: r.get("event") == "playback_heartbeat"
                         and 900.0 < (r.get("ts_mono") or 0) < 905.0)
        out = run(c)
        self._assert_broken(out)
        self.assertIn("heartbeat_gap",
                      json.dumps(out.detail["device_coverage"], ensure_ascii=False))


# --------------------------------------------------------------------------
# 7 虚假声明
# --------------------------------------------------------------------------

class TestR1_07_DeclaredOverlap(unittest.TestCase):
    def test_real_overlap_60_declared_1800(self):
        c = F.positive_case(overlap_s=60.0)
        c["declared"]["multi_client_overlap_s"] = 1800.0
        out = run(c)
        self.assertEqual(st(out, "A2.overlap"), "FAIL")
        self.assertEqual(st(out, "A2.declared_overlap"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_declared_missing_evidence_sufficient(self):
        c = F.positive_case(with_declared_overlap=False)
        out = run(c)
        self.assertEqual(st(out, "A2.overlap"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")
        self.assertEqual(st(out, "A2.declared_overlap"), "PASS")


# --------------------------------------------------------------------------
# 8 样本
# --------------------------------------------------------------------------

class TestR1_08_Samples(unittest.TestCase):
    def test_19_unique_fails(self):
        out = run(F.positive_case(n_samples=19))
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_20_valid_passes(self):
        out = run(F.positive_case(n_samples=20))
        self.assertEqual(st(out, "A2.T01.latency_samples"), "PASS")
        self.assertEqual(out.algorithm_verdict, "PASS")

    def test_duplicate_padding_rejected(self):
        c = F.positive_case(n_samples=20)
        # 把 T01 最后一个样本的 source_frame_seq 改成与上一个相同 -> 20 条但仅 19 个唯一
        t01 = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "latency_sample"]
        t01[-1]["source_frame_seq"] = t01[-2]["source_frame_seq"]
        out = run(c)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        self.assertEqual(out.detail["latency"]["T01"]["duplicate_source_seq"], 1)

    def test_out_of_window_padding_rejected(self):
        c = F.positive_case(n_samples=20)
        t01 = [r for r in c["rows"] if r.get("terminal_id") == "T01"
               and r.get("event") == "latency_sample"]
        for r in t01[:3]:
            r["ts_mono"] = -5.0
            r["ts_unix"] = F.BASE_UNIX - 5.0
        out = run(c)
        self.assertEqual(st(out, "A2.T01.latency_samples"), "FAIL")
        self.assertEqual(out.detail["latency"]["T01"]["out_of_window"], 3)


# --------------------------------------------------------------------------
# 9 延迟边界
# --------------------------------------------------------------------------

class TestR1_09_LatencyBoundaries(unittest.TestCase):
    def _one(self, *, e2e_ms=100.0, e2e_error_ms=0.0, first_ms=3000.0,
             tid="T01", limit_mobile=False):
        rows = F.build_session(tid, duration=1800.0, e2e_ms=e2e_ms,
                               e2e_error_ms=e2e_error_ms,
                               first_latency_ms=first_ms,
                               network="cellular" if tid == "T03" else None)
        case = {"rows": rows, "registry": F.registry_rows(),
                "network": F.network_evidence_rows("T03"),
                "manifest": F.make_manifest(),
                "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
        # 只测单端时，其它端缺证据会 BLOCKED；这里只看目标子项状态
        return {c.check_id: c for c in run(case).checks}

    def test_first_frame_8000_passes(self):
        self.assertEqual(self._one(first_ms=8000.0)[f"A2.T01.first_frame"].status, "PASS")

    def test_first_frame_8000_001_fails(self):
        self.assertEqual(self._one(first_ms=8000.001)[f"A2.T01.first_frame"].status, "FAIL")

    def test_desktop_p95_2000_passes(self):
        self.assertEqual(self._one(e2e_ms=2000.0)[f"A2.T01.latency_p95"].status, "PASS")

    def test_desktop_p95_2000_001_fails(self):
        self.assertEqual(self._one(e2e_ms=2000.001)[f"A2.T01.latency_p95"].status, "FAIL")

    def test_cellular_p95_5000_passes(self):
        self.assertEqual(self._one(tid="T03", e2e_ms=5000.0)
                         ["A2.T03.latency_p95"].status, "PASS")

    def test_cellular_p95_5000_001_fails(self):
        self.assertEqual(self._one(tid="T03", e2e_ms=5000.001)
                         ["A2.T03.latency_p95"].status, "FAIL")

    def test_borderline_with_error_is_blocked(self):
        """P95 ± 误差跨越门槛 -> BLOCKED，不判 PASS。"""
        checks = self._one(e2e_ms=1995.0, e2e_error_ms=10.0)
        self.assertEqual(checks["A2.T01.latency_p95"].status, "BLOCKED")


# --------------------------------------------------------------------------
# 10 网络
# --------------------------------------------------------------------------

class TestR1_10_Network(unittest.TestCase):
    def test_mobile_wifi_fails(self):
        c = base()
        for r in c["rows"]:
            if r.get("terminal_id") == "T03" and "network_kind" in r:
                r["network_kind"] = "wifi"
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_mobile_unknown_blocked(self):
        c = base()
        for r in c["rows"]:
            if r.get("terminal_id") == "T03" and "network_kind" in r:
                r["network_kind"] = "unknown"
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_self_report_only_blocked(self):
        c = base()
        c["network"] = F.network_evidence_rows("T03", method="client_self_report")
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_mid_switch_without_evidence(self):
        c = base()
        rows = []
        for r in c["rows"]:
            if r.get("terminal_id") == "T03" and "network_kind" in r \
                    and (r.get("ts_mono") or 0) > 900.0:
                r["network_kind"] = "wifi"
            rows.append(r)
        c["rows"] = rows
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertLess(out.detail["overlap"]["duration_s"], 1800.0)

    def test_network_evidence_outside_window(self):
        c = base()
        c["network"] = F.network_evidence_rows("T03", from_mono=-60.0,
                                               to_mono=100.0)
        out = run(c)
        self.assertEqual(st(out, "A2.T03.network"), "FAIL")


# --------------------------------------------------------------------------
# 11 缺证据
# --------------------------------------------------------------------------

class TestR1_11_MissingEvidence(unittest.TestCase):
    def test_no_terminal_state(self):
        c = base()
        c["rows"] = drop(c["rows"], lambda r: r.get("event") == "session_end")
        out = run(c)
        self.assertEqual(st(out, "A2.T01.terminal_state"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")
        # 无终态不得计入合格窗口 -> overlap 也不得 PASS
        self.assertNotEqual(st(out, "A2.overlap"), "PASS")

    def test_no_client_first_display(self):
        c = base()
        c["rows"] = drop(c["rows"], lambda r: r.get("event") == "client_first_display")
        out = run(c)
        self.assertEqual(st(out, "A2.T01.first_frame"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_proxy_first_frame_only(self):
        c = base()
        rows = []
        for r in c["rows"]:
            if r.get("event") == "client_first_display":
                r = dict(r)
                r["event"] = "proxy_first_frame"
                r.pop("first_display_latency_ms", None)
            rows.append(r)
        c["rows"] = rows
        out = run(c)
        self.assertEqual(st(out, "A2.T01.first_frame"), "BLOCKED")
        self.assertIn("proxy_first_frame", all_notes(out))

    def test_http_200_only_no_heartbeats(self):
        c = base()
        c["rows"] = drop(c["rows"], lambda r: r.get("event") == "playback_heartbeat")
        out = run(c)
        self.assertEqual(st(out, "A2.T01.coverage"), "BLOCKED")
        self.assertNotEqual(st(out, "A2.overlap"), "PASS")
        self.assertNotEqual(out.status, "PASS")

    def test_no_playback_stats(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat":
                r.pop("displayed_frames", None)
        out = run(c)
        self.assertNotEqual(out.status, "PASS")
        self.assertNotEqual(st(out, "A2.T01.coverage"), "PASS")


# --------------------------------------------------------------------------
# 12 数据质量
# --------------------------------------------------------------------------

class TestR1_12_DataQuality(unittest.TestCase):
    def test_nan_timestamp(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat" and r.get("terminal_id") == "T01":
                r["ts_mono"] = float("nan")
                break
        out = run(c)
        self.assertEqual(st(out, "A2.data_quality"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_negative_source_frame_seq(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat" and r.get("terminal_id") == "T01":
                r["source_frame_seq"] = -5
                break
        out = run(c)
        self.assertEqual(st(out, "A2.data_quality"), "FAIL")

    def test_cross_schema_revision(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat":
                r["schema_revision"] = "p50r0"
                break
        out = run(c)
        self.assertEqual(st(out, "A2.schema_revision"), "BLOCKED")
        self.assertNotEqual(out.status, "PASS")

    def test_cross_run_id_mixing(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat":
                r["run_id"] = "run_ffffffffffffffff"
                break
        out = run(c)
        self.assertEqual(st(out, "A2.provenance"), "FAIL")
        self.assertNotEqual(out.status, "PASS")

    def test_out_of_order_records(self):
        c = base()
        hbs = [i for i, r in enumerate(c["rows"])
               if r.get("event") == "playback_heartbeat"
               and r.get("terminal_id") == "T01"]
        i, j = hbs[100], hbs[200]
        c["rows"][i], c["rows"][j] = c["rows"][j], c["rows"][i]
        out = run(c)
        self.assertEqual(st(out, "A2.data_quality"), "FAIL")

    def test_duplicate_client_seq(self):
        c = base()
        hbs = [r for r in c["rows"] if r.get("event") == "playback_heartbeat"
               and r.get("terminal_id") == "T01"]
        hbs[5]["client_seq"] = hbs[4]["client_seq"]
        out = run(c)
        self.assertEqual(st(out, "A2.data_quality"), "FAIL")

    def test_mixed_gateway_clock_id(self):
        c = base()
        for r in c["rows"]:
            if r.get("event") == "playback_heartbeat" and r.get("terminal_id") == "T01":
                r["gateway_clock_id"] = "gwc_ffffffffffffffff"
                break
        out = run(c)
        self.assertEqual(st(out, "A2.clock_instance"), "FAIL")


# --------------------------------------------------------------------------
# 13 完整正例
# --------------------------------------------------------------------------

class TestR1_13_FullPositive(unittest.TestCase):
    def test_simulated_algorithm_pass_but_formal_not_pass(self):
        case = F.positive_case(scenario="simulated")
        out = run(case, env="simulated")
        self.assertEqual(out.algorithm_verdict, "PASS")
        self.assertNotEqual(out.status, "PASS")

    def test_real_full_evidence_passes(self):
        case = F.positive_case(scenario="real")
        out = run(case, env="real")
        self.assertEqual(out.algorithm_verdict, "PASS")
        self.assertEqual(out.status, "PASS")

    def test_declared_real_cannot_upgrade_simulated_evidence(self):
        case = F.positive_case(scenario="simulated")
        case["declared"]["scenario"] = "real"
        out = run(case, env="real")
        self.assertNotEqual(out.status, "PASS")

    def test_per_device_metrics_reported(self):
        out = run(F.positive_case())
        lat = out.detail["latency"]
        for tid in ("T01", "T02", "T03"):
            self.assertIn(tid, lat)
            self.assertEqual(lat[tid]["valid_unique_in_window"], 20)
            self.assertIsNotNone(lat[tid]["p95_ms"])
            self.assertIsNotNone(lat[tid]["display_fps"])


# --------------------------------------------------------------------------
# 集成：A2 不得影响 A1/A3–A7 的独立状态，也不得被聚合为全项通过
# --------------------------------------------------------------------------

class TestR1_Integration(unittest.TestCase):
    def _write(self, td, case, declared_extra=None):
        files = F.write_case(td, case)
        declared = dict(case.get("declared", {}))
        if declared_extra:
            declared.update(declared_extra)
        Path(files["declared.json"]).write_text(
            json.dumps(declared, ensure_ascii=False), encoding="utf-8")
        return td, files["declared.json"]

    def test_a2_independent_from_other_items(self):
        from evtest.contract import load_contract
        from evtest.adapters import acceptance

        c = load_contract()
        with tempfile.TemporaryDirectory() as td1, \
                tempfile.TemporaryDirectory() as td2:
            good = F.positive_case()
            bad = {"rows": [], "registry": F.registry_rows(), "network": [],
                   "declared": {"run_id": F.RUN_ID, "candidate_sha": F.SHA}}
            d1, decl1 = self._write(td1, good)
            d2, decl2 = self._write(td2, bad)
            rep1 = acceptance.build_acceptance(
                d1, c, run_id="r1", environment={"kind": "simulated"},
                declared=json.loads(Path(decl1).read_text(encoding="utf-8")))
            rep2 = acceptance.build_acceptance(
                d2, c, run_id="r2", environment={"kind": "simulated"},
                declared=json.loads(Path(decl2).read_text(encoding="utf-8")))

            a2_1 = rep1.get("A2_multi_client")
            a2_2 = rep2.get("A2_multi_client")
            self.assertNotEqual(a2_2.status, "PASS")
            # A1/A3–A7 的独立状态不因 A2 证据不同而改变
            for cid in ("A1_real_input", "A3_standalone", "A4_recovery",
                        "A5_permission", "A6_sustained", "A7_ai_recording"):
                self.assertEqual(rep1.get(cid).status, rep2.get(cid).status, cid)
            # 整体不得为 PASS
            self.assertNotEqual(rep1.overall, "PASS")
            self.assertNotEqual(rep2.overall, "PASS")


# --------------------------------------------------------------------------
# CLI 与 Python API 一致
# --------------------------------------------------------------------------

class TestR1_CliConsistency(unittest.TestCase):
    def _cli(self, evidence_root, declared_path, out_dir):
        cmd = [sys.executable, "-B", "-m", "evtest", "acceptance",
               "--evidence-root", evidence_root, "--run-id", "cli_t",
               "--declared", declared_path, "--environment", "synthetic",
               "--out", out_dir]
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        doc = json.loads((Path(out_dir) / "acceptance.json").read_text(encoding="utf-8"))
        for c in doc["checks"]:
            if c["id"] == "A2_multi_client":
                return c
        raise AssertionError("acceptance.json 缺少 A2_multi_client")

    def test_cli_matches_api_on_positive(self):
        case = F.positive_case()
        with tempfile.TemporaryDirectory() as td:
            files = F.write_case(td, case)
            a2_cli = self._cli(td, files["declared.json"], str(Path(td) / "out"))
            api = run(case)
            self.assertEqual(a2_cli["status"], api.status)
            self.assertEqual(a2_cli["observed"]["algorithm_verdict"],
                             api.algorithm_verdict)
            self.assertEqual(a2_cli["status"], "BLOCKED")  # 模拟样例不得 PASS

    def test_cli_matches_api_on_phone_only(self):
        case = {"rows": [], "registry": [], "network": [],
                "declared": {"multi_client_overlap_s": 1800.0}}
        with tempfile.TemporaryDirectory() as td:
            files = F.write_case(td, case)
            a2_cli = self._cli(td, files["declared.json"], str(Path(td) / "out"))
            api = run(case)
            self.assertEqual(a2_cli["status"], api.status)
            self.assertNotEqual(a2_cli["status"], "PASS")


if __name__ == "__main__":
    unittest.main()


class TestR1_SharedEntry(unittest.TestCase):
    """所有入口共用同一个 A2 判定函数。"""

    def test_multidevice_reexports_same_function(self):
        from evtest import a2 as engine
        from evtest import multidevice
        self.assertIs(multidevice.judge_a2, engine.judge_a2)

    def test_p50_bundle_bridge_matches_ingest(self):
        from evtest import a2_ingest
        from evtest.adapters import p50
        from evtest.contract import load_contract
        c = load_contract()
        with tempfile.TemporaryDirectory() as td:
            F.write_case(td, F.positive_case())
            a = p50.load_a2_bundle(td, c)
            b = a2_ingest.load_bundle(td, c.log_files)
            self.assertEqual(len(a.records), len(b.records))
            self.assertEqual(len(a.registry), len(b.registry))

    def test_cli_a2_matches_acceptance(self):
        case = F.positive_case()
        with tempfile.TemporaryDirectory() as td:
            files = F.write_case(td, case)
            cmd = [sys.executable, "-B", "-m", "evtest", "a2",
                   "--evidence-root", td, "--declared", files["declared.json"],
                   "--environment", "simulated",
                   "--out", str(Path(td) / "a2out")]
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            j = json.loads((Path(td) / "a2out" / "a2_result.json").read_text(encoding="utf-8"))
            api = run(case)
            self.assertEqual(j["status"], api.status)
            self.assertEqual(j["algorithm_verdict"], api.algorithm_verdict)
