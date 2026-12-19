"""contract / loaders / P48 适配器单元测试。"""
import json
import tempfile
import unittest
from pathlib import Path

from evtest import loaders, verdict
from evtest.adapters import p48
from evtest.contract import (CONFIRMED, PROVISIONAL, contract_summary,
                             load_contract)


class TestContract(unittest.TestCase):
    def test_default_loads(self):
        c = load_contract()
        self.assertTrue(c.version)
        self.assertIn(c.status, (CONFIRMED, PROVISIONAL))

    def test_confirmed_against_interface_v1(self):
        """INTERFACE.md 已发布，契约必须为 CONFIRMED 且 interface_version=1。"""
        c = load_contract()
        self.assertEqual(c.status, CONFIRMED)
        self.assertTrue(c.confirmed)
        self.assertEqual(c.interface_version, 1)
        self.assertEqual(c.source, "../INTERFACE.md")

    def test_contract_self_validation(self):
        c = load_contract()
        self.assertEqual(c.validate(), [])

    def test_frame_fields_are_stream_headers(self):
        """INTERFACE §3.3：帧头字段名。"""
        c = load_contract()
        self.assertEqual(c.frame_field("ts"), "X-Frame-Mono")
        self.assertEqual(c.frame_field("seq"), "X-Frame-Seq")
        self.assertEqual(c.frame_field("unix"), "X-Frame-Unix")
        self.assertEqual(c.frame_field("source_state"), "X-Source-State")
        self.assertEqual(c.frame_field("ai_state"), "X-AI-State")
        self.assertEqual(c.missing_frame_fields(), [])

    def test_time_unit_is_seconds(self):
        """INTERFACE §0.1：_mono/_unix 为秒。"""
        c = load_contract()
        self.assertEqual(c.time_unit, "s")
        self.assertEqual(c.to_ms, 1000.0)
        self.assertEqual(c.ts_field, "ts_mono")

    def test_event_kinds_match_interface(self):
        """INTERFACE §4.2 事件名。"""
        c = load_contract()
        self.assertEqual(c.kinds_for("disconnect"), ["stream_offline"])
        self.assertEqual(c.kinds_for("recovered"), ["reconnect_success"])
        self.assertEqual(c.kinds_for("reconnect"), ["reconnect_attempt"])
        self.assertIn("reconnect_gave_up", c.known_events)
        self.assertIn("ai_offline", c.known_events)

    def test_roles_are_viewer_admin(self):
        """INTERFACE §2.1：角色为 anonymous/viewer/admin。"""
        c = load_contract()
        self.assertEqual(c.roles, ["anonymous", "viewer", "admin"])

    def test_endpoints_are_api_v1(self):
        c = load_contract()
        self.assertEqual(c.base_path, "/api/v1")
        self.assertEqual(c.endpoint("stream_live"), "/api/v1/stream/live")
        self.assertEqual(c.endpoint("health"), "/api/v1/health")

    def test_admin_only_paths(self):
        c = load_contract()
        self.assertIn("/api/v1/admin/config", c.admin_only_paths)
        self.assertIn("/api/v1/admin/devices", c.admin_only_paths)

    def test_public_paths(self):
        c = load_contract()
        self.assertIn("/api/v1/health", c.public_paths)
        self.assertIn("/api/v1/auth/login", c.public_paths)

    def test_gates(self):
        c = load_contract()
        self.assertEqual(c.gate("latency_samples_per_device"), 20)
        self.assertEqual(c.gate("first_frame_s"), 8.0)
        self.assertEqual(c.gate("availability_pct"), 99.5)
        self.assertEqual(c.gate("revoke_stop_within_s"), 60.0)
        self.assertEqual(c.gate("offline_mark_within_s"), 5.0)
        self.assertEqual(c.gate("recover_within_s"), 30.0)

    def test_acceptance_output_contract(self):
        """INTERFACE §5.1：status 只允许五个取值，必测项 A1–A7。"""
        c = load_contract()
        self.assertEqual(c.allowed_statuses,
                         ["PASS", "FAIL", "NOT_RUN", "BLOCKED", "INTERRUPTED"])
        self.assertEqual(len(c.required_check_ids), 7)
        self.assertTrue(all(i.startswith("A") for i in c.required_check_ids))
        self.assertEqual(c.status_mapping["NOT_EVALUABLE"], "NOT_RUN")
        self.assertEqual(c.status_mapping["INVALID"], "FAIL")

    def test_negative_cases_n1_n10(self):
        c = load_contract()
        nc = c.negative_cases
        for i in range(1, 11):
            self.assertTrue(any(k.startswith(f"N{i}_") for k in nc),
                            f"缺少 N{i}_ 用例")

    def test_forbidden_public_ports(self):
        c = load_contract()
        for p in (554, 8080, 8081, 8443):
            self.assertIn(p, c.forbidden_public_ports)

    def test_log_files(self):
        c = load_contract()
        self.assertEqual(c.log_files["stream_events"], "logs/stream_events.jsonl")
        self.assertEqual(c.log_files["client_sessions"], "logs/client_sessions.jsonl")
        self.assertEqual(c.log_files["health"], "logs/health.jsonl")

    def test_availability_rule_present(self):
        c = load_contract()
        self.assertIn("frame_seq", c.availability_rule)

    def test_summary(self):
        s = contract_summary(load_contract())
        self.assertEqual(s["contract_status"], CONFIRMED)
        self.assertEqual(s["interface_version"], 1)
        self.assertEqual(s["problems"], [])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_contract("/nonexistent/contract.json")

    def test_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.json"
            p.write_text(json.dumps({
                "contract_version": "9.9",
                "contract_status": "CONFIRMED",
                "interface_version": 2,
                "frame_record": {"fields": {"ts": "t", "seq": "s"}},
            }), encoding="utf-8")
            c = load_contract(str(p))
            self.assertEqual(c.version, "9.9")
            self.assertEqual(c.interface_version, 2)
            self.assertEqual(c.frame_field("ts"), "t")

    def test_provisional_flagged_in_validate(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.json"
            p.write_text(json.dumps({
                "contract_version": "0.1", "contract_status": "PROVISIONAL",
                "frame_record": {"fields": {"ts": "t", "seq": "s"}},
                "auth": {"roles": ["viewer"], "protected_paths": ["/x"]},
                "acceptance_output": {"allowed_statuses": ["PASS"],
                                      "required_check_ids": ["A1_x"]},
            }), encoding="utf-8")
            c = load_contract(str(p))
            problems = c.validate()
            self.assertTrue(any("CONFIRMED" in p for p in problems))
            self.assertTrue(any("interface_version" in p for p in problems))


class TestLoaders(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def test_missing_file(self):
        with self.assertRaises(loaders.InputError):
            loaders.read_jsonl("/nonexistent.jsonl")

    def test_bad_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "b.jsonl"
            p.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaises(loaders.InputError):
                loaders.read_jsonl(str(p))

    def test_load_frames_jsonl_uses_contract_fields(self):
        """帧字段名来自契约（X-Frame-Mono / X-Frame-Seq）。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.jsonl"
            rows = [{"X-Frame-Mono": i * 0.033, "X-Frame-Seq": i + 1}
                    for i in range(10)]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            fr = loaders.load_frames(str(p), self.c)
            self.assertEqual(len(fr), 10)
            self.assertEqual(fr[0].seq, 1)
            self.assertAlmostEqual(fr[1].ts_ms, 33.0)

    def test_load_frames_csv(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.csv"
            p.write_text("X-Frame-Seq,X-Frame-Mono,X-Frame-Unix\n"
                         "1,0,0\n2,0.033,0.033\n", encoding="utf-8")
            fr = loaders.load_frames(str(p), self.c)
            self.assertEqual(len(fr), 2)
            self.assertAlmostEqual(fr[1].ts_ms, 33.0)

    def test_load_frames_no_ts_raises(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.jsonl"
            p.write_text(json.dumps({"X-Frame-Seq": 1}) + "\n", encoding="utf-8")
            with self.assertRaises(loaders.InputError):
                loaders.load_frames(str(p), self.c)

    def test_event_kind_mapping(self):
        """INTERFACE §4.2 事件名映射到逻辑类别。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "e.jsonl"
            rows = [
                {"ts_mono": 0.0, "device_id": "dev_1", "event": "stream_offline"},
                {"ts_mono": 1.0, "device_id": "dev_1", "event": "reconnect_attempt"},
                {"ts_mono": 2.0, "device_id": "dev_1", "event": "reconnect_success"},
                {"ts_mono": 3.0, "device_id": "dev_1", "event": "weird_thing"},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            ev = loaders.load_events(str(p), self.c)
            self.assertEqual(ev[0].kind, "disconnect")
            self.assertEqual(ev[1].kind, "reconnect")
            self.assertEqual(ev[2].kind, "recovered")
            self.assertEqual(ev[3].kind, "weird_thing")

    def test_load_latency(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "l.jsonl"
            rows = [{"ts_mono": i * 1.0, "device_id": "dev_1",
                     "latency_ms": 100.0 + i, "method": "synced_clock",
                     "network": "lan"} for i in range(5)]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            ls = loaders.load_latency(str(p), self.c)
            self.assertEqual(len(ls), 5)
            self.assertEqual(ls[0].network, "lan")

    def test_write_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = loaders.write_json(str(Path(td) / "sub" / "o.json"), {"a": 1})
            self.assertTrue(Path(p).is_file())


class TestP48Adapter(unittest.TestCase):
    """用最小合成运行目录验证适配器，不依赖仓库真实证据。"""

    def _mk_run(self, td, *, frames=100, fps=60.0, commit="abc1234",
                dirty=False, source="/dev/video0", target=1.0,
                summary=None, triggers=True):
        d = Path(td)
        (d / "run").mkdir(parents=True, exist_ok=True)
        with (d / "trace.csv").open("w", encoding="utf-8", newline="") as f:
            cols = ["frame_idx", "ts_ms", "wall_ts_ms", "event_ms",
                    "det_action", "det_total_ms", "det_pre_ms", "det_infer_ms",
                    "det_post_ms", "track_ms", "frame_total_ms", "det_count",
                    "triggered", "raw_events", "filtered_events", "loop_idx",
                    "is_loop_boundary", "decode_fails", "roi_infers"]
            f.write(",".join(cols) + "\n")
            for i in range(frames):
                ts = i * (1000.0 / fps)
                det = 12.0 if i % 2 == 0 else 0.0
                act = "MOTION" if i % 2 == 0 else "CACHE"
                f.write(",".join(str(x) for x in [
                    i + 1, round(ts, 4), round(ts, 4), 2.0, act, det,
                    0.5, 11.0, 0.5, 0.8, 20.0, 3, 0, 1000, 980, 0, 0, 0, 0
                ]) + "\n")
        if triggers:
            lines = []
            for tid in range(1, 6):
                for st in ("written", "claimed", "http_sent",
                           "vlm_succeeded", "evidence_written"):
                    lines.append(json.dumps({
                        "ts_mono_ms": tid * 100.0, "run_id": "t",
                        "trigger_id": tid, "stage": st}))
            (d / "run" / "trigger_accounting.jsonl").write_text(
                "\n".join(lines), encoding="utf-8")
        (d / "run" / "alerts.json").write_text(json.dumps([
            {"id": i, "vlm_succeeded": True, "end_to_end_s": 1.5,
             "timings_ms": {"http_roundtrip_ms": 1400.0}}
            for i in range(1, 6)]), encoding="utf-8")
        (d / "stats.log").write_text(
            "RAM 4000/7620MB SWAP 100/3810MB GR3D_FREQ 50% "
            "cpu@55C gpu@56C VDD_IN 6000mW\n" * 10, encoding="utf-8")
        (d / "vision.log").write_text(
            f"[SUMMARY] Frames={frames} | Elapsed={frames / fps:.2f}s\n",
            encoding="utf-8")
        (d / "runtime_manifest.json").write_text(json.dumps({
            "git_commit": commit, "git_dirty": dirty, "source": source,
            "pace": "unlimited", "source_fps": 30.0}), encoding="utf-8")
        (d / "soak_summary.json").write_text(json.dumps(
            summary if summary is not None else
            {"status": "PASS", "criteria_passed": True,
             "actual_elapsed_s": frames / fps,
             "meta": {"target_seconds": target}}), encoding="utf-8")
        return d

    def test_load_run(self):
        with tempfile.TemporaryDirectory() as td:
            d = self._mk_run(td)
            r = p48.load_run(str(d))
            self.assertEqual(len(r.trace_rows), 100)
            self.assertEqual(r.missing, [])

    def test_load_missing_dir(self):
        with self.assertRaises(p48.EvidenceError):
            p48.load_run("/nonexistent/run")

    def test_frame_timeline(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            tl = p48.frame_timeline(r)
            self.assertTrue(tl["available"])
            self.assertEqual(tl["frame_rows"], 100)
            self.assertEqual(tl["seq_integrity"]["duplicate"], 0)
            self.assertEqual(tl["seq_integrity"]["missing_frames"], 0)
            self.assertEqual(tl["wall_regressions"]["count"], 0)

    def test_module_timings(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            mt = p48.module_timings(r)
            self.assertTrue(mt["event_module_ms"]["available"])
            self.assertEqual(mt["warmup_frames"], 30)
            self.assertEqual(mt["steady_rows"], 70)
            self.assertEqual(mt["detection_full_infer"]["n"], 35)
            self.assertEqual(mt["det_action_counts"]["CACHE"], 35)

    def test_module_timings_warmup_excluded(self):
        """模块耗时必须只用稳态段，与冻结口径一致。"""
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            mt_all = p48.module_timings(r, warmup=0)
            mt_steady = p48.module_timings(r, warmup=30)
            self.assertEqual(mt_all["steady_rows"], 100)
            self.assertEqual(mt_steady["steady_rows"], 70)
            self.assertGreater(mt_all["detection_full_infer"]["n"],
                               mt_steady["detection_full_infer"]["n"])

    def test_reconcile_clean(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            t = p48.reconcile_triggers(r)
            self.assertEqual(t["written_count"], 5)
            self.assertEqual(t["succeeded_count"], 5)
            self.assertEqual(t["incomplete_at_exit_count"], 0)
            self.assertTrue(t["partition_valid"])

    def test_reconcile_incomplete(self):
        """未完成触发单独计数，不影响分区成立性。"""
        with tempfile.TemporaryDirectory() as td:
            d = self._mk_run(td, triggers=False)
            lines = []
            for tid in range(1, 6):
                stages = ["written", "claimed"]
                if tid != 3:
                    stages += ["http_sent", "vlm_succeeded"]
                for st in stages:
                    lines.append(json.dumps({
                        "ts_mono_ms": tid * 100.0, "run_id": "t",
                        "trigger_id": tid, "stage": st}))
            (Path(d) / "run" / "trigger_accounting.jsonl").write_text(
                "\n".join(lines), encoding="utf-8")
            r = p48.load_run(str(d))
            t = p48.reconcile_triggers(r)
            self.assertEqual(t["written_count"], 5)
            self.assertEqual(t["succeeded_count"], 4)
            self.assertEqual(t["incomplete_at_exit_count"], 1)
            self.assertTrue(t["partition_valid"])
            self.assertEqual(t["incomplete_examples"],
                             [{"run_id": "t", "trigger_id": 3}])

    def test_reconcile_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            d = self._mk_run(td, triggers=False)
            lines = []
            for tid in range(1, 3):
                for st in ("written", "vlm_succeeded", "vlm_failed"):
                    lines.append(json.dumps({
                        "ts_mono_ms": tid * 100.0, "run_id": "t",
                        "trigger_id": tid, "stage": st}))
            (Path(d) / "run" / "trigger_accounting.jsonl").write_text(
                "\n".join(lines), encoding="utf-8")
            r = p48.load_run(str(d))
            t = p48.reconcile_triggers(r)
            self.assertGreater(t["terminal_overlap_count"], 0)
            self.assertFalse(t["partition_valid"])

    def test_parse_stats(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            s = p48.parse_stats(r)
            self.assertEqual(s["ram_mib"]["max"], 4000.0)
            self.assertEqual(s["cpu_temp_c"]["max"], 55.0)
            self.assertEqual(s["power_w"]["max"], 6.0)

    def test_parse_vision_summary(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td, frames=600, fps=60.0)))
            out = p48.parse_vision_summary(r)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["frames"], 600)
            self.assertAlmostEqual(out[0]["elapsed_s"], 10.0)

    def test_vlm_latency(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            v = p48.vlm_latency(r)
            self.assertEqual(v["alert_count"], 5)
            self.assertEqual(v["vlm_succeeded"], 5)
            self.assertAlmostEqual(v["e2e_s"]["p95"], 1.5)

    def test_event_totals(self):
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td)))
            e = p48.event_totals(r, warmup=30)
            self.assertEqual(e["steady_rows"], 70)
            self.assertGreater(e["pass_rate_pct"], 0)

    def test_input_type_detection(self):
        from evtest.adapters import recompute
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td, source="/dev/video0")))
            self.assertEqual(recompute._input_type(r), "real_camera")
        with tempfile.TemporaryDirectory() as td:
            r = p48.load_run(str(self._mk_run(td, source="/data/img1")))
            self.assertEqual(recompute._input_type(r), "playback")


class TestRecompute(unittest.TestCase):
    def test_recompute_clean(self):
        from evtest.adapters import recompute
        from tests.test_contract_loaders import TestP48Adapter
        helper = TestP48Adapter()
        with tempfile.TemporaryDirectory() as td:
            d = helper._mk_run(td, frames=1200, fps=60.0, target=20.0,
                               source="/dev/video0")
            res = recompute.recompute_run(str(d), run_id="t", target_seconds=20.0)
            by = {c.check_id: c for c in res.report.checks}
            self.assertEqual(by["criteria.fps_mean"].status, verdict.PASS)
            self.assertEqual(by["criteria.complete_second_pct"].status, verdict.PASS)
            self.assertEqual(by["criteria.trigger_partition"].status, verdict.PASS)
            self.assertEqual(by["session.duration"].status, verdict.PASS)
            self.assertEqual(by["session.input_type"].status, verdict.PASS)

    def test_recompute_provenance_mismatch(self):
        from evtest.adapters import recompute
        from tests.test_contract_loaders import TestP48Adapter
        helper = TestP48Adapter()
        with tempfile.TemporaryDirectory() as td:
            d = helper._mk_run(td, frames=1200, fps=60.0, target=20.0,
                               commit="83f9ae3043e3")
            res = recompute.recompute_run(str(d), run_id="t", target_seconds=20.0,
                                          expected_commit="d7d3dfc7cf380")
            by = {c.check_id: c for c in res.report.checks}
            self.assertEqual(by["session.provenance"].status, verdict.INVALID)
            self.assertEqual(res.report.overall, verdict.INVALID)

    def test_recompute_short_run_interrupted(self):
        from evtest.adapters import recompute
        from tests.test_contract_loaders import TestP48Adapter
        helper = TestP48Adapter()
        with tempfile.TemporaryDirectory() as td:
            d = helper._mk_run(td, frames=600, fps=60.0, target=1800.0,
                               summary={"status": "PASS", "criteria_passed": True,
                                        "actual_elapsed_s": 0.0,
                                        "meta": {"target_seconds": 1800.0}})
            res = recompute.recompute_run(str(d), run_id="t", target_seconds=1800.0)
            by = {c.check_id: c for c in res.report.checks}
            self.assertEqual(by["session.duration"].status, verdict.INTERRUPTED)
            self.assertEqual(by["session.self_report_consistent"].status,
                             verdict.INVALID)
            self.assertNotEqual(res.report.overall, verdict.PASS)

    def test_recompute_playback_not_real(self):
        from evtest.adapters import recompute
        from tests.test_contract_loaders import TestP48Adapter
        helper = TestP48Adapter()
        with tempfile.TemporaryDirectory() as td:
            d = helper._mk_run(td, frames=1200, fps=60.0, target=20.0,
                               source="/data/img1")
            res = recompute.recompute_run(str(d), run_id="t", target_seconds=20.0)
            by = {c.check_id: c for c in res.report.checks}
            self.assertEqual(by["session.input_type"].status, verdict.NOT_EVALUABLE)

    def test_recompute_no_trace(self):
        from evtest.adapters import recompute
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "run").mkdir(parents=True, exist_ok=True)
            (d / "runtime_manifest.json").write_text("{}", encoding="utf-8")
            res = recompute.recompute_run(str(d), run_id="empty")
            by = {c.check_id: c for c in res.report.checks}
            self.assertEqual(by["frames.evidence"].status, verdict.NOT_EVALUABLE)
            self.assertNotEqual(res.report.overall, verdict.PASS)


if __name__ == "__main__":
    unittest.main()
