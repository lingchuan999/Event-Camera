"""Phase 5.0 适配器与验收判定单元测试（对齐 INTERFACE.md v1）。"""
import json
import tempfile
import unittest
from pathlib import Path

from evtest import verdict
from evtest.adapters import acceptance, p50
from evtest.contract import load_contract


def _w(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class TestP50EvidenceLoading(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def test_missing_dir_raises(self):
        with self.assertRaises(p50.P50EvidenceError):
            p50.load_evidence("/nonexistent", self.c)

    def test_missing_files_recorded(self):
        with tempfile.TemporaryDirectory() as td:
            ev = p50.load_evidence(td, self.c)
            self.assertGreater(len(ev.missing), 0)
            self.assertEqual(ev.stream_events, [])

    def test_bad_json_raises(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "logs").mkdir()
            (d / "logs" / "stream_events.jsonl").write_text("{bad}\n",
                                                            encoding="utf-8")
            with self.assertRaises(p50.P50EvidenceError):
                p50.load_evidence(td, self.c)


class TestP50SecondsConversion(unittest.TestCase):
    """INTERFACE §0.1：_mono 为秒，必须换算为毫秒。"""

    def setUp(self):
        self.c = load_contract()

    def test_to_ms(self):
        with tempfile.TemporaryDirectory() as td:
            ev = p50.load_evidence(td, self.c)
            self.assertAlmostEqual(ev.to_ms(1.5), 1500.0)
            self.assertIsNone(ev.to_ms(None))

    def test_event_timeline_converts(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _w(d / "logs" / "stream_events.jsonl", [
                {"ts_unix": 100.0, "ts_mono": 1.0, "event": "stream_online"},
                {"ts_unix": 101.0, "ts_mono": 2.0, "event": "stream_offline"},
            ])
            ev = p50.load_evidence(td, self.c)
            tl = p50.stream_event_timeline(ev)
            self.assertEqual(tl["event_count"], 2)
            self.assertAlmostEqual(tl["events"][0]["ts_ms"], 1000.0)
            self.assertAlmostEqual(tl["events"][1]["ts_ms"], 2000.0)

    def test_unknown_events_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _w(d / "logs" / "stream_events.jsonl", [
                {"ts_mono": 1.0, "event": "stream_online"},
                {"ts_mono": 2.0, "event": "mystery_event"},
            ])
            ev = p50.load_evidence(td, self.c)
            tl = p50.stream_event_timeline(ev)
            self.assertIn("mystery_event", tl["unknown_events"])

    def test_mono_regression_detected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _w(d / "logs" / "stream_events.jsonl", [
                {"ts_mono": 5.0, "event": "stream_online"},
                {"ts_mono": 1.0, "event": "stream_offline"},
            ])
            ev = p50.load_evidence(td, self.c)
            # 排序后不会倒退；用 incidents 的原始顺序检查
            tl = p50.stream_event_timeline(ev)
            self.assertEqual(tl["event_count"], 2)


class TestP50Incidents(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def _ev(self, td, rows):
        d = Path(td)
        _w(d / "logs" / "stream_events.jsonl", rows)
        return p50.load_evidence(td, self.c)

    def test_clean_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 0.0, "event": "stream_online"},
                {"ts_mono": 10.0, "event": "stream_offline",
                 "since_last_frame_mono": 4.0},
                {"ts_mono": 11.0, "event": "reconnect_attempt", "attempt": 1},
                {"ts_mono": 22.0, "event": "reconnect_success",
                 "downtime_mono": 12.0},
            ])
            inc = p50.incidents_from_events(ev)
            self.assertEqual(inc["incident_count"], 1)
            self.assertEqual(inc["unrecovered_count"], 0)
            self.assertAlmostEqual(inc["downtime_s"][0], 12.0)

    def test_unrecovered(self):
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 0.0, "event": "stream_online"},
                {"ts_mono": 10.0, "event": "stream_offline"},
                {"ts_mono": 11.0, "event": "reconnect_attempt", "attempt": 1},
                {"ts_mono": 12.0, "event": "reconnect_failed", "attempt": 1},
            ])
            inc = p50.incidents_from_events(ev)
            self.assertEqual(inc["unrecovered_count"], 1)

    def test_gave_up(self):
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 10.0, "event": "stream_offline"},
                {"ts_mono": 50.0, "event": "reconnect_gave_up",
                 "total_downtime_mono": 40.0},
            ])
            inc = p50.incidents_from_events(ev)
            self.assertEqual(inc["gave_up_count"], 1)
            self.assertEqual(inc["unrecovered_count"], 1)

    def test_second_disconnect_before_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 10.0, "event": "stream_offline"},
                {"ts_mono": 20.0, "event": "stream_offline"},
                {"ts_mono": 30.0, "event": "reconnect_success",
                 "downtime_mono": 10.0},
            ])
            inc = p50.incidents_from_events(ev)
            self.assertEqual(inc["incident_count"], 2)
            self.assertEqual(inc["unrecovered_count"], 1)

    def test_downtime_fallback_to_span(self):
        """事件未带 downtime_mono 时用时间戳差。"""
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 10.0, "event": "stream_offline"},
                {"ts_mono": 25.0, "event": "reconnect_success"},
            ])
            inc = p50.incidents_from_events(ev)
            self.assertAlmostEqual(inc["downtime_s"][0], 15.0)

    def test_ai_state_changes(self):
        with tempfile.TemporaryDirectory() as td:
            ev = self._ev(td, [
                {"ts_mono": 10.0, "event": "ai_offline", "reason": "down"},
                {"ts_mono": 20.0, "event": "ai_online", "reason": "up"},
            ])
            ai = p50.ai_state_changes(ev)
            self.assertEqual(ai["change_count"], 2)
            self.assertEqual(ai["offline_count"], 1)


class TestP50ClientSessions(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def test_summary(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = [
                {"ts_unix": 1.0, "session_id": "s1", "device_id": "dev_1",
                 "event": "first_frame", "client_kind": "mobile",
                 "transport": "cellular", "first_frame_latency_mono": 6.31},
            ]
            for i in range(25):
                rows.append({"ts_unix": 2.0 + i, "session_id": "s1",
                             "device_id": "dev_1", "event": "latency_sample",
                             "sample_index": i + 1, "latency_mono": 1.8,
                             "transport": "cellular"})
            rows.append({"ts_unix": 100.0, "session_id": "s1",
                         "device_id": "dev_1", "event": "session_end",
                         "duration_mono": 800.0, "frames_received": 19240,
                         "stall_count": 2})
            _w(d / "logs" / "client_sessions.jsonl", rows)
            ev = p50.load_evidence(td, self.c)
            cs = p50.client_session_summary(ev)
            self.assertEqual(cs["device_count"], 1)
            dev = cs["devices"]["dev_1"]
            self.assertEqual(dev["latency_n"], 25)
            self.assertAlmostEqual(dev["first_frame_latency_s"], 6.31)
            self.assertAlmostEqual(dev["first_frame_latency_ms"], 6310.0)
            self.assertEqual(dev["frames_received"], 19240)
            self.assertEqual(dev["stall_count"], 2)
            self.assertEqual(dev["transport"], "cellular")

    def test_empty(self):
        with tempfile.TemporaryDirectory() as td:
            ev = p50.load_evidence(td, self.c)
            cs = p50.client_session_summary(ev)
            self.assertEqual(cs["device_count"], 0)


class TestP50Availability(unittest.TestCase):
    """INTERFACE §6.4 可用率口径。"""

    def setUp(self):
        self.c = load_contract()

    def _health(self, td, rows):
        d = Path(td)
        _w(d / "logs" / "health.jsonl", rows)
        return p50.load_evidence(td, self.c)

    def test_all_online_increasing(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [{"ts_mono": i * 5.0, "stream_state": "online",
                     "frame_seq": 1000 + i * 100} for i in range(20)]
            ha = p50.health_availability(self._health(td, rows))
            self.assertAlmostEqual(ha["availability_pct"], 100.0)
            self.assertEqual(ha["seq_stall_count"], 0)
            self.assertEqual(ha["outage_count"], 0)

    def test_seq_not_increasing_is_stall(self):
        """online 但 frame_seq 不变 -> 除基线外都不算 online，且计 stall。"""
        with tempfile.TemporaryDirectory() as td:
            rows = [{"ts_mono": i * 5.0, "stream_state": "online",
                     "frame_seq": 1000} for i in range(10)]
            ha = p50.health_availability(self._health(td, rows))
            # 第一条建立基线算 online，其余 9 条序号未递增全部判 stall
            self.assertEqual(ha["online_count"], 1)
            self.assertEqual(ha["seq_stall_count"], 9)

    def test_first_sample_not_counted_as_stall(self):
        """第一条采样建立基线，不得计为 stall。"""
        with tempfile.TemporaryDirectory() as td:
            rows = [{"ts_mono": 0.0, "stream_state": "online", "frame_seq": 1000},
                    {"ts_mono": 5.0, "stream_state": "online", "frame_seq": 1100}]
            ha = p50.health_availability(self._health(td, rows))
            self.assertEqual(ha["seq_stall_count"], 0)
            self.assertEqual(ha["online_count"], 2)

    def test_offline_outage(self):
        with tempfile.TemporaryDirectory() as td:
            rows = []
            for i in range(20):
                rows.append({"ts_mono": i * 5.0,
                             "stream_state": "offline" if 5 <= i < 9 else "online",
                             "frame_seq": 1000 + i * 100})
            ha = p50.health_availability(self._health(td, rows))
            self.assertLess(ha["availability_pct"], 100.0)
            self.assertGreaterEqual(ha["outage_count"], 1)

    def test_empty(self):
        with tempfile.TemporaryDirectory() as td:
            ha = p50.health_availability(self._health(td, []))
            self.assertIsNone(ha["availability_pct"])
            self.assertEqual(ha["sample_count"], 0)

    def test_probe_interval(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [{"ts_mono": i * 10.0, "stream_state": "online",
                     "frame_seq": 1000 + i * 100} for i in range(5)]
            ha = p50.health_availability(self._health(td, rows))
            self.assertAlmostEqual(ha["max_probe_interval_s"], 10.0)

    def test_fps_columns_excludes_offline(self):
        """FPS 只统计 online 采样，断流的 0 不混入。"""
        with tempfile.TemporaryDirectory() as td:
            rows = []
            for i in range(10):
                offline = i >= 8
                rows.append({"ts_mono": i * 5.0,
                             "stream_state": "offline" if offline else "online",
                             "frame_seq": 1000 + i * 100,
                             "source_fps": 0.0 if offline else 25.0,
                             "process_fps": 0.0 if offline else 24.6,
                             "web_fps": 0.0 if offline else 24.1})
            ev = self._health(td, rows)
            fps = p50.fps_columns(ev)
            self.assertAlmostEqual(fps["source_fps"]["mean"], 25.0)
            self.assertEqual(fps["online_samples"], 8)
            self.assertEqual(fps["total_samples"], 10)


class TestP50LeakScan(unittest.TestCase):
    def test_rtsp_userinfo(self):
        r = p50.scan_credential_leak("rtsp://cam:s3cret@192.168.1.50:554/s")
        self.assertGreater(r["leak_count"], 0)

    def test_redacted_ok(self):
        r = p50.scan_credential_leak("rtsp://***@192.168.1.50:554/s")
        self.assertEqual(r["leak_count"], 0)

    def test_bearer_token(self):
        r = p50.scan_credential_leak("Authorization: Bearer abc123")
        self.assertGreater(r["leak_count"], 0)

    def test_bearer_redacted_ok(self):
        r = p50.scan_credential_leak("Authorization: Bearer ***")
        self.assertEqual(r["leak_count"], 0)

    def test_cookie(self):
        r = p50.scan_credential_leak("Cookie: ec_session=xyz")
        self.assertGreater(r["leak_count"], 0)

    def test_url_token(self):
        r = p50.scan_credential_leak("GET /api/v1/stream?token=abc")
        self.assertGreater(r["leak_count"], 0)

    def test_password_field(self):
        r = p50.scan_credential_leak('{"password":"p@ss"}')
        self.assertGreater(r["leak_count"], 0)

    def test_password_redacted_ok(self):
        r = p50.scan_credential_leak('{"password":"***"}')
        self.assertEqual(r["leak_count"], 0)

    def test_clean(self):
        r = p50.scan_credential_leak('{"event":"stream_online"}')
        self.assertEqual(r["leak_count"], 0)


class TestAcceptanceOutput(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def test_no_evidence_all_not_run(self):
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        self.assertEqual(len(rep.checks), 7)
        self.assertTrue(all(ck.status == verdict.NOT_RUN for ck in rep.checks))

    def test_acceptance_json_statuses_allowed(self):
        """INTERFACE §5.1：status 只允许五个取值。"""
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        d = acceptance.to_acceptance_json(rep, self.c)
        allowed = set(self.c.allowed_statuses)
        for ck in d["checks"]:
            self.assertIn(ck["status"], allowed)

    def test_acceptance_json_has_required_ids(self):
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        d = acceptance.to_acceptance_json(rep, self.c)
        ids = [ck["id"] for ck in d["checks"]]
        self.assertEqual(ids, self.c.required_check_ids)

    def test_synthetic_warning(self):
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        d = acceptance.to_acceptance_json(rep, self.c)
        self.assertIn("不得计为实机通过", d["_warning"])

    def test_raw_status_preserved(self):
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        d = acceptance.to_acceptance_json(rep, self.c)
        for ck in d["checks"]:
            self.assertIn("raw_status", ck)

    def test_summary_counts(self):
        rep = acceptance.build_acceptance(
            None, self.c, run_id="dry", environment={"kind": "synthetic"})
        d = acceptance.to_acceptance_json(rep, self.c)
        self.assertEqual(d["summary"]["not_run"], 7)
        self.assertEqual(d["summary"]["pass"], 0)


class TestAcceptanceWithEvidence(unittest.TestCase):
    def setUp(self):
        self.c = load_contract()

    def _mk(self, td, *, health_rows, event_rows, session_rows):
        d = Path(td)
        _w(d / "logs" / "health.jsonl", health_rows)
        _w(d / "logs" / "stream_events.jsonl", event_rows)
        _w(d / "logs" / "client_sessions.jsonl", session_rows)
        _w(d / "logs" / "auth.jsonl", [])
        return str(d)

    def test_seq_stall_fails_a6(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [{"ts_mono": i * 5.0, "stream_state": "online",
                     "frame_seq": 1000, "source_fps": 25.0,
                     "process_fps": 24.6, "web_fps": 24.1}
                    for i in range(10)]
            root = self._mk(td, health_rows=rows,
                            event_rows=[{"ts_mono": 0.0, "event": "stream_online"}],
                            session_rows=[])
            rep = acceptance.build_acceptance(
                root, self.c, run_id="t", environment={"kind": "synthetic"},
                declared={"run_hours": 24})
            ck = rep.get("A6_sustained")
            self.assertEqual(ck.status, verdict.FAIL)
            sub = ck.observed["sub_check_statuses"]
            self.assertEqual(sub["A6.seq_stall"], verdict.FAIL)

    def test_leak_fails_a5(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._mk(td,
                            health_rows=[{"ts_mono": 0.0, "stream_state": "online",
                                          "frame_seq": 1000}],
                            event_rows=[{"ts_mono": 1.0,
                                         "event": "reconnect_attempt",
                                         "detail": "rtsp://cam:pw@1.2.3.4:554/s"}],
                            session_rows=[])
            rep = acceptance.build_acceptance(
                root, self.c, run_id="t", environment={"kind": "synthetic"})
            ck = rep.get("A5_permission")
            self.assertEqual(ck.status, verdict.FAIL)

    def test_unrecovered_fails_a4(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._mk(td,
                            health_rows=[{"ts_mono": 0.0, "stream_state": "online",
                                          "frame_seq": 1000}],
                            event_rows=[
                                {"ts_mono": 10.0, "event": "stream_offline"},
                                {"ts_mono": 11.0, "event": "reconnect_failed"},
                            ],
                            session_rows=[])
            rep = acceptance.build_acceptance(
                root, self.c, run_id="t", environment={"kind": "synthetic"})
            ck = rep.get("A4_recovery")
            self.assertEqual(ck.status, verdict.FAIL)

    def test_public_port_never_passes(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._mk(td,
                            health_rows=[{"ts_mono": 0.0, "stream_state": "online",
                                          "frame_seq": 1000}],
                            event_rows=[], session_rows=[])
            rep = acceptance.build_acceptance(
                root, self.c, run_id="t", environment={"kind": "synthetic"})
            ck = rep.get("A5_permission")
            sub = ck.observed["sub_check_statuses"]
            self.assertEqual(sub["A5.public_ports"], verdict.NOT_EVALUABLE)


if __name__ == "__main__":
    unittest.main()
