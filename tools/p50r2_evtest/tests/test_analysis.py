"""frames / stream / session / multidevice 单元测试。"""
import unittest

from evtest import multidevice, numstat, session, stream, verdict
from evtest.frames import FrameRecord, analyze_timestamps, content_fingerprint_analysis, judge_frames
from evtest.stream import LatencySample, StreamEvent


def mk_frames(ts_list, seqs=None):
    out = []
    for i, t in enumerate(ts_list):
        out.append(FrameRecord(ts_ms=t,
                               seq=(seqs[i] if seqs else i + 1)))
    return out


class TestAnalyzeTimestamps(unittest.TestCase):
    def test_empty(self):
        a = analyze_timestamps([])
        self.assertEqual(a["status"], verdict.NOT_EVALUABLE)

    def test_clean(self):
        ts = [i * 33.3333 for i in range(200)]
        a = analyze_timestamps(mk_frames(ts))
        self.assertEqual(a["clock_regressions"]["count"], 0)
        self.assertEqual(a["sequence"]["duplicate_count"], 0)
        self.assertEqual(a["sequence"]["non_monotonic_count"], 0)
        self.assertEqual(a["sequence"]["missing_frames_total"], 0)
        self.assertEqual(a["freeze"]["count"], 0)
        self.assertFalse(a["stale_frame_risk"]["suspected"])

    def test_clock_regression(self):
        ts = [i * 33.0 for i in range(100)]
        ts[50] = ts[49] - 5000.0
        a = analyze_timestamps(mk_frames(ts))
        self.assertGreaterEqual(a["clock_regressions"]["count"], 1)
        self.assertLess(a["clock_regressions"]["max_backward_ms"], 0)

    def test_duplicate_seq(self):
        ts = [i * 33.0 for i in range(50)]
        seqs = list(range(1, 51))
        seqs[30] = seqs[10]
        a = analyze_timestamps(mk_frames(ts, seqs))
        self.assertGreaterEqual(a["sequence"]["duplicate_count"], 1)
        self.assertTrue(a["stale_frame_risk"]["suspected"])

    def test_non_monotonic_seq(self):
        ts = [i * 33.0 for i in range(50)]
        seqs = list(range(1, 51))
        seqs[30] = 5
        a = analyze_timestamps(mk_frames(ts, seqs))
        self.assertGreaterEqual(a["sequence"]["non_monotonic_count"], 1)

    def test_missing_seq(self):
        ts = [i * 33.0 for i in range(50)]
        seqs = list(range(1, 51))
        seqs[30] = 40   # 跳号
        a = analyze_timestamps(mk_frames(ts, seqs))
        self.assertGreater(a["sequence"]["missing_frames_total"], 0)

    def test_freeze(self):
        ts = [i * 33.0 for i in range(20)]
        ts.append(ts[-1] + 5000.0)
        ts += [ts[-1] + i * 33.0 for i in range(1, 20)]
        a = analyze_timestamps(mk_frames(ts))
        self.assertGreaterEqual(a["freeze"]["count"], 1)

    def test_no_seq_field(self):
        frames = [FrameRecord(ts_ms=i * 33.0, seq=None) for i in range(20)]
        a = analyze_timestamps(frames)
        self.assertFalse(a["sequence"]["available"])


class TestJudgeFrames(unittest.TestCase):
    def test_no_evidence(self):
        checks = judge_frames(analyze_timestamps([]))
        self.assertTrue(all(c.status == verdict.NOT_EVALUABLE for c in checks))

    def test_clean_passes(self):
        ts = [i * (1000.0 / 60.0) for i in range(600)]
        checks = judge_frames(analyze_timestamps(mk_frames(ts)))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["frames.decoded_frames"].status, verdict.PASS)
        self.assertEqual(by["frames.clock_monotonic"].status, verdict.PASS)
        self.assertEqual(by["frames.no_duplicate_seq"].status, verdict.PASS)
        self.assertEqual(by["frames.seq_monotonic"].status, verdict.PASS)
        self.assertEqual(by["frames.no_missing_seq"].status, verdict.PASS)
        self.assertEqual(by["frames.freeze"].status, verdict.PASS)

    def test_regression_fails(self):
        ts = [i * (1000.0 / 60.0) for i in range(600)]
        ts[300] = ts[299] - 1000.0
        checks = judge_frames(analyze_timestamps(mk_frames(ts)))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["frames.clock_monotonic"].status, verdict.FAIL)

    def test_no_seq_gives_not_evaluable(self):
        frames = [FrameRecord(ts_ms=i * 16.0, seq=None) for i in range(300)]
        checks = judge_frames(analyze_timestamps(frames))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["frames.sequence"].status, verdict.NOT_EVALUABLE)

    def test_short_run_pacing_not_evaluable(self):
        ts = [i * 16.0 for i in range(40)]
        checks = judge_frames(analyze_timestamps(mk_frames(ts)))
        by = {c.check_id: c for c in checks}
        self.assertIn(by["frames.pacing"].status,
                      (verdict.NOT_EVALUABLE,))


class TestContentFingerprint(unittest.TestCase):
    def test_no_repeat(self):
        r = content_fingerprint_analysis(["a", "b", "c"])
        self.assertEqual(r["repeat_runs"], 0)

    def test_repeat_run(self):
        r = content_fingerprint_analysis(["a", "b", "b", "b", "c"])
        self.assertEqual(r["repeat_runs"], 1)
        self.assertEqual(r["longest_run"], 3)

    def test_empty(self):
        r = content_fingerprint_analysis([])
        self.assertEqual(r["frame_count"], 0)


class TestLatency(unittest.TestCase):
    def _samples(self, n, dev, net, base=300.0):
        return [LatencySample(ts_ms=i * 1000.0, latency_ms=base + i,
                              device=dev, method="synced_clock", network=net)
                for i in range(n)]

    def test_grouping(self):
        a = stream.analyze_latency(
            self._samples(25, "pc_a", "lan") + self._samples(25, "phone", "cellular"))
        self.assertEqual(a["total_samples"], 50)
        self.assertEqual(a["by_device"]["pc_a"]["n"], 25)
        self.assertEqual(a["by_network"]["cellular"]["n"], 25)

    def test_insufficient_samples(self):
        a = stream.analyze_latency(self._samples(5, "pc_a", "lan"))
        checks = stream.judge_latency(a, devices=["pc_a"])
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["latency.samples.pc_a"].status, verdict.NOT_EVALUABLE)

    def test_p95_limit(self):
        # 25 次采样，base=1900 起步；P95 必须超过 2000 ms 门控
        a = stream.analyze_latency(self._samples(25, "pc_a", "lan", base=1990.0))
        checks = stream.judge_latency(a, devices=["pc_a"])
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["latency.p95.lan"].status, verdict.FAIL)

    def test_unknown_network_flagged(self):
        s = [LatencySample(ts_ms=0.0, latency_ms=100.0, device="pc_a",
                           network="unknown") for _ in range(25)]
        checks = stream.judge_latency(stream.analyze_latency(s), devices=["pc_a"])
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["latency.network_label"].status, verdict.NOT_EVALUABLE)

    def test_no_samples(self):
        checks = stream.judge_latency(stream.analyze_latency([]), devices=["pc_a"])
        self.assertTrue(all(c.status == verdict.NOT_EVALUABLE for c in checks))


class TestDisconnects(unittest.TestCase):
    def test_no_events_is_not_run(self):
        a = stream.analyze_disconnects([])
        checks = stream.judge_disconnects(a)
        self.assertEqual(checks[0].status, verdict.NOT_RUN)

    def test_clean_recovery(self):
        evs = []
        for i in range(3):
            base = i * 60000.0
            evs += [
                StreamEvent(ts_ms=base + 1000.0, kind="disconnect", device="pc_a"),
                StreamEvent(ts_ms=base + 3000.0, kind="offline_marked", device="pc_a"),
                StreamEvent(ts_ms=base + 10000.0, kind="recovered", device="pc_a"),
            ]
        a = stream.analyze_disconnects(evs)
        self.assertEqual(a["incident_count"], 3)
        self.assertEqual(a["unrecovered_count"], 0)
        checks = stream.judge_disconnects(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["recovery.injections"].status, verdict.PASS)
        self.assertEqual(by["recovery.all_recovered"].status, verdict.PASS)
        self.assertEqual(by["recovery.offline_marked"].status, verdict.PASS)
        self.assertEqual(by["recovery.offline_mark_delay"].status, verdict.PASS)
        self.assertEqual(by["recovery.recover_delay"].status, verdict.PASS)

    def test_unrecovered(self):
        evs = [StreamEvent(ts_ms=1000.0, kind="disconnect", device="pc_a")]
        a = stream.analyze_disconnects(evs)
        self.assertEqual(a["unrecovered_count"], 1)
        checks = stream.judge_disconnects(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["recovery.all_recovered"].status, verdict.FAIL)
        self.assertEqual(by["recovery.offline_marked"].status, verdict.FAIL)

    def test_slow_offline_mark(self):
        evs = [
            StreamEvent(ts_ms=0.0, kind="disconnect", device="pc_a"),
            StreamEvent(ts_ms=20000.0, kind="offline_marked", device="pc_a"),
            StreamEvent(ts_ms=25000.0, kind="recovered", device="pc_a"),
        ]
        a = stream.analyze_disconnects(evs, offline_mark_within_s=5.0)
        checks = stream.judge_disconnects(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["recovery.offline_mark_delay"].status, verdict.FAIL)

    def test_slow_recovery(self):
        evs = [
            StreamEvent(ts_ms=0.0, kind="disconnect", device="pc_a"),
            StreamEvent(ts_ms=1000.0, kind="offline_marked", device="pc_a"),
            StreamEvent(ts_ms=60000.0, kind="recovered", device="pc_a"),
        ]
        a = stream.analyze_disconnects(evs, recover_within_s=30.0)
        checks = stream.judge_disconnects(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["recovery.recover_delay"].status, verdict.FAIL)

    def test_too_few_injections(self):
        evs = [
            StreamEvent(ts_ms=0.0, kind="disconnect", device="pc_a"),
            StreamEvent(ts_ms=1000.0, kind="offline_marked", device="pc_a"),
            StreamEvent(ts_ms=5000.0, kind="recovered", device="pc_a"),
        ]
        checks = stream.judge_disconnects(stream.analyze_disconnects(evs))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["recovery.injections"].status, verdict.FAIL)

    def test_device_filter(self):
        evs = [
            StreamEvent(ts_ms=0.0, kind="disconnect", device="pc_a"),
            StreamEvent(ts_ms=0.0, kind="disconnect", device="pc_b"),
        ]
        a = stream.analyze_disconnects(evs, device="pc_a")
        self.assertEqual(a["incident_count"], 1)


class TestStallsAndAvailability(unittest.TestCase):
    def test_stall(self):
        ts = [0.0, 100.0, 200.0, 2000.0, 2100.0]
        a = stream.analyze_stalls(ts, stall_gap_ms=500.0)
        self.assertEqual(a["stall_count"], 1)
        self.assertAlmostEqual(a["max_stall_ms"], 1800.0)

    def test_no_stall(self):
        a = stream.analyze_stalls([0.0, 100.0, 200.0])
        self.assertEqual(a["stall_count"], 0)

    def test_availability_full(self):
        ts = [i * 100.0 for i in range(100)]
        a = stream.analyze_availability(ts, max_gap_ms=1000.0)
        self.assertAlmostEqual(a["availability_pct"], 100.0)
        self.assertEqual(a["outage_count"], 0)

    def test_availability_with_outage(self):
        ts = [i * 100.0 for i in range(50)]
        ts.append(ts[-1] + 10000.0)
        ts += [ts[-1] + i * 100.0 for i in range(1, 50)]
        a = stream.analyze_availability(ts, max_gap_ms=1000.0)
        self.assertLess(a["availability_pct"], 100.0)
        self.assertEqual(a["outage_count"], 1)

    def test_availability_too_few(self):
        a = stream.analyze_availability([0.0])
        self.assertIsNone(a["availability_pct"])

    def test_judge_availability(self):
        ts = [i * 100.0 for i in range(100)]
        checks = stream.judge_availability(stream.analyze_availability(ts))
        self.assertTrue(all(c.status == verdict.PASS for c in checks))

    def test_judge_availability_fails(self):
        ts = [i * 100.0 for i in range(50)]
        ts.append(ts[-1] + 120000.0)
        ts += [ts[-1] + i * 100.0 for i in range(1, 50)]
        checks = stream.judge_availability(stream.analyze_availability(ts))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["availability.max_outage"].status, verdict.FAIL)


class TestSession(unittest.TestCase):
    def _ev(self, **kw):
        base = dict(run_id="r", target_seconds=1800.0,
                    frame_ts_ms=[i * 1000.0 for i in range(100)])
        base.update(kw)
        return session.SessionEvidence(**base)

    def test_span_from_frames(self):
        ev = self._ev()
        self.assertAlmostEqual(ev.observed_span_s(), 99.0)

    def test_span_from_logs(self):
        ev = session.SessionEvidence(run_id="r", target_seconds=100.0,
                                     log_spans=[{"elapsed_s": 50.0},
                                                {"elapsed_s": 80.0}])
        self.assertAlmostEqual(ev.observed_span_s(), 80.0)

    def test_no_span(self):
        ev = session.SessionEvidence(run_id="r")
        self.assertIsNone(ev.observed_span_s())

    def test_fake_1251_detected(self):
        ev = self._ev(
            frame_ts_ms=[i * (1251510.0 / 66363) for i in range(66363)],
            self_reported={"status": "PASS", "criteria_passed": True,
                           "actual_elapsed_s": 0.0},
            exit_signal="SIGTERM",
            trigger_terminal={"pending_left_at_exit": True, "incomplete": 1,
                              "partition_valid": False},
        )
        a = session.analyze_session(ev)
        self.assertTrue(a["contradictions"])
        checks = session.judge_session(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.duration"].status, verdict.INTERRUPTED)
        self.assertEqual(by["session.self_report_consistent"].status, verdict.INVALID)
        self.assertEqual(by["session.exit"].status, verdict.INVALID)
        self.assertEqual(by["session.trigger_terminal"].status, verdict.FAIL)

    def test_consistent_pass(self):
        ev = self._ev(target_seconds=99.0,
                      frame_ts_ms=[i * 1000.0 for i in range(100)],
                      self_reported={"status": "PASS", "criteria_passed": True,
                                     "actual_elapsed_s": 99.0},
                      exit_signal=None, exit_code=0,
                      trigger_terminal={"pending_left_at_exit": False,
                                        "incomplete": 0, "partition_valid": True},
                      input_type="real_camera")
        a = session.analyze_session(ev)
        self.assertEqual(a["contradictions"], [])
        checks = session.judge_session(a, require_real_input=True)
        self.assertTrue(all(c.status == verdict.PASS for c in checks))

    def test_playback_not_real(self):
        ev = self._ev(target_seconds=99.0, input_type="playback")
        checks = session.judge_session(session.analyze_session(ev),
                                       require_real_input=True)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.real_input"].status, verdict.NOT_EVALUABLE)

    def test_dirty_exit(self):
        ev = self._ev(target_seconds=99.0, exit_signal="SIGKILL")
        checks = session.judge_session(session.analyze_session(ev))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.exit"].status, verdict.INVALID)

    def test_nonzero_exit_code(self):
        ev = self._ev(target_seconds=99.0, exit_code=2)
        checks = session.judge_session(session.analyze_session(ev))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.exit"].status, verdict.INVALID)

    def test_missing_trigger_terminal(self):
        ev = self._ev(target_seconds=99.0)
        checks = session.judge_session(session.analyze_session(ev))
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.trigger_terminal"].status,
                         verdict.NOT_EVALUABLE)

    def test_provenance_in_session(self):
        ev = self._ev(target_seconds=99.0, git_commit="83f9ae3")
        checks = session.judge_session(session.analyze_session(ev),
                                       expected_commit="d7d3dfc7")
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["session.provenance"].status, verdict.INVALID)

    def test_parse_summary_lines(self):
        txt = "[SUMMARY][CUDA 12.6] Frames=66363 | Elapsed=1251.54s | AvgFPS=53.03"
        out = session.parse_summary_lines(txt)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["frames"], 66363)
        self.assertAlmostEqual(out[0]["elapsed_s"], 1251.54)

    def test_parse_summary_none(self):
        self.assertEqual(session.parse_summary_lines("no summary here"), [])

    def test_cross_check_invalid(self):
        ev = self._ev(frame_ts_ms=[i * 1000.0 for i in range(100)],
                      self_reported={"actual_elapsed_s": 0.0})
        c = session.cross_check_summary(session.analyze_session(ev))
        self.assertEqual(c.status, verdict.INVALID)

    def test_cross_check_ok(self):
        ev = self._ev(frame_ts_ms=[i * 1000.0 for i in range(100)],
                      self_reported={"actual_elapsed_s": 99.0})
        c = session.cross_check_summary(session.analyze_session(ev))
        self.assertEqual(c.status, verdict.PASS)

    def test_cross_check_missing(self):
        ev = self._ev(self_reported={})
        c = session.cross_check_summary(session.analyze_session(ev))
        self.assertEqual(c.status, verdict.NOT_EVALUABLE)


class TestMultiDevice(unittest.TestCase):
    def _stream(self, dev, role, net, dur_s=120.0, fps=25.0, n_lat=25,
                first=1000.0, base_lat=300.0):
        ts = [i * (1000.0 / fps) for i in range(int(dur_s * fps))]
        return multidevice.DeviceStream(
            device_id=dev, role=role, network=net,
            frame_ts_ms=ts, first_frame_ts_ms=first,
            session_start_ts_ms=0.0,
            latency_samples_ms=[base_lat + i for i in range(n_lat)],
            http_ok=True, evidence=[f"{dev}.log"])

    def test_three_device_ok(self):
        streams = [self._stream("pc_a", "pc", "lan"),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "cellular", base_lat=1500.0)]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.all_present"].status, verdict.PASS)
        self.assertEqual(by["multidevice.overlap"].status, verdict.PASS)
        self.assertEqual(by["multidevice.phone.cellular"].status, verdict.PASS)
        self.assertEqual(by["multidevice.pc_a.first_frame"].status, verdict.PASS)

    def test_missing_device(self):
        streams = [self._stream("pc_a", "pc", "lan"),
                   self._stream("phone", "phone", "cellular")]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.all_present"].status, verdict.NOT_EVALUABLE)
        self.assertEqual(by["multidevice.overlap"].status, verdict.NOT_EVALUABLE)

    def test_phone_not_cellular(self):
        streams = [self._stream("pc_a", "pc", "lan"),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "lan")]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.phone.cellular"].status,
                         verdict.NOT_EVALUABLE)

    def test_slow_first_frame(self):
        streams = [self._stream("pc_a", "pc", "lan", first=20000.0),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "cellular")]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0,
                                           first_frame_limit_s=8.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.pc_a.first_frame"].status, verdict.FAIL)

    def test_insufficient_latency_samples(self):
        streams = [self._stream("pc_a", "pc", "lan", n_lat=5),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "cellular")]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.pc_a.latency_samples"].status,
                         verdict.NOT_EVALUABLE)

    def test_cellular_p95_limit(self):
        streams = [self._stream("pc_a", "pc", "lan"),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "cellular", base_lat=9000.0)]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0,
                                           p95_limit_cellular_ms=5000.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.phone.latency_p95"].status, verdict.FAIL)

    def test_no_frames_is_not_evaluable(self):
        s = multidevice.DeviceStream(device_id="pc_a", role="pc", network="lan",
                                     http_ok=True)
        a = multidevice.analyze_devices([s], required_devices=["pc_a"])
        checks = multidevice.judge_devices(a)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.pc_a.decoded_frames"].status, verdict.FAIL)

    def test_overlap_with_gap(self):
        a = multidevice.DeviceStream(
            device_id="pc_a", frame_ts_ms=[0.0, 100.0, 200.0, 50000.0, 50100.0])
        b = multidevice.DeviceStream(
            device_id="pc_b", frame_ts_ms=[0.0, 100.0, 200.0, 50000.0, 50100.0])
        ov = multidevice.overlap_seconds([a, b], max_gap_ms=2000.0)
        self.assertLess(ov["overlap_s"], 1.0)

    def test_overlap_no_devices(self):
        ov = multidevice.overlap_seconds([])
        self.assertIsNone(ov["overlap_s"])

    def test_unknown_network_flagged(self):
        streams = [self._stream("pc_a", "pc", "unknown"),
                   self._stream("pc_b", "pc", "lan"),
                   self._stream("phone", "phone", "cellular")]
        a = multidevice.analyze_devices(streams,
                                        required_devices=["pc_a", "pc_b", "phone"])
        checks = multidevice.judge_devices(a, min_overlap_s=60.0)
        by = {c.check_id: c for c in checks}
        self.assertEqual(by["multidevice.pc_a.network_label"].status,
                         verdict.NOT_EVALUABLE)


if __name__ == "__main__":
    unittest.main()
