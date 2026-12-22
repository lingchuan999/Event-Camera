"""权限负测与故障注入的单元测试（对齐 INTERFACE.md v1）。

全部针对本地 127.0.0.1 模拟网关，验证「工具能检出权限缺陷」。
**不代表产品权限已验收。**
"""
import unittest

from evtest import authz, faults, verdict
from evtest.mock_server import BASE, MockServer, MockState

TOK_ADMIN = "tok-admin"
TOK_VIEWER = "tok-viewer"
TOK_PHONE = "tok-phone"
DEV_PHONE = "dev_0000000000000003"


class TestMockServerBasics(unittest.TestCase):
    def test_health_public(self):
        with MockServer() as s:
            r = authz.http_get(s.base_url + f"{BASE}/health")
            self.assertEqual(r.status, 200)
            self.assertTrue(r.json().get("mock"))

    def test_anonymous_stream_denied(self):
        with MockServer() as s:
            r = authz.http_get(s.base_url + f"{BASE}/stream/live")
            self.assertEqual(r.status, 401)
            self.assertIsNone(r.frame_seq())

    def test_authorized_stream_ok(self):
        with MockServer() as s:
            r = authz.http_get(s.base_url + f"{BASE}/stream/live", token=TOK_VIEWER)
            self.assertEqual(r.status, 200)

    def test_frame_seq_increments(self):
        with MockServer() as s:
            a = authz.http_get(s.base_url + f"{BASE}/stream/live",
                               token=TOK_VIEWER).frame_seq()
            b = authz.http_get(s.base_url + f"{BASE}/stream/live",
                               token=TOK_VIEWER).frame_seq()
            self.assertIsNotNone(a)
            self.assertLess(a, b)

    def test_cookie_auth_equivalent(self):
        """INTERFACE §2.2：Cookie 与 Bearer 等价。"""
        with MockServer() as s:
            r = authz.http_get(s.base_url + f"{BASE}/status",
                               token=TOK_VIEWER, use_cookie=True)
            self.assertEqual(r.status, 200)

    def test_login_sets_cookie(self):
        with MockServer() as s:
            r = authz.http_post(s.base_url + f"{BASE}/auth/login",
                                body={"username": "u", "password": "p",
                                      "device_name": "d"})
            self.assertEqual(r.status, 200)
            self.assertIn("ec_session", r.headers.get("Set-Cookie", ""))

    def test_login_requires_credentials(self):
        with MockServer() as s:
            r = authz.http_post(s.base_url + f"{BASE}/auth/login", body={})
            self.assertEqual(r.status, 400)

    def test_binds_loopback_only(self):
        with MockServer() as s:
            self.assertTrue(s.base_url.startswith("http://127.0.0.1:"))

    def test_admin_path_denied_for_viewer(self):
        with MockServer() as s:
            r = authz.http_get(s.base_url + f"{BASE}/admin/config", token=TOK_VIEWER)
            self.assertEqual(r.status, 403)


class TestNegativeSuite(unittest.TestCase):
    def test_clean_baseline_no_failures(self):
        """基线不得有任何 FAIL/INVALID。

        N10_public_port 在模拟环境恒为 NOT_EVALUABLE（无法验证公网暴露），
        因此不要求整体 PASS。
        """
        rep = authz.run_negative_suite()
        bad = [c.check_id for c in rep.checks
               if c.status in (verdict.FAIL, verdict.INVALID)]
        self.assertEqual(bad, [], f"基线不应有失败项：{bad}")
        self.assertTrue(rep.meta["simulated"])

    def test_n1_n3_anonymous(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        for cid in ("N1_anonymous_stream", "N2_anonymous_snapshot",
                    "N3_anonymous_recording"):
            self.assertEqual(by[cid].status, verdict.PASS, cid)

    def test_n4_viewer_write_config(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N4_viewer_write_config"].status, verdict.PASS)

    def test_n5_viewer_revoke(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N5_viewer_revoke"].status, verdict.PASS)

    def test_n6_revoked(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N6_revoked_still_reads"].status, verdict.PASS)

    def test_n8_url_token(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N8_url_token"].status, verdict.PASS)

    def test_n10_never_passes_in_simulation(self):
        """N10 在模拟环境必须为 NOT_EVALUABLE，不得判 PASS。"""
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N10_public_port"].status, verdict.NOT_EVALUABLE)

    def test_viewer_read_allowed(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by[f"authz.viewer_read{BASE}/stream/live"].status,
                         verdict.PASS)

    def test_direct_backend_denied(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by[f"N7_direct_backend{BASE}/status"].status, verdict.PASS)

    def test_no_credential_leak(self):
        rep = authz.run_negative_suite()
        leaks = [c.check_id for c in rep.checks
                 if c.check_id.startswith("N9_credential_leak")
                 and c.status != verdict.PASS]
        self.assertEqual(leaks, [])

    def test_frame_seq_monotonic(self):
        rep = authz.run_negative_suite()
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["authz.frame_seq"].status, verdict.PASS)

    def test_revoke_requires_admin(self):
        with MockServer() as s:
            r = authz.http_post(
                s.base_url + f"{BASE}/admin/devices/{DEV_PHONE}/revoke",
                token=TOK_VIEWER)
            self.assertEqual(r.status, 403)


class TestFaultDetection(unittest.TestCase):
    def test_revoke_not_enforced_detected(self):
        rep = faults.scenario_revoke_not_enforced()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N6_revoked_still_reads"].status, verdict.FAIL)

    def test_segment_unprotected_detected(self):
        rep = faults.scenario_segment_unprotected()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N2_anonymous_snapshot"].status, verdict.FAIL)
        self.assertEqual(by["N3_anonymous_recording"].status, verdict.FAIL)

    def test_direct_backend_open_detected(self):
        rep = faults.scenario_direct_backend_open()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N1_anonymous_stream"].status, verdict.FAIL)

    def test_readonly_can_write_detected(self):
        rep = faults.scenario_readonly_can_write()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N4_viewer_write_config"].status, verdict.FAIL)

    def test_stream_stall_detected(self):
        """HTTP 200 但 X-Frame-Seq 不变必须判 FAIL。"""
        rep = faults.scenario_stream_stall()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["authz.frame_seq"].status, verdict.FAIL)

    def test_url_token_accepted_detected(self):
        rep = faults.scenario_url_token_accepted()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["N8_url_token"].status, verdict.FAIL)

    def test_seq_regression_detected(self):
        rep = faults.scenario_seq_regression()
        self.assertNotEqual(rep.overall, verdict.PASS)
        by = {c.check_id: c for c in rep.checks}
        self.assertEqual(by["authz.frame_seq"].status, verdict.FAIL)

    def test_run_all_all_detected(self):
        r = faults.run_all()
        self.assertTrue(r["baseline_clean"], r["baseline_failed_checks"])
        self.assertTrue(r["all_counterexamples_detected"])
        self.assertTrue(r["simulated"])

    def test_run_all_marks_simulated(self):
        r = faults.run_all()
        self.assertIn("不得计为产品验收通过", r["warning"])
        self.assertEqual(r["environment"]["kind"], "synthetic")


class TestRevokeTiming(unittest.TestCase):
    def test_stop_within_recorded(self):
        with MockServer() as s:
            checks = authz.test_revoked_device(
                s.base_url, TOK_ADMIN, TOK_PHONE, DEV_PHONE,
                stop_within_s=60.0, poll_interval_s=0.05)
            by = {c.check_id: c for c in checks}
            c = by["N6_revoked_still_reads"]
            self.assertEqual(c.status, verdict.PASS)
            self.assertIsNotNone(c.observed["stopped_after_s"])
            self.assertLessEqual(c.observed["stopped_after_s"], 60.0)

    def test_no_new_frames_after_revoke(self):
        with MockServer() as s:
            checks = authz.test_revoked_device(
                s.base_url, TOK_ADMIN, TOK_PHONE, DEV_PHONE, poll_interval_s=0.05)
            by = {c.check_id: c for c in checks}
            self.assertEqual(by["N6_revoked_still_reads"].observed[
                "new_frames_after_revoke"], 0)

    def test_revoked_cannot_read_other_resources(self):
        with MockServer() as s:
            checks = authz.test_revoked_device(
                s.base_url, TOK_ADMIN, TOK_PHONE, DEV_PHONE, poll_interval_s=0.05)
            by = {c.check_id: c for c in checks}
            for p in (f"{BASE}/snapshots/snap_1", f"{BASE}/recordings/seg_1",
                      f"{BASE}/alerts"):
                self.assertEqual(by[f"N6_revoked{p}"].status, verdict.PASS)

    def test_revoke_writes_audit(self):
        """INTERFACE §2.3：撤销事件写入审计日志。"""
        st = MockState()
        with MockServer(state=st) as s:
            authz.http_post(
                s.base_url + f"{BASE}/admin/devices/{DEV_PHONE}/revoke",
                token=TOK_ADMIN)
            self.assertTrue(any(a["event"] == "device_revoked"
                                for a in st.audit_log))


if __name__ == "__main__":
    unittest.main()
