"""verdict 判定规则单元测试。

重点验证「不得 PASS」的硬规则。
"""
import unittest

from evtest import verdict
from evtest.verdict import Check, Report


class TestCheck(unittest.TestCase):
    def test_rejects_unknown_status(self):
        with self.assertRaises(ValueError):
            Check("x", "MAYBE", "expected")

    def test_to_dict_keeps_evidence(self):
        c = Check("x", verdict.PASS, "e", 1, evidence=["a.log"])
        d = c.to_dict()
        self.assertEqual(d["evidence"], ["a.log"])
        self.assertEqual(d["status"], verdict.PASS)


class TestReportOverall(unittest.TestCase):
    def test_empty_is_not_run(self):
        self.assertEqual(Report("r").overall, verdict.NOT_RUN)

    def test_all_pass(self):
        r = Report("r")
        r.add(Check("a", verdict.PASS, "e"))
        r.add(Check("b", verdict.PASS, "e"))
        self.assertEqual(r.overall, verdict.PASS)

    def test_invalid_beats_fail(self):
        r = Report("r")
        r.add(Check("a", verdict.FAIL, "e"))
        r.add(Check("b", verdict.INVALID, "e"))
        self.assertEqual(r.overall, verdict.INVALID)

    def test_interrupted_beats_fail(self):
        r = Report("r")
        r.add(Check("a", verdict.FAIL, "e"))
        r.add(Check("b", verdict.INTERRUPTED, "e"))
        self.assertEqual(r.overall, verdict.INTERRUPTED)

    def test_any_non_pass_blocks(self):
        for s in verdict.NON_PASS:
            r = Report("r")
            r.add(Check("a", verdict.PASS, "e"))
            r.add(Check("b", s, "e"))
            self.assertNotEqual(r.overall, verdict.PASS, f"{s} 不应被整体判 PASS")


class TestDurationGate(unittest.TestCase):
    def test_missing_target(self):
        c = verdict.duration_gate("d", None, 100.0)
        self.assertEqual(c.status, verdict.NOT_EVALUABLE)

    def test_missing_observed(self):
        c = verdict.duration_gate("d", 1800.0, None)
        self.assertEqual(c.status, verdict.NOT_EVALUABLE)

    def test_short_is_interrupted_never_pass(self):
        c = verdict.duration_gate("d", 1800.0, 1251.54)
        self.assertEqual(c.status, verdict.INTERRUPTED)
        self.assertNotEqual(c.status, verdict.PASS)
        self.assertTrue(any("不得判 PASS" in n for n in c.notes))

    def test_exact_ok(self):
        c = verdict.duration_gate("d", 60.0, 60.0)
        self.assertEqual(c.status, verdict.PASS)

    def test_tolerance(self):
        # 0.5% 以内算达标
        c = verdict.duration_gate("d", 1000.0, 996.0)
        self.assertEqual(c.status, verdict.PASS)
        c2 = verdict.duration_gate("d", 1000.0, 990.0)
        self.assertEqual(c2.status, verdict.INTERRUPTED)


class TestSampleGate(unittest.TestCase):
    def test_insufficient_not_evaluable(self):
        c = verdict.sample_gate("s", 5, 20)
        self.assertEqual(c.status, verdict.NOT_EVALUABLE)
        self.assertEqual(c.numerator, 5)
        self.assertEqual(c.denominator, 20)

    def test_sufficient(self):
        self.assertEqual(verdict.sample_gate("s", 25, 20).status, verdict.PASS)

    def test_missing(self):
        self.assertEqual(verdict.sample_gate("s", None, 20).status,
                         verdict.NOT_EVALUABLE)


class TestThresholdGate(unittest.TestCase):
    def test_le(self):
        self.assertEqual(verdict.threshold_gate("t", 1.0, 2.0, mode="le").status,
                         verdict.PASS)
        self.assertEqual(verdict.threshold_gate("t", 3.0, 2.0, mode="le").status,
                         verdict.FAIL)

    def test_ge(self):
        self.assertEqual(verdict.threshold_gate("t", 3.0, 2.0, mode="ge").status,
                         verdict.PASS)
        self.assertEqual(verdict.threshold_gate("t", 1.0, 2.0, mode="ge").status,
                         verdict.FAIL)

    def test_eq(self):
        self.assertEqual(verdict.threshold_gate("t", 0, 0, mode="eq").status,
                         verdict.PASS)

    def test_none_observed(self):
        self.assertEqual(verdict.threshold_gate("t", None, 2.0).status,
                         verdict.NOT_EVALUABLE)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            verdict.threshold_gate("t", 1.0, 2.0, mode="xx")


class TestProvenanceGate(unittest.TestCase):
    def test_match(self):
        c = verdict.provenance_gate("p", "d7d3dfc7cf380af5c", "d7d3dfc7cf380af5c")
        self.assertEqual(c.status, verdict.PASS)

    def test_mismatch_is_invalid(self):
        c = verdict.provenance_gate("p", "d7d3dfc7cf380af5c", "83f9ae3043e30058")
        self.assertEqual(c.status, verdict.INVALID)
        self.assertTrue(any("不一致" in n for n in c.notes))

    def test_missing_expected(self):
        self.assertEqual(verdict.provenance_gate("p", None, "abc").status,
                         verdict.NOT_EVALUABLE)

    def test_missing_observed(self):
        self.assertEqual(verdict.provenance_gate("p", "abc", None).status,
                         verdict.NOT_EVALUABLE)

    def test_dirty_mismatch(self):
        c = verdict.provenance_gate("p", "abc123", "abc123",
                                    expected_dirty=False, observed_dirty=True)
        self.assertEqual(c.status, verdict.INVALID)


class TestDecodedFrameGate(unittest.TestCase):
    def test_http_ok_but_no_frames_fails(self):
        c = verdict.decoded_frame_gate("f", 0, 100, http_ok=True)
        self.assertEqual(c.status, verdict.FAIL)
        self.assertTrue(any("仅 HTTP 可达" in n for n in c.notes))

    def test_enough_frames(self):
        self.assertEqual(
            verdict.decoded_frame_gate("f", 500, 100).status, verdict.PASS)

    def test_missing(self):
        self.assertEqual(
            verdict.decoded_frame_gate("f", None, 100).status,
            verdict.NOT_EVALUABLE)


class TestSimulatedGate(unittest.TestCase):
    def test_simulated_never_passes(self):
        c = verdict.simulated_gate("s", True)
        self.assertEqual(c.status, verdict.NOT_EVALUABLE)
        self.assertTrue(any("不得计为实机通过" in n for n in c.notes))

    def test_real(self):
        self.assertEqual(verdict.simulated_gate("s", False).status, verdict.PASS)


if __name__ == "__main__":
    unittest.main()
