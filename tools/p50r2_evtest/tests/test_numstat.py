"""numstat 单元测试。"""
import math
import unittest

from evtest import numstat


class TestPercentile(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(numstat.pct_linear([], 95))

    def test_single(self):
        self.assertEqual(numstat.pct_linear([7.0], 95), 7.0)

    def test_linear_interpolation(self):
        # numpy 口径：p50 of [1,2,3,4] = 2.5
        self.assertAlmostEqual(numstat.pct_linear([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(numstat.pct_linear([1, 2, 3, 4], 0), 1.0)
        self.assertAlmostEqual(numstat.pct_linear([1, 2, 3, 4], 100), 4.0)

    def test_ignores_none_and_nan(self):
        vals = [1.0, None, float("nan"), 3.0]
        self.assertAlmostEqual(numstat.pct_linear(vals, 50), 2.0)

    def test_p95_known(self):
        vals = list(range(1, 101))
        self.assertAlmostEqual(numstat.pct_linear(vals, 95), 95.05, places=4)


class TestSummarize(unittest.TestCase):
    def test_empty(self):
        s = numstat.summarize([])
        self.assertEqual(s["n"], 0)
        self.assertIsNone(s["mean"])
        self.assertIsNone(s["p95"])

    def test_basic(self):
        s = numstat.summarize([1.0, 2.0, 3.0])
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean"], 2.0)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["max"], 3.0)


class TestCompleteSecondBins(unittest.TestCase):
    def test_too_few(self):
        out = numstat.complete_second_bins([0.0, 1.0], warmup=30)
        self.assertEqual(out["complete_seconds"], 0)

    def test_exact_30fps(self):
        # 稳态 30 FPS，需要足够帧数才有完整秒
        ts = [i * (1000.0 / 30.0) for i in range(120)]
        out = numstat.complete_second_bins(ts, warmup=30, min_fps=30.0)
        self.assertGreaterEqual(out["complete_seconds"], 2)
        self.assertEqual(out["missing_seconds"], 0)

    def test_empty_bucket_counted(self):
        # 制造一个空秒
        ts = [0.0, 10.0]
        ts += [2000.0 + i * 10.0 for i in range(40)]
        out = numstat.complete_second_bins(ts, warmup=0, min_fps=30.0)
        self.assertGreaterEqual(out["missing_seconds"], 1)

    def test_trailing_incomplete_excluded(self):
        # 1.5 秒数据 -> 只有 1 个完整秒
        ts = [i * 50.0 for i in range(31)]   # 0..1500 ms
        out = numstat.complete_second_bins(ts, warmup=0, min_fps=10.0)
        self.assertEqual(out["complete_seconds"], 1)
        self.assertGreater(out["trailing_incomplete_frames"], 0)

    def test_fps_fencepost(self):
        # 稳态 100 帧，跨度 1 秒 -> FPS = 99/1
        ts = [i * 10.0 for i in range(100)]
        out = numstat.complete_second_bins(ts, warmup=0, min_fps=30.0)
        self.assertAlmostEqual(out["fps_fencepost"], 99.0 / 0.99, places=3)

    def test_longest_consecutive_below(self):
        ts = [0.0]
        # 连续 3 秒每秒只有 5 帧
        for sec in range(3):
            for i in range(5):
                ts.append(1000.0 * (sec + 1) + i * 100.0)
        ts.append(4000.0)
        out = numstat.complete_second_bins(ts, warmup=0, min_fps=30.0)
        self.assertGreaterEqual(out["longest_consecutive_below"], 2)


class TestIntervalAndCoverage(unittest.TestCase):
    def test_interval(self):
        st = numstat.interval_stats([0.0, 10.0, 30.0])
        self.assertEqual(st["n"], 2)
        self.assertAlmostEqual(st["mean"], 15.0)

    def test_coverage(self):
        self.assertAlmostEqual(numstat.coverage_seconds([0.0, 2500.0]), 2.5)
        self.assertIsNone(numstat.coverage_seconds([0.0]))


if __name__ == "__main__":
    unittest.main()
