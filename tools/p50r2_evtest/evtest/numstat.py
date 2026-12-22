"""统计基础：分位数与完整秒分桶。仅标准库，不依赖 numpy。

分位数口径与项目既有约定一致（线性插值，numpy 风格），
以便与 tools/acceptance_check.py 的历史数值可对照。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

WARMUP_FRAMES = 30
DEFAULT_MIN_FPS = 30.0


def pct_linear(vals: Sequence[Optional[float]], q: float) -> Optional[float]:
    """线性插值分位数（numpy.percentile 默认口径）。空集返回 None。"""
    a = sorted(float(v) for v in vals
               if v is not None and math.isfinite(float(v)))
    if not a:
        return None
    if len(a) == 1:
        return a[0]
    idx = (len(a) - 1) * q / 100.0
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (idx - lo)


def summarize(vals: Sequence[Optional[float]], want: Sequence[float] = (50, 95, 99)) -> Dict[str, Any]:
    """返回 n / mean / min / max / 指定分位数。保留 n 作为分母证据。"""
    a = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    out: Dict[str, Any] = {"n": len(a)}
    if not a:
        out.update({"mean": None, "min": None, "max": None})
        for q in want:
            out[f"p{int(q)}"] = None
        return out
    out["mean"] = round(sum(a) / len(a), 6)
    out["min"] = round(min(a), 6)
    out["max"] = round(max(a), 6)
    for q in want:
        out[f"p{int(q)}"] = round(pct_linear(a, q), 6)
    return out


def complete_second_bins(
    ts_ms: Iterable[float],
    warmup: int = WARMUP_FRAMES,
    min_fps: float = DEFAULT_MIN_FPS,
) -> Dict[str, Any]:
    """冻结口径的完整秒分桶统计。

    口径：
      * 前 warmup 帧为预热，稳态第 1 帧完成时刻为 t=0；
      * 完整秒为左闭右开 [k, k+1) 桶；
      * 尾部不完整秒不计入分母，单独计数；
      * 空桶计 0 帧（计入分母，计为不达标）；
      * FPS = (N_steady - 1) / (t_last - t_first)。
    """
    wall = [float(x) for x in ts_ms]
    steady = wall[warmup:]
    out: Dict[str, Any] = {
        "total_frames": len(wall),
        "steady_frames": len(steady),
        "warmup_frames": warmup,
        "min_fps": min_fps,
        "complete_seconds": 0,
        "missing_seconds": 0,
        "ge_min_seconds": 0,
        "pct_ge_min": None,
        "fps_fencepost": None,
        "window_mean": None,
        "trailing_incomplete_frames": 0,
        "histogram": {},
        "longest_consecutive_below": 0,
        "bins": [],
    }
    if len(steady) < 2:
        return out
    first = steady[0]
    rel = [(t - first) / 1000.0 for t in steady]
    last_rel = rel[-1]
    if last_rel <= 0.0:
        return out
    n_complete = int(math.floor(last_rel))
    bins: List[int] = [0] * n_complete
    for x in rel:
        k = int(math.floor(x))
        if 0 <= k < n_complete:
            bins[k] += 1
    out["complete_seconds"] = n_complete
    out["bins"] = bins
    out["missing_seconds"] = sum(1 for c in bins if c == 0)
    out["ge_min_seconds"] = sum(1 for c in bins if c >= min_fps)
    if n_complete > 0:
        out["pct_ge_min"] = round(100.0 * out["ge_min_seconds"] / n_complete, 4)
        out["window_mean"] = round(sum(bins) / n_complete, 4)
        out["histogram"] = {str(k): int(v) for k, v in sorted(Counter(bins).items())}
        out["trailing_incomplete_frames"] = sum(
            1 for x in rel if int(math.floor(x)) >= n_complete)
        best = cur = 0
        for c in bins:
            if c < min_fps:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        out["longest_consecutive_below"] = best
    out["fps_fencepost"] = round((len(steady) - 1) / last_rel, 6)
    return out


def interval_stats(ts_ms: Sequence[float]) -> Dict[str, Any]:
    """相邻帧间隔统计（毫秒）。"""
    if len(ts_ms) < 2:
        return {"n": 0, "mean": None, "min": None, "max": None,
                "p50": None, "p95": None, "p99": None}
    d = [float(ts_ms[i + 1]) - float(ts_ms[i]) for i in range(len(ts_ms) - 1)]
    return summarize(d)


def coverage_seconds(ts_ms: Sequence[float]) -> Optional[float]:
    """单调时钟跨度（秒）。少于 2 个点返回 None。"""
    if len(ts_ms) < 2:
        return None
    return (float(ts_ms[-1]) - float(ts_ms[0])) / 1000.0
