"""帧时间戳与帧率分析。

覆盖反例：
  * 时钟倒退（非单调时间戳）
  * 重复旧帧（帧序号回退 / 重复 / 长时间同一序号）
  * 冻结（长时间无新帧）
  * 采样缺失（空秒、尾部截断）

所有判定保留原始计数与分母。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import numstat, verdict
from .verdict import Check


@dataclass
class FrameRecord:
    """归一化帧记录。字段名由契约映射而来。"""

    ts_ms: float
    seq: Optional[int] = None
    wall_ts_ms: Optional[float] = None
    loop_idx: Optional[int] = None
    loop_boundary: Optional[int] = None
    decode_fail: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def analyze_timestamps(
    frames: Sequence[FrameRecord],
    *,
    warmup: int = numstat.WARMUP_FRAMES,
    min_fps: float = numstat.DEFAULT_MIN_FPS,
    freeze_gap_ms: float = 1000.0,
    evidence: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """帧时间戳健康度分析。不做通过判定，只产出可核验的计数。"""
    ev = list(evidence or [])
    n = len(frames)
    out: Dict[str, Any] = {
        "frame_count": n,
        "evidence": ev,
    }
    if n == 0:
        out["status"] = verdict.NOT_EVALUABLE
        out["reason"] = "无帧记录"
        return out

    ts = [f.ts_ms for f in frames]

    # --- 时钟倒退 ---
    regressions: List[Dict[str, Any]] = []
    for i in range(1, n):
        d = ts[i] - ts[i - 1]
        if d < 0:
            regressions.append({
                "index": i,
                "prev_ts_ms": ts[i - 1],
                "ts_ms": ts[i],
                "delta_ms": round(d, 3),
            })
    out["clock_regressions"] = {
        "count": len(regressions),
        "first": regressions[:5],
        "max_backward_ms": round(min((r["delta_ms"] for r in regressions),
                                     default=0.0), 3),
    }

    # --- 帧序号完整性 ---
    seqs = [f.seq for f in frames if f.seq is not None]
    seq_info: Dict[str, Any] = {"available": bool(seqs)}
    if seqs:
        dup: List[int] = []
        non_mono: List[Dict[str, Any]] = []
        seen: Dict[int, int] = {}
        for i, s in enumerate(seqs):
            if s in seen:
                dup.append(s)
            seen[s] = i
            if i > 0 and s < seqs[i - 1]:
                non_mono.append({"index": i, "prev": seqs[i - 1], "seq": s})
        gaps: List[Dict[str, Any]] = []
        for i in range(1, len(seqs)):
            step = seqs[i] - seqs[i - 1]
            if step > 1:
                gaps.append({"index": i, "prev": seqs[i - 1],
                             "seq": seqs[i], "missing": step - 1})
        seq_info.update({
            "count": len(seqs),
            "unique": len(set(seqs)),
            "duplicate_count": len(dup),
            "duplicate_examples": dup[:5],
            "non_monotonic_count": len(non_mono),
            "non_monotonic_examples": non_mono[:5],
            "gap_count": len(gaps),
            "missing_frames_total": sum(g["missing"] for g in gaps),
            "gap_examples": gaps[:5],
            "min_seq": min(seqs),
            "max_seq": max(seqs),
        })
    out["sequence"] = seq_info

    # --- 冻结 / 卡顿（按相邻间隔） ---
    intervals = [ts[i + 1] - ts[i] for i in range(n - 1)]
    freezes = [
        {"index": i + 1, "gap_ms": round(d, 3)}
        for i, d in enumerate(intervals) if d >= freeze_gap_ms
    ]
    out["freeze"] = {
        "threshold_ms": freeze_gap_ms,
        "count": len(freezes),
        "total_ms": round(sum(f["gap_ms"] for f in freezes), 3),
        "max_gap_ms": round(max((f["gap_ms"] for f in freezes), default=0.0), 3),
        "examples": freezes[:5],
    }
    out["interval_ms"] = numstat.interval_stats(ts)

    # --- 重复旧帧（内容层面） ---
    # 序号回退或重复即视为「可能重放旧帧」；调用方可另提供内容指纹做精确判断。
    out["stale_frame_risk"] = {
        "seq_duplicate": seq_info.get("duplicate_count", 0),
        "seq_non_monotonic": seq_info.get("non_monotonic_count", 0),
        "suspected": bool(seq_info.get("duplicate_count") or
                          seq_info.get("non_monotonic_count")),
    }

    # --- 帧率与完整秒分桶 ---
    out["pacing"] = numstat.complete_second_bins(ts, warmup=warmup, min_fps=min_fps)
    out["span_s"] = numstat.coverage_seconds(ts)
    out["status"] = "OK"
    return out


def content_fingerprint_analysis(
    fingerprints: Sequence[str],
    *,
    max_repeat: int = 1,
    evidence: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """按内容指纹检测重复旧帧。

    连续相同指纹超过 max_repeat 次即视为重放旧帧（浏览器看到画面在动但内容没更新）。
    """
    ev = list(evidence or [])
    runs: List[Dict[str, Any]] = []
    if fingerprints:
        cur = fingerprints[0]
        count = 1
        start = 0
        for i in range(1, len(fingerprints)):
            if fingerprints[i] == cur:
                count += 1
            else:
                if count > max_repeat:
                    runs.append({"start": start, "length": count, "value": cur})
                cur = fingerprints[i]
                count = 1
                start = i
        if count > max_repeat:
            runs.append({"start": start, "length": count, "value": cur})
    return {
        "frame_count": len(fingerprints),
        "unique": len(set(fingerprints)),
        "repeat_runs": len(runs),
        "repeat_frames": sum(r["length"] for r in runs),
        "longest_run": max((r["length"] for r in runs), default=0),
        "examples": runs[:5],
        "evidence": ev,
    }


# --------------------------------------------------------------------------
# 判定封装
# --------------------------------------------------------------------------

def judge_frames(
    analysis: Dict[str, Any],
    *,
    min_fps: float = numstat.DEFAULT_MIN_FPS,
    pct_ge_min_required: float = 95.0,
    allow_regressions: int = 0,
    allow_duplicates: int = 0,
    min_frames: int = 1,
    evidence: Optional[List[str]] = None,
    prefix: str = "frames",
) -> List[Check]:
    """把帧分析结果转成判定。"""
    ev = list(evidence or analysis.get("evidence") or [])
    checks: List[Check] = []

    if analysis.get("status") != "OK":
        checks.append(Check(f"{prefix}.evidence", verdict.NOT_EVALUABLE,
                            "帧记录存在", analysis.get("reason"),
                            evidence=ev, notes=["无帧记录，无法判定"]))
        return checks

    n = analysis["frame_count"]
    checks.append(verdict.decoded_frame_gate(
        f"{prefix}.decoded_frames", n, min_frames, evidence=ev))

    reg = analysis["clock_regressions"]
    checks.append(Check(
        f"{prefix}.clock_monotonic",
        verdict.PASS if reg["count"] <= allow_regressions else verdict.FAIL,
        f"时钟倒退 <= {allow_regressions} 次",
        reg["count"],
        numerator=reg["count"], denominator=n,
        evidence=ev,
        notes=([f"最大倒退 {reg['max_backward_ms']} ms"] if reg["count"] else []),
    ))

    seq = analysis["sequence"]
    if seq.get("available"):
        dup = seq.get("duplicate_count", 0)
        checks.append(Check(
            f"{prefix}.no_duplicate_seq",
            verdict.PASS if dup <= allow_duplicates else verdict.FAIL,
            f"重复帧序号 <= {allow_duplicates}",
            dup, numerator=dup, denominator=seq.get("count"),
            evidence=ev,
            notes=(["疑似重放旧帧"] if dup > allow_duplicates else []),
        ))
        nm = seq.get("non_monotonic_count", 0)
        checks.append(Check(
            f"{prefix}.seq_monotonic",
            verdict.PASS if nm == 0 else verdict.FAIL,
            "帧序号单调不减",
            nm, numerator=nm, denominator=seq.get("count"),
            evidence=ev,
            notes=(["帧序号回退，疑似重复旧帧或乱序"] if nm else []),
        ))
        miss = seq.get("missing_frames_total", 0)
        checks.append(Check(
            f"{prefix}.no_missing_seq",
            verdict.PASS if miss == 0 else verdict.FAIL,
            "无缺帧",
            miss, numerator=miss, denominator=seq.get("count"),
            evidence=ev,
            notes=([f"缺帧 {seq.get('gap_count')} 处"] if miss else []),
        ))
    else:
        checks.append(Check(f"{prefix}.sequence", verdict.NOT_EVALUABLE,
                            "帧序号可核验", None, evidence=ev,
                            notes=["帧记录无序号字段，无法核验重复/缺帧"]))

    pacing = analysis["pacing"]
    cs = pacing.get("complete_seconds", 0)
    if cs == 0:
        checks.append(Check(f"{prefix}.pacing", verdict.NOT_EVALUABLE,
                            f"完整秒 >= 1 且 ≥{min_fps}FPS 占比 >= {pct_ge_min_required}%",
                            None, evidence=ev,
                            notes=["完整秒为 0，时长不足，无法判定帧率"]))
    else:
        checks.append(verdict.threshold_gate(
            f"{prefix}.complete_second_pct",
            pacing.get("pct_ge_min"),
            pct_ge_min_required,
            mode="ge",
            evidence=ev,
            expected_text=f"≥{min_fps}FPS 完整秒占比 >= {pct_ge_min_required}%",
            numerator=pacing.get("ge_min_seconds"),
            denominator=cs,
        ))
        checks.append(verdict.threshold_gate(
            f"{prefix}.fps_mean",
            pacing.get("fps_fencepost"),
            min_fps,
            mode="ge",
            evidence=ev,
            expected_text=f"稳态 FPS >= {min_fps}",
        ))
        checks.append(Check(
            f"{prefix}.empty_seconds",
            verdict.PASS if pacing.get("missing_seconds", 0) == 0 else verdict.FAIL,
            "无空秒",
            pacing.get("missing_seconds", 0),
            numerator=pacing.get("missing_seconds", 0), denominator=cs,
            evidence=ev,
            notes=(["存在整秒无帧（采样缺失或断流）"]
                   if pacing.get("missing_seconds") else []),
        ))

    fr = analysis["freeze"]
    checks.append(Check(
        f"{prefix}.freeze",
        verdict.PASS if fr["count"] == 0 else verdict.FAIL,
        f"无 >= {fr['threshold_ms']} ms 的帧间隔",
        fr["count"], numerator=fr["count"], denominator=max(1, n - 1),
        evidence=ev,
        notes=([f"最长 {fr['max_gap_ms']} ms，累计 {fr['total_ms']} ms"]
               if fr["count"] else []),
    ))
    return checks
