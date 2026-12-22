"""运行会话核验：目标时长、单调时钟跨度、退出信号、触发终态。

这是防止「1251.54 秒冒充 1800 秒成功」的核心模块。

设计要点：
  * 判定只认「可核验的时钟跨度」（帧时间戳跨度 / 日志跨度 / 明确记录的单调跨度）；
  * 摘要里的自报字段（status / criteria_passed / actual_elapsed_s）只用于交叉核对，
    绝不作为判定输入；
  * 自报 PASS 但跨度不足 -> INTERRUPTED；
  * 自报字段与实测跨度矛盾（如 actual_elapsed_s=0 但帧跨度 1251 s）-> INVALID；
  * 退出信号非正常 / 触发终态不完整 -> 不得 PASS。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import numstat, verdict
from .verdict import Check

#: 正常退出信号白名单（None 表示未记录）
CLEAN_EXIT_SIGNALS = (None, "", "0", "EXIT", "NORMAL", "SIGTERM_HANDLED", "CLEAN")
#: 明确视为异常的退出信号
DIRTY_EXIT_SIGNALS = ("SIGKILL", "SIGINT", "SIGTERM", "SIGHUP", "SIGSEGV", "ABORT")

_SUMMARY_RE = re.compile(
    r"Frames\s*=\s*(\d+)\s*\|\s*Elapsed\s*=\s*([0-9.]+)\s*s", re.IGNORECASE)


@dataclass
class SessionEvidence:
    """一次运行会话的原始证据。字段全部可选，缺什么就判什么不可评。"""

    run_id: str
    target_seconds: Optional[float] = None
    frame_ts_ms: List[float] = field(default_factory=list)
    log_spans: List[Dict[str, Any]] = field(default_factory=list)
    self_reported: Dict[str, Any] = field(default_factory=dict)
    exit_signal: Optional[str] = None
    exit_code: Optional[int] = None
    trigger_terminal: Optional[Dict[str, Any]] = None
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    input_type: Optional[str] = None      # real_camera / playback / synth / unknown
    evidence_paths: List[str] = field(default_factory=list)

    def observed_span_s(self) -> Optional[float]:
        """可核验跨度：优先帧时间戳跨度，其次日志跨度最大值。"""
        s = numstat.coverage_seconds(self.frame_ts_ms)
        if s is not None:
            return s
        vals = [float(x["elapsed_s"]) for x in self.log_spans
                if x.get("elapsed_s") is not None]
        return max(vals) if vals else None


def parse_summary_lines(text: str) -> List[Dict[str, Any]]:
    """从 vision.log 之类的文本里抽取 [SUMMARY] 行。

    只做抽取，不做判定。抽不到就返回空列表。
    """
    out: List[Dict[str, Any]] = []
    for m in _SUMMARY_RE.finditer(text or ""):
        out.append({"frames": int(m.group(1)), "elapsed_s": float(m.group(2))})
    return out


def analyze_session(ev: SessionEvidence) -> Dict[str, Any]:
    """会话核验分析。输出可核验计数，不直接给 PASS。"""
    span = ev.observed_span_s()
    sr = ev.self_reported or {}
    self_elapsed = sr.get("actual_elapsed_s")
    self_status = sr.get("status")
    self_criteria = sr.get("criteria_passed")

    contradictions: List[str] = []
    if self_elapsed is not None and span is not None:
        try:
            se = float(self_elapsed)
        except (TypeError, ValueError):
            se = None
        if se is not None:
            if se == 0.0 and span > 1.0:
                contradictions.append(
                    f"自报 actual_elapsed_s=0 但可核验跨度 {span:.2f}s，摘要未被正常收尾")
            elif abs(se - span) > max(5.0, 0.02 * max(span, 1.0)):
                contradictions.append(
                    f"自报 actual_elapsed_s={se} 与可核验跨度 {span:.2f}s 相差过大")

    if self_status in ("PASS", "OK") and span is not None and \
            ev.target_seconds is not None and span < ev.target_seconds * 0.995:
        contradictions.append(
            f"自报 status={self_status} 但跨度 {span:.2f}s 未达目标 {ev.target_seconds}s")

    if self_criteria is True and span is not None and \
            ev.target_seconds is not None and span < ev.target_seconds * 0.995:
        contradictions.append(
            f"自报 criteria_passed=true 但跨度 {span:.2f}s 未达目标 {ev.target_seconds}s")

    return {
        "run_id": ev.run_id,
        "target_seconds": ev.target_seconds,
        "observed_span_s": round(span, 3) if span is not None else None,
        "frame_count": len(ev.frame_ts_ms),
        "log_spans": ev.log_spans,
        "self_reported": {
            "status": self_status,
            "criteria_passed": self_criteria,
            "actual_elapsed_s": self_elapsed,
            "_note": "自报字段仅用于交叉核对，不作为判定输入",
        },
        "contradictions": contradictions,
        "exit_signal": ev.exit_signal,
        "exit_code": ev.exit_code,
        "trigger_terminal": ev.trigger_terminal,
        "git_commit": ev.git_commit,
        "git_dirty": ev.git_dirty,
        "input_type": ev.input_type,
        "evidence": list(ev.evidence_paths),
    }


def judge_session(
    analysis: Dict[str, Any],
    *,
    expected_commit: Optional[str] = None,
    require_clean_exit: bool = True,
    require_trigger_terminal: bool = True,
    require_real_input: bool = False,
    evidence: Optional[List[str]] = None,
    prefix: str = "session",
) -> List[Check]:
    """会话门控判定。"""
    ev = list(evidence or analysis.get("evidence") or [])
    checks: List[Check] = []

    checks.append(verdict.duration_gate(
        f"{prefix}.duration",
        analysis.get("target_seconds"),
        analysis.get("observed_span_s"),
        evidence=ev,
        clock_source="monotonic_or_log_span",
    ))

    contradictions = analysis.get("contradictions") or []
    checks.append(Check(
        f"{prefix}.self_report_consistent",
        verdict.PASS if not contradictions else verdict.INVALID,
        "自报字段与可核验跨度一致",
        contradictions or "consistent",
        evidence=ev,
        notes=list(contradictions),
    ))

    if expected_commit:
        checks.append(verdict.provenance_gate(
            f"{prefix}.provenance", expected_commit,
            analysis.get("git_commit"), evidence=ev,
            observed_dirty=analysis.get("git_dirty")))

    if require_clean_exit:
        sig = analysis.get("exit_signal")
        code = analysis.get("exit_code")
        norm = (str(sig).strip().upper() if sig is not None else "")
        dirty = norm in DIRTY_EXIT_SIGNALS
        bad_code = code is not None and int(code) != 0
        ok = not dirty and not bad_code
        notes = []
        if dirty:
            notes.append(f"退出信号 {sig} 属异常终止")
        if bad_code:
            notes.append(f"退出码 {code} 非 0")
        checks.append(Check(
            f"{prefix}.exit",
            verdict.PASS if ok else verdict.INVALID,
            "正常退出（无异常信号、退出码 0）",
            {"signal": sig, "code": code},
            evidence=ev, notes=notes,
        ))

    if require_trigger_terminal:
        tt = analysis.get("trigger_terminal")
        if tt is None:
            checks.append(Check(f"{prefix}.trigger_terminal", verdict.NOT_EVALUABLE,
                                "触发终态完整（无悬挂）", None, evidence=ev,
                                notes=["无触发终态证据"]))
        else:
            pending = tt.get("pending_left_at_exit")
            incomplete = tt.get("incomplete", 0)
            partition = tt.get("partition_valid")
            ok = (pending is False) and (incomplete == 0) and (partition is not False)
            notes = []
            if pending:
                notes.append("退出时仍有未处理触发")
            if incomplete:
                notes.append(f"存在 {incomplete} 个未完成触发")
            if partition is False:
                notes.append("触发分区不成立（对账失败）")
            checks.append(Check(
                f"{prefix}.trigger_terminal",
                verdict.PASS if ok else verdict.FAIL,
                "触发终态完整（无悬挂、分区成立）",
                {"pending_left_at_exit": pending, "incomplete": incomplete,
                 "partition_valid": partition},
                evidence=ev, notes=notes,
            ))

    if require_real_input:
        it = analysis.get("input_type")
        checks.append(Check(
            f"{prefix}.real_input",
            verdict.PASS if it == "real_camera" else verdict.NOT_EVALUABLE,
            "真实相机输入",
            it, evidence=ev,
            notes=[] if it == "real_camera"
            else ["非真实相机输入，不得作为实机验收依据"],
        ))
    return checks


def cross_check_summary(
    analysis: Dict[str, Any],
    *,
    tolerance_s: float = 5.0,
) -> Check:
    """把自报时长与可核验跨度做交叉核对，单独产出一项。"""
    ev = list(analysis.get("evidence") or [])
    sr = (analysis.get("self_reported") or {}).get("actual_elapsed_s")
    span = analysis.get("observed_span_s")
    if sr is None or span is None:
        return Check("session.summary_crosscheck", verdict.NOT_EVALUABLE,
                     f"自报时长与实测跨度相差 <= {tolerance_s}s",
                     {"self_reported": sr, "observed": span}, evidence=ev,
                     notes=["缺少自报时长或实测跨度"])
    try:
        srf = float(sr)
    except (TypeError, ValueError):
        return Check("session.summary_crosscheck", verdict.INVALID,
                     f"自报时长与实测跨度相差 <= {tolerance_s}s",
                     {"self_reported": sr, "observed": span}, evidence=ev,
                     notes=["自报时长不是数值"])
    diff = abs(srf - float(span))
    ok = diff <= max(tolerance_s, 0.02 * float(span))
    return Check("session.summary_crosscheck",
                 verdict.PASS if ok else verdict.INVALID,
                 f"自报时长与实测跨度相差 <= {tolerance_s}s",
                 {"self_reported": srf, "observed": span, "diff_s": round(diff, 3)},
                 evidence=ev,
                 notes=[] if ok else ["自报时长不可信，不得作为验收依据"])
