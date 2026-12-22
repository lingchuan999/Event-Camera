"""判定状态机与「不得 PASS」硬规则。

核心原则（START-HERE.md 上线门槛）：
  * 缺日志、未足时、只有网页响应没有新解码帧 —— 一律不得报通过；
  * 合成/模拟结果不得计为实机通过；
  * 判定必须携带原始计数、分母和证据位置。

状态取值：
  PASS         证据齐备且满足门控
  FAIL         证据齐备但不满足门控
  INTERRUPTED  运行被中断，未达目标时长
  NOT_RUN      未执行
  BLOCKED      因外部条件（硬件/凭据/网络）无法执行
  NOT_EVALUABLE  有数据但不足以判定（采样不足、分母为 0 等）
  INVALID      证据自相矛盾或被判定为不可信（如冒充时长、版本不符）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PASS = "PASS"
FAIL = "FAIL"
INTERRUPTED = "INTERRUPTED"
NOT_RUN = "NOT_RUN"
BLOCKED = "BLOCKED"
NOT_EVALUABLE = "NOT_EVALUABLE"
INVALID = "INVALID"

ALL_STATUSES = (PASS, FAIL, INTERRUPTED, NOT_RUN, BLOCKED, NOT_EVALUABLE, INVALID)

#: 这些状态不允许被当作「通过」对外汇报
NON_PASS = (FAIL, INTERRUPTED, NOT_RUN, BLOCKED, NOT_EVALUABLE, INVALID)


@dataclass
class Check:
    """单项检查结果。evidence 必须指向原始证据位置。"""

    check_id: str
    status: str
    expected: str
    observed: Any = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    evidence: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in ALL_STATUSES:
            raise ValueError(f"unknown status: {self.status}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "expected": self.expected,
            "observed": self.observed,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "evidence": list(self.evidence),
            "notes": list(self.notes),
        }


@dataclass
class Report:
    """一次验收运行的汇总。"""

    run_id: str
    checks: List[Check] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        return check

    def get(self, check_id: str) -> Optional[Check]:
        for c in self.checks:
            if c.check_id == check_id:
                return c
        return None

    @property
    def overall(self) -> str:
        """整体判定：只有全部 PASS 才 PASS；任一 INVALID 则整体 INVALID。

        优先级：INVALID > INTERRUPTED > FAIL > NOT_EVALUABLE > BLOCKED > NOT_RUN > PASS
        """
        if not self.checks:
            return NOT_RUN
        statuses = [c.status for c in self.checks]
        for s in (INVALID, INTERRUPTED, FAIL, NOT_EVALUABLE, BLOCKED, NOT_RUN):
            if s in statuses:
                return s
        return PASS

    def counts(self) -> Dict[str, int]:
        out = {s: 0 for s in ALL_STATUSES}
        for c in self.checks:
            out[c.status] += 1
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "overall": self.overall,
            "counts": self.counts(),
            "meta": self.meta,
            "checks": [c.to_dict() for c in self.checks],
        }


# --------------------------------------------------------------------------
# 硬规则：以下任一条件成立时，禁止给出 PASS
# --------------------------------------------------------------------------

def duration_gate(
    check_id: str,
    target_s: Optional[float],
    observed_s: Optional[float],
    *,
    tolerance_ratio: float = 0.005,
    evidence: Optional[List[str]] = None,
    clock_source: str = "monotonic",
) -> Check:
    """时长门控。目标时长未达成 -> INTERRUPTED，绝不 PASS。

    observed_s 必须来自单调时钟跨度或日志跨度，不能取自摘要里的自报字段。
    """
    ev = list(evidence or [])
    if target_s is None:
        return Check(check_id, NOT_EVALUABLE, "target duration declared",
                     observed_s, evidence=ev,
                     notes=["目标时长缺失，无法判定"])
    if observed_s is None:
        return Check(check_id, NOT_EVALUABLE, f">= {target_s}s ({clock_source})",
                     None, evidence=ev,
                     notes=["未找到可核验的时钟跨度证据"])
    ok = observed_s >= target_s * (1.0 - tolerance_ratio)
    note = [f"clock_source={clock_source}"]
    if not ok:
        gap = target_s - observed_s
        note.append(f"缺口 {gap:.2f}s（{100.0 * gap / target_s:.1f}%）")
        note.append("未达目标时长，按规则不得判 PASS")
    return Check(
        check_id,
        PASS if ok else INTERRUPTED,
        f">= {target_s}s ({clock_source})",
        round(observed_s, 3),
        evidence=ev,
        notes=note,
    )


def sample_gate(
    check_id: str,
    n_samples: Optional[int],
    min_samples: int,
    *,
    evidence: Optional[List[str]] = None,
    what: str = "延迟采样",
) -> Check:
    """采样数量门控。采样不足 -> NOT_EVALUABLE，不得 PASS。"""
    ev = list(evidence or [])
    if n_samples is None:
        return Check(check_id, NOT_EVALUABLE, f">= {min_samples} 次{what}",
                     None, evidence=ev, notes=[f"{what}证据缺失"])
    ok = n_samples >= min_samples
    return Check(
        check_id,
        PASS if ok else NOT_EVALUABLE,
        f">= {min_samples} 次{what}",
        n_samples,
        numerator=n_samples,
        denominator=min_samples,
        evidence=ev,
        notes=[] if ok else [f"{what}仅 {n_samples} 次，不足 {min_samples} 次，分位数不可靠"],
    )


def threshold_gate(
    check_id: str,
    observed: Optional[float],
    limit: float,
    *,
    mode: str = "le",
    evidence: Optional[List[str]] = None,
    expected_text: str = "",
    numerator: Optional[int] = None,
    denominator: Optional[int] = None,
) -> Check:
    """数值门控。mode: le (<=), ge (>=), eq (==)。"""
    ev = list(evidence or [])
    exp = expected_text or (f"<= {limit}" if mode == "le" else
                            f">= {limit}" if mode == "ge" else f"== {limit}")
    if observed is None:
        return Check(check_id, NOT_EVALUABLE, exp, None,
                     numerator=numerator, denominator=denominator,
                     evidence=ev, notes=["无观测值"])
    if mode == "le":
        ok = observed <= limit
    elif mode == "ge":
        ok = observed >= limit
    elif mode == "eq":
        ok = observed == limit
    else:
        raise ValueError(f"unknown mode {mode}")
    return Check(check_id, PASS if ok else FAIL, exp, observed,
                 numerator=numerator, denominator=denominator, evidence=ev)


def provenance_gate(
    check_id: str,
    expected_commit: Optional[str],
    observed_commit: Optional[str],
    *,
    evidence: Optional[List[str]] = None,
    expected_dirty: Optional[bool] = None,
    observed_dirty: Optional[bool] = None,
) -> Check:
    """版本一致性门控。证据来自的提交与候选版本不符 -> INVALID。

    这是防止「用旧版本证据冒充候选版本验收」的关键规则。
    """
    ev = list(evidence or [])
    if not expected_commit:
        return Check(check_id, NOT_EVALUABLE, "candidate commit declared",
                     observed_commit, evidence=ev, notes=["未声明候选版本"])
    if not observed_commit:
        return Check(check_id, NOT_EVALUABLE,
                     f"commit == {expected_commit[:12]}", None,
                     evidence=ev, notes=["证据中未记录版本号"])
    ok = observed_commit.startswith(expected_commit[:12]) or \
        expected_commit.startswith(observed_commit[:12])
    notes = []
    if not ok:
        notes.append("证据版本与候选版本不一致，不得用于该候选版本的验收")
    if expected_dirty is not None and observed_dirty is not None and \
            bool(expected_dirty) != bool(observed_dirty):
        ok = False
        notes.append(f"dirty 标记不一致：期望 {expected_dirty}，实际 {observed_dirty}")
    return Check(check_id, PASS if ok else INVALID,
                 f"commit == {expected_commit[:12]}", observed_commit,
                 evidence=ev, notes=notes)


def decoded_frame_gate(
    check_id: str,
    decoded_frames: Optional[int],
    min_frames: int,
    *,
    http_ok: Optional[bool] = None,
    evidence: Optional[List[str]] = None,
) -> Check:
    """解码帧门控。HTTP 200 但无新解码帧 -> FAIL，不得 PASS。"""
    ev = list(evidence or [])
    if decoded_frames is None:
        return Check(check_id, NOT_EVALUABLE, f">= {min_frames} 个新解码帧",
                     None, evidence=ev, notes=["无解码帧计数证据"])
    ok = decoded_frames >= min_frames
    notes = []
    if not ok and http_ok:
        notes.append("网页有响应但新解码帧不足：仅 HTTP 可达不构成可观看")
    return Check(check_id, PASS if ok else FAIL,
                 f">= {min_frames} 个新解码帧", decoded_frames,
                 numerator=decoded_frames, denominator=min_frames,
                 evidence=ev, notes=notes)


def simulated_gate(check_id: str, is_simulated: bool,
                   evidence: Optional[List[str]] = None) -> Check:
    """模拟数据标记。合成结果永远不得计为实机通过。"""
    ev = list(evidence or [])
    if is_simulated:
        return Check(check_id, NOT_EVALUABLE, "real device evidence",
                     "simulated", evidence=ev,
                     notes=["合成/模拟结果，不得计为实机通过"])
    return Check(check_id, PASS, "real device evidence", "real", evidence=ev)
