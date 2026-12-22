"""A2 多端并发验收引擎（Phase 5.0-R2）。

规范来源：
  * `p50r1-m4/INTERFACE-R1.md`（客户端证据字段，沿用）
  * `DeepSeek-Flash-R2.md`「R2 冻结接口的最低要求」「联合验收的同一标准」
  * 冻结后的 `INTERFACE-R2.md` / `CONTRACT-READY-R2.md`（字段以契约为准）

本模块只做纯算法与判定，不读文件；解析见 `evtest/a2_ingest.py`。

R2 相对 R1 的关键整改：
  1. **运行清单（run manifest）**：全部记录按完整键（schema_revision/run_id/
     candidate_sha/scenario/gateway_clock_id/terminal_id/connection_id）匹配，
     不从其他文件补写缺失值；不一致即违规 FAIL。
  2. **严格类型**：`client_seq` 等只接受严格整数（拒 bool/float/str）；
     解析失败有明确排除原因，不静默转换。
  3. **client_seq 连续性**：同连接内 4 类客户端事件共用从 1 开始的严格递增
     正整数序号，按接收顺序（文件顺序）校验，不排序掩盖乱序；缺号/重复/回退/
     整列缺失/批次丢失不得形成连续合格证据（切分覆盖区间）。
  4. **登记→连接→显示→网络证明→延迟样本→终态 关联表**：
     - 登记记录必须匹配运行清单；登记先于连接；证明引用不能多端复用而无区分；
     - 网络证明必须匹配**同一 connection_id** 且覆盖该连接的合格观看区间；
     - 多份冲突证明不得任选一条。
  5. **逐帧离线导入**：解析 `logs/test_e2e_import.jsonl`，绑定同连接真实显示
     的 latency_sample 源帧；幂等重试计一次，冲突批次隔离；仅数量/无误差/
     无定位帧/未显示帧/窗口外不得计入。
  6. **测量路径固定**：每端在运行前固定 `calibrated_clock` 或 `same_screen_import`，
     两路原始记录都保留，禁止覆盖或选更快值；同源帧只计一次。
  7. **误差三界 P95**：分别对 max(0, v-e)、v、v+e 求 P95(线性插值，(n-1)*0.95)；
     上界达标才 PASS，下界超标 FAIL，跨线 BLOCKED。
  8. 模拟与实机不混报：模拟即使算法 PASS，正式状态仍 BLOCKED。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .verdict import Check

SCHEMA_REVISION = "p50r2"

#: 合法端到端延迟测量路径
LATENCY_PATHS = ("calibrated_clock", "same_screen_import")

#: 可单独成立的网络佐证方法
VALID_NETWORK_METHODS = ("operator_photo", "gateway_ip_observation")

#: 离线导入允许的测量方法
IMPORT_METHODS = ("same_screen_video", "same_screen_import", "same_screen")

#: R2 gateway writes batch ids as imp_<16 hex>; digests are SHA-256 hex.
IMPORT_BATCH_ID_RE = re.compile(r"^imp_[0-9a-f]{16}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
IMPORT_ASSOC_FIELDS = ("schema_revision", "run_id", "candidate_sha", "scenario",
                       "gateway_clock_id", "terminal_id", "connection_id",
                       "batch_id")

#: 4 类客户端事件共用 client_seq
CLIENT_EVENT_TYPES = ("client_first_display", "playback_heartbeat",
                      "latency_sample", "client_event")

#: 会切断覆盖区间的 client_event.kind
BREAK_CLIENT_KINDS = (
    "manual_refresh", "stream_disconnect", "stream_reconnect",
    "network_change", "visibility_change", "decode_error", "clock_resync",
)

#: 终端登记可接受（计入物理设备数）的核验方法
VERIFIED_METHODS = ("operator_photo_and_serial", "operator_attested")

#: 默认门控（START-HERE / INTERFACE §5.2 / R2 任务书；不得为通过而调低）
DEFAULT_GATES: Dict[str, Any] = {
    "overlap_s": 1800.0,
    "max_heartbeat_gap_s": 3.0,
    "first_frame_ms": 8000.0,
    "latency_samples_per_device": 20,
    "latency_p95_lan_ms": 2000.0,
    "latency_p95_cellular_ms": 5000.0,
    "required_desktops": 2,
    "required_mobiles": 1,
}

#: 声明与实测允许的容差（仅提示；不参与计分）
DECLARED_TOLERANCE_S = 1.0


# ---------------------------------------------------------------------------
# 归一化模型
# ---------------------------------------------------------------------------

@dataclass
class Rec:
    """一条 `client_sessions.jsonl` 归一化记录。"""

    event: str
    line: int
    file: str
    schema_revision: Optional[str] = None
    run_id: Optional[str] = None
    candidate_sha: Optional[str] = None
    scenario: Optional[str] = None
    gateway_clock_id: Optional[str] = None
    terminal_id: Optional[str] = None
    connection_id: Optional[str] = None
    ts_mono: Optional[float] = None
    ts_unix: Optional[float] = None
    client_seq: Optional[int] = None
    client_seq_state: str = "missing"
    client_mono_ms: Optional[float] = None
    client_request_start_mono_ms: Optional[float] = None
    client_first_display_mono_ms: Optional[float] = None
    first_display_latency_ms: Optional[float] = None
    client_display_mono_ms: Optional[float] = None
    source_frame_seq: Optional[int] = None
    visible: Optional[bool] = None
    frame_fresh: Optional[bool] = None
    displayed_frames: Optional[int] = None
    stall_count: Optional[int] = None
    stall_ms: Optional[float] = None
    network_kind: Optional[str] = None
    sample_index: Optional[int] = None
    e2e_latency_ms: Optional[float] = None
    e2e_basis: Optional[str] = None
    e2e_error_ms: Optional[float] = None
    proxy_latency_ms: Optional[float] = None
    clock_error_ms: Optional[float] = None
    kind: Optional[str] = None
    detail: Optional[str] = None
    reason: Optional[str] = None
    duration_client_mono_ms: Optional[float] = None
    first_frame_latency_mono: Optional[float] = None
    transport: Optional[str] = None
    client_kind: Optional[str] = None
    type_errors: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def where(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class RegistryEntry:
    """`logs/test_registry.jsonl` 的终端登记（含 R2 完整关联键）。"""

    terminal_id: str
    expected_kind: str
    expected_network: str
    verification_method: str
    verification_ref: Optional[str]
    verified_unix: Optional[float]
    verified_until_unix: Optional[float] = None
    counts_as_device: Optional[bool] = None
    schema_revision: Optional[str] = None
    run_id: Optional[str] = None
    candidate_sha: Optional[str] = None
    scenario: Optional[str] = None
    gateway_clock_id: Optional[str] = None
    ts_mono: Optional[float] = None
    line: int = 0
    file: str = ""

    @property
    def verified(self) -> bool:
        if self.counts_as_device is False:
            return False
        return (self.verification_method in VERIFIED_METHODS
                and bool(self.verification_ref)
                and self.verified_unix is not None)


@dataclass
class NetworkEvidence:
    """`logs/test_network_evidence.jsonl` 网络佐证（含 R2 完整关联键）。"""

    terminal_id: str
    connection_id: Optional[str]
    network_kind: str
    method: str
    evidence_ref: Optional[str]
    verified_from_unix: Optional[float]
    verified_to_unix: Optional[float]
    schema_revision: Optional[str] = None
    run_id: Optional[str] = None
    candidate_sha: Optional[str] = None
    scenario: Optional[str] = None
    gateway_clock_id: Optional[str] = None
    ts_mono: Optional[float] = None
    line: int = 0
    file: str = ""

    @property
    def valid_method(self) -> bool:
        return self.method in VALID_NETWORK_METHODS


@dataclass
class ImportRow:
    """`logs/test_e2e_import.jsonl` 逐帧离线导入行。"""

    line: int
    file: str
    is_summary: bool = False
    is_sample: bool = True
    schema_revision: Optional[str] = None
    run_id: Optional[str] = None
    candidate_sha: Optional[str] = None
    scenario: Optional[str] = None
    gateway_clock_id: Optional[str] = None
    terminal_id: Optional[str] = None
    connection_id: Optional[str] = None
    batch_id: Optional[str] = None
    method: Optional[str] = None
    evidence_ref: Optional[str] = None
    frame_ref: Optional[str] = None
    source_frame_seq: Optional[int] = None
    e2e_latency_ms: Optional[float] = None
    e2e_error_ms: Optional[float] = None
    batch_total: Optional[int] = None
    batch_complete: Optional[bool] = None
    summary_samples: Optional[int] = None
    batch_digest: Optional[str] = None
    batch_method: Optional[str] = None
    e2e_basis: Optional[str] = None
    ts_mono: Optional[float] = None
    ts_unix: Optional[float] = None
    operator: Optional[str] = None
    verified_unix: Optional[float] = None
    type_errors: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def where(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class RunManifest:
    """固定本轮运行清单。"""

    schema_revision: Optional[str]
    run_id: Optional[str]
    candidate_sha: Optional[str]
    scenario: Optional[str]
    gateway_clock_id: Optional[str]
    terminals: List[str] = field(default_factory=list)
    latency_path: Dict[str, str] = field(default_factory=dict)
    file: str = ""
    line: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Interval:
    start: float
    end: float
    connection_id: Optional[str]
    start_line: Optional[int] = None
    end_line: Optional[int] = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class BreakPoint:
    at: float
    reason: str
    detail: str = ""


@dataclass
class DeviceCoverage:
    terminal_id: str
    intervals: List[Interval] = field(default_factory=list)
    breaks: List[BreakPoint] = field(default_factory=list)
    heartbeat_count: int = 0
    rejected_heartbeats: int = 0

    @property
    def longest(self) -> float:
        return max((iv.duration for iv in self.intervals), default=0.0)


# ---------------------------------------------------------------------------
# 纯统计 / 区间运算
# ---------------------------------------------------------------------------

def p95_linear(values: Sequence[float]) -> Optional[float]:
    """线性插值 P95，索引 (n-1)*0.95；比较前不四舍五入。"""
    a = sorted(float(v) for v in values
               if v is not None and isinstance(v, (int, float))
               and not isinstance(v, bool) and math.isfinite(float(v)))
    if not a:
        return None
    if len(a) == 1:
        return a[0]
    idx = (len(a) - 1) * 0.95
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (idx - lo)


def error_bound_p95(values: Sequence[float], errors: Sequence[float],
                    limit: float) -> Dict[str, Any]:
    """误差三界 P95 判定：上界达标 PASS，下界超标 FAIL，跨线 BLOCKED。

    lower_i = max(0, v_i - e_i)；mid_i = v_i；upper_i = v_i + e_i。
    三条序列各自独立排序求 P95（同一线性插值口径）。
    """
    vals = list(values)
    errs = list(errors)
    lower = [max(0.0, v - e) for v, e in zip(vals, errs)]
    upper = [v + e for v, e in zip(vals, errs)]
    p_lo = p95_linear(lower)
    p_mid = p95_linear(vals)
    p_hi = p95_linear(upper)
    if p_hi is None:
        return {"status": "BLOCKED", "lower": None, "mid": None, "upper": None,
                "limit": limit}
    if p_hi <= limit:
        status = "PASS"
    elif p_lo is not None and p_lo > limit:
        status = "FAIL"
    else:
        status = "BLOCKED"
    return {"status": status, "lower": p_lo, "mid": p_mid, "upper": p_hi,
            "limit": limit}


def longest_common_interval(
    per_device: Sequence[Sequence[Interval]],
) -> Optional[Dict[str, Any]]:
    """三端有效区间的最长连续公共段（每端取自同一条连续区间）。"""
    sets = [list(s) for s in per_device]
    if not sets or any(len(s) == 0 for s in sets):
        return None
    best: Optional[Dict[str, Any]] = None
    for combo in _product_intervals(sets):
        start = max(iv.start for iv in combo)
        end = min(iv.end for iv in combo)
        if end <= start:
            continue
        dur = end - start
        if best is None or dur > best["duration_s"]:
            best = {"start": start, "end": end, "duration_s": dur,
                    "intervals": list(combo)}
    return best


def _product_intervals(sets):
    if len(sets) == 1:
        for a in sets[0]:
            yield (a,)
        return
    for a in sets[0]:
        for rest in _product_intervals(sets[1:]):
            yield (a,) + rest


def classify_records(records: Sequence[Rec]) -> Dict[str, List[Rec]]:
    out: Dict[str, List[Rec]] = {}
    for r in records:
        out.setdefault(r.event or "unknown", []).append(r)
    return out


#: INTERFACE-R2 §4 每类客户端事件额外必填字段（另加公共关联键与时间/源帧）
REQUIRED_BY_EVENT = {
    "client_first_display": ("client_request_start_mono_ms",
                             "client_first_display_mono_ms",
                             "first_display_latency_ms", "visible", "frame_fresh"),
    "playback_heartbeat": ("client_mono_ms", "visible", "frame_fresh",
                           "displayed_frames", "stall_count", "stall_ms"),
    "latency_sample": ("sample_index", "client_display_mono_ms",
                       "visible", "frame_fresh"),
    "client_event": ("client_mono_ms", "kind"),
}


def required_field_missing(records: Sequence[Rec]) -> List[Dict[str, Any]]:
    """检查 INTERFACE-R2 §4 必填字段（缺失即记录，不补写）。"""
    out: List[Dict[str, Any]] = []
    for r in records:
        if r.event not in CLIENT_EVENT_TYPES:
            continue
        miss: List[str] = []
        if r.ts_mono is None:
            miss.append("ts_mono")
        if r.ts_unix is None:
            miss.append("ts_unix")
        if r.source_frame_seq is None:
            miss.append("source_frame_seq")
        for f in REQUIRED_BY_EVENT.get(r.event, ()):
            if getattr(r, f) is None:
                miss.append(f)
        if miss:
            out.append({"line": r.line, "event": r.event, "missing": miss})
    return out


# ---------------------------------------------------------------------------
# 严格序号校验（4 类客户端事件共用，按接收/文件顺序）
# ---------------------------------------------------------------------------

@dataclass
class SeqReport:
    connection_id: Optional[str]
    total_records: int = 0
    ok: bool = True
    column_missing: bool = False
    issues: List[Dict[str, Any]] = field(default_factory=list)
    issue_lines: Set[int] = field(default_factory=set)
    last_seq: Optional[int] = None


def validate_client_sequences(conn_recs: Sequence[Rec]) -> SeqReport:
    """校验同一连接内 4 类客户端事件共用 client_seq。

    规则：
      * 从 1 开始、严格递增正整数（1,2,3... 连续，不允许缺号）；
      * 拒 bool/float/str（type_errors 已记录）；
      * 按文件（接收）顺序校验，不排序。
    """
    rep = SeqReport(connection_id=conn_recs[0].connection_id if conn_recs else None)
    rep.total_records = len(conn_recs)
    if not conn_recs:
        return rep

    missing = [r for r in conn_recs if r.client_seq_state == "missing"]
    if len(missing) == len(conn_recs):
        rep.column_missing = True
        rep.ok = False
        rep.issues.append({"reason": "client_seq_column_missing",
                           "line": conn_recs[0].line})
        rep.issue_lines = {r.line for r in conn_recs}
        return rep

    expected = 1
    for r in conn_recs:
        if r.client_seq_state == "missing":
            rep.ok = False
            rep.issues.append({"reason": "client_seq_missing", "line": r.line})
            rep.issue_lines.add(r.line)
            continue
        if r.client_seq_state != "ok" or r.client_seq is None:
            rep.ok = False
            rep.issues.append({"reason": f"client_seq_{r.client_seq_state}",
                               "line": r.line})
            rep.issue_lines.add(r.line)
            continue
        v = r.client_seq
        if v < 1:
            rep.ok = False
            rep.issues.append({"reason": "client_seq_not_positive",
                               "line": r.line, "value": v})
            rep.issue_lines.add(r.line)
        elif v != expected:
            reason = ("client_seq_duplicate_or_regress"
                      if rep.last_seq is not None and v <= rep.last_seq
                      else "client_seq_gap_or_start")
            rep.ok = False
            rep.issues.append({"reason": reason, "line": r.line,
                               "value": v, "expected": expected})
            rep.issue_lines.add(r.line)
        rep.last_seq = v
        expected = v + 1
    return rep


# ---------------------------------------------------------------------------
# 覆盖区间构造
# ---------------------------------------------------------------------------

def _is_finite_num(x: Optional[float]) -> bool:
    return (x is not None and isinstance(x, (int, float))
            and not isinstance(x, bool) and math.isfinite(float(x)))


def build_coverage(
    heartbeats: Sequence[Rec],
    break_events: Sequence[Rec] = (),
    *,
    terminal_id: str,
    max_gap_s: float = 3.0,
    issue_lines: Optional[Set[int]] = None,
    settled_connections: Optional[Set[str]] = None,
) -> DeviceCoverage:
    """由有效心跳构造单设备覆盖区间。"""
    cov = DeviceCoverage(terminal_id=terminal_id)
    hbs = [h for h in heartbeats if h.terminal_id == terminal_id]
    cov.heartbeat_count = len(hbs)
    issues = issue_lines or set()

    by_conn: Dict[str, List[Rec]] = {}
    for h in hbs:
        key = h.connection_id or f"__none__:{id(h)}"
        by_conn.setdefault(key, []).append(h)

    breaks: List[BreakPoint] = []
    for conn, rows in by_conn.items():
        if settled_connections is not None and conn not in settled_connections:
            # 无终态连接不得计入合格窗口
            continue
        # 按文件顺序（不排序）；ts 乱序由 data_quality 另行判 FAIL
        valid_rows = []
        for r in rows:
            if not _is_finite_num(r.ts_mono) or r.type_errors:
                cov.rejected_heartbeats += 1
                continue
            valid_rows.append(r)

        cur_start: Optional[float] = None
        cur_start_line: Optional[int] = None
        prev: Optional[Rec] = None
        for r in valid_rows:
            if prev is None:
                prev = r
                continue
            reason = _break_reason(prev, r, break_events, max_gap_s, issues)
            if reason is None:
                if cur_start is None:
                    cur_start = float(prev.ts_mono)  # type: ignore[arg-type]
                    cur_start_line = prev.line
            else:
                if cur_start is not None:
                    cov.intervals.append(Interval(
                        start=cur_start, end=float(prev.ts_mono),  # type: ignore[arg-type]
                        connection_id=None if conn.startswith("__none__:") else conn,
                        start_line=cur_start_line, end_line=prev.line))
                    cur_start = None
                    cur_start_line = None
                breaks.append(BreakPoint(at=float(prev.ts_mono),  # type: ignore[arg-type]
                                        reason=reason,
                                        detail=f"line {prev.line}->{r.line}"))
            prev = r
        if cur_start is not None and prev is not None:
            cov.intervals.append(Interval(
                start=cur_start, end=float(prev.ts_mono),  # type: ignore[arg-type]
                connection_id=None if conn.startswith("__none__:") else conn,
                start_line=cur_start_line, end_line=prev.line))

    cov.breaks = sorted(breaks, key=lambda b: b.at)
    cov.intervals.sort(key=lambda iv: iv.start)
    return cov


def _break_reason(prev: Rec, cur: Rec, break_events: Sequence[Rec],
                  max_gap_s: float, issue_lines: Set[int]) -> Optional[str]:
    if prev.connection_id != cur.connection_id:
        return "connection_changed"
    if not (_is_finite_num(prev.ts_mono) and _is_finite_num(cur.ts_mono)):
        return "non_finite_timestamp"
    gap = float(cur.ts_mono) - float(prev.ts_mono)  # type: ignore[arg-type]
    if gap <= 0:
        return "time_not_increasing"
    if gap > max_gap_s:
        return f"heartbeat_gap>{max_gap_s}s"
    # 显式切断事件优先（manual_refresh / stream_disconnect / ...）
    for ev in break_events:
        if ev.terminal_id and ev.terminal_id != prev.terminal_id:
            continue
        if ev.connection_id and prev.connection_id and ev.connection_id != prev.connection_id:
            continue
        if not _is_finite_num(ev.ts_mono):
            continue
        if float(prev.ts_mono) < float(ev.ts_mono) <= float(cur.ts_mono):  # type: ignore[arg-type]
            return f"client_event:{ev.kind or ev.event}"
    # 区间内（含两端）出现 client_seq 违规 -> 不得形成连续证据
    if issue_lines:
        if any(prev.line <= L <= cur.line for L in issue_lines):
            return "client_seq_issue"
    if prev.client_seq is None or cur.client_seq is None:
        return "client_seq_missing"
    if cur.client_seq <= prev.client_seq:
        return "client_seq_not_increasing"
    if prev.source_frame_seq is None or cur.source_frame_seq is None:
        return "missing_source_frame_seq"
    if cur.source_frame_seq <= prev.source_frame_seq:
        return "duplicate_or_stale_source_frame"
    if prev.displayed_frames is None or cur.displayed_frames is None:
        return "missing_displayed_frames"
    if cur.displayed_frames <= prev.displayed_frames:
        return "displayed_frames_not_advancing"
    if prev.visible is not True or cur.visible is not True:
        return "not_visible"
    if prev.frame_fresh is not True or cur.frame_fresh is not True:
        return "frame_not_fresh"
    if (prev.network_kind or "unknown") != (cur.network_kind or "unknown"):
        return "network_switched"
    return None


# ---------------------------------------------------------------------------
# 运行清单与关联键
# ---------------------------------------------------------------------------

_SHA_RE = None


def _is_sha40(v: Optional[str]) -> bool:
    if not isinstance(v, str) or len(v) != 40:
        return False
    return all(c in "0123456789abcdef" for c in v)


def _sha_match(obs: Optional[str], exp: Optional[str]) -> bool:
    if not obs or not exp:
        return False
    a, b = obs.strip().lower(), exp.strip().lower()
    if len(a) == 40 and len(b) == 40:
        return a == b
    return a.startswith(b[:12]) or b.startswith(a[:12])


def manifest_problems(man: Optional[RunManifest],
                      declared: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """返回 (fatal_problems, blocked_problems)。"""
    fatal: List[str] = []
    blocked: List[str] = []
    if man is None:
        return [], ["未提供运行清单（run_manifest），运行上下文不可确定"]
    if man.schema_revision != SCHEMA_REVISION:
        fatal.append(f"运行清单 schema_revision={man.schema_revision!r} 不是 {SCHEMA_REVISION}")
    if not man.run_id:
        fatal.append("运行清单缺少 run_id")
    if not _is_sha40(man.candidate_sha):
        fatal.append(f"运行清单 candidate_sha 非 40 位小写 hex：{man.candidate_sha!r}")
    if man.scenario not in ("simulated", "real"):
        fatal.append(f"运行清单 scenario={man.scenario!r} 非法")
    if not man.gateway_clock_id:
        fatal.append("运行清单缺少 gateway_clock_id")
    if not man.terminals:
        blocked.append("运行清单未固定 terminals 清单")
    if not man.latency_path:
        blocked.append("运行清单未固定每端延迟测量路径 latency_path")
    # declared 与清单冲突
    if declared:
        if declared.get("run_id") and declared["run_id"] != man.run_id:
            fatal.append(f"declared.run_id={declared['run_id']} 与清单不一致")
        if declared.get("candidate_sha") and \
                not _sha_match(str(declared["candidate_sha"]), man.candidate_sha):
            fatal.append("declared.candidate_sha 与清单不一致")
        if declared.get("scenario") and declared["scenario"] != man.scenario:
            fatal.append("declared.scenario 与清单不一致")
    return fatal, blocked


def _assoc_mismatches(obj: Any, man: Optional[RunManifest],
                      *, require=None) -> List[str]:
    """核对对象的公共关联键是否与运行清单一致。返回不匹配字段名列表。"""
    if man is None:
        return ["run_manifest_missing"]
    need = require or ("schema_revision", "run_id", "candidate_sha", "scenario",
                       "gateway_clock_id")
    out = []
    for f in need:
        mv = getattr(man, f, None)
        ov = getattr(obj, f, None)
        if f == "candidate_sha":
            if not _sha_match(ov, mv):
                out.append(f)
        elif ov != mv:
            out.append(f)
    return out


# ---------------------------------------------------------------------------
# 主判定
# ---------------------------------------------------------------------------

@dataclass
class A2Outcome:
    status: str
    algorithm_verdict: str
    checks: List[Check]
    detail: Dict[str, Any]

    def to_checks(self) -> List[Check]:
        return self.checks


def _mk(cid: str, ok: bool, expected: str, observed: Any = None,
        *, evidence: Optional[List[str]] = None, notes: Optional[List[str]] = None,
        numerator: Optional[int] = None, denominator: Optional[int] = None) -> Check:
    return Check(cid, "PASS" if ok else "FAIL", expected, observed,
                 numerator=numerator, denominator=denominator,
                 evidence=list(evidence or []), notes=list(notes or []))


def _blocked(cid: str, expected: str, notes: List[str],
             evidence: Optional[List[str]] = None) -> Check:
    return Check(cid, "BLOCKED", expected, None,
                 evidence=list(evidence or []), notes=list(notes or []))


def _aggregate_status(checks: Sequence[Check]) -> str:
    st = [c.status for c in checks]
    if "FAIL" in st or "INVALID" in st:
        return "FAIL"
    if "INTERRUPTED" in st:
        return "INTERRUPTED"
    if "BLOCKED" in st:
        return "BLOCKED"
    if "NOT_RUN" in st:
        return "NOT_RUN"
    if "NOT_EVALUABLE" in st:
        return "BLOCKED"
    return "PASS" if all(s == "PASS" for s in st) else "NOT_RUN"


def _type_issue_lines(records: Sequence[Rec]) -> Set[int]:
    return {r.line for r in records if r.type_errors}


def judge_a2(
    records: Sequence[Rec],
    *,
    registry: Sequence[RegistryEntry] = (),
    network_evidence: Sequence[NetworkEvidence] = (),
    imports: Sequence[ImportRow] = (),
    manifest: Optional[RunManifest] = None,
    declared: Optional[Dict[str, Any]] = None,
    environment_kind: str = "simulated",
    gates: Optional[Dict[str, Any]] = None,
) -> A2Outcome:
    """A2 多端并发验收的唯一判定函数（R2）。"""
    declared = declared or {}
    g = dict(DEFAULT_GATES)
    if gates:
        g.update({k: v for k, v in gates.items() if k in g})

    # 运行清单：优先证据根 run_manifest 文件；缺失时可由操作方冻结的
    # declared（含完整清单字段与 terminals）作为清单来源。两者冲突由
    # manifest_problems(declared) 判 FAIL。
    if manifest is None and declared:
        if all(declared.get(k) for k in ("run_id", "candidate_sha", "scenario",
                                         "gateway_clock_id", "terminals")):
            manifest = RunManifest(
                schema_revision=str(declared.get("schema_revision") or SCHEMA_REVISION),
                run_id=str(declared.get("run_id")),
                candidate_sha=str(declared.get("candidate_sha")),
                scenario=str(declared.get("scenario")),
                gateway_clock_id=str(declared.get("gateway_clock_id")),
                terminals=[str(x) for x in (declared.get("terminals") or [])],
                latency_path=dict(declared.get("latency_path") or {}),
                file="<declared>", line=0, raw=dict(declared))

    checks: List[Check] = []
    detail: Dict[str, Any] = {
        "gates": g, "excluded_records": [], "device_coverage": {},
        "latency": {}, "environment_kind": environment_kind,
        "registry": [], "imports": {}, "input_counts": {
            "client_sessions": len(records), "registry": len(registry),
            "network_evidence": len(network_evidence), "imports": len(imports),
        },
    }
    ev_all = sorted({r.file for r in records}) or []

    # ---------- 0. 运行清单 ----------
    m_fatal, m_blocked = manifest_problems(manifest, declared)
    if m_fatal:
        checks.append(_mk("A2.run_manifest", False,
                          f"运行清单完整且自洽（schema_revision={SCHEMA_REVISION}）",
                          {"fatal": m_fatal, "blocked": m_blocked},
                          evidence=ev_all, notes=["运行清单不合法：" + "；".join(m_fatal)]))
    elif m_blocked:
        checks.append(_blocked("A2.run_manifest",
                               f"运行清单完整且自洽（schema_revision={SCHEMA_REVISION}）",
                               m_blocked, ev_all))
    else:
        checks.append(_mk("A2.run_manifest", True,
                          f"运行清单完整且自洽（schema_revision={SCHEMA_REVISION}）",
                          {"run_id": manifest.run_id,
                           "candidate_sha": manifest.candidate_sha,
                           "scenario": manifest.scenario,
                           "gateway_clock_id": manifest.gateway_clock_id,
                           "terminals": manifest.terminals,
                           "latency_path": manifest.latency_path},
                          evidence=([manifest.file] if manifest else ev_all)))
    detail["manifest"] = ({
        "run_id": manifest.run_id, "candidate_sha": manifest.candidate_sha,
        "scenario": manifest.scenario, "gateway_clock_id": manifest.gateway_clock_id,
        "terminals": list(manifest.terminals),
        "latency_path": dict(manifest.latency_path),
        "file": manifest.file,
    } if manifest else None)

    # ---------- 1. 版本 / 运行 / 场景 / 时钟一致性 ----------
    # 时钟实例：任何设备出现多个 gateway_clock_id 即 FAIL（不因先排除而漏检）
    clk_by_term: Dict[str, set] = {}
    for r in records:
        if r.terminal_id and r.gateway_clock_id:
            clk_by_term.setdefault(r.terminal_id, set()).add(r.gateway_clock_id)
    mixed_clock = {k: sorted(v) for k, v in clk_by_term.items() if len(v) > 1}
    if mixed_clock:
        checks.append(_mk("A2.clock_instance", False,
                          "同一设备只使用一个 gateway_clock_id", mixed_clock,
                          evidence=ev_all,
                          notes=["跨 gateway_clock_id（重启前后）禁止拼接"]))
    else:
        checks.append(_mk("A2.clock_instance", True,
                          "同一设备只使用一个 gateway_clock_id", "ok",
                          evidence=ev_all))

    legacy = [r for r in records if r.schema_revision != SCHEMA_REVISION]
    if legacy:
        checks.append(Check(
            "A2.schema_revision", "BLOCKED",
            f"客户端记录 schema_revision == {SCHEMA_REVISION}",
            {"legacy_records": len(legacy),
             "examples": [r.where() for r in legacy[:5]]},
            evidence=ev_all,
            notes=[f"{len(legacy)} 条记录不是 {SCHEMA_REVISION} 格式"
                   f"（旧日志可读但不能作为 {SCHEMA_REVISION} 正式证据）"]))
    else:
        checks.append(_mk("A2.schema_revision", True,
                          f"客户端记录 schema_revision == {SCHEMA_REVISION}",
                          "ok", evidence=ev_all))

    # 公共关联键：缺失（阻塞）与不匹配（违规排除）
    required_assoc = ["schema_revision", "run_id", "candidate_sha", "scenario",
                      "gateway_clock_id", "terminal_id", "connection_id"]
    missing_assoc: List[Dict[str, Any]] = []
    active: List[Rec] = []
    excluded: List[Dict[str, Any]] = []
    for r in records:
        if r.schema_revision != SCHEMA_REVISION:
            # 旧格式：保留在 active 里做缺口诊断；schema 检查已 BLOCKED
            missing_fields = [f for f in required_assoc if not getattr(r, f)]
            if missing_fields:
                missing_assoc.append({"line": r.line, "event": r.event,
                                      "missing": missing_fields})
            active.append(r)
            continue
        miss = [f for f in required_assoc if not getattr(r, f)]
        if miss:
            missing_assoc.append({"line": r.line, "event": r.event,
                                  "missing": miss})
            active.append(r)
            continue
        mismatch = []
        if manifest is not None:
            mismatch = _assoc_mismatches(r, manifest, require=(
                "run_id", "candidate_sha", "scenario", "gateway_clock_id"))
        if mismatch:
            excluded.append({"line": r.line, "file": r.file,
                             "event": r.event, "reason": ",".join(mismatch)})
            continue
        active.append(r)

    if missing_assoc:
        checks.append(Check("A2.association_fields", "BLOCKED",
                            "每条记录携带全部关联字段（不从其他文件补写）",
                            missing_assoc[:10], evidence=ev_all,
                            notes=["部分记录缺少关联字段，不能参与判定"]))
    else:
        checks.append(_mk("A2.association_fields", True,
                          "每条记录携带全部关联字段（不从其他文件补写）",
                          "ok", evidence=ev_all))

    detail["excluded_records"] = excluded[:50]
    detail["excluded_count"] = len(excluded)
    if excluded:
        checks.append(_mk("A2.provenance", False,
                          "同一运行/版本/场景/时钟，禁止拼接",
                          {"excluded_count": len(excluded),
                           "examples": excluded[:5]},
                          evidence=ev_all,
                          notes=["存在与运行清单不匹配的记录（禁止拼接、不得补写）"]))
    else:
        checks.append(_mk("A2.provenance", True,
                          "同一运行/版本/场景/时钟，禁止拼接", "ok",
                          evidence=ev_all))

    # ---------- 2. 终端登记与身份 ----------
    entries = list(registry)
    if not entries and declared.get("devices"):
        # 兼容旧输入：从 declared.devices 构造（未核实）
        for d in declared.get("devices") or []:
            if isinstance(d, dict) and d.get("terminal_id"):
                entries.append(RegistryEntry(
                    terminal_id=str(d["terminal_id"]),
                    expected_kind=str(d.get("kind") or d.get("expected_kind") or "unknown"),
                    expected_network=str(d.get("expected_network") or "unknown"),
                    verification_method=("operator_photo_and_serial"
                                         if d.get("verified") else "none"),
                    verification_ref=d.get("verification_ref"),
                    verified_unix=d.get("verified_unix"),
                    schema_revision=SCHEMA_REVISION,
                    run_id=None, candidate_sha=None, scenario=None,
                    gateway_clock_id=None,
                ))

    reg_blocked: List[str] = []
    reg_fatal: List[str] = []
    deduped: List[RegistryEntry] = []
    seen_tid: Dict[str, RegistryEntry] = {}
    for e in entries:
        if e.terminal_id in seen_tid:
            reg_blocked.append(f"登记重复：{e.terminal_id}，只计一次")
            continue
        seen_tid[e.terminal_id] = e
        deduped.append(e)

    if not deduped:
        reg_blocked.append("未提供冻结设备清单（test_registry.jsonl）")
    for e in deduped:
        if manifest is None:
            reg_blocked.append(f"{e.terminal_id} 缺少运行清单，登记归属无法核对")
        else:
            mm = _assoc_mismatches(e, manifest)
            if mm:
                reg_fatal.append(
                    f"{e.terminal_id} 登记关联键不匹配本轮清单：{','.join(mm)}")

    verified_entries = [e for e in deduped if e.verified]
    for e in deduped:
        if not e.verified:
            reg_blocked.append(
                f"{e.terminal_id} 未核实（method={e.verification_method}, "
                f"ref={'有' if e.verification_ref else '无'}, "
                f"verified_unix={'有' if e.verified_unix is not None else '无'}）")

    # 已核实物理设备构成：2 台不同电脑 desktop + 1 部 mobile
    desktops = [e for e in verified_entries if e.expected_kind == "desktop"]
    mobiles = [e for e in verified_entries if e.expected_kind == "mobile"]
    if len(desktops) < 2:
        reg_blocked.append(
            f"缺少第二台电脑：已核实 desktop {len(desktops)} 台（需 2 台）")
    if len(mobiles) < 1:
        reg_blocked.append("缺少手机：已核实 mobile 0 部（需 1 部）")
    elif len(mobiles) > 1:
        reg_blocked.append(f"手机端数量超出固定清单：{len(mobiles)} 部（需 1 部）")

    # 相同证明文件被多端复用且无逐端区分信息 -> BLOCKED
    ref_terms: Dict[str, Set[str]] = {}
    for e in deduped:
        if e.verification_ref:
            ref_terms.setdefault(e.verification_ref, set()).add(e.terminal_id)
    reused_refs = {ref: sorted(ts) for ref, ts in ref_terms.items() if len(ts) > 1}
    if reused_refs:
        reg_blocked.append(
            "相同核验证明被多个终端复用且无可逐端区分信息：" + json_short(reused_refs))

    # 登记清单须与运行清单的 terminals 一致
    if manifest is not None and manifest.terminals:
        reg_ids = {e.terminal_id for e in deduped}
        extra = sorted(reg_ids - set(manifest.terminals))
        missing_t = sorted(set(manifest.terminals) - reg_ids)
        if extra:
            reg_fatal.append(f"登记包含清单外终端：{extra}")
        if missing_t:
            reg_blocked.append(f"清单终端缺少登记：{missing_t}")

    # 登记先于连接：verified_unix 必须早于该终端最早客户端记录时间
    for e in deduped:
        if e.verified_unix is None:
            continue
        t_unix = [r.ts_unix for r in active
                  if r.terminal_id == e.terminal_id and _is_finite_num(r.ts_unix)]
        if t_unix and e.verified_unix > min(t_unix) + 1e-6:
            reg_fatal.append(
                f"{e.terminal_id} 登记晚于连接（verified_unix={e.verified_unix} > "
                f"首条记录 ts_unix={min(t_unix)}）")
        vu = e.verified_until_unix
        if vu is not None:
            if e.verified_unix is not None and vu < e.verified_unix:
                reg_fatal.append(f"{e.terminal_id} 证明有效期倒置")
            if t_unix and vu + 1e-6 < min(t_unix):
                reg_fatal.append(
                    f"{e.terminal_id} 证明已过期（verified_until_unix={vu} < "
                    f"首条记录 ts_unix={min(t_unix)}）")

    if reg_fatal:
        checks.append(_mk("A2.device_registry", False,
                          "冻结 3 台已核实物理设备（2 desktop + 1 mobile），登记归属本轮清单",
                          {"fatal": reg_fatal, "blocked": reg_blocked},
                          evidence=ev_all, notes=["登记不合规：" + "；".join(reg_fatal)]))
    elif reg_blocked:
        checks.append(_blocked("A2.device_registry",
                               "冻结 3 台已核实物理设备（2 desktop + 1 mobile），登记归属本轮清单",
                               reg_blocked, ev_all))
    else:
        checks.append(_mk("A2.device_registry", True,
                          "冻结 3 台已核实物理设备（2 desktop + 1 mobile），登记归属本轮清单",
                          [e.terminal_id for e in verified_entries],
                          evidence=ev_all,
                          numerator=len(verified_entries), denominator=3))

    specs: List[RegistryEntry] = list(verified_entries)
    if not specs:
        # 诊断用：记录里出现的终端（未核实）
        derived: Dict[str, RegistryEntry] = {}
        for r in active:
            if not r.terminal_id or r.terminal_id in derived:
                continue
            kind = r.client_kind if r.client_kind in ("desktop", "mobile") else "unknown"
            derived[r.terminal_id] = RegistryEntry(
                terminal_id=r.terminal_id, expected_kind=kind,
                expected_network="unknown", verification_method="none",
                verification_ref=None, verified_unix=None)
        specs = list(derived.values())
        detail["registry_derived_from_records"] = True
    detail["registry"] = [{
        "terminal_id": e.terminal_id, "kind": e.expected_kind,
        "network": e.expected_network, "method": e.verification_method,
        "ref": e.verification_ref, "verified_unix": e.verified_unix,
        "line": e.line,
    } for e in deduped]

    # 身份冲突：同一 connection_id 出现多个 terminal_id / 未登记终端
    identity_conflicts: List[Dict[str, Any]] = []
    conn_terms: Dict[str, Set[str]] = {}
    for r in active:
        if r.connection_id and r.terminal_id:
            conn_terms.setdefault(r.connection_id, set()).add(r.terminal_id)
    for conn, tids in conn_terms.items():
        if len(tids) > 1:
            identity_conflicts.append({
                "connection_id": conn, "terminals": sorted(tids),
                "reason": "同一 connection_id 出现多个 terminal_id（冒用/拼接）"})
    known_tids = {e.terminal_id for e in deduped}
    unknown_t = sorted({r.terminal_id for r in active
                        if r.terminal_id and r.terminal_id not in known_tids})
    if unknown_t:
        identity_conflicts.append({"reason": "出现未登记终端", "terminals": unknown_t})
    if identity_conflicts:
        det = []
        for it in identity_conflicts[:5]:
            if it.get("reason") == "出现未登记终端":
                det.append(f"未登记终端：{it.get('terminals')}")
            else:
                det.append(f"连接 {it.get('connection_id')} 出现 {it.get('terminals')}")
        checks.append(_mk("A2.device_identity", False,
                          "会话终端映射一致，无冒用/无跨连接混用",
                          identity_conflicts[:10], evidence=ev_all,
                          notes=["终端映射冲突：" + "；".join(det)]))
    else:
        checks.append(_mk("A2.device_identity", True,
                          "会话终端映射一致，无冒用/无跨连接混用", "ok",
                          evidence=ev_all))

    # ---------- 3. 分类与覆盖 ----------
    by_event = classify_records(active)
    first_displays = by_event.get("client_first_display", [])
    heartbeats_all = by_event.get("playback_heartbeat", [])
    latency_all = by_event.get("latency_sample", [])
    session_ends = by_event.get("session_end", [])
    client_events = by_event.get("client_event", [])
    proxy_firsts = by_event.get("proxy_first_frame", []) + by_event.get("first_frame", [])

    break_events = [e for e in client_events if e.kind in BREAK_CLIENT_KINDS]
    manual_refresh_events = [e for e in client_events if e.kind == "manual_refresh"]

    present_terminals = {r.terminal_id for r in active if r.terminal_id}
    present_specs = [e for e in specs if e.terminal_id in present_terminals]

    # 事件覆盖（缺端）
    if manifest is not None and manifest.terminals:
        missing_manifest_terms = sorted(
            set(manifest.terminals) - present_terminals &
            {e.terminal_id for e in deduped})
    else:
        missing_manifest_terms = []
    if len(present_specs) < 3:
        missing = [e.terminal_id for e in specs if e.terminal_id not in present_terminals]
        notes = [f"有证据的物理终端 {len(present_specs)} 台，需 3 台（2 台电脑 + 1 部手机）"]
        if missing:
            notes.insert(0, f"缺端：{', '.join(missing)}")
        if detail.get("registry_derived_from_records"):
            notes.append("未冻结设备清单，终端列表由记录推断，不能作为验收依据")
        checks.append(_blocked(
            "A2.all_devices_present",
            "三端均有客户端会话证据（2 台电脑 + 1 部手机）", notes, ev_all))
    else:
        checks.append(_mk("A2.all_devices_present", True,
                          "三端均有客户端会话证据（2 台电脑 + 1 部手机）",
                          sorted(present_terminals), evidence=ev_all,
                          numerator=len(present_specs), denominator=3))

    # ---------- 4. 逐端 ----------
    coverages: Dict[str, DeviceCoverage] = {}
    device_reports: Dict[str, Any] = {}
    seq_fail_terms: Set[str] = set()
    seq_block_terms: Set[str] = set()
    seq_issue_lines_by_term: Dict[str, Set[int]] = {}

    # 第一遍：逐端 client_seq 校验 + 覆盖区间
    for spec in specs:
        tid = spec.terminal_id
        if tid not in present_terminals:
            device_reports[tid] = {"present": False}
            continue
        dev_ev = sorted({r.file for r in active if r.terminal_id == tid}) or ev_all
        hbs_all = [h for h in heartbeats_all if h.terminal_id == tid]
        ends = [r for r in session_ends if r.terminal_id == tid]

        # 同一连接内 4 类客户端事件共用 client_seq，按文件顺序
        conns: Dict[str, List[Rec]] = {}
        for r in active:
            if r.terminal_id != tid:
                continue
            if r.event not in CLIENT_EVENT_TYPES:
                continue
            key = r.connection_id or "__none__"
            conns.setdefault(key, []).append(r)

        seq_reports = {}
        issue_lines: Set[int] = set()
        column_missing_conns = []
        fail_conns = []
        for conn, recs in conns.items():
            rep = validate_client_sequences(recs)
            seq_reports[conn] = {
                "ok": rep.ok, "total": rep.total_records,
                "column_missing": rep.column_missing,
                "issues": rep.issues[:20],
            }
            issue_lines |= rep.issue_lines
            if rep.column_missing:
                column_missing_conns.append(conn)
            elif not rep.ok:
                fail_conns.append(conn)
        seq_issue_lines_by_term[tid] = issue_lines
        detail.setdefault("client_seq", {})[tid] = seq_reports

        if column_missing_conns:
            seq_block_terms.add(tid)
            checks.append(_blocked(
                f"A2.{tid}.client_seq",
                "同连接 4 类客户端事件共用从 1 起严格递增的正整数 client_seq",
                [f"连接 {c} 的 client_seq 整列缺失" for c in column_missing_conns],
                dev_ev))
        elif fail_conns:
            seq_fail_terms.add(tid)
            checks.append(_mk(
                f"A2.{tid}.client_seq", False,
                "同连接 4 类客户端事件共用从 1 起严格递增的正整数 client_seq",
                {c: seq_reports[c] for c in fail_conns},
                evidence=dev_ev,
                notes=[f"client_seq 违规连接：{', '.join(fail_conns)}"
                       "（缺号/重复/回退/类型非法/未从 1 开始）"]))
        else:
            checks.append(_mk(
                f"A2.{tid}.client_seq", True,
                "同连接 4 类客户端事件共用从 1 起严格递增的正整数 client_seq",
                {"connections": len(conns),
                 "records": sum(len(v) for v in conns.values())},
                evidence=dev_ev))

        # 必填字段（§4）
        dev_client_recs = [r for r in active
                           if r.terminal_id == tid and r.event in CLIENT_EVENT_TYPES]
        missing_req = required_field_missing(dev_client_recs)
        if missing_req:
            checks.append(_mk(
                f"A2.{tid}.required_fields", False,
                "每种客户端事件具备 INTERFACE-R2 §4 必填字段",
                missing_req[:10], evidence=dev_ev,
                notes=[f"{len(missing_req)} 条客户端记录缺少必填字段"]))
        else:
            checks.append(_mk(
                f"A2.{tid}.required_fields", True,
                "每种客户端事件具备 INTERFACE-R2 §4 必填字段",
                {"records": len(dev_client_recs)}, evidence=dev_ev))

        # 覆盖区间：无终态连接不得计入
        end_conns = {e.connection_id for e in ends}
        cov = build_coverage(hbs_all, break_events, terminal_id=tid,
                             max_gap_s=g["max_heartbeat_gap_s"],
                             issue_lines=issue_lines,
                             settled_connections=end_conns)
        coverages[tid] = cov
        detail["device_coverage"][tid] = {
            "heartbeats": cov.heartbeat_count,
            "rejected_heartbeats": cov.rejected_heartbeats,
            "intervals": [{"start": round(iv.start, 3), "end": round(iv.end, 3),
                           "duration_s": round(iv.duration, 3),
                           "connection_id": iv.connection_id,
                           "start_line": iv.start_line, "end_line": iv.end_line}
                          for iv in cov.intervals],
            "longest_s": round(cov.longest, 3),
            "breaks": [{"at": round(b.at, 3), "reason": b.reason, "detail": b.detail}
                       for b in cov.breaks[:50]],
            "settled_connections": sorted(x for x in end_conns if x),
        }
        if len(hbs_all) < 2:
            checks.append(_blocked(
                f"A2.{tid}.coverage",
                "有效心跳构造的连续覆盖区间",
                [f"playback_heartbeat 仅 {len(hbs_all)} 条，无法构造区间"], dev_ev))
        else:
            checks.append(_mk(
                f"A2.{tid}.coverage", cov.longest > 0,
                "存在有效连续播放区间（新帧+可见+显示计数前进+序号连续+无断点）",
                {"longest_s": round(cov.longest, 3),
                 "intervals": len(cov.intervals), "breaks": len(cov.breaks)},
                evidence=dev_ev,
                notes=[] if cov.longest > 0 else ["有效覆盖为 0：所有相邻心跳均被切断"]))

    # ---------- 5. 三端重叠 ----------
    ordered = [e.terminal_id for e in specs]
    per_dev: List[List[Interval]] = []
    for tid in ordered:
        cov = coverages.get(tid)
        per_dev.append(cov.intervals if cov else [])

    best: Optional[Dict[str, Any]] = None
    if len(ordered) >= 3 and all(per_dev):
        best = longest_common_interval(per_dev)
    detail["overlap"] = ({
        "start": best["start"], "end": best["end"],
        "duration_s": best["duration_s"],
        "intervals": [{"terminal_id": iv_term,
                       "start": iv.start, "end": iv.end,
                       "connection_id": iv.connection_id,
                       "start_line": iv.start_line, "end_line": iv.end_line}
                      for iv_term, iv in zip(ordered, best["intervals"])],
    } if best else None)

    declared_overlap = declared.get("multi_client_overlap_s")
    detail["declared_overlap_s"] = declared_overlap
    overlap_computed: Optional[float]
    if best is None:
        if any(not x for x in per_dev) or len(ordered) < 3:
            checks.append(_blocked(
                "A2.overlap",
                f"三端有效区间最长交集 >= {g['overlap_s']} s",
                ["至少一端缺少可用覆盖区间，无法计算交集"], ev_all))
            overlap_computed = None
        else:
            checks.append(_mk("A2.overlap", False,
                              f"三端有效区间最长交集 >= {g['overlap_s']} s",
                              {"longest_common_s": 0.0}, evidence=ev_all,
                              notes=["三端无共同有效区间"]))
            overlap_computed = 0.0
    else:
        overlap_computed = best["duration_s"]
        ok = overlap_computed >= g["overlap_s"]
        checks.append(_mk(
            "A2.overlap", ok,
            f"三端有效区间最长交集 >= {g['overlap_s']} s",
            {"longest_common_s": round(overlap_computed, 3),
             "start": round(best["start"], 3), "end": round(best["end"], 3)},
            evidence=ev_all,
            numerator=int(math.floor(overlap_computed)),
            denominator=int(g["overlap_s"]),
            notes=[] if ok else
            [f"最长连续共同观看 {overlap_computed:.6f}s < {g['overlap_s']}s"]))

    detail["overlap_duration_s"] = overlap_computed

    # 声明一致性（只核对，不计分）
    if declared_overlap is None:
        checks.append(Check("A2.declared_overlap", "PASS",
                            "声明仅作核对；缺失时按证据独立计算",
                            "not provided", evidence=ev_all,
                            notes=["未提供声明值，按证据独立计算"]))
    elif overlap_computed is None:
        checks.append(Check("A2.declared_overlap", "NOT_EVALUABLE",
                            "声明与证据一致", {"declared": declared_overlap},
                            evidence=ev_all, notes=["缺证据，无法核对声明值"]))
    else:
        try:
            dv = float(declared_overlap)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            dv = float("nan")
        consistent = (math.isfinite(dv) and
                      abs(dv - overlap_computed) <= max(
                          DECLARED_TOLERANCE_S, 0.01 * max(overlap_computed, 1.0)))
        checks.append(_mk(
            "A2.declared_overlap", consistent, "声明与证据一致",
            {"declared": declared_overlap, "computed": round(overlap_computed, 3)},
            evidence=ev_all,
            notes=[] if consistent else
            [f"声明 {declared_overlap}s 与实测最长交集 "
             f"{overlap_computed:.3f}s 矛盾（声明不作计分依据）"]))

    # 合格窗口与各端对应连接
    win: Optional[Tuple[float, float]] = None
    term_qual_conn: Dict[str, Optional[str]] = {}
    if best is not None:
        win = (best["start"], best["end"])
        for tid, iv in zip(ordered, best["intervals"]):
            term_qual_conn[tid] = iv.connection_id

    # ---------- 6. 逐端：首帧 / 终态 / 网络 / 延迟 ----------
    # 导入完整性先做全局块级校验（跨终端、跨批次），再进入逐端绑定。
    known_import_terminals: Set[str] = {e.terminal_id for e in deduped}
    if manifest is not None:
        known_import_terminals |= set(manifest.terminals)
    import_analysis = _analyze_import_blocks(imports, manifest,
                                             known_import_terminals or None)
    detail["import_batches"] = {
        tid: [dict(e) for e in ents]
        for tid, ents in import_analysis.get("batches_by_tid", {}).items()
    }
    detail["_import_binding_violations"] = []

    for spec in specs:
        tid = spec.terminal_id
        if tid not in present_terminals:
            continue
        dev_ev = sorted({r.file for r in active if r.terminal_id == tid}) or ev_all
        dev_recs = [r for r in active if r.terminal_id == tid]
        dev_hbs = [r for r in heartbeats_all if r.terminal_id == tid]
        ends = [r for r in session_ends if r.terminal_id == tid]
        fds = [r for r in first_displays if r.terminal_id == tid]

        # 6.1 首帧
        ff_val = None
        if not fds:
            pf = [r for r in proxy_firsts if r.terminal_id == tid]
            checks.append(_blocked(
                f"A2.{tid}.first_frame",
                f"客户端首次显示 first_display_latency_ms <= {g['first_frame_ms']} ms",
                ["仅有代理侧 proxy_first_frame，不能作为端到端首帧证据" if pf
                 else "缺少 client_first_display 记录"], dev_ev))
        else:
            r0 = fds[0] if _is_finite_num(fds[0].ts_mono) else min(
                fds, key=lambda r: (r.ts_mono if _is_finite_num(r.ts_mono) else math.inf))
            lat = r0.first_display_latency_ms
            if lat is None and _is_finite_num(r0.client_request_start_mono_ms) and \
                    _is_finite_num(r0.client_first_display_mono_ms):
                lat = float(r0.client_first_display_mono_ms) - float(r0.client_request_start_mono_ms)
            ff_val = lat
            if r0.frame_fresh is not True or r0.visible is not True:
                checks.append(_blocked(
                    f"A2.{tid}.first_frame",
                    f"客户端首次显示 first_display_latency_ms <= {g['first_frame_ms']} ms",
                    ["首帧记录 frame_fresh/visible 不为 true，不能作为首个新画面证据"],
                    dev_ev))
            elif lat is None:
                checks.append(_blocked(
                    f"A2.{tid}.first_frame",
                    f"客户端首次显示 first_display_latency_ms <= {g['first_frame_ms']} ms",
                    [f"首帧记录缺少可比延迟（line {r0.line}）"], dev_ev))
            elif lat < 0:
                checks.append(_mk(
                    f"A2.{tid}.first_frame", False,
                    f"客户端首次显示 <= {g['first_frame_ms']} ms",
                    {"first_display_latency_ms": lat, "line": r0.line},
                    evidence=dev_ev, notes=["首帧时差为负，时钟/记录异常"]))
            else:
                ok = lat <= g["first_frame_ms"]
                checks.append(_mk(
                    f"A2.{tid}.first_frame", ok,
                    f"客户端首次显示 <= {g['first_frame_ms']} ms",
                    {"first_display_latency_ms": lat, "line": r0.line},
                    evidence=dev_ev,
                    notes=[] if ok else [f"首帧 {lat} ms 超过 {g['first_frame_ms']} ms"]))

        # 6.2 终态
        if not ends:
            checks.append(_blocked(
                f"A2.{tid}.terminal_state",
                "存在明确终态 session_end",
                ["缺少 session_end：无终态的连接不得计入合格窗口"], dev_ev))
        else:
            bad = [e for e in ends if str(e.reason or "").lower() in
                   ("error", "crash", "crashed", "abnormal", "killed")]
            checks.append(_mk(
                f"A2.{tid}.terminal_state", not bad,
                "存在明确终态 session_end",
                {"session_end_count": len(ends),
                 "reasons": sorted({str(e.reason) for e in ends})},
                evidence=dev_ev,
                notes=["存在异常终态"] if bad else []))

        # 6.3 网络（R2：严格连接匹配 + 覆盖该连接合格区间 + 冲突不选边）
        _judge_network(
            spec, tid, dev_ev, dev_hbs, network_evidence, manifest,
            win=win, qual_conn=term_qual_conn.get(tid),
            coverages=coverages, active=active, checks=checks, detail=detail)

        # 6.4 延迟：路径固定 + 样本 + 三界 P95
        _judge_latency(
            spec, tid, dev_ev, dev_recs, latency_all, imports, manifest,
            declared, coverages=coverages, win=win,
            qual_conn=term_qual_conn.get(tid), gates=g,
            checks=checks, detail=detail, import_analysis=import_analysis)
        detail["latency"][tid]["first_frame_ms"] = ff_val

    # 导入完整性违规汇总：任何坏批次/篡改/缺摘要都不得被其他合格样本掩盖。
    all_imp_viol = list(import_analysis.get("violations", []))
    all_imp_viol.extend(detail.pop("_import_binding_violations", []))
    deduped_viol = []
    seen_viol = set()
    for v in all_imp_viol:
        key = (v.get("terminal_id"), v.get("batch_id"),
               tuple(sorted(v.get("codes", []))), tuple(v.get("lines", [])))
        if key in seen_viol:
            continue
        seen_viol.add(key)
        deduped_viol.append(v)
    detail["import_integrity"] = {
        "violations": deduped_viol,
        "batch_count": sum(len(v) for v in
                           import_analysis.get("batches_by_tid", {}).values()),
    }
    if deduped_viol:
        checks.append(_mk(
            "A2.import_integrity", False,
            "逐帧导入批次完整、摘要可重算且逐帧内容一致",
            deduped_viol[:20], evidence=ev_all,
            notes=["导入批次完整性违规："
                   + "；".join(f"{v.get('terminal_id')}/{v.get('batch_id')}:"
                              f"{','.join(v.get('codes', []))}"
                              for v in deduped_viol[:5])]))

    # ---------- 7. 无人工刷新 ----------
    if manual_refresh_events:
        checks.append(_mk(
            "A2.no_refresh", False, "全程无人工刷新",
            [{"line": r.line, "terminal": r.terminal_id, "detail": r.detail}
             for r in manual_refresh_events[:10]],
            evidence=ev_all, notes=["出现 manual_refresh 事件（人工刷新）"]))
    else:
        checks.append(_mk("A2.no_refresh", True, "全程无人工刷新", "ok",
                          evidence=ev_all))

    # ---------- 8. 数据质量 ----------
    bad: List[Dict[str, Any]] = []
    for r in active:
        if r.type_errors:
            bad.append({"line": r.line, "event": r.event,
                        "issue": "type_error", "fields": r.type_errors})
        if r.event == "playback_heartbeat":
            if r.ts_mono is None:
                bad.append({"line": r.line, "issue": "ts_mono 缺失或非有限"})
            if r.source_frame_seq is not None and r.source_frame_seq < 0:
                bad.append({"line": r.line, "issue": "source_frame_seq 为负"})
        if r.event == "latency_sample":
            if r.source_frame_seq is not None and r.source_frame_seq < 0:
                bad.append({"line": r.line, "issue": "source_frame_seq 为负"})
            if r.e2e_latency_ms is not None and r.e2e_latency_ms < 0:
                bad.append({"line": r.line, "issue": "e2e_latency_ms 为负"})
    # 客户端事件序号违规也计入数据质量（R1 断言沿用）
    for tid in sorted(seq_fail_terms | seq_block_terms):
        for conn, rep in (detail.get("client_seq", {}).get(tid) or {}).items():
            for iss in (rep.get("issues") or [])[:5]:
                bad.append({"terminal": tid, "connection": conn,
                            "issue": iss.get("reason"),
                            "line": iss.get("line")})
    # 文件顺序乱序：同一连接心跳 ts_mono 在文件中必须非降
    last_ts: Dict[Tuple[str, Optional[str]], float] = {}
    for r in heartbeats_all:
        if r.ts_mono is None:
            continue
        key = (r.terminal_id or "", r.connection_id)
        ts = float(r.ts_mono)
        if key in last_ts and ts < last_ts[key]:
            bad.append({"line": r.line, "issue": "record_out_of_order",
                        "ts_mono": ts, "prev_ts_mono": last_ts[key]})
        last_ts[key] = ts
    if bad:
        checks.append(_mk("A2.data_quality", False,
                          "记录类型/时间戳/序号/延迟合法且可证实",
                          bad[:12], evidence=ev_all,
                          notes=["发现非法、乱序或无法证实的记录"]))
    else:
        checks.append(_mk("A2.data_quality", True,
                          "记录类型/时间戳/序号/延迟合法且可证实", "ok",
                          evidence=ev_all))

    rej = {tid: c.rejected_heartbeats for tid, c in coverages.items()
           if c.rejected_heartbeats}
    if rej:
        checks.append(_mk("A2.rejected_heartbeats", True,
                          "非法心跳剔除，不计为有效时长", rej, evidence=ev_all,
                          notes=["非法心跳已剔除，未按 0 秒计"]))

    detail["device_reports"] = device_reports
    return _finish(checks, detail, declared, environment_kind, active, g)


def json_short(obj: Any, n: int = 160) -> str:
    import json as _json
    s = _json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


# ---------------------------------------------------------------------------
# 网络判定
# ---------------------------------------------------------------------------

def _offset_unix_minus_mono(recs: Sequence[Rec]) -> Optional[float]:
    vals = sorted(r.ts_unix - r.ts_mono for r in recs
                  if _is_finite_num(r.ts_unix) and _is_finite_num(r.ts_mono))
    if not vals:
        return None
    return vals[len(vals) // 2]


def _judge_network(spec: RegistryEntry, tid: str, dev_ev: List[str],
                   dev_hbs: Sequence[Rec],
                   network_evidence: Sequence[NetworkEvidence],
                   manifest: Optional[RunManifest],
                   *, win, qual_conn, coverages, active, checks, detail) -> None:
    cov = coverages.get(tid)
    rows = [n for n in network_evidence if n.terminal_id == tid]

    # 电脑端：不强制独立网络佐证（按心跳 network_kind 判定 lan/wifi）；
    # 若提供了证明则同样执行关联与覆盖校验。
    if spec.expected_kind != "mobile" and not rows:
        hb_kinds0 = sorted({(h.network_kind or "unknown") for h in dev_hbs})
        if not hb_kinds0 or hb_kinds0 == ["unknown"]:
            checks.append(_blocked(
                f"A2.{tid}.network", "电脑走 lan/wifi 且已标注",
                [f"电脑端心跳 network_kind 为 unknown（{hb_kinds0}），无法确认 lan/wifi"],
                dev_ev))
        elif set(hb_kinds0) <= {"lan", "wifi"}:
            checks.append(_mk(f"A2.{tid}.network", True, "电脑走 lan/wifi 且已标注",
                              {"heartbeat_kinds": hb_kinds0}, evidence=dev_ev))
        elif "unknown" in hb_kinds0:
            checks.append(_blocked(
                f"A2.{tid}.network", "电脑走 lan/wifi 且已标注",
                [f"电脑端 network_kind 含 unknown（{hb_kinds0}），证据不足"], dev_ev))
        else:
            checks.append(_mk(f"A2.{tid}.network", False, "电脑走 lan/wifi 且已标注",
                              {"heartbeat_kinds": hb_kinds0}, evidence=dev_ev,
                              notes=["电脑端心跳 network_kind 不是 lan/wifi"]))
        return

    # 关联层：与运行清单 / 连接归属不匹配 → 违规（不选边）
    foreign: List[Dict[str, Any]] = []
    valid_methods: List[NetworkEvidence] = []
    conn_ids = {r.connection_id for r in active
                if r.terminal_id == tid and r.connection_id}
    for n in rows:
        mm = _assoc_mismatches(n, manifest, require=(
            "schema_revision", "run_id", "candidate_sha", "scenario",
            "gateway_clock_id")) if manifest is not None else ["run_manifest_missing"]
        if n.connection_id is None or n.connection_id not in conn_ids:
            mm = list(mm) + ["connection_id"]
        if mm:
            foreign.append({"line": n.line, "reason": ",".join(mm),
                            "connection_id": n.connection_id})
            continue
        if n.valid_method and n.evidence_ref:
            valid_methods.append(n)

    # 合格窗口对应的连接（有 best 用 best 的连接；否则用最长区间连接）
    target_conn = qual_conn
    if target_conn is None and cov is not None and cov.intervals:
        target_conn = max(cov.intervals, key=lambda x: x.duration).connection_id

    # 心跳层面的网络类型观察
    hb_kinds = sorted({(h.network_kind or "unknown") for h in dev_hbs})

    if foreign:
        checks.append(_mk(
            f"A2.{tid}.network", False,
            "网络证明匹配本轮运行与对应连接，且独立佐证覆盖合格区间",
            {"foreign_evidence": foreign[:10], "heartbeat_kinds": hb_kinds},
            evidence=dev_ev,
            notes=["网络证明与运行清单或 connection_id 不匹配（跨批次/跨连接引用禁止）"]))
        return

    if not valid_methods:
        if rows:
            note = ["仅有客户端自填/不可成立的网络佐证（需 operator_photo 或 gateway_ip_observation）"]
        else:
            note = ["缺少网络佐证记录"]
        checks.append(_blocked(
            f"A2.{tid}.network",
            "网络证明匹配本轮运行与对应连接，且独立佐证覆盖合格区间",
            note, dev_ev))
        return

    if spec.expected_kind == "mobile":
        if "wifi" in hb_kinds or "lan" in hb_kinds:
            checks.append(_mk(
                f"A2.{tid}.network", False,
                "手机走蜂窝 cellular，且网络有独立佐证",
                {"heartbeat_kinds": hb_kinds}, evidence=dev_ev,
                notes=["手机端心跳出现 Wi-Fi/局域网网络，未覆盖蜂窝场景"]))
            return
        if "cellular" not in hb_kinds:
            checks.append(_blocked(
                f"A2.{tid}.network", "手机走蜂窝 cellular，且网络有独立佐证",
                [f"心跳 network_kind 未出现 cellular（{hb_kinds}）"], dev_ev))
            return

    # 覆盖判定：必须匹配合格窗口的 connection_id 并覆盖其墙钟区间
    matched_conn = [n for n in valid_methods if n.connection_id == target_conn]
    if target_conn is None or not matched_conn:
        checks.append(_mk(
            f"A2.{tid}.network", False,
            "网络证明匹配本轮运行与对应连接，且独立佐证覆盖合格区间",
            {"target_conn": target_conn, "evidence_conns":
             sorted({n.connection_id for n in valid_methods})},
            evidence=dev_ev,
            notes=["没有与合格区间 connection_id 对应的网络佐证（不能用其他连接证明顶替）"]))
        return

    # 计算该连接墙钟偏移与窗口
    conn_recs = [r for r in active
                 if r.terminal_id == tid and r.connection_id == target_conn]
    off = _offset_unix_minus_mono(conn_recs)
    target_iv = None
    if cov is not None:
        cands = [iv for iv in cov.intervals if iv.connection_id == target_conn]
        if win is not None:
            cands = [iv for iv in cands
                     if iv.start <= win[0] + 1e-9 and iv.end >= win[1] - 1e-9]
        if cands:
            target_iv = max(cands, key=lambda x: x.duration)
    if target_iv is None or off is None:
        checks.append(_blocked(
            f"A2.{tid}.network", "网络证明覆盖该连接的合格观看区间",
            ["无对应连接的合格区间或无墙钟偏移可算"], dev_ev))
        return
    w_from = target_iv.start + off
    w_to = target_iv.end + off

    covering = []
    not_covering = []
    for n in matched_conn:
        if n.verified_from_unix is None or n.verified_to_unix is None:
            not_covering.append({"line": n.line, "reason": "缺少有效期限"})
            continue
        if float(n.verified_from_unix) <= w_from + 1e-6 and \
                float(n.verified_to_unix) >= w_to - 1e-6:
            covering.append(n)
        else:
            not_covering.append({"line": n.line, "reason": "validity_not_covering",
                                 "from": n.verified_from_unix, "to": n.verified_to_unix})

    if not covering:
        checks.append(_mk(
            f"A2.{tid}.network", False,
            "网络证明匹配本轮运行与对应连接，且独立佐证覆盖合格区间",
            {"window_unix": [round(w_from, 3), round(w_to, 3)],
             "not_covering": not_covering[:10]},
            evidence=dev_ev,
            notes=["网络佐证有效期未覆盖该连接的合格观看区间"]))
        return

    kinds_set = sorted({n.network_kind for n in covering})
    if spec.expected_kind == "mobile":
        if len(kinds_set) > 1:
            checks.append(_blocked(
                f"A2.{tid}.network", "手机走蜂窝 cellular，且网络有独立佐证",
                [f"同连接存在多份冲突网络证明（{kinds_set}），不得任选一条"],
                dev_ev))
            return
        if "cellular" not in kinds_set:
            checks.append(_mk(
                f"A2.{tid}.network", False,
                "手机走蜂窝 cellular，且网络有独立佐证",
                {"covering_kinds": kinds_set}, evidence=dev_ev,
                notes=["覆盖合格区间的网络佐证不是 cellular"]))
            return
    else:
        if len(kinds_set) > 1:
            checks.append(_blocked(
                f"A2.{tid}.network", "电脑走 lan/wifi，且网络有独立佐证",
                [f"同连接存在多份冲突网络证明（{kinds_set}）"], dev_ev))
            return
        if not (set(kinds_set) & {"lan", "wifi"}):
            checks.append(_mk(
                f"A2.{tid}.network", False,
                "电脑走 lan/wifi，且网络有独立佐证",
                {"covering_kinds": kinds_set}, evidence=dev_ev,
                notes=["电脑端网络佐证类型不合法"]))
            return

    detail.setdefault("network", {})[tid] = {
        "target_conn": target_conn,
        "window_unix": [round(w_from, 3), round(w_to, 3)],
        "covering_refs": sorted({str(n.evidence_ref) for n in covering}),
        "methods": sorted({n.method for n in covering}),
        "kinds": kinds_set,
    }
    checks.append(_mk(
        f"A2.{tid}.network", True,
        "网络证明匹配本轮运行与对应连接，且独立佐证覆盖合格区间",
        {"conn": target_conn, "window_unix": [round(w_from, 3), round(w_to, 3)],
         "kinds": kinds_set,
         "evidence_refs": sorted({str(n.evidence_ref) for n in covering})},
        evidence=dev_ev + sorted({str(n.evidence_ref) for n in covering})))


# ---------------------------------------------------------------------------
# 延迟与离线导入判定
# ---------------------------------------------------------------------------

def _judge_latency(spec: RegistryEntry, tid: str, dev_ev: List[str],
                   dev_recs: Sequence[Rec], latency_all: Sequence[Rec],
                   imports: Sequence[ImportRow], manifest: Optional[RunManifest],
                   declared: Dict[str, Any], *, coverages, win, qual_conn,
                   gates: Dict[str, Any], checks: List[Check], detail,
                   import_analysis: Optional[Dict[str, Any]] = None) -> None:
    g = gates
    cov = coverages.get(tid)

    # 1) 固定测量路径
    path = None
    if manifest is not None and manifest.latency_path:
        path = manifest.latency_path.get(tid)
    if path is None and isinstance(declared.get("latency_path"), dict):
        path = declared["latency_path"].get(tid)
    if path is None:
        checks.append(_blocked(
            f"A2.{tid}.latency_path",
            "运行前固定每端测量路径（calibrated_clock 或 same_screen_import）",
            ["运行清单未固定该端延迟测量路径"], dev_ev))
    elif path not in LATENCY_PATHS:
        checks.append(_mk(
            f"A2.{tid}.latency_path", False,
            "运行前固定每端测量路径（calibrated_clock 或 same_screen_import）",
            {"path": path}, evidence=dev_ev,
            notes=[f"latency_path={path!r} 非法"]))
    else:
        checks.append(_mk(
            f"A2.{tid}.latency_path", True,
            "运行前固定每端测量路径", {"path": path}, evidence=dev_ev))

    # 合格窗口与目标连接
    target_conn = qual_conn
    if target_conn is None and cov is not None and cov.intervals:
        target_conn = max(cov.intervals, key=lambda x: x.duration).connection_id

    lat = {
        "path": path,
        "window": [round(win[0], 3), round(win[1], 3)] if win else None,
        "qualified_connection": target_conn,
        "auto": {"total": 0, "valid": 0, "invalid": 0, "out_of_window": 0,
                 "duplicate": 0, "wrong_basis": 0, "wrong_connection": 0},
        "import": {"rows": 0, "valid_bound": 0, "excluded": 0,
                   "reasons": {}, "batches": []},
        "valid_unique_in_window": 0,
        "out_of_window": 0, "duplicate_source_seq": 0,
        "p95_ms": None, "limit_ms": None,
        "display_fps": None, "stall_count": 0, "stall_ms": 0.0,
    }
    detail.setdefault("latency", {})[tid] = lat

    # 2) 汇总自动样本（保留两份原始记录：无论选哪条路都统计）
    samples = [r for r in latency_all if r.terminal_id == tid]
    lat["auto"]["total"] = len(samples)

    # 2a) 离线导入：原始统计与校验（无论路径都用同一函数，保留原始信息）
    imp = _evaluate_imports(tid, imports, dev_recs, samples, manifest,
                            target_conn=target_conn, win=win,
                            analysis=import_analysis)
    lat["import"] = {k: imp.get(k, 0) for k in
                     ("rows", "sample_rows", "summary_rows", "valid_bound",
                      "excluded", "reasons", "batches", "bound_by_conn",
                      "valid_batch_ids", "integrity_violations")}
    for v in imp.get("integrity_violations", []):
        detail.setdefault("_import_binding_violations", []).append(v)

    # 3) 按固定路径选值
    chosen: List[Tuple[float, float, int, str]] = []  # (value, error, seq, src)
    if path == "calibrated_clock":
        seen_seq: Set[int] = set()
        for r in samples:
            if r.connection_id != target_conn:
                lat["auto"]["wrong_connection"] += 1
                continue
            if r.e2e_latency_ms is None or r.e2e_latency_ms < 0:
                lat["auto"]["invalid"] += 1
                continue
            if r.e2e_basis != "calibrated_clock":
                lat["auto"]["wrong_basis"] += 1
                continue
            if r.e2e_error_ms is None or r.e2e_error_ms < 0:
                lat["auto"]["invalid"] += 1
                continue
            if r.visible is not True or r.frame_fresh is not True:
                lat["auto"]["invalid"] += 1
                continue
            if r.source_frame_seq is None or r.source_frame_seq < 0:
                lat["auto"]["invalid"] += 1
                continue
            if win is not None and not (win[0] - 1e-9 <= (r.ts_mono or -1e30)
                                        <= win[1] + 1e-9):
                lat["auto"]["out_of_window"] += 1
                continue
            if r.source_frame_seq in seen_seq:
                lat["auto"]["duplicate"] += 1
                continue
            seen_seq.add(r.source_frame_seq)
            lat["auto"]["valid"] += 1
            chosen.append((float(r.e2e_latency_ms), float(r.e2e_error_ms),
                           int(r.source_frame_seq), f"{r.file}:{r.line}"))
        valid_n = len(chosen)
        lat["valid_unique_in_window"] = valid_n
    elif path == "same_screen_import":
        # 用离线导入绑定到同连接真实显示的源帧；自动 e2e 即使存在也不计分
        for item in imp["bound"]:
            chosen.append((item["e2e_latency_ms"], item["e2e_error_ms"],
                           item["source_frame_seq"], item["where"]))
        # 同源帧跨批次只计一次（值不同已由导入评估标记冲突并排除）
        uniq: Dict[int, Tuple[float, float, int, str]] = {}
        for it in chosen:
            uniq.setdefault(it[2], it)
        chosen = list(uniq.values())
        lat["valid_unique_in_window"] = len(chosen)
    else:
        lat["valid_unique_in_window"] = 0
        lat["auto"]["valid"] = 0

    # R1 兼容诊断字段（不参与判定）
    lat["out_of_window"] = lat["auto"]["out_of_window"]
    lat["duplicate_source_seq"] = lat["auto"]["duplicate"]

    # 4) 样本数量门控
    total_samples_avail = len(samples) + lat["import"]["rows"]
    if path in LATENCY_PATHS:
        if total_samples_avail == 0:
            checks.append(_blocked(
                f"A2.{tid}.latency_samples",
                f"合格窗口内 >= {g['latency_samples_per_device']} 个不同源帧的有效延迟样本",
                ["缺少延迟样本与离线导入记录"], dev_ev))
        else:
            n = len(chosen)
            enough = n >= g["latency_samples_per_device"]
            checks.append(_mk(
                f"A2.{tid}.latency_samples", enough,
                f"合格窗口内 >= {g['latency_samples_per_device']} 个不同源帧的有效延迟样本",
                {"path": path, "valid_unique_in_window": n,
                 "auto": dict(lat["auto"]),
                 "import_excluded": lat["import"]["excluded"],
                 "import_reasons": lat["import"]["reasons"]},
                evidence=dev_ev,
                numerator=n, denominator=g["latency_samples_per_device"],
                notes=[] if enough else
                [f"有效唯一样本 {n} 个，不足 {g['latency_samples_per_device']} 个"]))
    # 样本缺失时不额外产生 p95 检查（旧口径：R1 测试对 0 样本断言 latency_p95 BLOCKED）
    if len(chosen) == 0:
        if path in LATENCY_PATHS:
            checks.append(_blocked(
                f"A2.{tid}.latency_p95",
                "端到端延迟 P95 达标（三界：上界达标才 PASS）",
                ["无有效延迟样本"], dev_ev))
        return

    # 5) 三界误差 P95
    vals = [c[0] for c in chosen]
    errs = [c[1] for c in chosen]
    limit = (g["latency_p95_cellular_ms"] if spec.expected_kind == "mobile"
             else g["latency_p95_lan_ms"])
    res = error_bound_p95(vals, errs, limit)
    lat["p95_ms"] = res
    lat["limit_ms"] = limit
    st = res["status"]
    if st == "PASS":
        checks.append(_mk(
            f"A2.{tid}.latency_p95", True,
            f"端到端延迟 P95 <= {limit} ms（上界达标才通过）",
            {"path": path, "p95_lower_ms": res["lower"], "p95_ms": res["mid"],
             "p95_upper_ms": res["upper"], "n": len(vals), "limit_ms": limit},
            evidence=dev_ev, numerator=len(vals)))
    elif st == "FAIL":
        checks.append(_mk(
            f"A2.{tid}.latency_p95", False,
            f"端到端延迟 P95 <= {limit} ms（上界达标才通过）",
            {"path": path, "p95_lower_ms": res["lower"], "p95_ms": res["mid"],
             "p95_upper_ms": res["upper"], "n": len(vals), "limit_ms": limit},
            evidence=dev_ev, numerator=len(vals),
            notes=[f"下界 P95 {res['lower']:.6f} ms 已超过 {limit} ms"]))
    else:
        checks.append(Check(
            f"A2.{tid}.latency_p95", "BLOCKED",
            f"端到端延迟 P95 <= {limit} ms（上界达标才通过）",
            {"path": path, "p95_lower_ms": res["lower"], "p95_ms": res["mid"],
             "p95_upper_ms": res["upper"], "n": len(vals), "limit_ms": limit},
            evidence=dev_ev,
            notes=["P95 误差下界与上界跨过门槛，临界无法确认，不判 PASS"]))

    lat["valid_frame_ids"] = sorted({int(c[2]) for c in chosen})

    # 6) 实际显示 FPS / 卡顿（报告）
    hbs = [h for h in dev_recs if h.event == "playback_heartbeat"]
    pts = [h for h in hbs if _is_finite_num(h.ts_mono)
           and h.displayed_frames is not None]
    fps = None
    if len(pts) >= 2 and float(pts[-1].ts_mono) > float(pts[0].ts_mono):  # type: ignore[arg-type]
        fps = (pts[-1].displayed_frames - pts[0].displayed_frames) / (  # type: ignore[operator]
            float(pts[-1].ts_mono) - float(pts[0].ts_mono))  # type: ignore[arg-type]
    ends = [e for e in dev_recs if e.event == "session_end"]
    lat["display_fps"] = fps
    lat["stall_count"] = sum((e.stall_count or 0) for e in ends)
    lat["stall_ms"] = sum((e.stall_ms or 0.0) for e in ends)


def _raw_num_ok(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _canonical_import_digest(sample_rows: Sequence[ImportRow]) -> str:
    """Rebuild the frozen canonical sample array from raw log rows and SHA-256 it.

    Field order in each object is fixed by the contract, numbers keep the exact JSON
    integer/float type that was persisted, and rows stay in file order (never sorted
    by frame sequence, so reordering is detectable).
    """
    samples = []
    for r in sample_rows:
        raw = r.raw if isinstance(r.raw, dict) else {}
        samples.append({
            "source_frame_seq": raw.get("source_frame_seq"),
            "e2e_latency_ms": raw.get("e2e_latency_ms"),
            "e2e_error_ms": raw.get("e2e_error_ms"),
            "frame_ref": raw.get("frame_ref"),
            "method": raw.get("method"),
        })
    canonical = json.dumps(samples, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _import_assoc_mismatches(obj: Any, man: Optional[RunManifest]) -> List[str]:
    if man is None:
        return ["run_manifest_missing"]
    out = []
    for f in ("schema_revision", "run_id", "candidate_sha", "scenario",
              "gateway_clock_id"):
        ov = getattr(obj, f, None)
        mv = getattr(man, f, None)
        if f == "candidate_sha":
            if not (isinstance(ov, str) and isinstance(mv, str)
                    and len(ov) == 40 and ov == mv):
                out.append(f)
        elif ov != mv:
            out.append(f)
    return out


def _import_assoc_equal(a: Any, b: Any) -> List[str]:
    out = []
    for f in IMPORT_ASSOC_FIELDS:
        if getattr(a, f, None) != getattr(b, f, None):
            out.append(f)
    return out


def _validate_import_block(rows: Sequence[ImportRow], summary: ImportRow,
                           manifest: Optional[RunManifest],
                           known_terminals: Optional[Set[str]]
                           ) -> Tuple[Dict[str, Any], List[ImportRow]]:
    """Validate one contiguous sample block plus its closing summary row.

    Returns (entry, valid_rows_if_ok). Any single defect invalidates the whole batch.
    """
    reasons: Dict[str, int] = {}

    def bump(code: str, n: int = 1):
        reasons[code] = reasons.get(code, 0) + n

    raw_s = summary.raw if isinstance(summary.raw, dict) else {}
    tid = summary.terminal_id or (rows[0].terminal_id if rows else "") or ""
    bid = summary.batch_id or (rows[0].batch_id if rows else "") or ""
    first_line = min([r.line for r in rows] + [summary.line])
    last_line = max([r.line for r in rows] + [summary.line])

    # ---- summary row ----
    if summary.type_errors:
        bump("type_error")
    for f in _import_assoc_mismatches(summary, manifest):
        bump(f"association_mismatch:{f}")
    if not isinstance(summary.batch_id, str) or not IMPORT_BATCH_ID_RE.match(summary.batch_id):
        bump("bad_batch_id")
    if summary.terminal_id is None:
        bump("association_mismatch:terminal_id")
    elif known_terminals is not None and summary.terminal_id not in known_terminals:
        bump("unknown_import_terminal")
    if summary.connection_id is None:
        bump("association_mismatch:connection_id")
    if not isinstance(summary.method, str) or summary.method not in IMPORT_METHODS:
        bump("invalid_method")
    if not isinstance(raw_s.get("evidence_ref"), str) or not raw_s.get("evidence_ref", "").strip():
        bump("missing_evidence_ref")
    n_decl = summary.summary_samples
    if type(n_decl) is not int or n_decl <= 0:
        bump("bad_summary_samples")
    sdig = raw_s.get("batch_digest")
    if not isinstance(sdig, str) or not SHA256_HEX_RE.match(sdig):
        bump("missing_or_bad_digest")
    if not isinstance(raw_s.get("operator"), str) or not raw_s.get("operator", "").strip():
        bump("missing_operator")
    if "verified_unix" in raw_s and not _raw_num_ok(raw_s.get("verified_unix")):
        bump("bad_verified_unix")

    # ---- per sample row ----
    unique_frames: Set[int] = set()
    row_digests: Set[str] = set()
    duplicates = 0
    for r in rows:
        raw = r.raw if isinstance(r.raw, dict) else {}
        if r.type_errors:
            bump("type_error")
        for f in _import_assoc_mismatches(r, manifest):
            bump(f"association_mismatch:{f}")
        for f in IMPORT_ASSOC_FIELDS:
            val = getattr(r, f, None)
            if val is None or val == "":
                bump(f"missing_association:{f}")
        if not isinstance(r.batch_id, str) or not IMPORT_BATCH_ID_RE.match(r.batch_id):
            bump("bad_batch_id")
        if r.terminal_id is None:
            bump("association_mismatch:terminal_id")
        elif known_terminals is not None and r.terminal_id not in known_terminals:
            bump("unknown_import_terminal")
        if r.connection_id is None:
            bump("association_mismatch:connection_id")

        # exact association must match the closing summary row
        for f in _import_assoc_equal(r, summary):
            bump(f"association_mismatch:{f}")

        # source frame sequence: strict non-negative integer, unique inside batch
        if type(r.source_frame_seq) is not int or r.source_frame_seq < 0:
            bump("bad_source_frame_seq")
        else:
            if r.source_frame_seq in unique_frames:
                duplicates += 1
                bump("duplicate_source_frame")
            unique_frames.add(r.source_frame_seq)

        # numeric measurements: presence, strict type, finite and non-negative.
        raw_lat = raw.get("e2e_latency_ms", _MISSING_FIELD)
        if raw_lat is _MISSING_FIELD or raw_lat is None:
            bump("missing_or_invalid_value")
        elif not _raw_num_ok(raw_lat) or float(raw_lat) < 0:
            bump("bad_e2e_latency_ms")
        raw_err = raw.get("e2e_error_ms", _MISSING_FIELD)
        if raw_err is _MISSING_FIELD or raw_err is None:
            bump("missing_error_basis")
        elif not _raw_num_ok(raw_err) or float(raw_err) < 0:
            bump("bad_e2e_error_ms")

        if not isinstance(raw.get("frame_ref"), str) or not raw.get("frame_ref", "").strip():
            bump("missing_frame_ref")
        if not isinstance(raw.get("evidence_ref"), str) or not raw.get("evidence_ref", "").strip():
            bump("missing_evidence_ref")
        if raw.get("evidence_ref") != raw_s.get("evidence_ref"):
            bump("batch_metadata_mismatch:evidence_ref")
        if "operator" in raw and raw.get("operator") != raw_s.get("operator"):
            bump("batch_metadata_mismatch:operator")
        if "verified_unix" in raw and raw.get("verified_unix") != raw_s.get("verified_unix"):
            bump("batch_metadata_mismatch:verified_unix")

        rmethod = raw.get("method")
        if not isinstance(rmethod, str) or rmethod not in IMPORT_METHODS:
            bump("invalid_method")
        rbm = raw.get("batch_method")
        if rbm is not None and not isinstance(rbm, str):
            bump("invalid_batch_method")
        elif isinstance(rbm, str) and isinstance(summary.method, str) and rbm != summary.method:
            bump("batch_method_mismatch")

        basis = raw.get("e2e_basis")
        if basis is not None and basis != "same_screen_import":
            bump("invalid_e2e_basis")

        rdig = raw.get("batch_digest")
        if not isinstance(rdig, str) or not SHA256_HEX_RE.match(rdig):
            bump("missing_or_bad_digest")
        else:
            row_digests.add(rdig)

        bs = r.batch_total
        if type(bs) is not int or bs < 0:
            bump("bad_batch_size")
        elif type(n_decl) is int and bs != n_decl:
            bump("batch_size_mismatch")
            bump("incomplete_batch")

    # ---- counts: summary.samples == row count == unique frame count == row batch_size ----
    n_rows = len(rows)
    n_unique = len(unique_frames)
    if type(n_decl) is int:
        if n_rows != n_decl:
            bump("incomplete_batch")
            bump("count_mismatch")
        if n_unique != n_decl:
            bump("count_mismatch")
        if duplicates:
            bump("count_mismatch")
        for r in rows:
            if type(r.batch_total) is int and r.batch_total != n_rows:
                # already recorded per row, ensure the incomplete marker exists
                if "incomplete_batch" not in reasons:
                    bump("incomplete_batch")

    # ---- digest: all rows + summary must carry one value equal to recomputation ----
    if len(row_digests) > 1:
        bump("digest_mismatch")
    if isinstance(sdig, str) and row_digests and (
            len(row_digests) > 1 or next(iter(row_digests)) != sdig):
        bump("digest_mismatch")
    try:
        recomputed = _canonical_import_digest(rows)
    except Exception:
        recomputed = None
        bump("digest_recompute_failed")
    if isinstance(sdig, str) and recomputed is not None and recomputed != sdig:
        bump("digest_mismatch")

    status = "ok"
    if reasons:
        conflict_codes = ("duplicate_batch", "summary_batch_mismatch",
                          "summary_without_samples", "summary_before_rows")
        if any(c in reasons for c in conflict_codes):
            status = "conflict"
        elif "incomplete_batch" in reasons:
            status = "incomplete"
        else:
            status = "invalid"
    entry: Dict[str, Any] = {
        "batch_id": bid, "terminal_id": tid, "rows": n_rows,
        "unique_frames": n_unique, "total_declared": n_decl,
        "digest": sdig if isinstance(sdig, str) else None,
        "status": status, "reasons": reasons,
        "lines": [first_line, last_line],
    }
    return entry, (list(rows) if status == "ok" else [])


def _analyze_import_blocks(imports: Sequence[ImportRow],
                           manifest: Optional[RunManifest],
                           known_terminals: Optional[Set[str]] = None
                           ) -> Dict[str, Any]:
    """Validate the import log as ordered batch blocks (global, terminal-independent).

    Returns invalid batch entries, valid rows per terminal, and a violations list so
    a bad batch can never be hidden by other good batches.
    """
    batches_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    valid_rows_by_tid: Dict[str, List[ImportRow]] = {}
    violations: List[Dict[str, Any]] = []
    closed_or_tainted: Set[str] = set()
    seen_open_ids: Set[str] = set()

    def record_entry(entry: Dict[str, Any]):
        tid = entry.get("terminal_id") or "(unknown)"
        batches_by_tid.setdefault(tid, []).append(entry)
        if entry["status"] != "ok":
            violations.append({
                "terminal_id": tid, "batch_id": entry.get("batch_id") or "",
                "codes": sorted(entry.get("reasons", {}).keys()),
                "lines": entry.get("lines", []),
                "stage": entry.get("stage", "block"),
            })

    def incomplete_entry(block: Dict[str, Any], code: str,
                         extra_reason: Optional[str] = None) -> Dict[str, Any]:
        brows = block["rows"]
        bid = block.get("batch_id") or ""
        first = min([r.line for r in brows] + ([block["start_line"]] if block.get("start_line") else []))
        last = max([r.line for r in brows] + ([block["start_line"]] if block.get("start_line") else []))
        reasons = {"incomplete_batch": max(len(brows), 1), code: max(len(brows), 1)}
        if extra_reason:
            reasons[extra_reason] = reasons.get(extra_reason, 0) + 1
        tid = next((r.terminal_id for r in brows if r.terminal_id), "") or ""
        entry = {
            "batch_id": bid, "terminal_id": tid,
            "rows": len(brows),
            "unique_frames": len({r.source_frame_seq for r in brows
                                  if type(r.source_frame_seq) is int}),
            "total_declared": block.get("declared"),
            "digest": block.get("digest"),
            "status": "incomplete", "reasons": reasons,
            "lines": [first, last], "stage": "structure",
        }
        if block.get("tainted") or bid in closed_or_tainted:
            entry["status"] = "conflict"
            entry["reasons"]["duplicate_batch"] = 1
        return entry

    open_block: Optional[Dict[str, Any]] = None
    for r in imports:
        if r.is_summary:
            if open_block is None:
                entry = {
                    "batch_id": r.batch_id or "",
                    "terminal_id": r.terminal_id or "",
                    "rows": 0, "unique_frames": 0,
                    "total_declared": r.summary_samples,
                    "digest": (r.raw or {}).get("batch_digest") if isinstance(r.raw, dict) else None,
                    "status": "conflict",
                    "reasons": {"summary_without_samples": 1, "conflict_batch": 1},
                    "lines": [r.line, r.line], "stage": "structure",
                }
                if r.batch_id:
                    closed_or_tainted.add(r.batch_id)
                record_entry(entry)
                continue
            if r.batch_id != open_block.get("batch_id"):
                # A summary for another batch arrived while this block was open:
                # close the open block as incomplete and reject the stray summary.
                ent = incomplete_entry(open_block, "summary_batch_mismatch")
                ent["status"] = "conflict"
                ent["reasons"]["summary_batch_mismatch"] = 1
                record_entry(ent)
                if open_block.get("batch_id"):
                    closed_or_tainted.add(open_block["batch_id"])
                stray = {
                    "batch_id": r.batch_id or "",
                    "terminal_id": r.terminal_id or "",
                    "rows": 0, "unique_frames": 0,
                    "total_declared": r.summary_samples,
                    "digest": (r.raw or {}).get("batch_digest") if isinstance(r.raw, dict) else None,
                    "status": "conflict",
                    "reasons": {"summary_batch_mismatch": 1, "conflict_batch": 1},
                    "lines": [r.line, r.line], "stage": "structure",
                }
                if r.batch_id:
                    closed_or_tainted.add(r.batch_id)
                record_entry(stray)
                open_block = None
                continue
            rows = list(open_block["rows"])
            entry, valid_rows = _validate_import_block(rows, r, manifest, known_terminals)
            if open_block.get("tainted") or (r.batch_id in closed_or_tainted and entry["status"] == "ok"):
                entry["status"] = "conflict" if entry["reasons"] else "conflict"
                entry["reasons"]["duplicate_batch"] = entry["reasons"].get("duplicate_batch", 0) + 1
                valid_rows = []
            if entry["status"] == "ok":
                tid = entry["terminal_id"] or ""
                valid_rows_by_tid.setdefault(tid, []).extend(valid_rows)
                closed_or_tainted.add(entry["batch_id"])
            else:
                if entry.get("batch_id"):
                    closed_or_tainted.add(entry["batch_id"])
                record_entry(entry)
            if entry["status"] == "ok":
                tid = entry["terminal_id"] or ""
                batches_by_tid.setdefault(tid, []).append(entry)
            open_block = None
            continue

        if r.is_sample:
            if not r.batch_id:
                entry = {
                    "batch_id": "", "terminal_id": r.terminal_id or "",
                    "rows": 1, "unique_frames": 0, "total_declared": None,
                    "digest": None, "status": "invalid",
                    "reasons": {"missing_batch_id": 1},
                    "lines": [r.line, r.line], "stage": "structure",
                }
                record_entry(entry)
                continue
            if open_block is None:
                tainted = r.batch_id in closed_or_tainted
                open_block = {"batch_id": r.batch_id, "rows": [r],
                              "start_line": r.line, "tainted": tainted}
            elif r.batch_id == open_block["batch_id"]:
                open_block["rows"].append(r)
                if r.batch_id in closed_or_tainted:
                    open_block["tainted"] = True
            else:
                # previous block never got its closing summary: incomplete + tainted
                ent = incomplete_entry(open_block, "missing_batch_summary")
                record_entry(ent)
                if open_block.get("batch_id"):
                    closed_or_tainted.add(open_block["batch_id"])
                tainted = r.batch_id in closed_or_tainted
                open_block = {"batch_id": r.batch_id, "rows": [r],
                              "start_line": r.line, "tainted": tainted}
            continue

        # unknown event row inside import evidence: never silently ignored
        entry = {
            "batch_id": r.batch_id or "",
            "terminal_id": r.terminal_id or "",
            "rows": 1, "unique_frames": 0,
            "total_declared": None, "digest": None,
            "status": "invalid",
            "reasons": {"unknown_import_event": 1},
            "lines": [r.line, r.line], "stage": "structure",
        }
        record_entry(entry)

    if open_block is not None:
        ent = incomplete_entry(open_block, "missing_batch_summary")
        record_entry(ent)
        if open_block.get("batch_id"):
            closed_or_tainted.add(open_block["batch_id"])

    return {"batches_by_tid": batches_by_tid,
            "valid_rows_by_tid": valid_rows_by_tid,
            "violations": violations}


_MISSING_FIELD = object()


def _evaluate_imports(tid: str, imports: Sequence[ImportRow],
                      dev_recs: Sequence[Rec], samples: Sequence[Rec],
                      manifest: Optional[RunManifest], *, target_conn, win,
                      analysis: Optional[Dict[str, Any]] = None
                      ) -> Dict[str, Any]:
    """校验并绑定该终端的逐帧离线导入。返回统计与 bound 列表。"""
    out: Dict[str, Any] = {"rows": 0, "sample_rows": 0, "summary_rows": 0,
                           "valid_bound": 0, "excluded": 0,
                           "reasons": {}, "batches": [], "bound": [],
                           "bound_by_conn": {},
                           "integrity_violations": [],
                           "valid_batch_ids": []}

    def _bump(reason: str, n: int = 1):
        out["reasons"][reason] = out["reasons"].get(reason, 0) + n
        out["excluded"] += n

    rows = [r for r in imports if r.terminal_id == tid]
    out["rows"] = len(rows)
    if not rows and analysis is None:
        return out
    if analysis is None:
        analysis = _analyze_import_blocks(imports, manifest, None)
    if not rows:
        return out

    out["sample_rows"] = sum(1 for r in rows if r.is_sample)
    out["summary_rows"] = sum(1 for r in rows if r.is_summary)

    entries = list(analysis.get("batches_by_tid", {}).get(tid, []))
    out["batches"] = [dict(e) for e in entries]
    for e in entries:
        if e.get("status") != "ok":
            for code, cnt in (e.get("reasons") or {}).items():
                out["reasons"][code] = out["reasons"].get(code, 0) + int(cnt)
            out["excluded"] += max(int(e.get("rows", 0)), 1)
            out["integrity_violations"].append({
                "terminal_id": tid, "batch_id": e.get("batch_id") or "",
                "codes": sorted((e.get("reasons") or {}).keys()),
                "lines": e.get("lines", []), "stage": e.get("stage", "block"),
            })

    # 连接 -> 该连接 latency_sample 按 source_frame_seq 索引（真实显示记录）
    display_index: Dict[Tuple[str, int], Rec] = {}
    conn_ids = {r.connection_id for r in dev_recs if r.connection_id}
    for s in samples:
        if s.connection_id and s.source_frame_seq is not None:
            display_index[(s.connection_id, int(s.source_frame_seq))] = s

    valid_rows = list(analysis.get("valid_rows_by_tid", {}).get(tid, []))
    if not valid_rows:
        return out

    # Bind per batch: one unknown/out-of-window/not-visible frame invalidates the
    # entire batch, not just that row, so a partially valid batch cannot be counted.
    by_batch: Dict[str, List[ImportRow]] = {}
    for r in valid_rows:
        by_batch.setdefault(r.batch_id or "", []).append(r)

    bound_candidates: List[ImportRow] = []
    for bid, brows in by_batch.items():
        batch_bad: Dict[str, int] = {}
        for r in brows:
            conn = r.connection_id
            disp = display_index.get((conn or "", int(r.source_frame_seq)))  # type: ignore[arg-type]
            reason = None
            if disp is None:
                reason = "no_display_record"
            elif win is not None and (disp.ts_mono is None or not (
                    win[0] - 1e-9 <= float(disp.ts_mono) <= win[1] + 1e-9)):
                reason = "display_outside_window"
            elif disp.visible is not True or disp.frame_fresh is not True:
                reason = "display_not_valid"
            elif target_conn is not None and conn != target_conn:
                reason = "display_not_in_qualified_connection"
            if reason:
                batch_bad[reason] = batch_bad.get(reason, 0) + 1
        if batch_bad:
            for code, cnt in batch_bad.items():
                out["reasons"][code] = out["reasons"].get(code, 0) + cnt
            out["excluded"] += len(brows)
            out["integrity_violations"].append({
                "terminal_id": tid, "batch_id": bid or "",
                "codes": sorted(batch_bad.keys()),
                "lines": [brows[0].line, brows[-1].line], "stage": "binding",
            })
            for e in out["batches"]:
                if (e.get("batch_id") or "") == bid and e.get("status") == "ok":
                    e["status"] = "unbound"
                    e["reasons"] = dict(batch_bad)
            continue
        bound_candidates.extend(brows)

    # 同源帧跨批次只计一次；同帧不同值 -> 冲突并拒绝该帧（且构成违规）
    per_frame: Dict[int, ImportRow] = {}
    conflicts: Set[int] = set()
    for r in bound_candidates:
        key = int(r.source_frame_seq)  # type: ignore[arg-type]
        if key in per_frame:
            prev = per_frame[key]
            if (prev.e2e_latency_ms != r.e2e_latency_ms or
                    prev.e2e_error_ms != r.e2e_error_ms):
                conflicts.add(key)
                out["reasons"]["conflicting_frame_value"] = \
                    out["reasons"].get("conflicting_frame_value", 0) + 1
                out["integrity_violations"].append({
                    "terminal_id": tid,
                    "batch_id": r.batch_id or "",
                    "codes": ["conflicting_frame_value"],
                    "lines": [prev.line, r.line], "stage": "cross_batch",
                })
            continue
        per_frame[key] = r

    for key in conflicts:
        per_frame.pop(key, None)
        out["excluded"] += 1

    bound = []
    for key in sorted(per_frame):
        r = per_frame[key]
        bound.append({
            "source_frame_seq": key,
            "e2e_latency_ms": float(r.e2e_latency_ms),  # type: ignore[arg-type]
            "e2e_error_ms": float(r.e2e_error_ms),  # type: ignore[arg-type]
            "where": r.where(),
            "batch_id": r.batch_id,
            "frame_ref": r.frame_ref,
            "method": r.method,
            "evidence_ref": r.evidence_ref,
        })
    out["bound"] = bound
    out["valid_bound"] = len(bound)
    out["valid_batch_ids"] = sorted({r.batch_id for r in per_frame.values() if r.batch_id})
    by_conn: Dict[str, int] = {}
    for r in per_frame.values():
        by_conn[r.connection_id or ""] = by_conn.get(r.connection_id or "", 0) + 1
    out["bound_by_conn"] = by_conn
    return out


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _finish(checks: List[Check], detail: Dict[str, Any],
            declared: Dict[str, Any], environment_kind: str,
            active: Sequence[Rec], gates: Dict[str, Any]) -> A2Outcome:
    alg = _aggregate_status(checks)
    scenario_decl = declared.get("scenario")
    manifest = detail.get("manifest") or {}
    man_scenario = manifest.get("scenario")
    rec_scenarios = sorted({r.scenario for r in active if r.scenario})
    real_evidence = (environment_kind == "real" and man_scenario == "real"
                     and scenario_decl in (None, "real")
                     and rec_scenarios == ["real"])

    if alg == "PASS" and not real_evidence:
        status = "BLOCKED"
        detail["formal_note"] = (
            "模拟样例：算法预期通过；正式 A2 必须要求实机证据，模拟与实机不能混报")
    elif alg == "PASS" and real_evidence:
        status = "PASS"
        detail["formal_note"] = "实机证据满足 A2 门槛"
    else:
        status = alg
    detail["algorithm_verdict"] = alg
    detail["environment_kind"] = environment_kind
    detail["scenario_declared"] = scenario_decl
    detail["scenario_in_records"] = rec_scenarios
    detail["gates"] = gates
    return A2Outcome(status=status, algorithm_verdict=alg,
                     checks=checks, detail=detail)
