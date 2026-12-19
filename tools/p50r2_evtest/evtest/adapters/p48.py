"""Phase 4.8 证据的只读适配器。

约束：
  * 只读，不写项目仓库，不 import 仓库内任何模块；
  * 独立实现全部口径，不复用 tools/acceptance_check.py 或 benchmarks/*；
  * 原始日志是唯一复算输入，soak_summary.json 只用于事后交叉核对。

支持的原始证据：
  trace.csv                  每帧一行（frame_idx / ts_ms / wall_ts_ms / 各模块耗时）
  run/trigger_accounting.jsonl  触发阶段账本
  run/alerts.json            研判终态记录
  stats.log                  tegrastats 资源采样
  vision.log                 运行日志（含 [SUMMARY] 行）
  runtime_manifest.json      版本与配置
  soak_summary.json          自报摘要（仅交叉核对）
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# 与仓库 trace.csv 表头一致的列名；缺失列时对应指标标为不可评。
TRACE_COLUMNS = (
    "frame_idx", "ts_ms", "candidate_events", "candidate_on", "candidate_off",
    "raw_events", "filtered_events", "on_events", "off_events", "activity_pct",
    "event_ms", "det_action", "det_total_ms", "det_pre_ms", "det_infer_ms",
    "det_post_ms", "track_ms", "frame_total_ms", "det_count", "triggered",
    "eff_baf_window_ms", "baf_mode", "baf_kernel", "wall_ts_ms", "loop_idx",
    "is_loop_boundary", "preview_published", "preview_overwrites",
    "trigger_overwrites", "decode_fails", "roi_infers",
)

_SUMMARY_RE = re.compile(
    r"Frames\s*=\s*(\d+)\s*\|\s*Elapsed\s*=\s*([0-9.]+)\s*s", re.IGNORECASE)

_RAM_RE = re.compile(r"RAM\s+(\d+)/(\d+)MB")
_SWAP_RE = re.compile(r"SWAP\s+(\d+)/(\d+)MB")
_VDD_RE = re.compile(r"VDD_IN\s+(\d+)mW")
_CPU_TEMP_RE = re.compile(r"cpu@([0-9.]+)C")
_GPU_TEMP_RE = re.compile(r"gpu@([0-9.]+)C")
_GR3D_RE = re.compile(r"GR3D_FREQ\s+(\d+)%")


class EvidenceError(Exception):
    """证据缺失或格式不符。"""


def _f(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> Optional[int]:
    f = _f(v)
    return int(f) if f is not None else None


@dataclass
class P48Run:
    """一个 Phase 4.8 运行目录的只读视图。"""

    run_dir: Path
    run_id: str = ""
    trace_rows: List[Dict[str, str]] = field(default_factory=list)
    trigger_rows: List[Dict[str, Any]] = field(default_factory=list)
    alerts: List[Dict[str, Any]] = field(default_factory=list)
    stats_lines: List[str] = field(default_factory=list)
    vision_text: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)

    @property
    def path(self) -> str:
        return str(self.run_dir)


def load_run(run_dir: str, *, run_id: Optional[str] = None,
             read_trace: bool = True) -> P48Run:
    """只读加载一个运行目录。缺失文件记入 missing，不静默忽略。"""
    d = Path(run_dir)
    if not d.is_dir():
        raise EvidenceError(f"运行目录不存在: {run_dir}")
    run = P48Run(run_dir=d, run_id=run_id or d.name)

    trace = d / "trace.csv"
    if read_trace and trace.is_file():
        with trace.open("r", encoding="utf-8", newline="") as f:
            run.trace_rows = list(csv.DictReader(f))
    elif read_trace:
        run.missing.append("trace.csv")

    tj = d / "run" / "trigger_accounting.jsonl"
    if tj.is_file():
        for ln, line in enumerate(tj.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                run.trigger_rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise EvidenceError(f"{tj}:{ln} JSON 解析失败: {e}") from e
    else:
        run.missing.append("run/trigger_accounting.jsonl")

    aj = d / "run" / "alerts.json"
    if aj.is_file():
        try:
            data = json.loads(aj.read_text(encoding="utf-8", errors="ignore"))
            run.alerts = data if isinstance(data, list) else []
        except json.JSONDecodeError:
            run.missing.append("run/alerts.json(解析失败)")
    else:
        run.missing.append("run/alerts.json")

    sl = d / "stats.log"
    if sl.is_file():
        run.stats_lines = sl.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        run.missing.append("stats.log")

    vl = d / "vision.log"
    if vl.is_file():
        run.vision_text = vl.read_text(encoding="utf-8", errors="ignore")
    else:
        run.missing.append("vision.log")

    mf = d / "runtime_manifest.json"
    if mf.is_file():
        try:
            run.manifest = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            run.missing.append("runtime_manifest.json(解析失败)")
    else:
        run.missing.append("runtime_manifest.json")

    sm = d / "soak_summary.json"
    if sm.is_file():
        try:
            run.summary = json.loads(sm.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            run.missing.append("soak_summary.json(解析失败)")
    else:
        run.missing.append("soak_summary.json")

    return run


# --------------------------------------------------------------------------
# 帧时间轴
# --------------------------------------------------------------------------

def frame_timeline(run: P48Run, *, ts_field: str = "wall_ts_ms") -> Dict[str, Any]:
    """提取帧时间轴。

    帧率口径用 wall_ts_ms（真实单调墙钟）。ts_ms 是源时间轴（回放时为理想值），
    两者必须分列，不能混用。
    """
    rows = run.trace_rows
    wall = [_f(r.get("wall_ts_ms")) for r in rows]
    src = [_f(r.get("ts_ms")) for r in rows]
    seq = [_i(r.get("frame_idx")) for r in rows]

    wall_clean = [x for x in wall if x is not None]
    src_clean = [x for x in src if x is not None]
    seq_clean = [x for x in seq if x is not None]

    out: Dict[str, Any] = {
        "run_id": run.run_id,
        "run_dir": run.path,
        "frame_rows": len(rows),
        "wall_ts_count": len(wall_clean),
        "src_ts_count": len(src_clean),
        "seq_count": len(seq_clean),
        "ts_field_used": ts_field,
    }
    if not wall_clean:
        out["available"] = False
        out["reason"] = "trace.csv 无 wall_ts_ms 列或全为空"
        return out

    out["available"] = True
    out["wall_ts_ms"] = wall_clean
    out["src_ts_ms"] = src_clean
    out["seq"] = seq_clean

    # 序号完整性
    dup = 0
    non_mono = 0
    missing = 0
    seen = set()
    for i, s in enumerate(seq_clean):
        if s in seen:
            dup += 1
        seen.add(s)
        if i > 0:
            step = s - seq_clean[i - 1]
            if step < 0:
                non_mono += 1
            elif step > 1:
                missing += step - 1
    out["seq_integrity"] = {
        "duplicate": dup, "non_monotonic": non_mono, "missing_frames": missing,
        "min": min(seq_clean) if seq_clean else None,
        "max": max(seq_clean) if seq_clean else None,
    }

    # 时间戳倒退
    reg = 0
    max_back = 0.0
    for i in range(1, len(wall_clean)):
        d = wall_clean[i] - wall_clean[i - 1]
        if d < 0:
            reg += 1
            max_back = min(max_back, d)
    out["wall_regressions"] = {"count": reg, "max_backward_ms": round(max_back, 3)}

    # 循环边界
    lb = [_i(r.get("is_loop_boundary")) for r in rows]
    out["loop_boundaries"] = sum(1 for x in lb if x)
    loops = [_i(r.get("loop_idx")) for r in rows]
    loops_clean = [x for x in loops if x is not None]
    out["max_loop_idx"] = max(loops_clean) if loops_clean else None

    df = [_i(r.get("decode_fails")) for r in rows]
    df_clean = [x for x in df if x is not None]
    out["decode_fails_last"] = df_clean[-1] if df_clean else None
    out["decode_fails_max"] = max(df_clean) if df_clean else None
    return out


def module_timings(run: P48Run, *, warmup: int = 30) -> Dict[str, Any]:
    """各模块耗时列（毫秒）。只做提取与分位数，不做判定。

    口径：与冻结约定一致，模块耗时只用稳态段（去掉前 warmup 帧）。
    检测耗时只统计真正推理的帧（det_action != CACHE）。
    """
    from .. import numstat

    rows = run.trace_rows
    steady = rows[warmup:] if len(rows) > warmup else rows

    cols = {
        "event_ms": "event_module_ms",
        "det_total_ms": "detection_total_ms",
        "det_pre_ms": "detection_pre_ms",
        "det_infer_ms": "detection_infer_ms",
        "det_post_ms": "detection_post_ms",
        "track_ms": "tracking_ms",
        "frame_total_ms": "frame_total_ms",
    }
    out: Dict[str, Any] = {"warmup_frames": warmup, "steady_rows": len(steady)}
    for col, name in cols.items():
        vals = [_f(r.get(col)) for r in steady]
        vals = [v for v in vals if v is not None]
        if not vals:
            out[name] = {"n": 0, "p95": None, "available": False}
            continue
        st = numstat.summarize(vals)
        st["available"] = True
        out[name] = st
    # 检测只在 det_action 非 CACHE 时真正推理
    det_full = [_f(r.get("det_total_ms")) for r in steady
                if (r.get("det_action") or "").upper() != "CACHE"]
    det_full = [v for v in det_full if v is not None]
    out["detection_full_infer"] = (
        {**numstat.summarize(det_full), "available": True, "n": len(det_full)}
        if det_full else {"n": 0, "p95": None, "available": False})
    out["det_action_counts"] = _count_values(
        [r.get("det_action") for r in steady])
    out["roi_infers_last"] = _last_int(rows, "roi_infers")
    return out


def _count_values(vals) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in vals:
        k = str(v) if v is not None else "None"
        out[k] = out.get(k, 0) + 1
    return out


def _last_int(rows: List[Dict[str, str]], col: str) -> Optional[int]:
    for r in reversed(rows):
        v = _i(r.get(col))
        if v is not None:
            return v
    return None


def event_totals(run: P48Run, *, warmup: int = 30) -> Dict[str, Any]:
    """事件原始/过滤后累计（稳态段）。"""
    rows = run.trace_rows
    steady = rows[warmup:] if len(rows) > warmup else rows

    def total(rs, col):
        return sum(_f(r.get(col)) or 0.0 for r in rs)

    raw = total(steady, "raw_events")
    filt = total(steady, "filtered_events")
    return {
        "warmup_frames": warmup,
        "steady_rows": len(steady),
        "raw_total": raw,
        "filtered_total": filt,
        "pass_rate_pct": round(100.0 * filt / raw, 6) if raw > 0 else None,
    }


# --------------------------------------------------------------------------
# 触发对账（独立实现）
# --------------------------------------------------------------------------

TERMINAL_STAGES = ("vlm_succeeded", "vlm_failed", "overwritten")


def reconcile_triggers(run: P48Run) -> Dict[str, Any]:
    """独立触发对账。

    分母 = 到达 written 阶段的 (run_id, trigger_id) 集合。
    终态集合（succeeded / failed / overwritten）必须两两不交且并集等于分母，
    剩余部分为 incomplete_at_exit。
    """
    written: set = set()
    succeeded: set = set()
    failed: set = set()
    overwritten: set = set()
    claimed: set = set()
    evidence_written: set = set()
    write_failed: set = set()
    seen_non_wf: set = set()
    dup_terminal: List[Any] = []
    dup_stage: List[Any] = []
    seen_stage_attempt: set = set()
    attempt_ids: Dict[Any, set] = {}
    http_rows: List[Any] = []

    for r in run.trigger_rows:
        rid = str(r.get("run_id", "default"))
        try:
            tid = int(r.get("trigger_id", 0))
        except (TypeError, ValueError):
            tid = 0
        st = r.get("stage", "")
        key = (rid, tid)
        try:
            aid = int(r.get("attempt_id", 1) or 1)
        except (TypeError, ValueError):
            aid = 1

        if st == "write_failed":
            write_failed.add(key)
            continue
        seen_non_wf.add(key)
        attempt_ids.setdefault(key, set()).add(aid)
        if st == "http_sent":
            http_rows.append((rid, tid, aid))
        sk = (key, st, aid)
        if st != "claim" and sk in seen_stage_attempt:
            dup_stage.append((rid, tid, st, aid))
        seen_stage_attempt.add(sk)

        if st == "written":
            written.add(key)
        elif st == "claimed":
            claimed.add(key)
        elif st == "overwritten":
            if key in overwritten:
                dup_terminal.append(key)
            overwritten.add(key)
        elif st == "vlm_succeeded":
            if key in succeeded:
                dup_terminal.append(key)
            succeeded.add(key)
        elif st == "vlm_failed":
            if key in failed:
                dup_terminal.append(key)
            failed.add(key)
        elif st == "evidence_written":
            evidence_written.add(key)

    resolved = succeeded | failed | overwritten
    incomplete = sorted(written - resolved)
    overlaps = sorted((succeeded & failed) | (succeeded & overwritten) |
                      (failed & overwritten))
    unknown = sorted(seen_non_wf - written)
    union_ok = (resolved | set(incomplete)) == written and not overlaps
    unexplained = len(unknown) + len(overlaps) + len(dup_terminal) + len(dup_stage)

    max_attempt = {k: (max(v) if v else 0) for k, v in attempt_ids.items()}
    retry = sum(1 for k, v in max_attempt.items() if v >= 2)
    retry_recovered = sum(1 for k in succeeded if max_attempt.get(k, 1) >= 2)
    first_ok = sum(1 for k in succeeded if max_attempt.get(k, 1) <= 1)

    return {
        "written_count": len(written),
        "write_failed_count": len(write_failed),
        "succeeded_count": len(succeeded),
        "failed_count": len(failed),
        "overwritten_count": len(overwritten),
        "incomplete_at_exit_count": len(incomplete),
        "evidence_written_count": len(evidence_written),
        "claimed_count": len(claimed),
        "unknown_id_count": len(unknown),
        "terminal_overlap_count": len(overlaps),
        "duplicate_terminal_count": len(dup_terminal),
        "duplicate_stage_attempt_count": len(dup_stage),
        "unexplained_gap_count": unexplained,
        "partition_valid": bool(union_ok and unexplained == 0),
        "http_request_count": len(http_rows),
        "retry_trigger_count": retry,
        "retry_recovered_count": retry_recovered,
        "first_attempt_success_count": first_ok,
        "incomplete_examples": [{"run_id": k[0], "trigger_id": k[1]}
                                for k in incomplete[:10]],
    }


def vlm_latency(run: P48Run) -> Dict[str, Any]:
    """研判端到端耗时（来自 alerts.json）。"""
    from .. import numstat

    e2e = []
    ok = 0
    err = 0
    stage: Dict[str, List[float]] = {}
    for a in run.alerts:
        if a.get("vlm_succeeded", a.get("level") != "error"):
            ok += 1
        else:
            err += 1
        v = _f(a.get("end_to_end_s"))
        if v is not None:
            e2e.append(v)
        tm = a.get("timings_ms") or {}
        for k, val in tm.items():
            fv = _f(val)
            if fv is not None:
                stage.setdefault(k, []).append(fv)
    return {
        "alert_count": len(run.alerts),
        "vlm_succeeded": ok,
        "vlm_error": err,
        "e2e_s": {**numstat.summarize(e2e), "n": len(e2e)},
        "over_3s_count": sum(1 for x in e2e if x > 3.0),
        "stage_ms": {k: {**numstat.summarize(v), "n": len(v)}
                     for k, v in sorted(stage.items())},
    }


# --------------------------------------------------------------------------
# 资源
# --------------------------------------------------------------------------

def parse_stats(run: P48Run) -> Dict[str, Any]:
    """解析 tegrastats 采样。"""
    from .. import numstat

    rams, swaps, pwrs, cpu_t, gpu_t, gr3d = [], [], [], [], [], []
    for line in run.stats_lines:
        m = _RAM_RE.search(line)
        if m:
            rams.append(float(m.group(1)))
        m = _SWAP_RE.search(line)
        if m:
            swaps.append(float(m.group(1)))
        m = _VDD_RE.search(line)
        if m:
            pwrs.append(float(m.group(1)) / 1000.0)
        m = _CPU_TEMP_RE.search(line)
        if m:
            cpu_t.append(float(m.group(1)))
        m = _GPU_TEMP_RE.search(line)
        if m:
            gpu_t.append(float(m.group(1)))
        m = _GR3D_RE.search(line)
        if m:
            gr3d.append(float(m.group(1)))

    def pack(vals):
        if not vals:
            return {"n": 0, "max": None, "mean": None}
        return {"n": len(vals), "max": round(max(vals), 3),
                "mean": round(sum(vals) / len(vals), 3),
                "min": round(min(vals), 3)}

    return {
        "sample_lines": len(run.stats_lines),
        "ram_mib": pack(rams),
        "swap_mib": pack(swaps),
        "power_w": pack(pwrs),
        "cpu_temp_c": pack(cpu_t),
        "gpu_temp_c": pack(gpu_t),
        "gpu_freq_pct": pack(gr3d),
    }


def parse_vision_summary(run: P48Run) -> List[Dict[str, Any]]:
    out = []
    for m in _SUMMARY_RE.finditer(run.vision_text or ""):
        out.append({"frames": int(m.group(1)), "elapsed_s": float(m.group(2))})
    return out
