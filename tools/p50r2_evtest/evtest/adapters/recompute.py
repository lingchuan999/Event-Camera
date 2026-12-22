"""Phase 4.8 七项硬指标独立复算。

口径（与项目冻结约定一致，但代码独立实现，不 import 仓库模块）：
  * 预热 30 帧，稳态第 1 帧完成时刻为 t=0；
  * 完整秒为左闭右开 [k, k+1) 桶，尾部不完整秒不计入分母；
  * 空桶计 0 帧并计入分母；
  * FPS = (N_steady - 1) / (t_last - t_first)，用 wall_ts_ms（真实墙钟）；
  * 分位数为线性插值。

七项：
  1. fps_mean >= 30
  2. ≥30 FPS 完整秒占比 >= 95%
  3. 事件 P95 <= 5 ms
  4. 检测 P95 <= 20 ms
  5. 研判 P95 <= 3 s
  6. RAM 峰值 <= 5632 MiB
  7. 触发分区成立

另加会话级核验：目标时长、单调跨度、退出信号、触发终态、版本一致性。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import numstat, verdict
from ..verdict import Check, Report
from . import p48

DEFAULT_CRITERIA = {
    "fps_mean_ge": 30.0,
    "complete_second_ge30_pct_ge": 95.0,
    "event_p95_ms_le": 5.0,
    "detection_p95_ms_le": 20.0,
    "vlm_p95_s_le": 3.0,
    "ram_mib_le": 5632.0,
}

WARMUP = numstat.WARMUP_FRAMES


@dataclass
class RecomputeResult:
    report: Report
    detail: Dict[str, Any]


def recompute_run(
    run_dir: str,
    *,
    run_id: Optional[str] = None,
    target_seconds: Optional[float] = None,
    expected_commit: Optional[str] = None,
    criteria: Optional[Dict[str, float]] = None,
    read_trace: bool = True,
) -> RecomputeResult:
    """对单个运行目录做独立复算。"""
    crit = dict(DEFAULT_CRITERIA)
    if criteria:
        crit.update(criteria)

    run = p48.load_run(run_dir, run_id=run_id, read_trace=read_trace)
    rid = run.run_id
    rep = Report(run_id=rid, meta={
        "run_dir": run.path,
        "missing_evidence": list(run.missing),
        "criteria": crit,
        "input": "raw evidence only; soak_summary.json used for cross-check only",
    })

    detail: Dict[str, Any] = {"run_id": rid, "run_dir": run.path,
                              "missing_evidence": list(run.missing)}

    # ---------------- 帧时间轴 ----------------
    tl = p48.frame_timeline(run)
    detail["timeline"] = {k: v for k, v in tl.items()
                          if k not in ("wall_ts_ms", "src_ts_ms", "seq")}
    ev_paths = [str(Path(run.path) / "trace.csv")]

    if not tl.get("available"):
        rep.add(Check("frames.evidence", verdict.NOT_EVALUABLE,
                      "trace.csv 含 wall_ts_ms", tl.get("reason"),
                      evidence=ev_paths,
                      notes=["无帧时间轴，全部帧率指标不可评"]))
        wall: List[float] = []
    else:
        wall = tl["wall_ts_ms"]
        seqi = tl["seq_integrity"]
        rep.add(Check("frames.seq_duplicate", verdict.PASS if seqi["duplicate"] == 0
                      else verdict.FAIL, "重复帧号 = 0", seqi["duplicate"],
                      numerator=seqi["duplicate"], denominator=tl["seq_count"],
                      evidence=ev_paths))
        rep.add(Check("frames.seq_non_monotonic",
                      verdict.PASS if seqi["non_monotonic"] == 0 else verdict.FAIL,
                      "帧号非单调 = 0", seqi["non_monotonic"],
                      numerator=seqi["non_monotonic"], denominator=tl["seq_count"],
                      evidence=ev_paths))
        rep.add(Check("frames.missing", verdict.PASS if seqi["missing_frames"] == 0
                      else verdict.FAIL, "缺帧 = 0", seqi["missing_frames"],
                      numerator=seqi["missing_frames"], denominator=tl["seq_count"],
                      evidence=ev_paths))
        reg = tl["wall_regressions"]
        rep.add(Check("frames.clock_monotonic",
                      verdict.PASS if reg["count"] == 0 else verdict.FAIL,
                      "墙钟倒退 = 0", reg["count"],
                      numerator=reg["count"], denominator=len(wall),
                      evidence=ev_paths,
                      notes=([f"最大倒退 {reg['max_backward_ms']} ms"]
                             if reg["count"] else [])))
        rep.add(Check("frames.decode_fails",
                      verdict.PASS if (tl.get("decode_fails_max") or 0) == 0
                      else verdict.FAIL, "解码失败 = 0",
                      tl.get("decode_fails_max"), evidence=ev_paths))

    # ---------------- 帧率与完整秒 ----------------
    pacing = numstat.complete_second_bins(wall, warmup=WARMUP,
                                          min_fps=crit["fps_mean_ge"]) if wall else {}
    detail["pacing"] = {k: v for k, v in pacing.items() if k != "bins"}
    if pacing.get("complete_seconds", 0) > 0:
        rep.add(verdict.threshold_gate(
            "criteria.fps_mean", pacing.get("fps_fencepost"), crit["fps_mean_ge"],
            mode="ge", evidence=ev_paths,
            expected_text=f"稳态 FPS >= {crit['fps_mean_ge']}"))
        rep.add(verdict.threshold_gate(
            "criteria.complete_second_pct", pacing.get("pct_ge_min"),
            crit["complete_second_ge30_pct_ge"], mode="ge", evidence=ev_paths,
            expected_text=f"≥{crit['fps_mean_ge']}FPS 完整秒占比 >= "
                          f"{crit['complete_second_ge30_pct_ge']}%",
            numerator=pacing.get("ge_min_seconds"),
            denominator=pacing.get("complete_seconds")))
        rep.add(Check("frames.empty_seconds",
                      verdict.PASS if pacing.get("missing_seconds", 0) == 0
                      else verdict.FAIL, "空秒 = 0",
                      pacing.get("missing_seconds", 0),
                      numerator=pacing.get("missing_seconds", 0),
                      denominator=pacing.get("complete_seconds"),
                      evidence=ev_paths))
    else:
        rep.add(Check("criteria.fps_mean", verdict.NOT_EVALUABLE,
                      f"稳态 FPS >= {crit['fps_mean_ge']}", None,
                      evidence=ev_paths, notes=["完整秒为 0，时长不足"]))
        rep.add(Check("criteria.complete_second_pct", verdict.NOT_EVALUABLE,
                      f"≥{crit['fps_mean_ge']}FPS 完整秒占比 >= "
                      f"{crit['complete_second_ge30_pct_ge']}%", None,
                      evidence=ev_paths, notes=["完整秒为 0，时长不足"]))

    # ---------------- 模块耗时 ----------------
    mt = p48.module_timings(run) if run.trace_rows else {}
    detail["module_timings"] = mt
    ev_mt = ev_paths

    ev_p95 = (mt.get("event_module_ms") or {}).get("p95")
    rep.add(verdict.threshold_gate(
        "criteria.event_p95", ev_p95, crit["event_p95_ms_le"], mode="le",
        evidence=ev_mt, expected_text=f"事件 P95 <= {crit['event_p95_ms_le']} ms",
        numerator=(mt.get("event_module_ms") or {}).get("n")))

    det = mt.get("detection_full_infer") or {}
    det_p95 = det.get("p95")
    rep.add(verdict.threshold_gate(
        "criteria.detection_p95", det_p95, crit["detection_p95_ms_le"], mode="le",
        evidence=ev_mt,
        expected_text=f"检测 P95 <= {crit['detection_p95_ms_le']} ms（全量推理）",
        numerator=det.get("n")))

    # ---------------- 研判 ----------------
    vlm = p48.vlm_latency(run)
    detail["vlm"] = vlm
    ev_vlm = [str(Path(run.path) / "run" / "alerts.json")]
    e2e = vlm.get("e2e_s") or {}
    rep.add(verdict.threshold_gate(
        "criteria.vlm_p95", e2e.get("p95"), crit["vlm_p95_s_le"], mode="le",
        evidence=ev_vlm, expected_text=f"研判 P95 <= {crit['vlm_p95_s_le']} s",
        numerator=e2e.get("n")))

    # ---------------- 资源 ----------------
    res = p48.parse_stats(run)
    detail["resources"] = res
    ev_res = [str(Path(run.path) / "stats.log")]
    ram_max = (res.get("ram_mib") or {}).get("max")
    rep.add(verdict.threshold_gate(
        "criteria.ram", ram_max, crit["ram_mib_le"], mode="le",
        evidence=ev_res, expected_text=f"RAM 峰值 <= {crit['ram_mib_le']} MiB",
        numerator=(res.get("ram_mib") or {}).get("n")))

    # ---------------- 触发对账 ----------------
    trig = p48.reconcile_triggers(run)
    detail["triggers"] = trig
    ev_trig = [str(Path(run.path) / "run" / "trigger_accounting.jsonl")]
    if not run.trigger_rows:
        rep.add(Check("criteria.trigger_partition", verdict.NOT_EVALUABLE,
                      "触发分区成立", None, evidence=ev_trig,
                      notes=["无触发账本"]))
    else:
        rep.add(Check("criteria.trigger_partition",
                      verdict.PASS if trig["partition_valid"] else verdict.FAIL,
                      "触发分区成立（终态互斥且并集等于分母）",
                      trig["partition_valid"],
                      numerator=trig["written_count"],
                      denominator=trig["written_count"],
                      evidence=ev_trig,
                      notes=([f"未解释缺口 {trig['unexplained_gap_count']}，"
                              f"未完成 {trig['incomplete_at_exit_count']}"]
                             if not trig["partition_valid"] else [])))
        rep.add(Check("triggers.incomplete",
                      verdict.PASS if trig["incomplete_at_exit_count"] == 0
                      else verdict.FAIL, "退出时无未完成触发",
                      trig["incomplete_at_exit_count"],
                      numerator=trig["incomplete_at_exit_count"],
                      denominator=trig["written_count"], evidence=ev_trig))

    # ---------------- 事件量 ----------------
    detail["events"] = p48.event_totals(run, warmup=WARMUP) if run.trace_rows else {}

    # ---------------- 会话级核验 ----------------
    log_spans = p48.parse_vision_summary(run)
    detail["log_summary_lines"] = log_spans

    target = target_seconds
    if target is None:
        target = _f(run.summary.get("meta", {}).get("target_seconds"))
    if target is None and log_spans:
        # 无声明目标时，只能用日志跨度做「是否跑完」的自洽检查，不反推目标
        target = None

    span = numstat.coverage_seconds(wall) if wall else None
    if span is None and log_spans:
        span = max(x["elapsed_s"] for x in log_spans)

    sr = {
        "status": run.summary.get("status"),
        "criteria_passed": run.summary.get("criteria_passed"),
        "actual_elapsed_s": run.summary.get("actual_elapsed_s"),
    }

    contradictions: List[str] = []
    if sr["actual_elapsed_s"] is not None and span is not None:
        try:
            se = float(sr["actual_elapsed_s"])
        except (TypeError, ValueError):
            se = None
        if se is not None:
            if se == 0.0 and span > 1.0:
                contradictions.append(
                    f"自报 actual_elapsed_s=0 但可核验跨度 {span:.2f}s，摘要未正常收尾")
            elif abs(se - span) > max(5.0, 0.02 * max(span, 1.0)):
                contradictions.append(
                    f"自报 {se}s 与可核验跨度 {span:.2f}s 相差过大")
    if sr["status"] in ("PASS", "OK") and target and span and \
            span < float(target) * 0.995:
        contradictions.append(
            f"自报 status={sr['status']} 但跨度 {span:.2f}s 未达目标 {target}s")
    if sr["criteria_passed"] is True and target and span and \
            span < float(target) * 0.995:
        contradictions.append(
            f"自报 criteria_passed=true 但跨度 {span:.2f}s 未达目标 {target}s")

    detail["session"] = {
        "target_seconds": target,
        "observed_span_s": round(span, 3) if span is not None else None,
        "self_reported": sr,
        "contradictions": contradictions,
        "git_commit": run.manifest.get("git_commit"),
        "git_dirty": run.manifest.get("git_dirty"),
        "input_type": _input_type(run),
        "pace": run.manifest.get("pace"),
        "source_fps": run.manifest.get("source_fps"),
        "source": run.manifest.get("source"),
        "exit_signal": _exit_signal(run),
        "exit_code": _exit_code(run),
    }

    ev_sess = [str(Path(run.path) / "vision.log"),
               str(Path(run.path) / "soak_summary.json"),
               str(Path(run.path) / "runtime_manifest.json")]

    rep.add(verdict.duration_gate("session.duration", target, span,
                                  evidence=ev_sess,
                                  clock_source="wall_ts_span_or_vision_log"))
    rep.add(Check("session.self_report_consistent",
                  verdict.PASS if not contradictions else verdict.INVALID,
                  "自报字段与可核验跨度一致",
                  contradictions or "consistent", evidence=ev_sess,
                  notes=list(contradictions)))
    if expected_commit:
        rep.add(verdict.provenance_gate(
            "session.provenance", expected_commit,
            run.manifest.get("git_commit"), evidence=ev_sess,
            observed_dirty=run.manifest.get("git_dirty")))

    it = detail["session"]["input_type"]
    rep.add(Check("session.input_type",
                  verdict.PASS if it == "real_camera" else verdict.NOT_EVALUABLE,
                  "真实相机输入", it, evidence=ev_sess,
                  notes=[] if it == "real_camera"
                  else ["回放/合成输入，不得作为实机验收依据"]))

    rep.add(Check("session.exit", verdict.NOT_EVALUABLE,
                  "正常退出（无异常信号、退出码 0）",
                  {"signal": detail["session"]["exit_signal"],
                   "code": detail["session"]["exit_code"]},
                  evidence=ev_sess,
                  notes=["原始证据未记录退出信号与退出码，需由运行方补充"]))

    return RecomputeResult(report=rep, detail=detail)


def _f(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _input_type(run: p48.P48Run) -> str:
    src = str(run.manifest.get("source") or "")
    it = str(run.summary.get("meta", {}).get("input_type") or "")
    if it:
        return it
    if not src:
        return "unknown"
    if src.startswith("/dev/video"):
        return "real_camera"
    if src in ("synth", "synthetic"):
        return "synth"
    if src.endswith(".mp4") or "img" in src or "dataset" in src:
        return "playback"
    return "unknown"


def _exit_signal(run: p48.P48Run) -> Optional[str]:
    for key in ("exit_signal", "signal"):
        if key in run.summary:
            return run.summary.get(key)
    return None


def _exit_code(run: p48.P48Run) -> Optional[int]:
    for key in ("exit_code", "returncode"):
        if key in run.summary:
            try:
                return int(run.summary[key])
            except (TypeError, ValueError):
                return None
    return None
