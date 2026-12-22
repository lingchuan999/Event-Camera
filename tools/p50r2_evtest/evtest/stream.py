"""网络延迟、卡顿、断流与恢复分析。

覆盖反例：
  * 断流未恢复（超时未标记离线 / 恢复超时）
  * 采样缺失（延迟采样不足）
  * 撤权后仍可读（由 authz 模块处理，这里只提供事件时间线）

所有判定保留原始计数、分母与证据位置。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import numstat, verdict
from .verdict import Check


@dataclass
class StreamEvent:
    """归一化流事件。kind 已由契约映射到逻辑类别。"""

    ts_ms: float
    kind: str                       # 逻辑类别：connect/disconnect/recovered/...
    device: Optional[str] = None
    detail: str = ""
    seq: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LatencySample:
    ts_ms: float
    latency_ms: float
    device: Optional[str] = None
    method: str = "unknown"
    network: str = "unknown"


# --------------------------------------------------------------------------
# 延迟
# --------------------------------------------------------------------------

def analyze_latency(samples: Sequence[LatencySample]) -> Dict[str, Any]:
    """延迟采样统计，按设备与网络分列。"""
    by_device: Dict[str, List[float]] = {}
    by_network: Dict[str, List[float]] = {}
    by_method: Dict[str, int] = {}
    for s in samples:
        d = s.device or "unknown"
        by_device.setdefault(d, []).append(float(s.latency_ms))
        by_network.setdefault(s.network or "unknown", []).append(float(s.latency_ms))
        by_method[s.method or "unknown"] = by_method.get(s.method or "unknown", 0) + 1

    def _pack(vals: List[float]) -> Dict[str, Any]:
        st = numstat.summarize(vals)
        st["n"] = len(vals)
        return st

    return {
        "total_samples": len(samples),
        "by_device": {k: _pack(v) for k, v in sorted(by_device.items())},
        "by_network": {k: _pack(v) for k, v in sorted(by_network.items())},
        "methods": by_method,
        "p95_all_ms": numstat.pct_linear([s.latency_ms for s in samples], 95),
    }


def judge_latency(
    analysis: Dict[str, Any],
    *,
    min_samples_per_device: int = 20,
    p95_limit_lan_ms: float = 2000.0,
    p95_limit_cellular_ms: float = 5000.0,
    devices: Optional[Sequence[str]] = None,
    evidence: Optional[List[str]] = None,
    prefix: str = "latency",
) -> List[Check]:
    """延迟门控：每端采样数 + 按网络的 P95。"""
    ev = list(evidence or [])
    checks: List[Check] = []
    by_dev = analysis.get("by_device", {})
    by_net = analysis.get("by_network", {})

    wanted = list(devices) if devices else sorted(by_dev.keys())
    if not wanted:
        checks.append(Check(f"{prefix}.devices", verdict.NOT_EVALUABLE,
                            "至少一个设备有延迟采样", None, evidence=ev,
                            notes=["无任何延迟采样"]))
        return checks

    for dev in wanted:
        n = by_dev.get(dev, {}).get("n", 0)
        checks.append(verdict.sample_gate(
            f"{prefix}.samples.{dev}", n, min_samples_per_device,
            evidence=ev, what=f"{dev} 延迟采样"))

    for net, limit in (("lan", p95_limit_lan_ms), ("cellular", p95_limit_cellular_ms)):
        if net not in by_net:
            continue
        st = by_net[net]
        checks.append(verdict.threshold_gate(
            f"{prefix}.p95.{net}", st.get("p95"), limit, mode="le",
            evidence=ev,
            expected_text=f"{net} P95 <= {limit} ms",
            numerator=st.get("n"),
        ))

    unknown = by_net.get("unknown")
    if unknown:
        checks.append(Check(
            f"{prefix}.network_label", verdict.NOT_EVALUABLE,
            "每条采样标注 lan/cellular", unknown.get("n"),
            numerator=unknown.get("n"), denominator=analysis.get("total_samples"),
            evidence=ev,
            notes=["存在未标注网络的采样，无法归入门控"],
        ))
    return checks


# --------------------------------------------------------------------------
# 断流与恢复
# --------------------------------------------------------------------------

def analyze_disconnects(
    events: Sequence[StreamEvent],
    *,
    offline_mark_within_s: float = 5.0,
    recover_within_s: float = 30.0,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """断流/恢复配对分析。

    对每次断流：
      * offline_marked 是否在 offline_mark_within_s 内出现；
      * recovered 是否在 recover_within_s 内出现；
      * 未恢复则记为 unrecovered。
    """
    evs = [e for e in events if device is None or e.device == device]
    evs = sorted(evs, key=lambda e: e.ts_ms)

    incidents: List[Dict[str, Any]] = []
    open_disc: Optional[StreamEvent] = None
    for e in evs:
        if e.kind == "disconnect":
            if open_disc is not None:
                incidents.append({
                    "disconnect_ts_ms": open_disc.ts_ms,
                    "device": open_disc.device,
                    "offline_marked": None,
                    "offline_mark_delay_s": None,
                    "recovered_ts_ms": None,
                    "recover_delay_s": None,
                    "unrecovered": True,
                    "note": "再次断流前未恢复",
                })
            open_disc = e
        elif e.kind == "offline_marked" and open_disc is not None:
            if incidents and incidents[-1].get("offline_marked") is None and \
                    incidents[-1].get("disconnect_ts_ms") == open_disc.ts_ms:
                continue
            delay = (e.ts_ms - open_disc.ts_ms) / 1000.0
            open_disc.extra["_marked"] = e.ts_ms
            open_disc.extra["_mark_delay_s"] = delay
        elif e.kind in ("recovered", "reconnect") and open_disc is not None:
            delay = (e.ts_ms - open_disc.ts_ms) / 1000.0
            marked = open_disc.extra.get("_marked")
            incidents.append({
                "disconnect_ts_ms": open_disc.ts_ms,
                "device": open_disc.device,
                "offline_marked": marked,
                "offline_mark_delay_s": open_disc.extra.get("_mark_delay_s"),
                "recovered_ts_ms": e.ts_ms,
                "recover_delay_s": round(delay, 3),
                "unrecovered": False,
            })
            open_disc = None

    if open_disc is not None:
        marked = open_disc.extra.get("_marked")
        incidents.append({
            "disconnect_ts_ms": open_disc.ts_ms,
            "device": open_disc.device,
            "offline_marked": marked,
            "offline_mark_delay_s": open_disc.extra.get("_mark_delay_s"),
            "recovered_ts_ms": None,
            "recover_delay_s": None,
            "unrecovered": True,
            "note": "事件流结束时仍未恢复",
        })

    mark_delays = [i["offline_mark_delay_s"] for i in incidents
                   if i["offline_mark_delay_s"] is not None]
    rec_delays = [i["recover_delay_s"] for i in incidents
                  if i["recover_delay_s"] is not None]

    return {
        "device": device,
        "event_count": len(evs),
        "incident_count": len(incidents),
        "unrecovered_count": sum(1 for i in incidents if i["unrecovered"]),
        "unmarked_count": sum(1 for i in incidents if i["offline_marked"] is None),
        "offline_mark_delay_s": numstat.summarize(mark_delays),
        "recover_delay_s": numstat.summarize(rec_delays),
        "offline_mark_within_s": offline_mark_within_s,
        "recover_within_s": recover_within_s,
        "incidents": incidents,
    }


def judge_disconnects(
    analysis: Dict[str, Any],
    *,
    required_injections: int = 3,
    evidence: Optional[List[str]] = None,
    prefix: str = "recovery",
) -> List[Check]:
    """恢复门控：断流次数、离线标记时限、恢复时限、无未恢复。"""
    ev = list(evidence or [])
    checks: List[Check] = []
    n = analysis.get("incident_count", 0)
    if n == 0:
        checks.append(Check(f"{prefix}.injections", verdict.NOT_RUN,
                            f"模拟断流 >= {required_injections} 次", 0,
                            evidence=ev, notes=["未发现断流事件，恢复能力未验证"]))
        return checks

    checks.append(verdict.threshold_gate(
        f"{prefix}.injections", n, required_injections, mode="ge",
        evidence=ev, expected_text=f"断流次数 >= {required_injections}",
        numerator=n, denominator=required_injections))

    unrec = analysis.get("unrecovered_count", 0)
    checks.append(Check(
        f"{prefix}.all_recovered",
        verdict.PASS if unrec == 0 else verdict.FAIL,
        "所有断流均恢复", unrec,
        numerator=unrec, denominator=n, evidence=ev,
        notes=(["存在未恢复的断流"] if unrec else []),
    ))

    unmarked = analysis.get("unmarked_count", 0)
    checks.append(Check(
        f"{prefix}.offline_marked",
        verdict.PASS if unmarked == 0 else verdict.FAIL,
        "每次断流均有离线标记", unmarked,
        numerator=unmarked, denominator=n, evidence=ev,
        notes=(["存在未标记离线的断流"] if unmarked else []),
    ))

    limit = analysis.get("offline_mark_within_s")
    st = analysis.get("offline_mark_delay_s", {})
    if st.get("n"):
        checks.append(verdict.threshold_gate(
            f"{prefix}.offline_mark_delay", st.get("max"), limit, mode="le",
            evidence=ev, expected_text=f"离线标记 <= {limit} s",
            numerator=st.get("n")))
    else:
        checks.append(Check(f"{prefix}.offline_mark_delay", verdict.NOT_EVALUABLE,
                            f"离线标记 <= {limit} s", None, evidence=ev,
                            notes=["无离线标记延迟数据"]))

    rlimit = analysis.get("recover_within_s")
    rst = analysis.get("recover_delay_s", {})
    if rst.get("n"):
        checks.append(verdict.threshold_gate(
            f"{prefix}.recover_delay", rst.get("max"), rlimit, mode="le",
            evidence=ev, expected_text=f"恢复 <= {rlimit} s",
            numerator=rst.get("n")))
    else:
        checks.append(Check(f"{prefix}.recover_delay", verdict.NOT_EVALUABLE,
                            f"恢复 <= {rlimit} s", None, evidence=ev,
                            notes=["无恢复延迟数据"]))
    return checks


# --------------------------------------------------------------------------
# 卡顿与可用率
# --------------------------------------------------------------------------

def analyze_stalls(
    ts_ms: Sequence[float],
    *,
    stall_gap_ms: float = 500.0,
) -> Dict[str, Any]:
    """按帧时间戳检测卡顿（长时间无新帧）。"""
    if len(ts_ms) < 2:
        return {"frame_count": len(ts_ms), "stall_count": 0,
                "stall_total_ms": 0.0, "max_stall_ms": 0.0, "stalls": [],
                "threshold_ms": stall_gap_ms}
    stalls = []
    for i in range(len(ts_ms) - 1):
        d = float(ts_ms[i + 1]) - float(ts_ms[i])
        if d >= stall_gap_ms:
            stalls.append({"index": i + 1, "start_ms": float(ts_ms[i]),
                           "gap_ms": round(d, 3)})
    return {
        "frame_count": len(ts_ms),
        "threshold_ms": stall_gap_ms,
        "stall_count": len(stalls),
        "stall_total_ms": round(sum(s["gap_ms"] for s in stalls), 3),
        "max_stall_ms": round(max((s["gap_ms"] for s in stalls), default=0.0), 3),
        "stalls": stalls[:20],
    }


def analyze_availability(
    ts_ms: Sequence[float],
    *,
    max_gap_ms: float = 1000.0,
) -> Dict[str, Any]:
    """可用率：把超过 max_gap_ms 的间隔视为不可用。

    可用时间 = 总跨度 - 不可用间隔总和（只扣超出阈值的部分不算，只扣整个间隔）。
    为保守起见，整个超阈值间隔都计为不可用。
    """
    if len(ts_ms) < 2:
        return {"span_s": None, "unavailable_s": None, "availability_pct": None,
                "outage_count": 0, "max_outage_s": None, "threshold_ms": max_gap_ms}
    span = (float(ts_ms[-1]) - float(ts_ms[0])) / 1000.0
    unavailable = 0.0
    outages = []
    for i in range(len(ts_ms) - 1):
        d = float(ts_ms[i + 1]) - float(ts_ms[i])
        if d >= max_gap_ms:
            unavailable += d / 1000.0
            outages.append({"start_ms": float(ts_ms[i]), "duration_s": round(d / 1000.0, 3)})
    avail = 100.0 * (span - unavailable) / span if span > 0 else None
    return {
        "span_s": round(span, 3),
        "unavailable_s": round(unavailable, 3),
        "availability_pct": round(avail, 4) if avail is not None else None,
        "outage_count": len(outages),
        "max_outage_s": round(max((o["duration_s"] for o in outages), default=0.0), 3),
        "threshold_ms": max_gap_ms,
        "outages": outages[:20],
    }


def judge_availability(
    analysis: Dict[str, Any],
    *,
    min_availability_pct: float = 99.5,
    max_single_outage_s: float = 60.0,
    evidence: Optional[List[str]] = None,
    prefix: str = "availability",
) -> List[Check]:
    ev = list(evidence or [])
    checks: List[Check] = []
    if analysis.get("span_s") is None:
        checks.append(Check(f"{prefix}.span", verdict.NOT_EVALUABLE,
                            "存在可核验的运行跨度", None, evidence=ev,
                            notes=["帧记录不足 2 条"]))
        return checks
    checks.append(verdict.threshold_gate(
        f"{prefix}.pct", analysis.get("availability_pct"), min_availability_pct,
        mode="ge", evidence=ev,
        expected_text=f"可观看时间 >= {min_availability_pct}%",
        numerator=analysis.get("outage_count"),
        denominator=analysis.get("span_s")))
    checks.append(verdict.threshold_gate(
        f"{prefix}.max_outage", analysis.get("max_outage_s"), max_single_outage_s,
        mode="le", evidence=ev,
        expected_text=f"单次不可用 <= {max_single_outage_s} s"))
    return checks
