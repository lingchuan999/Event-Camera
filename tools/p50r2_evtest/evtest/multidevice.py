"""多设备并发验收分析。

R1 说明：
  * 正式 A2 判定统一走 `evtest.a2.judge_a2`（本模块 re-export 为 `judge_a2`）；
  * 本文件下方的 `analyze_devices` / `judge_devices` / `overlap_seconds`
    保留为旧版单元测试使用的历史实现，不再作为 A2 的判定入口。


覆盖：
  * 每端首帧时间（相对会话起点）
  * 每端实际播放帧率（分列，不与相机源 FPS 混用）
  * 每端延迟采样
  * 三端重叠观看时长
  * 手机是否走了蜂窝网络

设计要点：
  * 每端独立分列，绝不用相机源 FPS 证明播放端 FPS；
  * 重叠时长按「所有必需端同时有帧」的时间轴求交；
  * 任一必需端缺证据 -> 该项 NOT_EVALUABLE，不得 PASS。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import numstat, verdict
from .verdict import Check


@dataclass
class DeviceStream:
    """单端观看记录。"""

    device_id: str
    role: str = "unknown"              # pc / phone / tablet
    network: str = "unknown"           # lan / cellular
    frame_ts_ms: List[float] = field(default_factory=list)
    first_frame_ts_ms: Optional[float] = None
    session_start_ts_ms: Optional[float] = None
    latency_samples_ms: List[float] = field(default_factory=list)
    http_ok: Optional[bool] = None
    evidence: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _intervals(ts: Sequence[float], max_gap_ms: float) -> List[tuple]:
    """把帧时间戳切成「连续观看区间」，超过 max_gap_ms 视为中断。"""
    if not ts:
        return []
    s = sorted(float(t) for t in ts)
    out = []
    start = prev = s[0]
    for t in s[1:]:
        if t - prev > max_gap_ms:
            out.append((start, prev))
            start = t
        prev = t
    out.append((start, prev))
    return out


def _intersect(a: List[tuple], b: List[tuple]) -> List[tuple]:
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def overlap_seconds(
    streams: Sequence[DeviceStream],
    *,
    device_ids: Optional[Sequence[str]] = None,
    max_gap_ms: float = 2000.0,
) -> Dict[str, Any]:
    """计算指定端集合的观看区间交集总时长（秒）。"""
    wanted = list(device_ids) if device_ids else [s.device_id for s in streams]
    by_id = {s.device_id: s for s in streams}
    missing = [d for d in wanted if d not in by_id or not by_id[d].frame_ts_ms]

    present = [by_id[d] for d in wanted if d in by_id and by_id[d].frame_ts_ms]
    if not present:
        return {"device_ids": wanted, "missing": missing,
                "overlap_s": None, "intervals": [],
                "per_device_s": {}, "max_gap_ms": max_gap_ms}

    ivs = [_intervals(s.frame_ts_ms, max_gap_ms) for s in present]
    cur = ivs[0]
    for nxt in ivs[1:]:
        cur = _intersect(cur, nxt)
    total = sum((hi - lo) for lo, hi in cur) / 1000.0
    return {
        "device_ids": wanted,
        "missing": missing,
        "overlap_s": round(total, 3),
        "intervals": [{"start_ms": lo, "end_ms": hi,
                       "duration_s": round((hi - lo) / 1000.0, 3)} for lo, hi in cur],
        "per_device_s": {s.device_id: round(
            sum((hi - lo) for lo, hi in iv) / 1000.0, 3)
            for s, iv in zip(present, ivs)},
        "max_gap_ms": max_gap_ms,
    }


def analyze_devices(
    streams: Sequence[DeviceStream],
    *,
    required_devices: Optional[Sequence[str]] = None,
    phone_network_required: str = "cellular",
    max_gap_ms: float = 2000.0,
) -> Dict[str, Any]:
    """逐端分析 + 重叠时长。"""
    by_id = {s.device_id: s for s in streams}
    wanted = list(required_devices) if required_devices else [s.device_id for s in streams]

    per: Dict[str, Any] = {}
    for dev in wanted:
        s = by_id.get(dev)
        if s is None:
            per[dev] = {"present": False, "evidence": [],
                        "notes": ["该端无任何记录"]}
            continue
        ts = sorted(float(t) for t in s.frame_ts_ms)
        first_frame_s = None
        if s.first_frame_ts_ms is not None and s.session_start_ts_ms is not None:
            first_frame_s = (s.first_frame_ts_ms - s.session_start_ts_ms) / 1000.0
        elif ts and s.session_start_ts_ms is not None:
            first_frame_s = (ts[0] - s.session_start_ts_ms) / 1000.0
        per[dev] = {
            "present": True,
            "role": s.role,
            "network": s.network,
            "frame_count": len(ts),
            "decoded_frames": len(ts),
            "http_ok": s.http_ok,
            "first_frame_s": round(first_frame_s, 3) if first_frame_s is not None else None,
            "span_s": numstat.coverage_seconds(ts),
            "playback_fps": (round((len(ts) - 1) / ((ts[-1] - ts[0]) / 1000.0), 4)
                             if len(ts) >= 2 and ts[-1] > ts[0] else None),
            "latency": numstat.summarize(s.latency_samples_ms),
            "latency_n": len(s.latency_samples_ms),
            "stalls": _stall_summary(ts, max_gap_ms),
            "evidence": list(s.evidence),
            "notes": list(s.notes),
        }

    ov = overlap_seconds(streams, device_ids=wanted, max_gap_ms=max_gap_ms)

    phone_devs = [d for d in wanted
                  if by_id.get(d) and by_id[d].role == "phone"]
    phone_net = {d: (by_id[d].network if d in by_id else None) for d in phone_devs}

    return {
        "required_devices": wanted,
        "per_device": per,
        "overlap": ov,
        "phone_network": phone_net,
        "phone_network_required": phone_network_required,
        "missing_devices": [d for d in wanted
                            if not per.get(d, {}).get("present")],
    }


def _stall_summary(ts: Sequence[float], max_gap_ms: float) -> Dict[str, Any]:
    if len(ts) < 2:
        return {"count": 0, "total_s": 0.0, "max_s": 0.0}
    gaps = [(ts[i + 1] - ts[i]) for i in range(len(ts) - 1)
            if ts[i + 1] - ts[i] >= max_gap_ms]
    return {
        "count": len(gaps),
        "total_s": round(sum(gaps) / 1000.0, 3),
        "max_s": round(max(gaps, default=0.0) / 1000.0, 3),
        "threshold_ms": max_gap_ms,
    }


def judge_devices(
    analysis: Dict[str, Any],
    *,
    min_overlap_s: float = 1800.0,
    first_frame_limit_s: float = 8.0,
    min_latency_samples: int = 20,
    p95_limit_lan_ms: float = 2000.0,
    p95_limit_cellular_ms: float = 5000.0,
    min_decoded_frames: int = 1,
    evidence: Optional[List[str]] = None,
    prefix: str = "multidevice",
) -> List[Check]:
    """多端门控判定。"""
    ev = list(evidence or [])
    checks: List[Check] = []
    per = analysis.get("per_device", {})
    wanted = analysis.get("required_devices", [])

    if not wanted:
        checks.append(Check(f"{prefix}.devices", verdict.NOT_EVALUABLE,
                            "至少一个设备", None, evidence=ev,
                            notes=["未声明必需设备"]))
        return checks

    missing = analysis.get("missing_devices") or []
    checks.append(Check(
        f"{prefix}.all_present",
        verdict.PASS if not missing else verdict.NOT_EVALUABLE,
        f"全部必需端有记录：{', '.join(wanted)}",
        missing or "all present",
        numerator=len(wanted) - len(missing), denominator=len(wanted),
        evidence=ev,
        notes=([f"缺端：{', '.join(missing)}"] if missing else []),
    ))

    for dev in wanted:
        d = per.get(dev, {})
        if not d.get("present"):
            continue
        dev_ev = ev + list(d.get("evidence") or [])

        checks.append(verdict.decoded_frame_gate(
            f"{prefix}.{dev}.decoded_frames", d.get("decoded_frames"),
            min_decoded_frames, http_ok=d.get("http_ok"), evidence=dev_ev))

        checks.append(verdict.threshold_gate(
            f"{prefix}.{dev}.first_frame", d.get("first_frame_s"),
            first_frame_limit_s, mode="le", evidence=dev_ev,
            expected_text=f"首帧 <= {first_frame_limit_s} s"))

        checks.append(verdict.sample_gate(
            f"{prefix}.{dev}.latency_samples", d.get("latency_n"),
            min_latency_samples, evidence=dev_ev, what=f"{dev} 延迟采样"))

        lat = d.get("latency") or {}
        net = d.get("network")
        limit = p95_limit_cellular_ms if net == "cellular" else p95_limit_lan_ms
        if lat.get("n"):
            checks.append(verdict.threshold_gate(
                f"{prefix}.{dev}.latency_p95", lat.get("p95"), limit, mode="le",
                evidence=dev_ev,
                expected_text=f"{dev}({net}) P95 <= {limit} ms",
                numerator=lat.get("n")))
        else:
            checks.append(Check(f"{prefix}.{dev}.latency_p95",
                                verdict.NOT_EVALUABLE,
                                f"{dev}({net}) P95 <= {limit} ms", None,
                                evidence=dev_ev, notes=["无延迟采样"]))

        if net not in ("lan", "cellular"):
            checks.append(Check(
                f"{prefix}.{dev}.network_label", verdict.NOT_EVALUABLE,
                "网络标注为 lan 或 cellular", net, evidence=dev_ev,
                notes=["网络类型未标注，无法归入门控"]))

    # 手机必须走蜂窝
    phone_net = analysis.get("phone_network") or {}
    req_net = analysis.get("phone_network_required", "cellular")
    for dev, net in phone_net.items():
        ok = net == req_net
        checks.append(Check(
            f"{prefix}.{dev}.cellular",
            verdict.PASS if ok else verdict.NOT_EVALUABLE,
            f"手机端使用 {req_net}", net, evidence=ev,
            notes=[] if ok else [f"手机端网络为 {net}，未覆盖蜂窝场景"]))

    ov = analysis.get("overlap", {})
    if ov.get("missing"):
        checks.append(Check(
            f"{prefix}.overlap", verdict.NOT_EVALUABLE,
            f"三端重叠 >= {min_overlap_s} s", None, evidence=ev,
            notes=[f"缺端：{', '.join(ov['missing'])}"]))
    elif ov.get("overlap_s") is None:
        checks.append(Check(f"{prefix}.overlap", verdict.NOT_EVALUABLE,
                            f"三端重叠 >= {min_overlap_s} s", None, evidence=ev,
                            notes=["无重叠数据"]))
    else:
        checks.append(verdict.threshold_gate(
            f"{prefix}.overlap", ov["overlap_s"], min_overlap_s, mode="ge",
            evidence=ev, expected_text=f"多端重叠观看 >= {min_overlap_s} s"))
    return checks

# ---------------------------------------------------------------------------
# R1：唯一 A2 判定入口（与 adapters/acceptance.py 共用同一函数）
# ---------------------------------------------------------------------------
from .a2 import judge_a2  # noqa: E402,F401  (re-export)
