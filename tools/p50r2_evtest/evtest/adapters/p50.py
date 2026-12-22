"""Phase 5.0 网关日志只读适配器（对齐 INTERFACE.md v1）。

读取：
  logs/stream_events.jsonl     掉线、重连、AI 状态、录像与空间事件（§4.2）
  logs/client_sessions.jsonl   每客户端首帧、延迟采样、会话结束（§4.3）
  logs/health.jsonl            周期健康快照，≤10 秒一条（§6.4）
  logs/auth.jsonl              登录、登出、撤销（§6.2）

单位：INTERFACE §0.1 规定 `_mono` / `_unix` 为**秒** float。
本模块统一换算为**毫秒**输出，便于与既有 numstat 口径一致。
换算系数来自契约 `time.to_ms`。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..contract import Contract


class P50EvidenceError(Exception):
    """Phase 5.0 证据缺失或格式不符。"""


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


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for ln, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise P50EvidenceError(f"{path}:{ln} JSON 解析失败: {e}") from e
    return out


@dataclass
class P50Evidence:
    """一次 Phase 5.0 验收运行的只读证据视图。"""

    root: Path
    contract: Contract
    stream_events: List[Dict[str, Any]] = field(default_factory=list)
    client_sessions: List[Dict[str, Any]] = field(default_factory=list)
    health: List[Dict[str, Any]] = field(default_factory=list)
    auth: List[Dict[str, Any]] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)

    @property
    def path(self) -> str:
        return str(self.root)

    def to_ms(self, seconds: Optional[float]) -> Optional[float]:
        """秒 → 毫秒。None 原样返回。"""
        if seconds is None:
            return None
        return seconds * self.contract.to_ms


def load_evidence(root: str, contract: Contract) -> P50Evidence:
    """只读加载 Phase 5.0 证据目录。缺失文件记入 missing。"""
    d = Path(root)
    if not d.is_dir():
        raise P50EvidenceError(f"证据目录不存在: {root}")
    lf = contract.log_files
    ev = P50Evidence(root=d, contract=contract)

    for attr, key in (("stream_events", "stream_events"),
                      ("client_sessions", "client_sessions"),
                      ("health", "health"),
                      ("auth", "auth")):
        rel = lf.get(key)
        if not rel:
            ev.missing.append(f"{key}(契约未定义路径)")
            continue
        p = d / rel
        if not p.is_file():
            # 兼容直接放在根目录的情况
            alt = d / Path(rel).name
            if alt.is_file():
                p = alt
            else:
                ev.missing.append(rel)
                continue
        setattr(ev, attr, _read_jsonl(p))
    return ev


# --------------------------------------------------------------------------
# 掉线与重连（§4.2）
# --------------------------------------------------------------------------

def stream_event_timeline(ev: P50Evidence) -> Dict[str, Any]:
    """把 stream_events.jsonl 归一化成毫秒时间轴。"""
    f = ev.contract.event_fields
    k_ts = f.get("ts", "ts_mono")
    k_unix = f.get("unix", "ts_unix")
    k_kind = f.get("kind", "event")

    rows: List[Dict[str, Any]] = []
    unknown: List[str] = []
    known = set(ev.contract.known_events)
    for r in ev.stream_events:
        ts = _f(r.get(k_ts))
        kind = str(r.get(k_kind, ""))
        if kind and kind not in known:
            unknown.append(kind)
        rows.append({
            "ts_ms": ev.to_ms(ts),
            "unix": _f(r.get(k_unix)),
            "kind": kind,
            "raw": r,
        })
    rows = [x for x in rows if x["ts_ms"] is not None]
    rows.sort(key=lambda x: x["ts_ms"])

    # 单调性自检
    regress = 0
    for i in range(1, len(rows)):
        if rows[i]["ts_ms"] < rows[i - 1]["ts_ms"]:
            regress += 1

    return {
        "event_count": len(rows),
        "unknown_events": sorted(set(unknown)),
        "mono_regressions": regress,
        "events": rows,
        "evidence": str(ev.root / ev.contract.log_files.get("stream_events", "")),
    }


def incidents_from_events(ev: P50Evidence) -> Dict[str, Any]:
    """从 §4.2 事件重建断流区间。

    配对规则：
      stream_offline  → 断流开始
      reconnect_success → 恢复，downtime_mono 优先取事件自带值
      reconnect_gave_up → 放弃，标记未恢复
    """
    tl = stream_event_timeline(ev)
    rows = tl["events"]

    incidents: List[Dict[str, Any]] = []
    open_off: Optional[Dict[str, Any]] = None
    attempts = 0
    for r in rows:
        k = r["kind"]
        if k == "stream_offline":
            if open_off is not None:
                incidents.append({**open_off, "recovered": False,
                                  "note": "再次断流前未恢复"})
            open_off = {
                "offline_ts_ms": r["ts_ms"],
                "offline_unix": r["unix"],
                "reason": r["raw"].get("reason"),
                "last_frame_seq": _i(r["raw"].get("last_frame_seq")),
                "since_last_frame_mono": _f(r["raw"].get("since_last_frame_mono")),
                "attempts": 0,
                "recovered": False,
                "recovered_ts_ms": None,
                "downtime_s": None,
                "gave_up": False,
            }
            attempts = 0
        elif k == "reconnect_attempt":
            attempts += 1
            if open_off is not None:
                open_off["attempts"] = attempts
        elif k == "reconnect_failed":
            if open_off is not None:
                open_off.setdefault("failed_attempts", 0)
                open_off["failed_attempts"] += 1
        elif k == "reconnect_success":
            if open_off is not None:
                dt = _f(r["raw"].get("downtime_mono"))
                open_off["recovered"] = True
                open_off["recovered_ts_ms"] = r["ts_ms"]
                open_off["downtime_s"] = dt if dt is not None else (
                    (r["ts_ms"] - open_off["offline_ts_ms"]) / 1000.0
                    if r["ts_ms"] is not None and open_off["offline_ts_ms"] is not None
                    else None)
                open_off["frame_seq_resume"] = _i(r["raw"].get("frame_seq_resume"))
                incidents.append(open_off)
                open_off = None
        elif k == "reconnect_gave_up":
            if open_off is not None:
                open_off["gave_up"] = True
                open_off["total_downtime_s"] = _f(r["raw"].get("total_downtime_mono"))
                incidents.append(open_off)
                open_off = None

    if open_off is not None:
        incidents.append({**open_off, "recovered": False,
                          "note": "事件流结束时仍未恢复"})

    downtimes = [i["downtime_s"] for i in incidents if i.get("downtime_s") is not None]
    return {
        "incident_count": len(incidents),
        "unrecovered_count": sum(1 for i in incidents if not i["recovered"]),
        "gave_up_count": sum(1 for i in incidents if i.get("gave_up")),
        "downtime_s": downtimes,
        "incidents": incidents,
        "unknown_events": tl["unknown_events"],
        "mono_regressions": tl["mono_regressions"],
    }


def ai_state_changes(ev: P50Evidence) -> Dict[str, Any]:
    """AI 模块状态变化（停止 AI 后视频仍须可看）。"""
    rows = stream_event_timeline(ev)["events"]
    changes = [{"ts_ms": r["ts_ms"], "kind": r["kind"], "reason": r["raw"].get("reason")}
               for r in rows if r["kind"] in ("ai_online", "ai_offline")]
    return {
        "change_count": len(changes),
        "offline_count": sum(1 for c in changes if c["kind"] == "ai_offline"),
        "changes": changes,
    }


# --------------------------------------------------------------------------
# 客户端会话（§4.3）
# --------------------------------------------------------------------------

def client_session_summary(ev: P50Evidence) -> Dict[str, Any]:
    """按设备汇总首帧、延迟采样、会话结束。"""
    f = ev.contract.client_session_fields
    k_dev = f.get("device", "device_id")
    k_kind = f.get("kind", "event")
    k_transport = f.get("transport", "transport")
    k_ck = f.get("client_kind", "client_kind")
    k_ffl = f.get("first_frame_latency", "first_frame_latency_mono")
    k_lat = f.get("latency", "latency_mono")
    k_frames = f.get("frames_received", "frames_received")
    k_stall = f.get("stall_count", "stall_count")
    k_dur = f.get("duration", "duration_mono")

    per: Dict[str, Dict[str, Any]] = {}
    for r in ev.client_sessions:
        dev = str(r.get(k_dev, "unknown"))
        d = per.setdefault(dev, {
            "device_id": dev,
            "client_kind": r.get(k_ck),
            "transport": r.get(k_transport),
            "first_frame_latency_s": None,
            "first_frame_latency_ms": None,
            "latency_samples_s": [],
            "latency_samples_ms": [],
            "sessions": 0,
            "frames_received": 0,
            "stall_count": 0,
            "duration_s": 0.0,
        })
        kind = str(r.get(k_kind, ""))
        if kind == "first_frame":
            v = _f(r.get(k_ffl))
            if v is not None:
                d["first_frame_latency_s"] = v
                d["first_frame_latency_ms"] = ev.to_ms(v)
            if r.get(k_transport):
                d["transport"] = r.get(k_transport)
            if r.get(k_ck):
                d["client_kind"] = r.get(k_ck)
        elif kind == "latency_sample":
            v = _f(r.get(k_lat))
            if v is not None:
                d["latency_samples_s"].append(v)
                d["latency_samples_ms"].append(ev.to_ms(v))
        elif kind == "session_end":
            d["sessions"] += 1
            d["frames_received"] += _i(r.get(k_frames)) or 0
            d["stall_count"] += _i(r.get(k_stall)) or 0
            d["duration_s"] += _f(r.get(k_dur)) or 0.0

    for d in per.values():
        d["latency_n"] = len(d["latency_samples_ms"])
        d["transport"] = d.get("transport") or "unknown"
        d["client_kind"] = d.get("client_kind") or "unknown"

    return {
        "device_count": len(per),
        "devices": per,
        "record_count": len(ev.client_sessions),
        "evidence": str(ev.root / ev.contract.log_files.get("client_sessions", "")),
    }


# --------------------------------------------------------------------------
# 健康快照与可用率（§6.4）
# --------------------------------------------------------------------------

def health_availability(ev: P50Evidence) -> Dict[str, Any]:
    """按 INTERFACE §6.4 独立复算可用率。

    online 判定必须同时满足：
      stream_state == "online"  且  frame_seq 相对上一条采样严格递增。
    连续 offline 的最长区间即「单次不可用时长」。
    """
    f = ev.contract.health_fields
    k_ts = f.get("ts", "ts_mono")
    k_state = f.get("stream_state", "stream_state")
    k_seq = f.get("seq", "frame_seq")

    rows = []
    for r in ev.health:
        ts = _f(r.get(k_ts))
        if ts is None:
            continue
        rows.append({
            "ts_ms": ev.to_ms(ts),
            "stream_state": str(r.get(k_state, "")),
            "seq": _i(r.get(k_seq)),
            "raw": r,
        })
    rows.sort(key=lambda x: x["ts_ms"])

    if not rows:
        return {
            "sample_count": 0,
            "online_count": 0,
            "availability_pct": None,
            "max_outage_s": None,
            "outage_count": 0,
            "seq_stall_count": 0,
            "probe_interval_s": None,
            "max_probe_interval_s": None,
            "evidence": str(ev.root / ev.contract.log_files.get("health", "")),
            "rule": ev.contract.availability_rule,
        }

    online = 0
    seq_stall = 0
    prev_seq: Optional[int] = None
    flags: List[bool] = []
    for i, r in enumerate(rows):
        seq = r["seq"]
        state_online = r["stream_state"] == "online"
        if prev_seq is None:
            # 第一条采样建立基线，没有「上一条」可比较：
            # 只要 stream_state=online 就算 online，且不得计为 stall。
            seq_advanced = True
        else:
            seq_advanced = (seq is not None and seq > prev_seq)
        if state_online and not seq_advanced:
            seq_stall += 1
        is_online = state_online and seq_advanced
        flags.append(is_online)
        if is_online:
            online += 1
        if seq is not None:
            prev_seq = seq

    # 连续 offline 区间
    outages: List[Dict[str, Any]] = []
    start_idx: Optional[int] = None
    for i, ok in enumerate(flags):
        if not ok and start_idx is None:
            start_idx = i
        elif ok and start_idx is not None:
            outages.append({"start_ms": rows[start_idx]["ts_ms"],
                            "end_ms": rows[i]["ts_ms"],
                            "duration_s": round(
                                (rows[i]["ts_ms"] - rows[start_idx]["ts_ms"]) / 1000.0, 3)})
            start_idx = None
    if start_idx is not None:
        last = rows[-1]
        outages.append({"start_ms": rows[start_idx]["ts_ms"],
                        "end_ms": last["ts_ms"],
                        "duration_s": round(
                            (last["ts_ms"] - rows[start_idx]["ts_ms"]) / 1000.0, 3),
                        "note": "采样结束时仍未恢复"})

    intervals = [(rows[i + 1]["ts_ms"] - rows[i]["ts_ms"]) / 1000.0
                 for i in range(len(rows) - 1)]
    span_s = (rows[-1]["ts_ms"] - rows[0]["ts_ms"]) / 1000.0 if len(rows) > 1 else None

    return {
        "sample_count": len(rows),
        "online_count": online,
        "availability_pct": round(100.0 * online / len(rows), 4),
        "outage_count": len(outages),
        "max_outage_s": round(max((o["duration_s"] for o in outages), default=0.0), 3),
        "outages": outages[:20],
        "seq_stall_count": seq_stall,
        "span_s": round(span_s, 3) if span_s is not None else None,
        "probe_interval_s": round(sum(intervals) / len(intervals), 3) if intervals else None,
        "max_probe_interval_s": round(max(intervals), 3) if intervals else None,
        "evidence": str(ev.root / ev.contract.log_files.get("health", "")),
        "rule": ev.contract.availability_rule,
    }


def fps_columns(ev: P50Evidence) -> Dict[str, Any]:
    """相机输入 / AI 处理 / 网页播放 FPS 分列（INTERFACE §3.2 强制分列）。

    只统计 stream_state == "online" 的采样：断流期间 FPS 为 0 属于状态而非性能，
    混入会把「断流」误算成「帧率不达标」。
    """
    f = ev.contract.health_fields
    k_src = f.get("source_fps", "source_fps")
    k_proc = f.get("process_fps", "process_fps")
    k_web = f.get("web_fps", "web_fps")
    k_state = f.get("stream_state", "stream_state")

    from .. import numstat

    online_rows = [r for r in ev.health
                   if str(r.get(k_state, "")) == "online"]
    if not online_rows:
        online_rows = list(ev.health)

    src = [_f(r.get(k_src)) for r in online_rows]
    proc = [_f(r.get(k_proc)) for r in online_rows]
    web = [_f(r.get(k_web)) for r in online_rows]

    return {
        "source_fps": numstat.summarize(src),
        "process_fps": numstat.summarize(proc),
        "web_fps": numstat.summarize(web),
        "online_samples": len(online_rows),
        "total_samples": len(ev.health),
        "_note": ("三列必须分列，不得用相机 25 FPS 证明 30 FPS 指标；"
                  "FPS 只统计 online 采样"),
    }


# --------------------------------------------------------------------------
# 撤销事件（§2.3 / §6.2）
# --------------------------------------------------------------------------

def revoke_events(ev: P50Evidence) -> Dict[str, Any]:
    """从 auth.jsonl 提取撤销事件。"""
    out = []
    for r in ev.auth:
        if str(r.get("event", "")) == "device_revoked":
            out.append({
                "ts_unix": _f(r.get("ts_unix")),
                "device_id": r.get("device_id"),
                "by_username": r.get("by_username"),
                "reason": r.get("reason"),
            })
    return {"revoke_count": len(out), "revokes": out,
            "evidence": str(ev.root / ev.contract.log_files.get("auth", ""))}


# --------------------------------------------------------------------------
# 脱敏检查（§6.3 / N9）
# --------------------------------------------------------------------------

#: 出现即视为凭据泄露的模式
LEAK_PATTERNS = (
    ("rtsp_userinfo", r"rtsp://[^/\s:@]+:[^/\s@]+@"),
    ("bearer_token", r"(?i)authorization\s*:\s*bearer\s+(?!\*\*\*)\S+"),
    ("cookie_session", r"(?i)ec_session\s*=\s*(?!\*\*\*)\S+"),
    ("url_token", r"(?i)[?&](token|password|session|api_key)=(?!\*\*\*)\S+"),
    ("password_field", r"(?i)\"password\"\s*:\s*\"(?!\*\*\*)[^\"]+\""),
)


def scan_credential_leak(text: str, *, marker: str = "***") -> Dict[str, Any]:
    """扫描文本中的凭据泄露。marker 出现不算泄露。"""
    import re
    hits = []
    for name, pat in LEAK_PATTERNS:
        for m in re.finditer(pat, text or ""):
            hits.append({"pattern": name, "match": m.group(0)[:80]})
    return {"leak_count": len(hits), "hits": hits[:20], "marker": marker}


def scan_evidence_for_leaks(ev: P50Evidence) -> Dict[str, Any]:
    """扫描全部已加载日志的凭据泄露。"""
    import json as _json
    blobs = {
        "stream_events": "\n".join(_json.dumps(r, ensure_ascii=False) for r in ev.stream_events),
        "client_sessions": "\n".join(_json.dumps(r, ensure_ascii=False) for r in ev.client_sessions),
        "health": "\n".join(_json.dumps(r, ensure_ascii=False) for r in ev.health),
        "auth": "\n".join(_json.dumps(r, ensure_ascii=False) for r in ev.auth),
    }
    out = {}
    total = 0
    for name, text in blobs.items():
        r = scan_credential_leak(text, marker=ev.contract.redaction_marker)
        out[name] = r
        total += r["leak_count"]
    return {"total_leaks": total, "by_file": out,
            "marker": ev.contract.redaction_marker}


# ---------------------------------------------------------------------------
# R1：A2 证据桥接（客户端会话 + 终端登记 + 网络佐证）
# ---------------------------------------------------------------------------
def load_a2_bundle(root: str, contract: "Contract") -> Any:
    """按 R1 冻结格式读取 A2 证据（委托 a2_ingest，判定仍在 a2.judge_a2）。"""
    from .. import a2_ingest
    return a2_ingest.load_bundle(root, contract.log_files)


# 说明：本模块下方的 client_session_summary 为 v1 诊断用途的旧实现，
# 不再参与 A2 判定；A2 判定统一走 `evtest.a2.judge_a2`。
