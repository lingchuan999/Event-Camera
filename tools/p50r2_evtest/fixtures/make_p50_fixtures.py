"""Phase 5.0 网关日志合成夹具（对齐 INTERFACE.md v1）。

生成 logs/ 目录下的四个 JSONL：
  stream_events.jsonl    掉线与重连（§4.2）
  client_sessions.jsonl  首帧、延迟采样、会话结束（§4.3）
  health.jsonl           健康快照（§6.4）
  auth.jsonl             登录与撤销（§6.2）

场景：
  p50_ok            三端正常，含 3 次断流均恢复
  p50_unrecovered   断流未恢复
  p50_seq_stall     stream_state=online 但 frame_seq 不递增
  p50_leak          日志中出现凭据
  p50_short         时长不足（冒充长测）

**全部为合成数据，不得计为实机验收结果。**
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

P50_FIXTURES = ["p50_ok", "p50_unrecovered", "p50_seq_stall",
                "p50_leak", "p50_short"]

BASE_UNIX = 1797600000.0
DEVICES = [
    ("dev_0000000000000001", "desktop", "lan"),
    ("dev_0000000000000002", "desktop", "lan"),
    ("dev_0000000000000003", "mobile", "cellular"),
]


def _w(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _health(duration_s: float, *, interval_s: float = 5.0,
            stall_windows: Optional[List[float]] = None,
            offline_windows: Optional[List[tuple]] = None,
            fps: float = 24.0) -> List[Dict[str, Any]]:
    """生成健康快照。stall_windows 内的采样 frame_seq 不递增。"""
    stall_windows = stall_windows or []
    offline_windows = offline_windows or []
    rows = []
    n = int(duration_s / interval_s)
    seq = 1000
    for i in range(n):
        t = i * interval_s
        in_stall = any(a <= t < b for a, b in
                       [(w, w + interval_s) for w in stall_windows])
        in_offline = any(a <= t < b for a, b in offline_windows)
        if not in_stall:
            seq += int(fps * interval_s)
        rows.append({
            "ts_unix": round(BASE_UNIX + t, 6),
            "ts_mono": round(t, 6),
            "stream_state": "offline" if in_offline else "online",
            "ai_state": "online",
            "frame_seq": seq,
            "web_fps": 0.0 if in_offline else fps,
            "process_fps": 0.0 if in_offline else fps + 0.5,
            "source_fps": 0.0 if in_offline else 25.0,
            "active_clients": 3,
            "free_bytes": 412000000000,
            "used_bytes": 12884901888,
            "ram_used_mib": 4834,
            "load_1m": 1.2,
        })
    return rows


def _sessions(*, samples: int = 25, first_frame_s: float = 3.0,
              lat_base: float = 0.4, lat_spread: float = 0.8,
              stall_count: int = 0) -> List[Dict[str, Any]]:
    rows = []
    for dev, ck, tr in DEVICES:
        base = 0.4 if tr == "lan" else 1.5
        rows.append({
            "ts_unix": round(BASE_UNIX + 1.0, 6),
            "session_id": f"ses_{dev[-4:]}",
            "device_id": dev,
            "event": "first_frame",
            "client_kind": ck,
            "transport": tr,
            "connect_mono": 0.0,
            "first_frame_mono": first_frame_s,
            "first_frame_latency_mono": first_frame_s,
            "frame_seq": 1000,
        })
        for i in range(samples):
            rows.append({
                "ts_unix": round(BASE_UNIX + 10.0 + i, 6),
                "session_id": f"ses_{dev[-4:]}",
                "device_id": dev,
                "event": "latency_sample",
                "sample_index": i + 1,
                "latency_mono": round(base + (i % 10) * lat_spread / 10.0, 4),
                "frame_seq": 1000 + i * 24,
                "transport": tr,
            })
        rows.append({
            "ts_unix": round(BASE_UNIX + 1800.0, 6),
            "session_id": f"ses_{dev[-4:]}",
            "device_id": dev,
            "event": "session_end",
            "duration_mono": 1800.0,
            "frames_received": 43200,
            "stall_count": stall_count,
            "reason": "client_closed",
        })
    return rows


def _events_disconnect_recover(times: List[float],
                               recover: bool = True) -> List[Dict[str, Any]]:
    rows = [{"ts_unix": round(BASE_UNIX, 6), "ts_mono": 0.0,
             "event": "service_start", "pid": 1234,
             "version": "5.0.0", "git_commit": "d7d3dfc7cf380af5c"}]
    rows.append({"ts_unix": round(BASE_UNIX + 0.5, 6), "ts_mono": 0.5,
                 "event": "stream_online", "frame_seq": 1000})
    for i, t in enumerate(times, 1):
        rows.append({
            "ts_unix": round(BASE_UNIX + t, 6), "ts_mono": round(t, 6),
            "event": "stream_offline", "reason": "read_timeout",
            "last_frame_seq": 1000 + i * 100,
            "since_last_frame_mono": 4.2,
        })
        rows.append({
            "ts_unix": round(BASE_UNIX + t + 1.0, 6),
            "ts_mono": round(t + 1.0, 6),
            "event": "reconnect_attempt", "attempt": 1,
            "backoff_mono": 1.0, "max_attempts": 0,
        })
        if recover:
            rows.append({
                "ts_unix": round(BASE_UNIX + t + 12.0, 6),
                "ts_mono": round(t + 12.0, 6),
                "event": "reconnect_success", "attempt": 2,
                "downtime_mono": 12.0, "frame_seq_resume": 1000 + i * 100 + 1,
            })
        else:
            rows.append({
                "ts_unix": round(BASE_UNIX + t + 2.0, 6),
                "ts_mono": round(t + 2.0, 6),
                "event": "reconnect_failed", "attempt": 1, "error": "timeout",
            })
    return rows


def _auth(revoked: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = [{"ts_unix": round(BASE_UNIX + 0.1, 6), "event": "login_success",
             "username": "alice", "device_id": DEVICES[0][0],
             "role": "viewer", "client_ip": "100.x.x.x"}]
    if revoked:
        rows.append({"ts_unix": round(BASE_UNIX + 900.0, 6),
                     "event": "device_revoked", "device_id": revoked,
                     "by_username": "admin", "reason": "manual"})
    return rows


def _meta(d: Path, name: str, expected: List[str], desc: str,
          must: List[str], **extra) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({
        "fixture": name, "simulated": True,
        "expected_overall": expected,
        "description": desc,
        "must_detect": must,
        "environment": {"kind": "synthetic",
                        "note": "合成夹具，不得计为实机通过"},
        **extra,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def make_p50_ok(out: Path) -> Dict[str, Any]:
    d = out / "p50_ok"
    times = [7200.0, 43200.0, 79200.0]
    ev = _events_disconnect_recover(times)
    # AI 停止后恢复，视频仍可看（INTERFACE §4.2 ai_offline/ai_online）
    ev.append({"ts_unix": round(BASE_UNIX + 50000.0, 6), "ts_mono": 50000.0,
               "event": "ai_offline", "reason": "llama_server_down"})
    ev.append({"ts_unix": round(BASE_UNIX + 50030.0, 6), "ts_mono": 50030.0,
               "event": "ai_online", "reason": "llama_server_up"})
    _w(d / "logs" / "stream_events.jsonl", ev)
    _w(d / "logs" / "client_sessions.jsonl", _sessions())
    # 24 小时健康快照，3 次 12 秒断流 -> 可用率约 99.96%
    _w(d / "logs" / "health.jsonl",
       _health(86400.0, interval_s=10.0,
               offline_windows=[(t, t + 12.0) for t in times]))
    _w(d / "logs" / "auth.jsonl", _auth())
    _meta(d, "p50_ok", ["PASS"], "三端正常，3 次断流均恢复，24 小时运行", [],
          declared={
              "camera_source_kind": "rtsp",
              "camera_resolution": {"width": 1280, "height": 720},
              "multi_client_overlap_s": 1800.0,
              "laptop_off_verified": True,
              "usb_dependency_removed": True,
              "jetson_independent_power": True,
              "restart_recover_s": 60.0,
              "always_on_minutes": 30,
              "video_ok_during_ai_offline": True,
              "run_hours": 24,
              "no_oom": True, "no_disk_full": True, "no_manual_restart": True,
              "recording": {"enabled": True, "record_verified": True,
                            "auth_playback_verified": True,
                            "quota_verified": True, "low_space_verified": True},
          })
    return {"name": "p50_ok", "dir": str(d), "expected": ["PASS"]}


def make_p50_unrecovered(out: Path) -> Dict[str, Any]:
    d = out / "p50_unrecovered"
    times = [300.0, 900.0, 1500.0]
    _w(d / "logs" / "stream_events.jsonl",
       _events_disconnect_recover(times, recover=False))
    _w(d / "logs" / "client_sessions.jsonl", _sessions())
    _w(d / "logs" / "health.jsonl",
       _health(1800.0, offline_windows=[(t, t + 300.0) for t in times]))
    _w(d / "logs" / "auth.jsonl", _auth())
    _meta(d, "p50_unrecovered", ["FAIL"], "断流未恢复", ["A4.all_recovered"],
          declared={"camera_source_kind": "rtsp",
                     "camera_resolution": {"width": 1280, "height": 720}})
    return {"name": "p50_unrecovered", "dir": str(d), "expected": ["FAIL"]}


def make_p50_seq_stall(out: Path) -> Dict[str, Any]:
    """反例：stream_state=online 但 frame_seq 不递增。"""
    d = out / "p50_seq_stall"
    _w(d / "logs" / "stream_events.jsonl",
       _events_disconnect_recover([300.0, 900.0, 1500.0]))
    _w(d / "logs" / "client_sessions.jsonl", _sessions())
    _w(d / "logs" / "health.jsonl",
       _health(1800.0, stall_windows=[100.0, 200.0, 300.0, 400.0, 500.0]))
    _w(d / "logs" / "auth.jsonl", _auth())
    _meta(d, "p50_seq_stall", ["FAIL"],
          "stream_state=online 但 frame_seq 未递增（旧帧冒充实时）",
          ["A6.seq_stall"],
          declared={"camera_source_kind": "rtsp",
                     "camera_resolution": {"width": 1280, "height": 720},
                     "run_hours": 24})
    return {"name": "p50_seq_stall", "dir": str(d), "expected": ["FAIL"]}


def make_p50_leak(out: Path) -> Dict[str, Any]:
    """反例：日志中出现凭据。"""
    d = out / "p50_leak"
    ev = _events_disconnect_recover([300.0])
    ev.append({"ts_unix": round(BASE_UNIX + 400.0, 6), "ts_mono": 400.0,
               "event": "reconnect_attempt", "attempt": 2,
               "detail": "rtsp://cam:s3cret@192.168.1.50:554/stream1"})
    _w(d / "logs" / "stream_events.jsonl", ev)
    _w(d / "logs" / "client_sessions.jsonl", _sessions())
    _w(d / "logs" / "health.jsonl", _health(1800.0))
    _w(d / "logs" / "auth.jsonl", _auth())
    _meta(d, "p50_leak", ["FAIL"], "日志中出现 RTSP 口令", ["A5.credential_leak"],
          declared={"camera_source_kind": "rtsp",
                     "camera_resolution": {"width": 1280, "height": 720}})
    return {"name": "p50_leak", "dir": str(d), "expected": ["FAIL"]}


def make_p50_short(out: Path) -> Dict[str, Any]:
    """反例：时长不足冒充长测。"""
    d = out / "p50_short"
    _w(d / "logs" / "stream_events.jsonl",
       _events_disconnect_recover([100.0]))
    _w(d / "logs" / "client_sessions.jsonl", _sessions())
    _w(d / "logs" / "health.jsonl", _health(1251.54))
    _w(d / "logs" / "auth.jsonl", _auth())
    _meta(d, "p50_short", ["FAIL", "NOT_RUN"],
          "仅 1251.54 秒，冒充 24 小时运行", ["A6.run_hours"],
          declared={"camera_source_kind": "rtsp",
                     "camera_resolution": {"width": 1280, "height": 720},
                     "run_hours": 0.35})
    return {"name": "p50_short", "dir": str(d), "expected": ["FAIL", "NOT_RUN"]}


BUILDERS = {
    "p50_ok": make_p50_ok,
    "p50_unrecovered": make_p50_unrecovered,
    "p50_seq_stall": make_p50_seq_stall,
    "p50_leak": make_p50_leak,
    "p50_short": make_p50_short,
}


def build_p50(out_dir: str) -> List[Dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in P50_FIXTURES:
        manifest.append(BUILDERS[name](out))
    (out / "P50_MANIFEST.json").write_text(json.dumps({
        "fixtures": manifest,
        "simulated": True,
        "warning": "全部为合成数据，不得计为实机验收结果",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    for m in build_p50(target):
        print(f"{m['name']:20s} expected={m['expected']} dir={m['dir']}")
