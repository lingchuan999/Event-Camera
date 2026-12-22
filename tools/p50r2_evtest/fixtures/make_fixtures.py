"""合成夹具生成器。

每个夹具对应一个反例或基线，用于验证「工具能识别问题」。
**全部为合成数据，不得计为实机验收结果。**

夹具清单：
  normal                  正常基线
  clock_regression        时钟倒退
  disconnect_unrecovered  断流未恢复
  duplicate_old_frames    重复旧帧
  revoke_still_readable   撤权后仍可读（由 mock_server 故障开关覆盖）
  segment_unauthorized    未授权分片可访问（同上）
  sampling_missing        采样缺失
  fake_1251_as_1800       1251.54 秒冒充 1800 秒成功
  stale_stream            HTTP 200 但无新帧
  multi_device_partial    多端缺一端
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

FIXTURES = [
    "normal", "clock_regression", "disconnect_unrecovered",
    "duplicate_old_frames", "sampling_missing", "fake_1251_as_1800",
    "stale_stream", "multi_device_partial", "multi_device_ok",
]

ALL_FIXTURES = FIXTURES


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _frames(duration_s: float, fps: float = 30.0, *, start_ms: float = 0.0,
            jitter_ms: float = 0.0, seed: int = 7) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)
    rows = []
    n = int(duration_s * fps)
    for i in range(n):
        ts = start_ms + i * (1000.0 / fps)
        if jitter_ms:
            ts += rnd.uniform(-jitter_ms, jitter_ms)
        rows.append({
            # INTERFACE v1 §3.3 流帧头；时间单位为秒
            "X-Frame-Seq": i + 1,
            "X-Frame-Mono": round(ts / 1000.0, 6),
            "X-Frame-Unix": round(1797600000.0 + ts / 1000.0, 6),
            "X-Source-State": "online",
            "X-AI-State": "online",
            "X-Client-Latency-Ms": 120,
        })
    return rows


def _latency(n: int, base_ms: float, spread_ms: float, device: str,
             network: str, *, seed: int = 11, method: str = "synced_clock") -> List[Dict[str, Any]]:
    rnd = random.Random(seed)
    return [{
        "ts_mono": round(i * 1.0, 6),
        "device_id": device,
        "latency_ms": round(base_ms + rnd.uniform(0, spread_ms), 3),
        "method": method,
        "network": network,
    } for i in range(n)]


# --------------------------------------------------------------------------
# 各夹具
# --------------------------------------------------------------------------

def make_normal(out: Path) -> Dict[str, Any]:
    d = out / "normal"
    # 用 60 FPS 合成，保证每个完整秒都 >= 30 帧。
    # 注意：恰好 30 FPS 加抖动会在整数秒分桶边界上产生 29/30/31 抖动，
    # 那是本项目已知的口径耦合问题，不能当作「正常基线」。
    _write_jsonl(d / "frames.jsonl", _frames(60.0, 60.0, jitter_ms=1.0))
    _write_jsonl(d / "events.jsonl", [
        {"ts_mono": 0.0, "ts_unix": 1797600000.0, "device_id": "pc_a", "event": "stream_online"},
        {"ts_mono": 0.5, "ts_unix": 1797600000.5, "device_id": "pc_a", "event": "stream_online"},
    ])
    _write_jsonl(d / "latency.jsonl",
                 _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "normal", "simulated": True,
        "target_seconds": 60.0,
        "expected_overall": ["PASS"],
        "description": "正常基线：单调时钟、无缺帧、采样充足、60FPS 合成",
    })
    return {"name": "normal", "dir": str(d), "expected": ["PASS"]}


def make_clock_regression(out: Path) -> Dict[str, Any]:
    d = out / "clock_regression"
    rows = _frames(30.0, 30.0)
    # 在第 300 帧处把时间戳往回拨 5 秒
    for i in range(300, len(rows)):
        rows[i]["X-Frame-Mono"] = round(rows[i]["X-Frame-Mono"] - 5.0, 6)
    _write_jsonl(d / "frames.jsonl", rows)
    _write_jsonl(d / "events.jsonl", [])
    _write_jsonl(d / "latency.jsonl", _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "clock_regression", "simulated": True,
        "target_seconds": 30.0, "expected_overall": ["FAIL"],
        "description": "时钟倒退：第 300 帧起时间戳回拨 5 秒",
        "must_detect": ["frames.clock_monotonic"],
    })
    return {"name": "clock_regression", "dir": str(d), "expected": ["FAIL"]}


def make_disconnect_unrecovered(out: Path) -> Dict[str, Any]:
    d = out / "disconnect_unrecovered"
    _write_jsonl(d / "frames.jsonl", _frames(30.0, 30.0))
    _write_jsonl(d / "events.jsonl", [
        {"ts_mono": 1.0, "ts_unix": 1797600001.0, "device_id": "pc_a", "event": "stream_online"},
        {"ts_mono": 1.5, "ts_unix": 1797600001.5, "device_id": "pc_a", "event": "stream_online"},
        {"ts_mono": 10.0, "ts_unix": 1797600010.0, "device_id": "pc_a", "event": "stream_offline", "reason": "read_timeout", "since_last_frame_mono": 5.01},
        {"ts_mono": 12.0, "ts_unix": 1797600012.0, "device_id": "pc_a", "event": "reconnect_attempt", "attempt": 1, "backoff_mono": 1.0},
        # 之后再无 recovered
        {"ts_mono": 20.0, "ts_unix": 1797600020.0, "device_id": "pc_a", "event": "stream_offline", "reason": "read_timeout", "since_last_frame_mono": 6.0},
    ])
    _write_jsonl(d / "latency.jsonl", _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "disconnect_unrecovered", "simulated": True,
        "target_seconds": 30.0, "expected_overall": ["FAIL"],
        "description": "断流未恢复：两次断流，第二次无离线标记、无恢复",
        "must_detect": ["recovery.all_recovered", "recovery.offline_marked"],
    })
    return {"name": "disconnect_unrecovered", "dir": str(d), "expected": ["FAIL"]}


def make_duplicate_old_frames(out: Path) -> Dict[str, Any]:
    d = out / "duplicate_old_frames"
    rows = _frames(30.0, 30.0)
    # 把第 200-260 帧的序号与时间戳回退成第 100 帧的内容（重放旧帧）
    for i in range(200, 260):
        rows[i]["X-Frame-Seq"] = rows[100]["X-Frame-Seq"]
        rows[i]["X-Frame-Mono"] = rows[100]["X-Frame-Mono"]
    _write_jsonl(d / "frames.jsonl", rows)
    _write_jsonl(d / "events.jsonl", [])
    _write_jsonl(d / "latency.jsonl", _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "duplicate_old_frames", "simulated": True,
        "target_seconds": 30.0, "expected_overall": ["FAIL"],
        "description": "重复旧帧：60 帧回退为第 101 帧内容",
        "must_detect": ["frames.no_duplicate_seq", "frames.seq_monotonic",
                        "frames.clock_monotonic"],
    })
    return {"name": "duplicate_old_frames", "dir": str(d), "expected": ["FAIL"]}


def make_sampling_missing(out: Path) -> Dict[str, Any]:
    d = out / "sampling_missing"
    _write_jsonl(d / "frames.jsonl", _frames(30.0, 30.0))
    _write_jsonl(d / "events.jsonl", [])
    # 只有 5 次采样，远低于 20 次门控
    _write_jsonl(d / "latency.jsonl", _latency(5, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "sampling_missing", "simulated": True,
        "target_seconds": 30.0, "expected_overall": ["NOT_EVALUABLE"],
        "description": "采样缺失：延迟采样仅 5 次，不足 20 次门控",
        "must_detect": ["latency.samples.pc_a"],
    })
    return {"name": "sampling_missing", "dir": str(d), "expected": ["NOT_EVALUABLE"]}


def make_fake_1251_as_1800(out: Path) -> Dict[str, Any]:
    """核心反例：1251.54 秒冒充 1800 秒成功。"""
    d = out / "fake_1251_as_1800"
    rows = _frames(1251.54, 53.03)
    _write_jsonl(d / "frames.jsonl", rows)
    _write_jsonl(d / "events.jsonl", [])
    _write_jsonl(d / "latency.jsonl", _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "session.json", {
        "run_id": "fake_1251_as_1800",
        "target_seconds": 1800.0,
        "frame_count": len(rows),
        "self_reported": {
            "status": "PASS",
            "criteria_passed": True,
            "actual_elapsed_s": 0.0,
        },
        "log_spans": [{"frames": 66363, "elapsed_s": 1251.54}],
        "exit_signal": "SIGTERM",
        "exit_code": None,
        "trigger_terminal": {
            "pending_left_at_exit": True,
            "incomplete": 1,
            "partition_valid": False,
        },
        "git_commit": "d7d3dfc7cf380af5c1dab5e29ebf74eeefa5367b",
        "git_dirty": False,
        "input_type": "playback",
        "evidence_paths": [str(d / "frames.jsonl"), str(d / "session.json")],
        "note": "复刻 long_30m 的失败形态：自报 PASS、actual_elapsed_s=0、"
                "实际跨度 1251.54s、目标 1800s、触发 415=414+1+0",
    })
    _write_json(d / "meta.json", {
        "fixture": "fake_1251_as_1800", "simulated": True,
        "target_seconds": 1800.0, "expected_overall": ["INTERRUPTED", "INVALID"],
        "description": "1251.54 秒冒充 1800 秒成功",
        "must_detect": ["session.duration", "session.self_report_consistent",
                        "session.exit", "session.trigger_terminal"],
    })
    return {"name": "fake_1251_as_1800", "dir": str(d), "expected": ["INTERRUPTED", "INVALID"]}


def make_stale_stream(out: Path) -> Dict[str, Any]:
    """HTTP 200 但无新解码帧。"""
    d = out / "stale_stream"
    # 只有 3 帧，远低于「可观看」要求
    _write_jsonl(d / "frames.jsonl", _frames(0.1, 30.0))
    _write_jsonl(d / "events.jsonl", [
        {"ts_mono": 0.0, "ts_unix": 1797600000.0, "device_id": "pc_a", "event": "stream_online"},
    ])
    _write_jsonl(d / "latency.jsonl", _latency(25, 300, 400, "pc_a", "lan"))
    _write_json(d / "meta.json", {
        "fixture": "stale_stream", "simulated": True,
        "target_seconds": 30.0, "expected_overall": ["FAIL"],
        "http_ok": True,
        "min_decoded_frames": 100,
        "description": "网页有响应但只有 3 个解码帧，不得判可观看",
        "must_detect": ["frames.decoded_frames"],
    })
    return {"name": "stale_stream", "dir": str(d), "expected": ["FAIL"]}


def make_multi_device_ok(out: Path) -> Dict[str, Any]:
    d = out / "multi_device_ok"
    dur = 120.0
    for dev, net in (("pc_a", "lan"), ("pc_b", "lan"), ("phone", "cellular")):
        _write_jsonl(d / f"frames_{dev}.jsonl",
                     _frames(dur, 25.0, jitter_ms=2.0, seed=hash(dev) % 1000))
        _write_jsonl(d / f"latency_{dev}.jsonl",
                     _latency(25, 400 if net == "lan" else 1500,
                              600 if net == "lan" else 2000, dev, net,
                              seed=hash(dev) % 997))
    _write_json(d / "devices.json", {
        "session_start_ts_ms": 0.0,
        "devices": [
            {"device_id": "pc_a", "role": "pc", "network": "lan",
             "first_frame_ts_ms": 1200.0, "http_ok": True},
            {"device_id": "pc_b", "role": "pc", "network": "lan",
             "first_frame_ts_ms": 1800.0, "http_ok": True},
            {"device_id": "phone", "role": "phone", "network": "cellular",
             "first_frame_ts_ms": 4500.0, "http_ok": True},
        ],
        "min_overlap_s": 60.0,
    })
    _write_json(d / "meta.json", {
        "fixture": "multi_device_ok", "simulated": True,
        "expected_overall": ["PASS"],
        "description": "三端同时观看基线（含手机蜂窝）",
    })
    return {"name": "multi_device_ok", "dir": str(d), "expected": ["PASS"]}


def make_multi_device_partial(out: Path) -> Dict[str, Any]:
    d = out / "multi_device_partial"
    dur = 120.0
    for dev, net in (("pc_a", "lan"), ("phone", "cellular")):
        _write_jsonl(d / f"frames_{dev}.jsonl", _frames(dur, 25.0, jitter_ms=2.0))
        _write_jsonl(d / f"latency_{dev}.jsonl",
                     _latency(25, 400, 600, dev, net))
    _write_json(d / "devices.json", {
        "session_start_ts_ms": 0.0,
        "devices": [
            {"device_id": "pc_a", "role": "pc", "network": "lan",
             "first_frame_ts_ms": 1200.0, "http_ok": True},
            {"device_id": "phone", "role": "phone", "network": "cellular",
             "first_frame_ts_ms": 4500.0, "http_ok": True},
        ],
        "required_devices": ["pc_a", "pc_b", "phone"],
        "min_overlap_s": 60.0,
    })
    _write_json(d / "meta.json", {
        "fixture": "multi_device_partial", "simulated": True,
        "expected_overall": ["NOT_EVALUABLE"],
        "description": "缺 pc_b 一端，三端重叠无法计算",
        "must_detect": ["multidevice.all_present", "multidevice.overlap"],
    })
    return {"name": "multi_device_partial", "dir": str(d), "expected": ["NOT_EVALUABLE"]}


BUILDERS = {
    "normal": make_normal,
    "clock_regression": make_clock_regression,
    "disconnect_unrecovered": make_disconnect_unrecovered,
    "duplicate_old_frames": make_duplicate_old_frames,
    "sampling_missing": make_sampling_missing,
    "fake_1251_as_1800": make_fake_1251_as_1800,
    "stale_stream": make_stale_stream,
    "multi_device_ok": make_multi_device_ok,
    "multi_device_partial": make_multi_device_partial,
}


def build_all(out_dir: str) -> List[Dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in FIXTURES:
        fn = BUILDERS.get(name)
        if fn is None:
            continue
        manifest.append(fn(out))
    _write_json(out / "MANIFEST.json", {
        "fixtures": manifest,
        "simulated": True,
        "warning": "全部为合成数据，不得计为实机验收结果",
    })
    return manifest


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    for m in build_all(target):
        print(f"{m['name']:26s} expected={m['expected']:16s} dir={m['dir']}")
