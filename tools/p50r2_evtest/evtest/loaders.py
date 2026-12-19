"""参数化输入读取：JSONL / CSV / JSON / 文本。

所有输入都是文件路径，不写死任何目录。字段名由契约映射，
因此对齐 INTERFACE.md 时只需改契约 JSON。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .contract import Contract
from .frames import FrameRecord
from .stream import LatencySample, StreamEvent


class InputError(Exception):
    """输入文件缺失或格式不符。绝不静默降级。"""


def _num(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> Optional[int]:
    f = _num(v)
    return int(f) if f is not None else None


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"文件不存在: {path}")
    out = []
    with p.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise InputError(f"{path}:{ln} JSON 解析失败: {e}") from e
    return out


def read_csv(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"文件不存在: {path}")
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: str) -> Any:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"文件不存在: {path}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"文件不存在: {path}")
    return p.read_text(encoding="utf-8", errors="replace")


def load_frames(path: str, contract: Contract,
                *, fmt: Optional[str] = None) -> List[FrameRecord]:
    """按契约字段映射读取帧记录。fmt: jsonl / csv，缺省按后缀推断。

    时间字段按契约 `time.to_ms` 从契约单位（INTERFACE v1 为秒）换算为毫秒。
    """
    fmt = fmt or ("csv" if str(path).lower().endswith(".csv") else "jsonl")
    rows = read_csv(path) if fmt == "csv" else read_jsonl(path)
    f = contract.frame_fields
    k_ts = f.get("ts", "ts_ms")
    k_seq = f.get("seq", "frame_idx")
    k_unix = f.get("unix")
    k_loop = f.get("loop_idx")
    k_lb = f.get("loop_boundary")
    k_df = f.get("decode_fail")
    scale = contract.to_ms

    out: List[FrameRecord] = []
    for r in rows:
        ts = _num(r.get(k_ts))
        if ts is None:
            continue
        out.append(FrameRecord(
            ts_ms=ts * scale,
            seq=_int(r.get(k_seq)) if k_seq else None,
            wall_ts_ms=(_num(r.get(k_unix)) * scale) if k_unix and
            _num(r.get(k_unix)) is not None else None,
            loop_idx=_int(r.get(k_loop)) if k_loop else None,
            loop_boundary=_int(r.get(k_lb)) if k_lb else None,
            decode_fail=_int(r.get(k_df)) if k_df else None,
            extra=dict(r),
        ))
    if not out:
        raise InputError(f"{path}: 未解析到任何带时间戳的帧记录（字段 {k_ts}）")
    return out


def _map_kind(raw: str, kinds: Dict[str, List[str]]) -> str:
    """把字面事件名映射到逻辑类别；未知值原样保留。"""
    r = (raw or "").strip()
    for logical, literals in kinds.items():
        if r in literals or r.lower() == logical.lower():
            return logical
    return r or "unknown"


def load_events(path: str, contract: Contract,
                *, fmt: Optional[str] = None) -> List[StreamEvent]:
    """按契约读取事件记录。时间字段换算为毫秒。"""
    fmt = fmt or ("csv" if str(path).lower().endswith(".csv") else "jsonl")
    rows = read_csv(path) if fmt == "csv" else read_jsonl(path)
    f = contract.event_fields
    k_ts = f.get("ts", "ts_mono_ms")
    k_dev = f.get("device", contract.device_id_field)
    k_kind = f.get("kind", "event")
    k_detail = f.get("detail", "detail")
    k_seq = f.get("seq")
    kinds = contract.event_kinds
    scale = contract.to_ms

    out: List[StreamEvent] = []
    for r in rows:
        ts = _num(r.get(k_ts))
        if ts is None:
            continue
        out.append(StreamEvent(
            ts_ms=ts * scale,
            kind=_map_kind(str(r.get(k_kind, "")), kinds),
            device=r.get(k_dev),
            detail=str(r.get(k_detail, "") or ""),
            seq=_int(r.get(k_seq)) if k_seq else None,
            extra=dict(r),
        ))
    return out


def load_latency(path: str, contract: Contract,
                 *, fmt: Optional[str] = None) -> List[LatencySample]:
    """按契约读取延迟采样。

    `latency_ms` 字段名已表明单位为毫秒，不再换算；
    时间戳字段按契约换算为毫秒。
    """
    fmt = fmt or ("csv" if str(path).lower().endswith(".csv") else "jsonl")
    rows = read_csv(path) if fmt == "csv" else read_jsonl(path)
    f = (contract.raw.get("latency_record") or {}).get("fields", {})
    k_ts = f.get("ts", "ts_mono_ms")
    k_dev = f.get("device", contract.device_id_field)
    k_lat = f.get("latency_ms", "latency_ms")
    k_m = f.get("method", "method")
    k_net = f.get("network", "network")
    scale = contract.to_ms

    out: List[LatencySample] = []
    for r in rows:
        lat = _num(r.get(k_lat))
        if lat is None:
            continue
        ts = _num(r.get(k_ts))
        out.append(LatencySample(
            ts_ms=(ts * scale) if ts is not None else 0.0,
            latency_ms=lat,
            device=r.get(k_dev),
            method=str(r.get(k_m, "unknown") or "unknown"),
            network=str(r.get(k_net, "unknown") or "unknown"),
        ))
    return out


def write_json(path: str, data: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=False)
    return str(p)
