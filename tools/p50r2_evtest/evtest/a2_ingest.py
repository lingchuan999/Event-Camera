"""Phase 5.0-R2 证据解析：把冻结格式 JSONL 读成 `evtest.a2` 的归一化模型。

字段名来源：`INTERFACE-R1.md`（客户端会话沿用）+ R2 扩展
（run manifest / 逐帧离线导入）。**冻结契约 `CONTRACT-READY-R2.md` 发布后
以契约为准**；字段名集中在 `a2_ingest` 与 `contract.json` 的 `p50r2` 段。

**不做宽松类型转换**：类型不对的记录保留原始值并写入 `type_errors`，
由判定层给出排除原因（禁止把非法输入吞成合法值）。

文件：
  logs/client_sessions.jsonl        → Rec
  logs/test_registry.jsonl          → RegistryEntry
  logs/test_network_evidence.jsonl  → NetworkEvidence
  logs/test_e2e_import.jsonl        → ImportRow
  run_manifest.json / .jsonl        → RunManifest
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import a2

_MISSING = object()


def _strict_num(v: Any) -> Optional[float]:
    """严格数值：int/float 且有限；bool/str 一律 None。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _strict_int(v: Any) -> Optional[int]:
    """严格整数：仅 int（排除 bool；不接受 float/str）。"""
    return v if type(v) is int else None


def _strict_bool(v: Any) -> Optional[bool]:
    return v if type(v) is bool else None


def _str(v: Any) -> Optional[str]:
    if not isinstance(v, str):
        return None
    return v if v != "" else None


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    return type(v).__name__


def _read_jsonl(path: Path) -> Tuple[List[Tuple[int, Dict[str, Any]]], List[Dict[str, Any]]]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    errors: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append({"file": str(path), "line": line_no,
                               "error": f"JSON 解析失败: {e}"})
                continue
            if not isinstance(obj, dict):
                errors.append({"file": str(path), "line": line_no,
                               "error": "行不是 JSON 对象"})
                continue
            rows.append((line_no, obj))
    return rows, errors


# ---------------------------------------------------------------------------
# 客户端会话记录
# ---------------------------------------------------------------------------

def _rec_from_row(row: Dict[str, Any], line: int, file: str) -> a2.Rec:
    te: List[str] = []

    # client_seq：严格正整数；缺字段记 missing，其他类型记 bad_type
    raw_cs = row.get("client_seq", _MISSING)
    if raw_cs is _MISSING:
        cs_state, cs_val = "missing", None
    elif type(raw_cs) is int:
        cs_state, cs_val = "ok", raw_cs
    else:
        cs_val = None
        cs_state = f"bad_type:{_type_name(raw_cs)}"
        te.append(f"client_seq:{_type_name(raw_cs)}")

    def strict_int_field(key: str) -> Optional[int]:
        raw = row.get(key, _MISSING)
        if raw is _MISSING or raw is None:
            return None
        v = _strict_int(raw)
        if v is None:
            te.append(f"{key}:{_type_name(raw)}")
        return v

    def strict_bool_field(key: str) -> Optional[bool]:
        raw = row.get(key, _MISSING)
        if raw is _MISSING or raw is None:
            return None
        v = _strict_bool(raw)
        if v is None:
            te.append(f"{key}:{_type_name(raw)}")
        return v

    def strict_num_field(key: str) -> Optional[float]:
        raw = row.get(key, _MISSING)
        if raw is _MISSING or raw is None:
            return None
        v = _strict_num(raw)
        if v is None:
            te.append(f"{key}:{_type_name(raw) if isinstance(raw, (str, bool))
                      or raw is None or type(raw) not in (int, float)
                      else 'non_finite'}")
        return v

    return a2.Rec(
        event=str(row.get("event") or ""),
        line=line, file=file,
        schema_revision=_str(row.get("schema_revision")),
        run_id=_str(row.get("run_id")),
        candidate_sha=_str(row.get("candidate_sha")),
        scenario=_str(row.get("scenario")),
        gateway_clock_id=_str(row.get("gateway_clock_id")),
        # p50r2 记录必须自带 terminal_id；旧格式（非 p50r2）仅为缺口诊断
        # 借用 device_id/client_id 作标签，schema 检查已判 BLOCKED，不会升级通过。
        terminal_id=(_str(row.get("terminal_id"))
                     or (None if (_str(row.get("schema_revision")) == a2.SCHEMA_REVISION)
                         else (_str(row.get("device_id")) or _str(row.get("client_id"))))),
        connection_id=_str(row.get("connection_id")),
        ts_mono=strict_num_field("ts_mono"),
        ts_unix=strict_num_field("ts_unix"),
        client_seq=cs_val,
        client_seq_state=cs_state,
        client_mono_ms=strict_num_field("client_mono_ms"),
        client_request_start_mono_ms=strict_num_field("client_request_start_mono_ms"),
        client_first_display_mono_ms=strict_num_field("client_first_display_mono_ms"),
        first_display_latency_ms=strict_num_field("first_display_latency_ms"),
        client_display_mono_ms=strict_num_field("client_display_mono_ms"),
        source_frame_seq=strict_int_field("source_frame_seq"),
        visible=strict_bool_field("visible"),
        frame_fresh=strict_bool_field("frame_fresh"),
        displayed_frames=strict_int_field("displayed_frames"),
        stall_count=strict_int_field("stall_count"),
        stall_ms=strict_num_field("stall_ms"),
        network_kind=_str(row.get("network_kind")),
        sample_index=strict_int_field("sample_index"),
        e2e_latency_ms=strict_num_field("e2e_latency_ms"),
        e2e_basis=_str(row.get("e2e_basis")),
        e2e_error_ms=strict_num_field("e2e_error_ms"),
        proxy_latency_ms=strict_num_field("proxy_latency_ms"),
        clock_error_ms=strict_num_field("clock_error_ms"),
        kind=_str(row.get("kind")),
        detail=_str(row.get("detail")),
        reason=_str(row.get("reason")),
        duration_client_mono_ms=strict_num_field("duration_client_mono_ms"),
        first_frame_latency_mono=strict_num_field("first_frame_latency_mono"),
        transport=_str(row.get("transport")),
        client_kind=_str(row.get("client_kind")),
        type_errors=te,
        raw=row,
    )


def records_from_rows(rows: List[Dict[str, Any]], file: str = "<mem>") -> List[a2.Rec]:
    return [_rec_from_row(r, i + 1, file) for i, r in enumerate(rows)]


# ---------------------------------------------------------------------------
# 运行清单（run manifest）
# ---------------------------------------------------------------------------

def manifest_from_obj(obj: Dict[str, Any], *, file: str = "", line: int = 0
                      ) -> a2.RunManifest:
    def pick(*keys):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        return None

    raw_terminals = pick("terminals", "terminal_ids", "devices")
    terminals: List[str] = []
    if isinstance(raw_terminals, list):
        for t in raw_terminals:
            if isinstance(t, str):
                terminals.append(t)
            elif isinstance(t, dict) and isinstance(t.get("terminal_id"), str):
                terminals.append(t["terminal_id"])

    lp = pick("latency_path", "latency_paths", "latency_source", "latency_sources")
    latency_path: Dict[str, str] = {}
    if isinstance(lp, dict):
        for k, v in lp.items():
            if isinstance(k, str) and isinstance(v, str):
                latency_path[k] = v
    elif isinstance(lp, list):
        for item in lp:
            if isinstance(item, dict):
                tid = item.get("terminal_id")
                path = item.get("path") or item.get("latency_path") or item.get("source")
                if isinstance(tid, str) and isinstance(path, str):
                    latency_path[tid] = path

    return a2.RunManifest(
        schema_revision=_str(pick("schema_revision")),
        run_id=_str(pick("run_id")),
        candidate_sha=_str(pick("candidate_sha")),
        scenario=_str(pick("scenario")),
        gateway_clock_id=_str(pick("gateway_clock_id")),
        terminals=terminals,
        latency_path=latency_path,
        file=file, line=line, raw=obj,
    )


def manifest_from_text(text: str, file: str = "<manifest>"
                       ) -> Tuple[Optional[a2.RunManifest], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    s = text.strip()
    if not s:
        return None, [{"file": file, "line": 0, "error": "空清单"}]
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return manifest_from_obj(obj, file=file, line=1), errors
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return manifest_from_obj(obj[0], file=file, line=1), errors
    except json.JSONDecodeError:
        pass
    cand = None
    for ln, line in enumerate(s.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append({"file": file, "line": ln, "error": f"JSON 解析失败: {e}"})
            continue
        if not isinstance(o, dict):
            continue
        ev = str(o.get("event") or "")
        if ev in ("run_manifest", "manifest"):
            cand = (ln, o)
            break
        if cand is None:
            cand = (ln, o)
    if cand is None:
        errors.append({"file": file, "line": 0, "error": "未找到运行清单记录"})
        return None, errors
    return manifest_from_obj(cand[1], file=file, line=cand[0]), errors


# ---------------------------------------------------------------------------
# 终端登记
# ---------------------------------------------------------------------------

def registry_from_rows(rows: List[Dict[str, Any]],
                       file: str = "<registry>") -> List[a2.RegistryEntry]:
    out: List[a2.RegistryEntry] = []
    for i, r in enumerate(rows):
        if str(r.get("event") or "") != "terminal_registered":
            continue
        tid = _str(r.get("terminal_id"))
        if not tid:
            continue
        out.append(a2.RegistryEntry(
            terminal_id=tid,
            expected_kind=str(r.get("expected_kind") or "unknown"),
            expected_network=str(r.get("expected_network") or "unknown"),
            verification_method=str(r.get("verification_method") or "none"),
            verification_ref=_str(r.get("verification_ref")),
            verified_unix=_strict_num(r.get("verified_unix")),
            schema_revision=_str(r.get("schema_revision")),
            run_id=_str(r.get("run_id")),
            candidate_sha=_str(r.get("candidate_sha")),
            scenario=_str(r.get("scenario")),
            gateway_clock_id=_str(r.get("gateway_clock_id")),
            ts_mono=_strict_num(r.get("ts_mono")),
            line=i + 1, file=file,
        ))
    return out


# ---------------------------------------------------------------------------
# 网络证明
# ---------------------------------------------------------------------------

def network_evidence_from_rows(rows: List[Dict[str, Any]],
                               file: str = "<network>") -> List[a2.NetworkEvidence]:
    out: List[a2.NetworkEvidence] = []
    for i, r in enumerate(rows):
        if str(r.get("event") or "") not in ("network_evidence", "network_verified"):
            continue
        tid = _str(r.get("terminal_id"))
        if not tid:
            continue
        out.append(a2.NetworkEvidence(
            terminal_id=tid,
            connection_id=_str(r.get("connection_id")),
            network_kind=str(r.get("network_kind") or "unknown"),
            method=str(r.get("method") or "none"),
            evidence_ref=_str(r.get("evidence_ref")),
            verified_from_unix=_strict_num(r.get("verified_from_unix")),
            verified_to_unix=_strict_num(r.get("verified_to_unix")),
            schema_revision=_str(r.get("schema_revision")),
            run_id=_str(r.get("run_id")),
            candidate_sha=_str(r.get("candidate_sha")),
            scenario=_str(r.get("scenario")),
            gateway_clock_id=_str(r.get("gateway_clock_id")),
            ts_mono=_strict_num(r.get("ts_mono")),
            line=i + 1, file=file,
        ))
    return out


# ---------------------------------------------------------------------------
# 逐帧离线导入
# ---------------------------------------------------------------------------

IMPORT_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "event": ("event", "type"),
    "batch_id": ("import_batch_id", "batch_id", "import_id"),
    "batch_total": ("batch_total", "expected_samples", "batch_size",
                    "record_count", "total_frames"),
    "batch_complete": ("batch_complete", "complete", "is_complete"),
    "method": ("method", "measurement_method"),
    "evidence_ref": ("evidence_ref", "evidence"),
    "frame_ref": ("frame_ref", "frame", "locating_frame"),
    "source_frame_seq": ("source_frame_seq", "frame_seq", "source_seq"),
    "e2e_latency_ms": ("e2e_latency_ms", "latency_ms", "value_ms"),
    "e2e_error_ms": ("e2e_error_ms", "error_ms"),
    "operator": ("operator", "imported_by"),
    "verified_unix": ("verified_unix", "imported_unix"),
    "batch_digest": ("batch_digest", "digest"),
    "batch_method": ("batch_method",),
    "e2e_basis": ("e2e_basis",),
}

IMPORT_SAMPLE_EVENTS = ("e2e_import_sample", "e2e_import", "import_sample")
IMPORT_SUMMARY_EVENTS = ("e2e_import_summary", "import_summary", "e2e_import_count")


def _pick_alias(r: Dict[str, Any], key: str) -> Any:
    for name in IMPORT_FIELD_ALIASES.get(key, (key,)):
        if name in r:
            return r[name]
    return _MISSING


def import_rows_from_rows(rows: List[Dict[str, Any]],
                          file: str = "<import>") -> List[a2.ImportRow]:
    out: List[a2.ImportRow] = []
    for i, r in enumerate(rows):
        ev_raw = _pick_alias(r, "event")
        ev = ev_raw if isinstance(ev_raw, str) else ""
        is_summary = ev in ("e2e_import_batch",) + IMPORT_SUMMARY_EVENTS
        is_sample = ev in IMPORT_SAMPLE_EVENTS

        def strict_int(key: str):
            raw = _pick_alias(r, key)
            if raw is _MISSING or raw is None:
                return None, None
            v = _strict_int(raw)
            return v, (None if v is not None else _type_name(raw))

        def strict_num(key: str):
            raw = _pick_alias(r, key)
            if raw is _MISSING or raw is None:
                return None, None
            v = _strict_num(raw)
            bad = None if v is not None else (
                "non_finite" if isinstance(raw, (int, float)) and not isinstance(raw, bool)
                else _type_name(raw))
            return v, bad

        def strict_str(key: str):
            raw = _pick_alias(r, key)
            if raw is _MISSING or raw is None:
                return None
            return _str(raw)

        sfs, e_sfs = strict_int("source_frame_seq")
        val, e_val = strict_num("e2e_latency_ms")
        err, e_err = strict_num("e2e_error_ms")
        btotal, e_btotal = strict_int("batch_total")
        summary_samples, e_summary_samples = strict_int("samples")
        raw_complete = _pick_alias(r, "batch_complete")
        bcomplete, e_bc = None, None
        if raw_complete is not _MISSING and raw_complete is not None:
            bcomplete = _strict_bool(raw_complete)
            if bcomplete is None:
                e_bc = _type_name(raw_complete)

        te = [f"{k}:{v}" for k, v in
              (("source_frame_seq", e_sfs), ("e2e_latency_ms", e_val),
               ("e2e_error_ms", e_err), ("batch_total", e_btotal),
               ("batch_complete", e_bc), ("samples", e_summary_samples)) if v]

        out.append(a2.ImportRow(
            line=i + 1, file=file,
            is_summary=is_summary,
            is_sample=is_sample,
            schema_revision=_str(r.get("schema_revision")),
            run_id=_str(r.get("run_id")),
            candidate_sha=_str(r.get("candidate_sha")),
            scenario=_str(r.get("scenario")),
            gateway_clock_id=_str(r.get("gateway_clock_id")),
            terminal_id=_str(r.get("terminal_id")),
            connection_id=_str(r.get("connection_id")),
            batch_id=strict_str("batch_id"),
            method=strict_str("method"),
            evidence_ref=strict_str("evidence_ref"),
            frame_ref=strict_str("frame_ref"),
            source_frame_seq=sfs,
            e2e_latency_ms=val,
            e2e_error_ms=err,
            batch_total=btotal,
            batch_complete=bcomplete,
            summary_samples=summary_samples,
            batch_digest=strict_str("batch_digest"),
            batch_method=strict_str("batch_method"),
            e2e_basis=strict_str("e2e_basis"),
            ts_mono=_strict_num(r.get("ts_mono")),
            ts_unix=_strict_num(r.get("ts_unix")),
            operator=strict_str("operator"),
            verified_unix=_strict_num(r.get("verified_unix")),
            type_errors=te,
            raw=r,
        ))
    return out


# ---------------------------------------------------------------------------
# 统一装载
# ---------------------------------------------------------------------------

@dataclass
class EvidenceBundle:
    records: List[a2.Rec] = field(default_factory=list)
    registry: List[a2.RegistryEntry] = field(default_factory=list)
    network_evidence: List[a2.NetworkEvidence] = field(default_factory=list)
    imports: List[a2.ImportRow] = field(default_factory=list)
    manifest: Optional[a2.RunManifest] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)


MANIFEST_CANDIDATES = (
    "run_manifest.json", "run_manifest.jsonl",
    "logs/run_manifest.json", "logs/run_manifest.jsonl",
)


def load_bundle(root: str, log_files: Optional[Dict[str, str]] = None) -> EvidenceBundle:
    """读取 `<root>` 下的 R2 证据文件（只读）。"""
    d = Path(root)
    b = EvidenceBundle()
    lf = log_files or {}
    rel = {
        "client_sessions": lf.get("client_sessions", "logs/client_sessions.jsonl"),
        "registry": lf.get("registry", "logs/test_registry.jsonl"),
        "network_evidence": lf.get("network_evidence",
                                   "logs/test_network_evidence.jsonl"),
        "e2e_import": lf.get("e2e_import", "logs/test_e2e_import.jsonl"),
        "run_manifest": lf.get("run_manifest", ""),
    }

    def _path(candidates) -> Optional[Path]:
        for c in candidates:
            if not c:
                continue
            p = d / c
            if p.is_file():
                return p
            alt = d / Path(c).name
            if alt.is_file():
                return alt
        return None

    def _load(key: str):
        p = _path([rel[key]])
        if p is None:
            b.missing.append(rel[key])
            return None, []
        rows, errs = _read_jsonl(p)
        b.files[key] = str(p)
        b.errors.extend(errs)
        b.counts[key] = len(rows)
        return p, rows

    p, rows = _load("client_sessions")
    if p is not None:
        b.records = [_rec_from_row(r, ln, str(p)) for ln, r in rows]

    p, rows = _load("registry")
    if p is not None:
        b.registry = registry_from_rows([r for _, r in rows], str(p))

    p, rows = _load("network_evidence")
    if p is not None:
        b.network_evidence = network_evidence_from_rows([r for _, r in rows], str(p))

    p, rows = _load("e2e_import")
    if p is not None:
        b.imports = import_rows_from_rows([r for _, r in rows], str(p))

    cands = [rel["run_manifest"]] if rel["run_manifest"] else []
    cands += list(MANIFEST_CANDIDATES)
    mp = _path(cands)
    if mp is not None:
        b.files["run_manifest"] = str(mp)
        man, errs = manifest_from_text(
            mp.read_text(encoding="utf-8", errors="replace"), str(mp))
        b.manifest = man
        b.errors.extend(errs)
        b.counts["run_manifest"] = 1 if man is not None else 0
    else:
        b.missing.append("run_manifest.json")
        b.counts["run_manifest"] = 0
    return b
