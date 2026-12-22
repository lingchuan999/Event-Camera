"""Phase 5.0-R2 A2 虚拟时间夹具生成器（R2 迁移版）。

R1 的 13 类测试与 R2 的 A–J 矩阵共用本生成器；记录 schema_revision 已迁移到
`p50r2`，并新增运行清单（run_manifest）、完整关联键与逐帧离线导入构造器。

按 `p50r1-m4/INTERFACE-R1.md` 冻结格式生成 `client_sessions.jsonl` /
`test_registry.jsonl` / `test_network_evidence.jsonl` 行，
用于 13 类回归测试；使用虚拟时间，无需真实等待 30 分钟。

**全部为合成数据，不得计为实机验收结果。**
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

RUN_ID = "run_0a1b2c3d4e5f6071"
SHA = "f6349d5c07ccbafcae97c0e1c297acae3226a9d6"
GWC = "gwc_1122334455667788"
BASE_UNIX = 1797600000.0
SCHEMA = "p50r2"

TERMINALS = {
    "T01": {"kind": "desktop", "network": "lan"},
    "T02": {"kind": "desktop", "network": "wifi"},
    "T03": {"kind": "mobile", "network": "cellular"},
}

CONN = {"T01": "con_1000000000000001",
        "T02": "con_2000000000000002",
        "T03": "con_3000000000000003"}


def common(terminal: str, *, ts_mono: float, scenario: str = "simulated",
           run_id: str = RUN_ID, sha: str = SHA, gwc: str = GWC,
           connection_id: Optional[str] = None,
           schema_revision: str = SCHEMA) -> Dict[str, Any]:
    return {
        "schema_revision": schema_revision,
        "run_id": run_id,
        "candidate_sha": sha,
        "scenario": scenario,
        "gateway_clock_id": gwc,
        "terminal_id": terminal,
        "connection_id": connection_id or CONN.get(terminal, "con_0000000000000000"),
        "ts_unix": round(BASE_UNIX + ts_mono, 6),
        "ts_mono": round(ts_mono, 6),
    }


def _beat_times(start: float, duration: float, interval: float) -> List[float]:
    """起点到 start+duration 的心跳时刻；整秒步进 + 末尾余数补一拍。"""
    times = []
    k = int(duration // interval)
    for i in range(k + 1):
        times.append(start + i * interval)
    last = start + duration
    if abs(times[-1] - last) > 1e-9:
        times.append(last)
    return times


def build_session(
    terminal: str,
    *,
    kind: Optional[str] = None,
    connection_id: Optional[str] = None,
    start: float = 0.0,
    duration: float = 1800.0,
    interval: float = 1.0,
    network: Optional[str] = None,
    scenario: str = "simulated",
    first_latency_ms: float = 3000.0,
    e2e_ms: float = 100.0,
    e2e_values: Optional[Sequence[float]] = None,
    e2e_error_ms: float = 0.0,
    e2e_basis: str = "calibrated_clock",
    n_samples: int = 20,
    frames_per_beat: int = 25,
    frame_start: int = 1000,
    sample_seq_start: int = 50000,
    stall_count: int = 0,
    stall_ms: float = 0.0,
    end_reason: str = "client_closed",
    include_first: bool = True,
    include_heartbeats: bool = True,
    include_end: bool = True,
    include_samples: bool = True,
    hb_mutator=None,
    sample_mutator=None,
    first_mutator=None,
    end_mutator=None,
    client_seq_start: int = 1,
) -> List[Dict[str, Any]]:
    """生成一条客户端会话（client_first_display + heartbeats + samples + end）。"""
    info = TERMINALS.get(terminal, {"kind": "desktop", "network": "lan"})
    kind = kind or info["kind"]
    network = network or info["network"]
    conn = connection_id or CONN.get(terminal, "con_0000000000000000")
    rows: List[Dict[str, Any]] = []
    cseq = client_seq_start

    # --- client_first_display ---
    if include_first:
        lat = first_latency_ms
        fd = common(terminal, ts_mono=start - 0.5, scenario=scenario,
                    connection_id=conn)
        fd.update({
            "event": "client_first_display",
            "client_seq": cseq,
            "client_request_start_mono_ms": 1200.0,
            "client_first_display_mono_ms": 1200.0 + lat,
            "first_display_latency_ms": lat,
            "source_frame_seq": frame_start - 1,
            "frame_fresh": True,
            "visible": True,
        })
        cseq += 1
        if first_mutator:
            first_mutator(fd)
        rows.append(fd)

    # --- playback_heartbeat ---
    if include_heartbeats:
        times = _beat_times(start, duration, interval)
        for i, t in enumerate(times):
            hb = common(terminal, ts_mono=t, scenario=scenario, connection_id=conn)
            hb.update({
                "event": "playback_heartbeat",
                "client_seq": cseq,
                "client_mono_ms": round((t - start) * 1000.0 + 1200.0, 3),
                "source_frame_seq": frame_start + i * frames_per_beat,
                "visible": True,
                "frame_fresh": True,
                "displayed_frames": i * frames_per_beat,
                "stall_count": stall_count,
                "stall_ms": stall_ms,
                "network_kind": network,
            })
            if hb_mutator:
                hb_mutator(hb, i)
            cseq += 1
            rows.append(hb)

    # --- latency_sample ---
    if include_samples and n_samples > 0:
        vals = list(e2e_values) if e2e_values is not None else None
        for j in range(n_samples):
            t = start + duration * (j + 0.5) / n_samples
            s = common(terminal, ts_mono=t, scenario=scenario, connection_id=conn)
            v = float(vals[j]) if vals is not None and j < len(vals) else float(e2e_ms)
            s.update({
                "event": "latency_sample",
                "sample_index": j + 1,
                "client_seq": cseq,
                "source_frame_seq": sample_seq_start + j * 3,
                "source_publish_unix": round(BASE_UNIX + t - 0.05, 6),
                "client_display_mono_ms": round(t * 1000.0, 3),
                "client_display_unix": round(BASE_UNIX + t, 6),
                "clock_offset_ms": -12.5,
                "clock_error_ms": 18.0,
                "proxy_latency_ms": 41.2,
                "e2e_latency_ms": v,
                "e2e_basis": e2e_basis,
                "e2e_error_ms": e2e_error_ms,
                "visible": True,
                "frame_fresh": True,
                "network_kind": network,
            })
            if sample_mutator:
                sample_mutator(s, j)
            cseq += 1
            rows.append(s)

    # --- session_end ---
    if include_end:
        beats = int(duration // interval) + 1 if include_heartbeats else 0
        end = common(terminal, ts_mono=start + duration, scenario=scenario,
                     connection_id=conn)
        end.update({
            "event": "session_end",
            "client_seq": cseq,
            "client_mono_ms": round(duration * 1000.0 + 1200.0, 3),
            "reason": end_reason,
            "duration_client_mono_ms": round(duration * 1000.0, 3),
            "displayed_frames": max(0, (beats - 1) * frames_per_beat),
            "stall_count": stall_count,
            "stall_ms": stall_ms,
            "network_kind": network,
        })
        if end_mutator:
            end_mutator(end)
        rows.append(end)

    return rows


def client_event(terminal: str, *, ts_mono: float, kind: str,
                 detail: str = "", scenario: str = "simulated",
                 network: str = "cellular", visible: bool = True,
                 connection_id: Optional[str] = None) -> Dict[str, Any]:
    conn = connection_id or CONN.get(terminal, "con_0000000000000000")
    ev = common(terminal, ts_mono=ts_mono, scenario=scenario, connection_id=conn)
    ev.update({"event": "client_event", "kind": kind, "detail": detail,
               "network_kind": network, "visible": visible})
    return ev


def registry_row(tid: str, *, kind: str, network: str,
                 method: str = "operator_photo_and_serial",
                 scenario: str = "simulated") -> Dict[str, Any]:
    return {
        "schema_revision": SCHEMA, "ts_unix": BASE_UNIX + 0.0,
        "ts_mono": 0.0, "event": "terminal_registered",
        "run_id": RUN_ID, "candidate_sha": SHA, "scenario": scenario,
        "gateway_clock_id": GWC, "terminal_id": tid,
        "expected_kind": kind, "expected_network": network,
        "verification_method": method,
        "verification_ref": f"evidence/terminals/{tid}.jpg",
        "verified_unix": BASE_UNIX - 100.0, "registered_by": "admin1",
    }


def registry_rows(terminals: Optional[Sequence[str]] = None,
                  *, method: str = "operator_photo_and_serial",
                  scenario: str = "simulated") -> List[Dict[str, Any]]:
    tids = list(terminals or ["T01", "T02", "T03"])
    return [registry_row(t, kind=TERMINALS.get(t, {"kind": "desktop",
                                                   "network": "lan"})["kind"],
                         network=TERMINALS.get(t, {"kind": "desktop",
                                                   "network": "lan"})["network"],
                         method=method, scenario=scenario)
            for t in tids]


def network_evidence_rows(terminal: str = "T03",
                          *, from_mono: float = -60.0, to_mono: float = 1900.0,
                          network_kind: str = "cellular",
                          method: str = "operator_photo",
                          connection_id: Optional[str] = None,
                          scenario: str = "simulated",
                          evidence_ref: Optional[str] = None) -> List[Dict[str, Any]]:
    return [{
        "schema_revision": SCHEMA,
        "ts_unix": round(BASE_UNIX + from_mono, 6),
        "ts_mono": from_mono, "event": "network_evidence",
        "run_id": RUN_ID, "candidate_sha": SHA, "scenario": scenario,
        "gateway_clock_id": GWC, "terminal_id": terminal,
        "connection_id": connection_id or CONN.get(terminal),
        "network_kind": network_kind, "method": method,
        "evidence_ref": evidence_ref or f"evidence/network/{terminal}-{network_kind}.jpg",
        "verified_from_unix": round(BASE_UNIX + from_mono, 6),
        "verified_to_unix": round(BASE_UNIX + to_mono, 6),
        "note": "Wi-Fi 关闭，蜂窝图标可见",
    }]


def make_manifest(*, scenario: str = "simulated",
                  terminals: Optional[Sequence[str]] = None,
                  latency_path: Optional[Dict[str, str]] = None,
                  run_id: str = RUN_ID, candidate_sha: str = SHA,
                  gateway_clock_id: str = GWC,
                  schema_revision: str = SCHEMA) -> Dict[str, Any]:
    tids = list(terminals or ["T01", "T02", "T03"])
    lp = dict(latency_path or {t: "calibrated_clock" for t in tids})
    return {
        "schema_revision": schema_revision,
        "run_id": run_id,
        "candidate_sha": candidate_sha,
        "scenario": scenario,
        "gateway_clock_id": gateway_clock_id,
        "terminals": tids,
        "latency_path": lp,
    }


def positive_case(
    *,
    overlap_s: float = 1800.0,
    scenario: str = "simulated",
    n_samples: int = 20,
    e2e_ms: float = 100.0,
    e2e_error_ms: float = 0.0,
    first_latency_ms: float = 3000.0,
    with_declared_overlap: bool = True,
    latency_path: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """完整三端正例（2 台 desktop + 1 部 mobile cellular）。"""
    rows: List[Dict[str, Any]] = []
    for tid in ("T01", "T02", "T03"):
        rows += build_session(
            tid, duration=overlap_s, scenario=scenario,
            n_samples=n_samples, e2e_ms=e2e_ms, e2e_error_ms=e2e_error_ms,
            first_latency_ms=first_latency_ms,
            network="cellular" if tid == "T03" else None,
        )
    declared: Dict[str, Any] = {"run_id": RUN_ID, "candidate_sha": SHA,
                                "scenario": scenario}
    if with_declared_overlap:
        declared["multi_client_overlap_s"] = overlap_s
    return {
        "rows": rows,
        "registry": registry_rows(scenario=scenario),
        "network": network_evidence_rows(
            "T03", from_mono=-60.0, to_mono=overlap_s + 60.0, scenario=scenario),
        "manifest": make_manifest(scenario=scenario, latency_path=latency_path),
        "imports": [],
        "declared": declared,
        "scenario": scenario,
    }


def canonical_import_digest(samples: Sequence[Dict[str, Any]]) -> str:
    """Same canonical SHA-256 as the gateway: fixed 5 fields, file order, JSON types."""
    import hashlib
    arr = [{"source_frame_seq": s["source_frame_seq"],
            "e2e_latency_ms": s["e2e_latency_ms"],
            "e2e_error_ms": s["e2e_error_ms"],
            "frame_ref": s["frame_ref"],
            "method": s["method"]} for s in samples]
    blob = json.dumps(arr, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def import_rows(
    terminal: str = "T01", *,
    source_frame_seqs: Sequence[int],
    values: Optional[Sequence[float]] = None,
    errors: Optional[Sequence[float]] = None,
    batch_id: str = "imp_0000000000000001",
    batch_total: Optional[int] = None,
    batch_complete: Optional[bool] = None,
    method: str = "same_screen_video",
    evidence_ref: Optional[str] = None,
    connection_id: Optional[str] = None,
    scenario: str = "simulated",
    frame_refs: Optional[Sequence[str]] = None,
    run_id: str = RUN_ID, candidate_sha: str = SHA,
    gateway_clock_id: str = GWC, schema_revision: str = SCHEMA,
    terminal_override: Optional[str] = None,
    connection_override: Optional[str] = None,
    include_summary: bool = True,
    **overrides,
) -> List[Dict[str, Any]]:
    """Construct one complete R2 offline import block (per-frame samples + closing summary).

    The digest is computed from the exact persisted sample values in write order, and
    the summary row is appended after all sample rows, mirroring the real gateway.
    """
    seqs = list(source_frame_seqs)
    vals = list(values) if values is not None else [100.0] * len(seqs)
    errs = list(errors) if errors is not None else [0.0] * len(seqs)
    refs = list(frame_refs) if frame_refs is not None else [
        f"frame_{j:06d}" for j in range(len(seqs))]
    conn = connection_override or connection_id or CONN.get(terminal)
    ev_ref = evidence_ref or f"evidence/e2e/{terminal}-samescreen.mp4"
    total = batch_total if batch_total is not None else len(seqs)
    rows = []
    sample_core = []
    for j, seq in enumerate(seqs):
        row = {
            "schema_revision": schema_revision,
            "run_id": run_id,
            "candidate_sha": candidate_sha,
            "scenario": scenario,
            "gateway_clock_id": gateway_clock_id,
            "terminal_id": terminal_override or terminal,
            "connection_id": conn,
            "event": "e2e_import_sample",
            "batch_id": batch_id,
            "method": method,
            "batch_method": method,
            "evidence_ref": ev_ref,
            "frame_ref": refs[j] if j < len(refs) else f"frame_{j:06d}",
            "source_frame_seq": seq,
            "e2e_latency_ms": vals[j] if j < len(vals) else vals[-1],
            "e2e_error_ms": errs[j] if j < len(errs) else errs[-1],
            "e2e_basis": "same_screen_import",
            "ts_unix": round(BASE_UNIX + j * 0.25, 6),
            "ts_mono": round(j * 0.25, 6),
            "operator": "admin1",
            "verified_unix": BASE_UNIX + 10.0,
            "batch_size": total,
        }
        row.update(overrides)
        core = {"source_frame_seq": row["source_frame_seq"],
                "e2e_latency_ms": row["e2e_latency_ms"],
                "e2e_error_ms": row["e2e_error_ms"],
                "frame_ref": row["frame_ref"],
                "method": row["method"]}
        sample_core.append(core)
        rows.append(row)
    digest = canonical_import_digest(sample_core)
    for row in rows:
        row["batch_digest"] = digest
        if batch_complete is not None:
            row["batch_complete"] = batch_complete
    if include_summary:
        rows.append({
            "schema_revision": schema_revision,
            "run_id": run_id,
            "candidate_sha": candidate_sha,
            "scenario": scenario,
            "gateway_clock_id": gateway_clock_id,
            "terminal_id": terminal_override or terminal,
            "connection_id": conn,
            "event": "e2e_import_batch",
            "batch_id": batch_id,
            "method": method,
            "evidence_ref": ev_ref,
            "samples": total,
            "batch_digest": digest,
            "operator": "admin1",
            "verified_unix": BASE_UNIX + 10.0,
            "ts_unix": round(BASE_UNIX + len(seqs) * 0.25, 6),
            "ts_mono": round(len(seqs) * 0.25, 6),
        })
    return rows


def rebind_import_digest(rows: List[Dict[str, Any]]) -> None:
    """Recompute the canonical digest after a test mutates sample rows."""
    samples = [r for r in rows if r.get("event") == "e2e_import_sample"]
    digest = canonical_import_digest(samples)
    last_ts = max([float(r.get("ts_mono") or 0.0) for r in rows] or [0.0])
    for r in samples:
        r["batch_digest"] = digest
    for r in rows:
        if r.get("event") == "e2e_import_batch":
            r["batch_digest"] = digest
            r["samples"] = len(samples)


def write_case(directory: str, case: Dict[str, Any]) -> Dict[str, str]:
    """把 case 写成 logs/*.jsonl + run_manifest.json，返回文件路径。"""
    d = Path(directory)
    (d / "logs").mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in (("client_sessions.jsonl", case.get("rows", [])),
                       ("test_registry.jsonl", case.get("registry", [])),
                       ("test_network_evidence.jsonl", case.get("network", [])),
                       ("test_e2e_import.jsonl", case.get("imports", []))):
        p = d / "logs" / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[name] = str(p)
    if case.get("manifest") is not None:
        p = d / "run_manifest.json"
        p.write_text(json.dumps(case["manifest"], ensure_ascii=False, indent=2),
                     encoding="utf-8")
        files["run_manifest.json"] = str(p)
    p = d / "declared.json"
    p.write_text(json.dumps(case.get("declared", {}), ensure_ascii=False,
                            indent=1), encoding="utf-8")
    files["declared.json"] = str(p)
    # R3: sealed input manifest covering only the original evidence inputs.
    import hashlib as _hl
    entries = []
    for rel in ("run_manifest.json", "logs/client_sessions.jsonl",
                "logs/test_registry.jsonl", "logs/test_network_evidence.jsonl",
                "logs/test_e2e_import.jsonl"):
        fp = d / rel
        if fp.is_file():
            entries.append({"path": rel,
                            "sha256": _hl.sha256(fp.read_bytes()).hexdigest(),
                            "bytes": fp.stat().st_size})
    seal = {"schema_revision": "p50r3-inputs",
            "run_id": (case.get("manifest") or {}).get("run_id"),
            "files": entries}
    (d / "input_manifest.json").write_text(
        json.dumps(seal, ensure_ascii=False, indent=2), encoding="utf-8")
    files["input_manifest.json"] = str(d / "input_manifest.json")
    return files
