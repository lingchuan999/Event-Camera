"""Phase 5.0-R2 独立原始日志复算器（independent recompute）。

约束（DeepSeek-Flash-R2 D3 额外任务一）：
  * **只用标准库**；**不 import evtest 的任何主模块**（不调用主判断函数、
    主解析器、其时间区间或 P95 工具）；
  * **不读取主报告作为输入**；只读原始 JSONL 与冻结字段契约；
  * 使用与主算法**不同的实现方法**：
      - 覆盖区间交集用「时间边界扫描法」（把所有区间端点排序，逐基本区间判断
        三端是否被同一连续区间覆盖），而不是主算法的区间三元笛卡尔积；
      - 序号/类型/批次/导入绑定全部独立重写；
      - P95 独立实现（排序 + 线性插值 (n-1)*0.95）。
  * 输出独立 JSON + 与主报告的差异表；**不自动覆盖任一结果**。

运行：
  python3 -B -m evtest.independent --evidence-root <dir> [--declared <json>]
             [--environment simulated|real] [--out <dir>]
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

VERSION = "1.0.0-r2"
SCHEMA = "p50r2"
CLIENT_EVENTS = ("client_first_display", "playback_heartbeat",
                 "latency_sample", "client_event")
BREAK_KINDS = ("manual_refresh", "stream_disconnect", "stream_reconnect",
               "network_change", "visibility_change", "decode_error",
               "clock_resync")
VALID_NET_METHODS = ("operator_photo", "gateway_ip_observation")
IMPORT_METHODS = ("same_screen_video", "same_screen_import", "same_screen",
                  "calibrated_clock")
VERIFIED_METHODS = ("operator_photo_and_serial", "operator_attested")

GATES = {
    "overlap_s": 1800.0,
    "max_gap_s": 3.0,
    "first_frame_ms": 8000.0,
    "samples_min": 20,
    "p95_lan_ms": 2000.0,
    "p95_cellular_ms": 5000.0,
}


# ---------------------------------------------------------------------------
# 基础类型（独立实现）
# ---------------------------------------------------------------------------

def _is_num(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(float(v)))


def _num(v: Any) -> Optional[float]:
    return float(v) if _is_num(v) else None


def _int(v: Any) -> Optional[int]:
    return v if type(v) is int else None


def _bool(v: Any) -> Optional[bool]:
    return v if type(v) is bool else None


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) and v != "" else None


def _is_sha40(v: Any) -> bool:
    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{40}", v))


def pct95(vals: List[float]) -> Optional[float]:
    """排序 + 线性插值 (n-1)*0.95（独立实现）。"""
    a = sorted(vals)
    n = len(a)
    if n == 0:
        return None
    if n == 1:
        return a[0]
    pos = (n - 1) * 0.95
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return a[lo]
    frac = pos - lo
    return a[lo] * (1.0 - frac) + a[hi] * frac


def _read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    errs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                errs.append({"file": str(path), "line": i, "error": str(e)})
                continue
            if not isinstance(o, dict):
                errs.append({"file": str(path), "line": i, "error": "not object"})
                continue
            o = dict(o)
            o["_line"] = i
            o["_file"] = str(path)
            rows.append(o)
    return rows, errs


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 读取原始证据
# ---------------------------------------------------------------------------

def load_inputs(root: str, contract_path: Optional[str],
                declared_path: Optional[str]) -> Dict[str, Any]:
    d = Path(root)
    out: Dict[str, Any] = {"root": str(d), "files": {}, "errors": [],
                           "missing": [], "record_counts": {}}

    def take(rel: str, key: str, candidates=()) -> List[Dict[str, Any]]:
        paths = [d / rel] + [d / c for c in candidates] + [d / Path(rel).name]
        for p in paths:
            if p.is_file():
                rows, errs = _read_jsonl(p)
                out["files"][key] = {"path": str(p), "sha256": _sha256_file(p),
                                     "rows": len(rows)}
                out["errors"].extend(errs)
                out["record_counts"][key] = len(rows)
                return rows
        out["missing"].append(rel)
        out["record_counts"][key] = 0
        return []

    sessions = take("logs/client_sessions.jsonl", "client_sessions")
    registry = take("logs/test_registry.jsonl", "registry")
    network = take("logs/test_network_evidence.jsonl", "network_evidence")
    imports = take("logs/test_e2e_import.jsonl", "e2e_import")

    # run manifest：run_manifest.json/.jsonl，或 declared 中的清单字段
    manifest = None
    for cand in ("run_manifest.json", "run_manifest.jsonl",
                 "logs/run_manifest.json", "logs/run_manifest.jsonl"):
        p = d / cand
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = None
                for ln in text.splitlines():
                    try:
                        o = json.loads(ln)
                    except Exception:
                        continue
                    if isinstance(o, dict) and str(o.get("event", "")) in (
                            "run_manifest", "manifest"):
                        obj = o
                        break
            if isinstance(obj, dict):
                manifest = obj
                out["files"]["run_manifest"] = {
                    "path": str(p), "sha256": _sha256_file(p), "rows": 1}
            break

    declared = {}
    if declared_path and Path(declared_path).is_file():
        try:
            declared = json.loads(Path(declared_path).read_text(encoding="utf-8"))
        except Exception:
            declared = {}
    out["declared"] = declared
    if manifest is None and declared:
        need = ("run_id", "candidate_sha", "scenario", "gateway_clock_id", "terminals")
        if all(declared.get(k) for k in need):
            manifest = {
                "schema_revision": declared.get("schema_revision", SCHEMA),
                "run_id": declared.get("run_id"),
                "candidate_sha": declared.get("candidate_sha"),
                "scenario": declared.get("scenario"),
                "gateway_clock_id": declared.get("gateway_clock_id"),
                "terminals": declared.get("terminals"),
                "latency_path": declared.get("latency_path") or {},
            }
            out["manifest_source"] = "declared"
    elif manifest is not None:
        out["manifest_source"] = "run_manifest"
    out["manifest"] = manifest
    out["sessions"] = sessions
    out["registry"] = registry
    out["network"] = network
    out["imports"] = imports
    return out


# ---------------------------------------------------------------------------
# 终端与关联校验（独立实现）
# ---------------------------------------------------------------------------

def _manifest_ok(man: Optional[Dict[str, Any]]) -> List[str]:
    probs: List[str] = []
    if not isinstance(man, dict):
        return ["manifest_missing"]
    if man.get("schema_revision") != SCHEMA:
        probs.append("manifest_schema_revision")
    if not man.get("run_id"):
        probs.append("manifest_run_id_missing")
    if not _is_sha40(man.get("candidate_sha")):
        probs.append("manifest_candidate_sha_invalid")
    if man.get("scenario") not in ("simulated", "real"):
        probs.append("manifest_scenario_invalid")
    if not man.get("gateway_clock_id"):
        probs.append("manifest_gateway_clock_id_missing")
    if not isinstance(man.get("terminals"), list) or not man.get("terminals"):
        probs.append("manifest_terminals_missing")
    if not isinstance(man.get("latency_path"), dict) or not man.get("latency_path"):
        probs.append("manifest_latency_path_missing")
    return probs


def _keys_match(obj: Dict[str, Any], man: Dict[str, Any],
                fields: Tuple[str, ...]) -> List[str]:
    bad = []
    for f in fields:
        ov, mv = obj.get(f), man.get(f)
        if f == "candidate_sha":
            if not (isinstance(ov, str) and isinstance(mv, str)
                    and ov.lower() == mv.lower() and _is_sha40(ov.lower())):
                bad.append(f)
        elif ov != mv:
            bad.append(f)
    return bad


KEY_FIELDS = ("schema_revision", "run_id", "candidate_sha", "scenario",
              "gateway_clock_id")


def evaluate_registry(rows: List[Dict[str, Any]], man: Dict[str, Any]
                      ) -> Dict[str, Any]:
    entries = [r for r in rows if r.get("event") == "terminal_registered"]
    res: Dict[str, Any] = {"entries": [], "fatal": [], "blocked": []}
    seen: Dict[str, Dict[str, Any]] = {}
    for r in entries:
        tid = _str(r.get("terminal_id"))
        if not tid:
            continue
        if tid in seen:
            res["blocked"].append(f"duplicate_registration:{tid}")
            continue
        seen[tid] = r
        mm = _keys_match(r, man, KEY_FIELDS) if man else ["manifest_missing"]
        if mm:
            res["fatal"].append(f"{tid}:registry_keys_mismatch:{','.join(mm)}")
        method = str(r.get("verification_method") or "none")
        ref = _str(r.get("verification_ref"))
        vunix = _num(r.get("verified_unix"))
        until = _num(r.get("verified_until_unix"))
        counts = r.get("counts_as_device")
        verified = (method in VERIFIED_METHODS and ref is not None and vunix is not None
                    and counts is not False)
        res["entries"].append({
            "terminal_id": tid, "kind": r.get("expected_kind"),
            "network": r.get("expected_network"), "method": method,
            "ref": ref, "verified_unix": vunix, "verified_until_unix": until,
            "verified": verified, "line": r.get("_line"),
        })
        if not verified:
            res["blocked"].append(f"{tid}:unverified_or_none_method")
    # 相同证明复用
    ref_terms: Dict[str, Set[str]] = {}
    for e in res["entries"]:
        if e["ref"]:
            ref_terms.setdefault(e["ref"], set()).add(e["terminal_id"])
    for ref, ts in ref_terms.items():
        if len(ts) > 1:
            res["blocked"].append(f"reused_verification_ref:{ref}")
    # 构成
    kinds: Dict[str, List[str]] = {}
    for e in res["entries"]:
        if e["verified"]:
            kinds.setdefault(e["kind"] or "unknown", []).append(e["terminal_id"])
    if len(kinds.get("desktop", [])) < 2:
        res["blocked"].append("need_2_desktops")
    if len(kinds.get("mobile", [])) != 1:
        res["blocked"].append("need_1_mobile")
    # 清单一致性
    if man and man.get("terminals"):
        reg_ids = {e["terminal_id"] for e in res["entries"]}
        extra = sorted(reg_ids - set(man["terminals"]))
        miss = sorted(set(man["terminals"]) - reg_ids)
        if extra:
            res["fatal"].append(f"registry_extra_terminals:{extra}")
        if miss:
            res["blocked"].append(f"registry_missing_terminals:{miss}")
    return res


def _min_client_unix(sessions: List[Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r in sessions:
        tid = _str(r.get("terminal_id"))
        tu = _num(r.get("ts_unix"))
        if tid and tu is not None and r.get("schema_revision") == SCHEMA:
            out[tid] = min(out.get(tid, float("inf")), tu)
    return out


# ---------------------------------------------------------------------------
# 序号 + 覆盖区间（独立实现）
# ---------------------------------------------------------------------------

def validate_sequences(sessions: List[Dict[str, Any]]
                       ) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """按连接（terminal, connection）按文件顺序校验 client_seq。"""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in sessions:
        if r.get("event") not in CLIENT_EVENTS:
            continue
        tid = _str(r.get("terminal_id")) or "?"
        cid = _str(r.get("connection_id")) or "?"
        groups.setdefault((tid, cid), []).append(r)

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, recs in groups.items():
        missing_all = all(("client_seq" not in r) or r.get("client_seq") is None
                          for r in recs)
        expected = 1
        issues: List[Dict[str, Any]] = []
        bad_lines: Set[int] = set()
        last = None
        for r in recs:
            raw = r.get("client_seq", "<absent>")
            if raw == "<absent>" or raw is None:
                issues.append({"line": r.get("_line"), "reason": "missing"})
                bad_lines.add(int(r.get("_line") or 0))
                continue
            if type(raw) is not int:
                issues.append({"line": r.get("_line"),
                               "reason": f"bad_type:{type(raw).__name__}"})
                bad_lines.add(int(r.get("_line") or 0))
                continue
            if raw < 1:
                issues.append({"line": r.get("_line"), "reason": "not_positive"})
                bad_lines.add(int(r.get("_line") or 0))
            elif raw != expected:
                issues.append({"line": r.get("_line"),
                               "reason": "duplicate_or_regress" if (last is not None and raw <= last) else "gap_or_start",
                               "value": raw, "expected": expected})
                bad_lines.add(int(r.get("_line") or 0))
            last = raw
            expected = raw + 1
        out[key] = {
            "records": len(recs), "column_missing": missing_all,
            "ok": (not issues) and not missing_all,
            "issues": issues, "bad_lines": bad_lines,
            "status": ("BLOCKED" if missing_all else ("FAIL" if issues else "PASS")),
        }
    return out


def build_device_intervals(terminal: str, sessions: List[Dict[str, Any]],
                           seq_reports: Dict[Tuple[str, str], Dict[str, Any]],
                           max_gap_s: float) -> Dict[str, Any]:
    """时间边界扫描所需的逐连接有效区间。"""
    ends_by_conn: Set[str] = set()
    for r in sessions:
        if r.get("event") == "session_end" and _str(r.get("terminal_id")) == terminal:
            cid = _str(r.get("connection_id"))
            if cid:
                ends_by_conn.add(cid)

    hbs_by_conn: Dict[str, List[Dict[str, Any]]] = {}
    break_events: List[Dict[str, Any]] = []
    for r in sessions:
        if _str(r.get("terminal_id")) != terminal:
            continue
        if r.get("event") == "client_event" and r.get("kind") in BREAK_KINDS:
            break_events.append(r)
        if r.get("event") == "playback_heartbeat":
            cid = _str(r.get("connection_id")) or "?"
            hbs_by_conn.setdefault(cid, []).append(r)

    intervals: List[Dict[str, Any]] = []
    breaks: List[Dict[str, Any]] = []
    for cid, hbs in hbs_by_conn.items():
        if cid not in ends_by_conn:
            breaks.append({"connection": cid, "reason": "no_session_end"})
            continue
        rep = seq_reports.get((terminal, cid))
        bad_lines = rep["bad_lines"] if rep else set()
        cur_start = None
        prev = None
        for h in hbs:
            if prev is None:
                prev = h
                continue
            reason = _pair_reason(prev, h, break_events, max_gap_s, bad_lines)
            if reason is None:
                if cur_start is None:
                    cur_start = float(prev["ts_mono"])
            else:
                if cur_start is not None:
                    intervals.append({"start": cur_start, "end": float(prev["ts_mono"]),
                                      "connection": cid})
                    cur_start = None
                breaks.append({"at": float(prev["ts_mono"]), "reason": reason,
                               "line": prev.get("_line")})
            prev = h
        if cur_start is not None and prev is not None:
            intervals.append({"start": cur_start, "end": float(prev["ts_mono"]),
                              "connection": cid})
    intervals.sort(key=lambda x: (x["start"], x["end"]))
    return {"intervals": intervals, "breaks": breaks,
            "longest_s": max((iv["end"] - iv["start"] for iv in intervals), default=0.0)}


def _pair_reason(prev: Dict[str, Any], cur: Dict[str, Any],
                 break_events: List[Dict[str, Any]], max_gap: float,
                 bad_lines: Set[int]) -> Optional[str]:
    if _str(prev.get("connection_id")) != _str(cur.get("connection_id")):
        return "connection_changed"
    a, b = _num(prev.get("ts_mono")), _num(cur.get("ts_mono"))
    if a is None or b is None:
        return "bad_ts"
    if b - a <= 0:
        return "ts_not_increasing"
    if b - a > max_gap:
        return "gap>3s"
    for ev in break_events:
        te = _num(ev.get("ts_mono"))
        if te is None or _str(ev.get("connection_id")) not in (None, _str(prev.get("connection_id"))):
            continue
        if a < te <= b:
            return f"client_event:{ev.get('kind')}"
    lp, lc = int(prev.get("_line") or 0), int(cur.get("_line") or 0)
    if any(lp <= L <= lc for L in bad_lines):
        return "client_seq_issue"
    cs_p, cs_c = _int(prev.get("client_seq")), _int(cur.get("client_seq"))
    if cs_p is None or cs_c is None or cs_c <= cs_p:
        return "client_seq_not_increasing"
    sp, sc = _int(prev.get("source_frame_seq")), _int(cur.get("source_frame_seq"))
    if sp is None or sc is None or sc <= sp:
        return "stale_or_missing_source_frame"
    dp, dc = _int(prev.get("displayed_frames")), _int(cur.get("displayed_frames"))
    if dp is None or dc is None or dc <= dp:
        return "displayed_frames_not_advancing"
    if prev.get("visible") is not True or cur.get("visible") is not True:
        return "not_visible"
    if prev.get("frame_fresh") is not True or cur.get("frame_fresh") is not True:
        return "not_fresh"
    if (prev.get("network_kind") or "unknown") != (cur.get("network_kind") or "unknown"):
        return "network_switched"
    return None


# ---------------------------------------------------------------------------
# 时间边界扫描求最长公共连续段（与主算法不同的方法）
# ---------------------------------------------------------------------------

def longest_common_by_sweep(per_device: Dict[str, List[Dict[str, Any]]]
                            ) -> Optional[Dict[str, Any]]:
    """时间边界扫描：端点排序 → 基本区间 → 逐段判定三端覆盖与同一连续区间。"""
    tids = list(per_device.keys())
    if len(tids) < 3 or any(not per_device[t] for t in tids):
        return None
    points: Set[float] = set()
    for t in tids:
        for iv in per_device[t]:
            points.add(float(iv["start"]))
            points.add(float(iv["end"]))
    pts = sorted(points)
    best = None
    cur = None

    def covering(intervals: List[Dict[str, Any]], mid: float) -> Optional[int]:
        for i, iv in enumerate(intervals):
            if iv["start"] <= mid <= iv["end"]:
                return i
        return None

    def covering_elem(intervals, lo, hi) -> Optional[int]:
        mid = (lo + hi) / 2.0
        return covering(intervals, mid)

    for j in range(len(pts) - 1):
        lo, hi = pts[j], pts[j + 1]
        if hi <= lo:
            continue
        idx = {}
        ok = True
        for t in tids:
            i = covering_elem(per_device[t], lo, hi)
            if i is None:
                ok = False
                break
            idx[t] = i
        if not ok:
            if cur is not None:
                if best is None or cur["end"] - cur["start"] > best["end"] - best["start"]:
                    best = cur
                cur = None
            continue
        # 三端各自覆盖区间与上一基本区间相同（同一连续区间）才合并
        if cur is not None and cur["idx"] == idx:
            cur["end"] = hi
        else:
            if cur is not None:
                if best is None or cur["end"] - cur["start"] > best["end"] - best["start"]:
                    best = cur
            cur = {"start": lo, "end": hi, "idx": idx,
                   "ctx": {t: per_device[t][idx[t]].get("connection") for t in tids}}
    if cur is not None:
        if best is None or cur["end"] - cur["start"] > best["end"] - best["start"]:
            best = cur
    if best is None:
        return None
    return {"start": best["start"], "end": best["end"],
            "duration_s": best["end"] - best["start"],
            "connections": best["ctx"]}


# ---------------------------------------------------------------------------
# 延迟与导入（独立实现）
# ---------------------------------------------------------------------------

IMPORT_ASSOC_KEYS = ("schema_revision", "run_id", "candidate_sha", "scenario",
                     "gateway_clock_id", "terminal_id", "connection_id", "batch_id")
IMPORT_BATCH_RE = re.compile(r"^imp_[0-9a-f]{16}$")
IMPORT_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_MISS = object()


def _canonical_digest_from_raw(rows: List[Dict[str, Any]]) -> str:
    """Independent canonical reconstruction (strict field order, original JSON types)."""
    arr = []
    for r in rows:
        arr.append({
            "source_frame_seq": r.get("source_frame_seq"),
            "e2e_latency_ms": r.get("e2e_latency_ms"),
            "e2e_error_ms": r.get("e2e_error_ms"),
            "frame_ref": r.get("frame_ref"),
            "method": r.get("method"),
        })
    blob = json.dumps(arr, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _man_field_mismatch(row: Dict[str, Any], man: Dict[str, Any]
                        ) -> List[str]:
    out = []
    for f in ("schema_revision", "run_id", "candidate_sha", "scenario",
              "gateway_clock_id"):
        a, b = row.get(f), man.get(f)
        if f == "candidate_sha":
            if not (isinstance(a, str) and isinstance(b, str)
                    and len(a) == 40 and a == b):
                out.append(f)
        elif a != b:
            out.append(f)
    return out


def _check_block(rows: List[Dict[str, Any]], summary: Dict[str, Any],
                 man: Optional[Dict[str, Any]],
                 known: Optional[Set[str]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    reasons: Dict[str, int] = {}

    def add(code: str, n: int = 1):
        reasons[code] = reasons.get(code, 0) + n

    tid = _str(summary.get("terminal_id")) or (_str(rows[0].get("terminal_id")) if rows else None) or ""
    bid = _str(summary.get("batch_id")) or (_str(rows[0].get("batch_id")) if rows else None) or ""
    lines = [r.get("_line") for r in rows if isinstance(r.get("_line"), int)]
    if isinstance(summary.get("_line"), int):
        lines.append(summary["_line"])
    lines.sort()

    if man:
        for f in _man_field_mismatch(summary, man):
            add(f"association_mismatch:{f}")
    else:
        add("run_manifest_missing")
    if not isinstance(summary.get("batch_id"), str) or not IMPORT_BATCH_RE.match(summary["batch_id"]):
        add("bad_batch_id")
    if not _str(summary.get("connection_id")):
        add("association_mismatch:connection_id")
    if not _str(summary.get("terminal_id")):
        add("association_mismatch:terminal_id")
    elif known is not None and summary.get("terminal_id") not in known:
        add("unknown_import_terminal")
    if summary.get("method") not in IMPORT_METHODS:
        add("invalid_method")
    if not _str(summary.get("evidence_ref")):
        add("missing_evidence_ref")
    if not _str(summary.get("operator")):
        add("missing_operator")
    if "verified_unix" in summary and not _is_num(summary.get("verified_unix")):
        add("bad_verified_unix")
    decl = _int(summary.get("samples"))
    if decl is None or decl <= 0:
        add("bad_summary_samples")
    sdig = summary.get("batch_digest")
    if not isinstance(sdig, str) or not IMPORT_DIGEST_RE.match(sdig):
        add("missing_or_bad_digest")

    uniq: Set[int] = set()
    rd: Set[str] = set()
    dups = 0
    for r in rows:
        if man:
            for f in _man_field_mismatch(r, man):
                add(f"association_mismatch:{f}")
        else:
            add("run_manifest_missing")
        for k in IMPORT_ASSOC_KEYS:
            v = r.get(k)
            if v is None or v == "":
                add(f"missing_association:{k}")
        if not isinstance(r.get("batch_id"), str) or not IMPORT_BATCH_RE.match(r["batch_id"]):
            add("bad_batch_id")
        if not _str(r.get("terminal_id")):
            add("association_mismatch:terminal_id")
        elif known is not None and r.get("terminal_id") not in known:
            add("unknown_import_terminal")
        if not _str(r.get("connection_id")):
            add("association_mismatch:connection_id")
        # exact association fields equal to the summary row
        for k in IMPORT_ASSOC_KEYS:
            if r.get(k) != summary.get(k):
                add(f"association_mismatch:{k}")
        sf = _int(r.get("source_frame_seq"))
        if sf is None or sf < 0:
            add("bad_source_frame_seq")
        else:
            if sf in uniq:
                dups += 1
                add("duplicate_source_frame")
            uniq.add(sf)
        raw_lat = r.get("e2e_latency_ms", _MISS)
        if raw_lat is _MISS or raw_lat is None:
            add("missing_or_invalid_value")
        elif not _is_num(raw_lat) or float(raw_lat) < 0:
            add("bad_e2e_latency_ms")
        raw_err = r.get("e2e_error_ms", _MISS)
        if raw_err is _MISS or raw_err is None:
            add("missing_error_basis")
        elif not _is_num(raw_err) or float(raw_err) < 0:
            add("bad_e2e_error_ms")
        if not _str(r.get("frame_ref")):
            add("missing_frame_ref")
        if not _str(r.get("evidence_ref")):
            add("missing_evidence_ref")
        if r.get("evidence_ref") != summary.get("evidence_ref"):
            add("batch_metadata_mismatch:evidence_ref")
        if "operator" in r and r.get("operator") != summary.get("operator"):
            add("batch_metadata_mismatch:operator")
        if "verified_unix" in r and r.get("verified_unix") != summary.get("verified_unix"):
            add("batch_metadata_mismatch:verified_unix")
        meth = r.get("method")
        if meth not in IMPORT_METHODS:
            add("invalid_method")
        bm = r.get("batch_method")
        if bm is not None and not isinstance(bm, str):
            add("invalid_batch_method")
        elif isinstance(bm, str) and isinstance(summary.get("method"), str) \
                and bm != summary.get("method"):
            add("batch_method_mismatch")
        if r.get("e2e_basis") is not None and r.get("e2e_basis") != "same_screen_import":
            add("invalid_e2e_basis")
        dg = r.get("batch_digest")
        if not isinstance(dg, str) or not IMPORT_DIGEST_RE.match(dg):
            add("missing_or_bad_digest")
        else:
            rd.add(dg)
        bs = _int(r.get("batch_size"))
        if bs is None:
            bs = _int(r.get("batch_total"))
        if bs is None or bs < 0:
            add("bad_batch_size")
        elif decl is not None and bs != decl:
            add("batch_size_mismatch")
            add("incomplete_batch")

    n = len(rows)
    nu = len(uniq)
    if decl is not None:
        if n != decl:
            add("incomplete_batch")
            add("count_mismatch")
        if nu != decl:
            add("count_mismatch")
        if dups:
            add("count_mismatch")
    if len(rd) > 1:
        add("digest_mismatch")
    if isinstance(sdig, str) and rd and (len(rd) > 1 or next(iter(rd)) != sdig):
        add("digest_mismatch")
    try:
        got = _canonical_digest_from_raw(rows)
    except Exception:
        got = None
        add("digest_recompute_failed")
    if isinstance(sdig, str) and got is not None and got != sdig:
        add("digest_mismatch")

    status = "ok"
    if reasons:
        if any(c in reasons for c in ("duplicate_batch", "summary_batch_mismatch",
                                      "summary_without_samples", "summary_before_rows")):
            status = "conflict"
        elif "incomplete_batch" in reasons:
            status = "incomplete"
        else:
            status = "invalid"
    entry = {"batch_id": bid, "terminal_id": tid, "rows": n, "unique_frames": nu,
             "total_declared": decl, "digest": sdig if isinstance(sdig, str) else None,
             "status": status, "reasons": reasons,
             "lines": [lines[0], lines[-1]] if lines else [None, None]}
    return entry, (rows if status == "ok" else [])


def analyze_import_blocks(imports: List[Dict[str, Any]],
                          man: Optional[Dict[str, Any]],
                          known: Optional[Set[str]] = None) -> Dict[str, Any]:
    batches: Dict[str, List[Dict[str, Any]]] = {}
    valid_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    violations: List[Dict[str, Any]] = []
    tainted: Set[str] = set()
    open_blk: Optional[Dict[str, Any]] = None

    def put(entry: Dict[str, Any]):
        tid = entry.get("terminal_id") or "(unknown)"
        batches.setdefault(tid, []).append(entry)
        if entry["status"] != "ok":
            violations.append({"terminal_id": tid,
                               "batch_id": entry.get("batch_id") or "",
                               "codes": sorted(entry.get("reasons", {}).keys()),
                               "lines": entry.get("lines", []),
                               "stage": "block"})

    def bad_open(blk, code, extra=None):
        rows = blk["rows"]
        bid = blk.get("batch_id") or ""
        first = min([r.get("_line") or 0 for r in rows] + [blk.get("start") or 0])
        last = max([r.get("_line") or 0 for r in rows] + [blk.get("start") or 0])
        reasons = {"incomplete_batch": max(len(rows), 1), code: max(len(rows), 1)}
        if extra:
            reasons[extra] = 1
        status = "incomplete"
        if blk.get("tainted") or bid in tainted:
            status = "conflict"
            reasons["duplicate_batch"] = 1
        put({"batch_id": bid,
             "terminal_id": next((_str(r.get("terminal_id")) for r in rows
                                  if _str(r.get("terminal_id"))), "") or "",
             "rows": len(rows),
             "unique_frames": len({_int(r.get("source_frame_seq")) for r in rows
                                   if _int(r.get("source_frame_seq")) is not None}),
             "total_declared": blk.get("declared"), "digest": blk.get("digest"),
             "status": status, "reasons": reasons, "lines": [first, last]})

    for r in imports:
        ev = r.get("event")
        is_sum = ev == "e2e_import_batch" or ev in ("e2e_import_summary", "import_summary")
        is_samp = ev == "e2e_import_sample" or ev in ("e2e_import", "import_sample")
        if is_sum:
            if open_blk is None:
                bid = _str(r.get("batch_id")) or ""
                put({"batch_id": bid, "terminal_id": _str(r.get("terminal_id")) or "",
                     "rows": 0, "unique_frames": 0,
                     "total_declared": _int(r.get("samples")),
                     "digest": r.get("batch_digest"), "status": "conflict",
                     "reasons": {"summary_without_samples": 1, "conflict_batch": 1},
                     "lines": [r.get("_line"), r.get("_line")]})
                if bid:
                    tainted.add(bid)
                continue
            if r.get("batch_id") != open_blk.get("batch_id"):
                bad_open(open_blk, "summary_batch_mismatch")
                if open_blk.get("batch_id"):
                    tainted.add(open_blk["batch_id"])
                bid = _str(r.get("batch_id")) or ""
                if bid:
                    tainted.add(bid)
                put({"batch_id": bid, "terminal_id": _str(r.get("terminal_id")) or "",
                     "rows": 0, "unique_frames": 0,
                     "total_declared": _int(r.get("samples")),
                     "digest": r.get("batch_digest"), "status": "conflict",
                     "reasons": {"summary_batch_mismatch": 1, "conflict_batch": 1},
                     "lines": [r.get("_line"), r.get("_line")]})
                open_blk = None
                continue
            rows = list(open_blk["rows"])
            entry, good_rows = _check_block(rows, r, man, known)
            bid = entry["batch_id"]
            if open_blk.get("tainted") or (bid in tainted and entry["status"] == "ok"):
                entry["status"] = "conflict"
                entry["reasons"]["duplicate_batch"] = entry["reasons"].get("duplicate_batch", 0) + 1
                good_rows = []
            if entry["status"] == "ok":
                tid = entry.get("terminal_id") or ""
                valid_by_tid.setdefault(tid, []).extend(good_rows)
                batches.setdefault(tid, []).append(entry)
                if bid:
                    tainted.add(bid)
            else:
                if bid:
                    tainted.add(bid)
                put(entry)
            open_blk = None
            continue
        if is_samp:
            bid = _str(r.get("batch_id"))
            if not bid:
                put({"batch_id": "", "terminal_id": _str(r.get("terminal_id")) or "",
                     "rows": 1, "unique_frames": 0, "total_declared": None,
                     "digest": None, "status": "invalid",
                     "reasons": {"missing_batch_id": 1},
                     "lines": [r.get("_line"), r.get("_line")]})
                continue
            if open_blk is None:
                open_blk = {"batch_id": bid, "rows": [r],
                            "start": r.get("_line"), "tainted": bid in tainted}
            elif r.get("batch_id") == open_blk["batch_id"]:
                open_blk["rows"].append(r)
                if bid in tainted:
                    open_blk["tainted"] = True
            else:
                bad_open(open_blk, "missing_batch_summary")
                if open_blk.get("batch_id"):
                    tainted.add(open_blk["batch_id"])
                open_blk = {"batch_id": bid, "rows": [r],
                            "start": r.get("_line"), "tainted": bid in tainted}
            continue
        put({"batch_id": _str(r.get("batch_id")) or "",
             "terminal_id": _str(r.get("terminal_id")) or "",
             "rows": 1, "unique_frames": 0, "total_declared": None,
             "digest": None, "status": "invalid",
             "reasons": {"unknown_import_event": 1},
             "lines": [r.get("_line"), r.get("_line")]})
    if open_blk is not None:
        bad_open(open_blk, "missing_batch_summary")
        if open_blk.get("batch_id"):
            tainted.add(open_blk["batch_id"])
    return {"batches": batches, "valid_by_tid": valid_by_tid,
            "violations": violations}


def evaluate_imports(tid: str, imports: List[Dict[str, Any]],
                     sessions: List[Dict[str, Any]], man: Dict[str, Any],
                     target_conn: Optional[str], win: Optional[Tuple[float, float]],
                     analysis: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    out: Dict[str, Any] = {"rows": 0, "sample_rows": 0, "summary_rows": 0,
                           "valid_bound": 0, "excluded": 0, "reasons": {},
                           "bound": [], "batches": [],
                           "integrity_violations": [], "valid_batch_ids": []}
    rows = [r for r in imports if _str(r.get("terminal_id")) == tid]
    out["rows"] = len(rows)
    if not rows:
        return out
    if analysis is None:
        analysis = analyze_import_blocks(imports, man, None)

    def bump(code: str, n: int = 1):
        out["reasons"][code] = out["reasons"].get(code, 0) + n
        out["excluded"] += n

    out["sample_rows"] = sum(1 for r in rows if r.get("event") == "e2e_import_sample")
    out["summary_rows"] = sum(1 for r in rows if r.get("event") == "e2e_import_batch")
    entries = list(analysis.get("batches", {}).get(tid, []))
    out["batches"] = [dict(e) for e in entries]
    for e in entries:
        if e.get("status") != "ok":
            for code, cnt in (e.get("reasons") or {}).items():
                out["reasons"][code] = out["reasons"].get(code, 0) + int(cnt)
            out["excluded"] += max(int(e.get("rows", 0)), 1)
            out["integrity_violations"].append({
                "terminal_id": tid, "batch_id": e.get("batch_id") or "",
                "codes": sorted((e.get("reasons") or {}).keys()),
                "lines": e.get("lines", []), "stage": "block"})

    # 连接与显示索引
    display: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for s in sessions:
        if s.get("event") == "latency_sample" and _str(s.get("terminal_id")) == tid:
            cid = _str(s.get("connection_id"))
            sf = _int(s.get("source_frame_seq"))
            if cid and sf is not None:
                display[(cid, sf)] = s

    good_rows = list(analysis.get("valid_by_tid", {}).get(tid, []))
    if not good_rows:
        return out

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in good_rows:
        groups.setdefault(str(r.get("batch_id")), []).append(r)

    candidates: List[Dict[str, Any]] = []
    for bid, brows in groups.items():
        bad: Dict[str, int] = {}
        for r in brows:
            sf = int(r["source_frame_seq"])
            cid = str(r.get("connection_id"))
            disp = display.get((cid, sf))
            reason = None
            if disp is None:
                reason = "no_display_record"
            else:
                dts = _num(disp.get("ts_mono"))
                if win is not None and (dts is None or not (win[0] - 1e-9 <= dts <= win[1] + 1e-9)):
                    reason = "display_outside_window"
                elif disp.get("visible") is not True or disp.get("frame_fresh") is not True:
                    reason = "display_not_valid"
                elif target_conn is not None and cid != target_conn:
                    reason = "display_not_in_qualified_connection"
            if reason:
                bad[reason] = bad.get(reason, 0) + 1
        if bad:
            for code, cnt in bad.items():
                bump(code, cnt)
            out["integrity_violations"].append({
                "terminal_id": tid, "batch_id": bid,
                "codes": sorted(bad.keys()),
                "lines": [brows[0].get("_line"), brows[-1].get("_line")],
                "stage": "binding"})
            for e in out["batches"]:
                if e.get("batch_id") == bid and e.get("status") == "ok":
                    e["status"] = "unbound"
                    e["reasons"] = dict(bad)
            continue
        candidates.extend(brows)

    per_frame: Dict[int, Dict[str, Any]] = {}
    conflict_frames: Set[int] = set()
    for r in candidates:
        sf = int(r["source_frame_seq"])
        cur = {"source_frame_seq": sf, "e2e_latency_ms": float(r["e2e_latency_ms"]),
               "e2e_error_ms": float(r["e2e_error_ms"]),
               "line": r.get("_line"), "batch_id": r.get("batch_id")}
        if sf in per_frame:
            if (per_frame[sf]["e2e_latency_ms"] != cur["e2e_latency_ms"] or
                    per_frame[sf]["e2e_error_ms"] != cur["e2e_error_ms"]):
                conflict_frames.add(sf)
                out["reasons"]["conflicting_frame_value"] = \
                    out["reasons"].get("conflicting_frame_value", 0) + 1
                out["integrity_violations"].append({
                    "terminal_id": tid, "batch_id": r.get("batch_id"),
                    "codes": ["conflicting_frame_value"],
                    "lines": [per_frame[sf].get("line"), r.get("_line")],
                    "stage": "cross_batch"})
            continue
        per_frame[sf] = cur
    for sf in conflict_frames:
        per_frame.pop(sf, None)
        out["excluded"] += 1
    out["bound"] = [per_frame[k] for k in sorted(per_frame)]
    out["valid_bound"] = len(per_frame)
    out["valid_batch_ids"] = sorted({x.get("batch_id") for x in per_frame.values()
                                    if x.get("batch_id")})
    return out


def evaluate_network(tid: str, kind: str, rows: List[Dict[str, Any]],
                     sessions: List[Dict[str, Any]], man: Dict[str, Any],
                     target_conn: Optional[str], win: Optional[Tuple[float, float]],
                     intervals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """独立网络判定：连接匹配 + 覆盖该连接区间 + 不选边。"""
    mine = [r for r in rows if _str(r.get("terminal_id")) == tid]
    hb_kinds = sorted({str(r.get("network_kind") or "unknown") for r in sessions
                       if r.get("event") == "playback_heartbeat"
                       and _str(r.get("terminal_id")) == tid})
    res: Dict[str, Any] = {"status": None, "reasons": [], "kinds": hb_kinds}
    if kind != "mobile" and not mine:
        if not hb_kinds or hb_kinds == ["unknown"]:
            res["status"] = "BLOCKED"
            res["reasons"].append("desktop_network_unknown")
        elif set(hb_kinds) <= {"lan", "wifi"}:
            res["status"] = "PASS"
        else:
            res["status"] = "FAIL" if "unknown" not in hb_kinds else "BLOCKED"
        return res

    conns = {_str(r.get("connection_id")) for r in sessions
             if _str(r.get("terminal_id")) == tid and _str(r.get("connection_id"))}
    valid_method_rows: List[Dict[str, Any]] = []
    for r in mine:
        mm = _keys_match(r, man, KEY_FIELDS) if man else ["manifest_missing"]
        cid = _str(r.get("connection_id"))
        if not cid or cid not in conns:
            mm = list(mm) + ["connection_id"]
        if mm:
            res["status"] = "FAIL"
            res["reasons"].append("foreign_or_mismatched_network_evidence")
            return res
        if r.get("method") in VALID_NET_METHODS and _str(r.get("evidence_ref")):
            valid_method_rows.append(r)
    if not valid_method_rows:
        res["status"] = "BLOCKED"
        res["reasons"].append("no_valid_network_evidence")
        return res
    if kind == "mobile":
        if "wifi" in hb_kinds or "lan" in hb_kinds:
            res["status"] = "FAIL"
            res["reasons"].append("mobile_non_cellular_heartbeat")
            return res
        if "cellular" not in hb_kinds:
            res["status"] = "BLOCKED"
            res["reasons"].append("mobile_cellular_not_observed")
            return res
    # 目标连接
    conn = target_conn
    if conn is None and intervals:
        conn = max(intervals, key=lambda x: x["end"] - x["start"]).get("connection")
    if conn is None:
        res["status"] = "BLOCKED"
        res["reasons"].append("no_qualified_connection")
        return res
    cx = [n for n in valid_method_rows if _str(n.get("connection_id")) == conn]
    if not cx:
        res["status"] = "FAIL"
        res["reasons"].append("network_evidence_not_for_qualified_connection")
        return res
    # 偏移与覆盖
    recs = [r for r in sessions if _str(r.get("terminal_id")) == tid
            and _str(r.get("connection_id")) == conn]
    offs = sorted(_num(r["ts_unix"]) - _num(r["ts_mono"]) for r in recs
                  if _num(r.get("ts_unix")) is not None and _num(r.get("ts_mono")) is not None)
    if not offs:
        res["status"] = "BLOCKED"
        res["reasons"].append("no_clock_offset")
        return res
    off = offs[len(offs) // 2]
    target_iv = None
    cands = [iv for iv in intervals if iv.get("connection") == conn
             and (win is None or (iv["start"] <= win[0] + 1e-9 and iv["end"] >= win[1] - 1e-9))]
    if cands:
        target_iv = max(cands, key=lambda x: x["end"] - x["start"])
    if target_iv is None:
        res["status"] = "BLOCKED"
        res["reasons"].append("no_qualified_interval_for_connection")
        return res
    lo, hi = target_iv["start"] + off, target_iv["end"] + off
    covering = []
    for n in cx:
        vf, vt = _num(n.get("verified_from_unix")), _num(n.get("verified_to_unix"))
        if vf is not None and vt is not None and vf <= lo + 1e-6 and vt >= hi - 1e-6:
            covering.append(n)
    if not covering:
        res["status"] = "FAIL"
        res["reasons"].append("network_validity_not_covering_interval")
        return res
    kinds = sorted({str(n.get("network_kind")) for n in covering})
    if len(kinds) > 1:
        res["status"] = "BLOCKED"
        res["reasons"].append("conflicting_network_proofs")
        return res
    if kind == "mobile":
        res["status"] = "PASS" if kinds == ["cellular"] else "FAIL"
    else:
        res["status"] = "PASS" if set(kinds) <= {"lan", "wifi"} else "FAIL"
    res["kinds_covering"] = kinds
    res["connection"] = conn
    return res


# ---------------------------------------------------------------------------
# 主入口：独立复算
# ---------------------------------------------------------------------------

def recompute(root: str, *, contract_path: Optional[str] = None,
              declared_path: Optional[str] = None,
              environment_kind: str = "simulated") -> Dict[str, Any]:
    inp = load_inputs(root, contract_path, declared_path)
    sessions = inp["sessions"]
    man = inp["manifest"]
    result: Dict[str, Any] = {
        "tool": f"evtest.independent {VERSION}",
        "algorithm": "time-boundary-sweep",
        "evidence_root": str(Path(root).resolve()),
        "inputs": {k: inp["files"].get(k) for k in
                   ("client_sessions", "registry", "network_evidence",
                    "e2e_import", "run_manifest")},
        "record_counts": inp["record_counts"],
        "manifest": man,
        "manifest_source": inp.get("manifest_source"),
        "manifest_problems": _manifest_ok(man),
        "missing": inp["missing"],
        "parse_errors": inp["errors"],
        "environment_kind": environment_kind,
    }

    if man is None:
        result["algorithm_verdict"] = "BLOCKED"
        result["status"] = "BLOCKED"
        result["reasons"] = ["manifest_missing"]
        return result

    declared = inp["declared"] or {}
    # declared 与清单冲突
    mprobs = list(result["manifest_problems"])
    if declared.get("run_id") and declared["run_id"] != man.get("run_id"):
        mprobs.append("declared_run_id_mismatch")
    if declared.get("scenario") and declared["scenario"] != man.get("scenario"):
        mprobs.append("declared_scenario_mismatch")
    result["manifest_problems"] = mprobs

    # 顶层原因
    fatal: List[str] = []
    blocked: List[str] = []
    if mprobs:
        # manifest 结构缺失属证据不足；值冲突属违规
        for p in mprobs:
            if p.endswith("_missing") or p in ("manifest_missing",):
                blocked.append(p)
            else:
                fatal.append(p)

    # 登记
    reg = evaluate_registry(inp["registry"], man)
    fatal += reg["fatal"]
    blocked += reg["blocked"]

    # 会话记录：只取 p50r2 + 完整键匹配的（不匹配即排除+违规）
    active: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    legacy_count = 0
    unclk: Dict[str, Set[str]] = {}
    for r in sessions:
        tid = _str(r.get("terminal_id"))
        gid = _str(r.get("gateway_clock_id"))
        if tid and gid:
            unclk.setdefault(tid, set()).add(gid)
        if r.get("schema_revision") != SCHEMA:
            legacy_count += 1
            active.append(r)   # 用于缺口诊断；legacy 已致 BLOCKED
            continue
        missing = [f for f in ("terminal_id", "connection_id") + KEY_FIELDS
                   if not _str(r.get(f))]
        if missing:
            active.append(r)
            continue
        mm = _keys_match(r, man, ("run_id", "candidate_sha", "scenario",
                                   "gateway_clock_id"))
        if mm:
            excluded.append({"line": r.get("_line"), "reason": ",".join(mm)})
            continue
        active.append(r)
    result["excluded_records"] = excluded[:20]
    result["excluded_count"] = len(excluded)
    if excluded:
        fatal.append("provenance_mismatch_records")
    if any(len(v) > 1 for v in unclk.values()):
        fatal.append("multiple_gateway_clock_id")
    if legacy_count:
        blocked.append(f"legacy_schema_records:{legacy_count}")

    # 终端集合（verified registry 与 manifest 交集）
    verified = [e for e in reg["entries"] if e["verified"]]
    tids = [e["terminal_id"] for e in verified]
    result["terminals"] = tids

    # 逐帧导入：先做全局块级完整性校验（独立实现，与主算法分别重算摘要）
    known_imp_terms: Set[str] = set(tids) | set(man.get("terminals") or [])
    imp_analysis = analyze_import_blocks(inp["imports"], man, known_imp_terms or None)
    result["integrity_violations"] = list(imp_analysis["violations"])
    for v in imp_analysis["violations"]:
        fatal.append("import_integrity:{}:{}:{}".format(
            v.get("terminal_id"), v.get("batch_id"),
            ",".join(v.get("codes", []))))

    # 序号校验
    seq_reports = validate_sequences(active)

    # 覆盖区间
    intervals_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    device_info: Dict[str, Any] = {}
    for e in verified:
        tid = e["terminal_id"]
        info = build_device_intervals(tid, active, seq_reports, GATES["max_gap_s"])
        intervals_by_tid[tid] = info["intervals"]
        # 该端序号状态
        t_statuses = [v["status"] for k, v in seq_reports.items() if k[0] == tid]
        seq_status = ("BLOCKED" if "BLOCKED" in t_statuses else
                      ("FAIL" if "FAIL" in t_statuses else "PASS")) if t_statuses else "BLOCKED"
        if seq_status == "BLOCKED":
            blocked.append(f"{tid}:client_seq_blocked")
        elif seq_status == "FAIL":
            fatal.append(f"{tid}:client_seq_fail")
        # 首帧
        fds = [r for r in active if r.get("event") == "client_first_display"
               and _str(r.get("terminal_id")) == tid]
        ff = None
        ff_status = "BLOCKED"
        if fds:
            f0 = fds[0]
            lat = _num(f0.get("first_display_latency_ms"))
            if lat is None and _num(f0.get("client_request_start_mono_ms")) is not None \
                    and _num(f0.get("client_first_display_mono_ms")) is not None:
                lat = _num(f0.get("client_first_display_mono_ms")) - _num(f0.get("client_request_start_mono_ms"))
            if f0.get("frame_fresh") is not True or f0.get("visible") is not True or lat is None:
                ff_status = "BLOCKED"
            elif lat < 0:
                ff_status = "FAIL"
            else:
                ff = lat
                ff_status = "PASS" if lat <= GATES["first_frame_ms"] else "FAIL"
        if ff_status == "FAIL":
            fatal.append(f"{tid}:first_frame_{ff:.3f}ms")
        elif ff_status == "BLOCKED":
            blocked.append(f"{tid}:first_frame_blocked")
        # 终态
        ends = [r for r in active if r.get("event") == "session_end"
                and _str(r.get("terminal_id")) == tid]
        term_status = "BLOCKED"
        if ends:
            bad = any(str(x.get("reason") or "").lower() in
                      ("error", "crash", "crashed", "abnormal", "killed") for x in ends)
            term_status = "FAIL" if bad else "PASS"
            if bad:
                fatal.append(f"{tid}:terminal_state_abnormal")
        else:
            blocked.append(f"{tid}:no_session_end")
        device_info[tid] = {
            "kind": e["kind"], "network": e["network"],
            "first_frame_ms": ff, "first_frame_status": ff_status,
            "terminal_state": term_status, "seq_status": seq_status,
            "intervals": info["intervals"], "breaks": info["breaks"][:30],
            "longest_s": info["longest_s"],
        }

    # 三端公共最长段（时间边界扫描）
    overlap = None
    per_dev = {t: intervals_by_tid.get(t, []) for t in tids}
    if len(tids) >= 3 and all(per_dev.values()):
        overlap = longest_common_by_sweep(per_dev)
    result["overlap"] = overlap
    overlap_s = overlap["duration_s"] if overlap else (0.0 if all(per_dev.values()) else None)
    win = (overlap["start"], overlap["end"]) if overlap else None
    qual_conn: Dict[str, Optional[str]] = {}
    if overlap:
        qual_conn = {t: overlap["connections"].get(t) for t in tids}
    # 无合格公共段时：退化为各端最长区间的连接（此时结论已因 overlap 非 PASS）
    for e in verified:
        t = e["terminal_id"]
        if not qual_conn.get(t):
            ivs = intervals_by_tid.get(t) or []
            if ivs:
                qual_conn[t] = max(ivs, key=lambda x: x["end"] - x["start"]).get("connection")
            else:
                qual_conn[t] = None

    if overlap is None:
        if any(not per_dev.get(t) for t in tids) or len(tids) < 3:
            blocked.append("overlap_not_computable")
        else:
            fatal.append("no_common_interval")
    elif overlap_s < GATES["overlap_s"]:
        fatal.append(f"overlap_{overlap_s:.3f}s_below_1800s")

    # 逐端：网络 + 延迟
    lat_by_tid: Dict[str, Any] = {}
    net_by_tid: Dict[str, Any] = {}
    for e in verified:
        tid = e["terminal_id"]
        net = evaluate_network(
            tid, e["kind"], inp["network"], active, man,
            qual_conn.get(tid), win, intervals_by_tid.get(tid, []))
        net_by_tid[tid] = net
        if net["status"] == "FAIL":
            fatal.append(f"{tid}:network_fail")
        elif net["status"] == "BLOCKED":
            blocked.append(f"{tid}:network_blocked")

        path = (man.get("latency_path") or {}).get(tid)
        lat = {"path": path, "valid": [], "p95": None, "p95_status": None,
               "limit_ms": None, "reasons": {}}
        if path is None:
            blocked.append(f"{tid}:latency_path_missing")
            lat_by_tid[tid] = lat
            continue
        if path not in ("calibrated_clock", "same_screen_import"):
            fatal.append(f"{tid}:latency_path_invalid")
            lat_by_tid[tid] = lat
            continue
        limit = (GATES["p95_cellular_ms"] if e["kind"] == "mobile"
                 else GATES["p95_lan_ms"])
        lat["limit_ms"] = limit
        samples = [r for r in active if r.get("event") == "latency_sample"
                   and _str(r.get("terminal_id")) == tid]
        if path == "calibrated_clock":
            seen: Set[int] = set()
            for r in samples:
                if _str(r.get("connection_id")) != qual_conn.get(tid):
                    lat["reasons"]["wrong_connection"] = lat["reasons"].get("wrong_connection", 0) + 1
                    continue
                v, er = _num(r.get("e2e_latency_ms")), _num(r.get("e2e_error_ms"))
                if v is None or v < 0 or er is None or er < 0 or r.get("e2e_basis") != "calibrated_clock":
                    lat["reasons"]["invalid_value_or_basis"] = lat["reasons"].get("invalid_value_or_basis", 0) + 1
                    continue
                if r.get("visible") is not True or r.get("frame_fresh") is not True:
                    lat["reasons"]["not_visible_or_fresh"] = lat["reasons"].get("not_visible_or_fresh", 0) + 1
                    continue
                sf, ts = _int(r.get("source_frame_seq")), _num(r.get("ts_mono"))
                if sf is None or sf < 0:
                    lat["reasons"]["bad_source_frame_seq"] = lat["reasons"].get("bad_source_frame_seq", 0) + 1
                    continue
                if win is not None and (ts is None or not (win[0] - 1e-9 <= ts <= win[1] + 1e-9)):
                    lat["reasons"]["outside_window"] = lat["reasons"].get("outside_window", 0) + 1
                    continue
                if sf in seen:
                    lat["reasons"]["duplicate_frame"] = lat["reasons"].get("duplicate_frame", 0) + 1
                    continue
                seen.add(sf)
                lat["valid"].append({"sf": sf, "v": v, "e": er, "line": r.get("_line")})
        else:
            imp = evaluate_imports(tid, inp["imports"], active, man,
                                   qual_conn.get(tid), win, analysis=imp_analysis)
            lat["import"] = {k: imp[k] for k in
                             ("rows", "sample_rows", "summary_rows", "valid_bound",
                              "excluded", "reasons", "batches",
                              "valid_batch_ids", "integrity_violations")}
            lat["valid"] = [{"sf": b["source_frame_seq"], "v": b["e2e_latency_ms"],
                             "e": b["e2e_error_ms"], "line": b.get("line")}
                            for b in imp["bound"]]
            for v in imp.get("integrity_violations", []):
                result["integrity_violations"].append(v)
                fatal.append("import_integrity:{}:{}:{}".format(
                    v.get("terminal_id"), v.get("batch_id"),
                    ",".join(v.get("codes", []))))
        n = len(lat["valid"])
        lat["n"] = n
        if n < GATES["samples_min"]:
            fatal.append(f"{tid}:latency_samples_{n}_below_20")
        if n > 0:
            vals = [x["v"] for x in lat["valid"]]
            errs = [x["e"] for x in lat["valid"]]
            lo = pct95([max(0.0, v - e) for v, e in zip(vals, errs)])
            mid = pct95(vals)
            hi = pct95([v + e for v, e in zip(vals, errs)])
            lat["p95"] = {"lower": lo, "mid": mid, "upper": hi}
            if hi is not None and hi <= limit:
                lat["p95_status"] = "PASS"
            elif lo is not None and lo > limit:
                lat["p95_status"] = "FAIL"
                fatal.append(f"{tid}:p95_lower_over_limit")
            else:
                lat["p95_status"] = "BLOCKED"
                blocked.append(f"{tid}:p95_borderline_blocked")
        else:
            blocked.append(f"{tid}:no_valid_latency_samples")
        # 显示 FPS / 卡顿（报告）
        hbs = [h for h in active if h.get("event") == "playback_heartbeat"
               and _str(h.get("terminal_id")) == tid]
        fps = None
        pts = [h for h in hbs if _num(h.get("ts_mono")) is not None
               and _int(h.get("displayed_frames")) is not None]
        if len(pts) >= 2:
            t0, t1 = _num(pts[0]["ts_mono"]), _num(pts[-1]["ts_mono"])
            if t1 > t0:
                fps = (_int(pts[-1]["displayed_frames"]) - _int(pts[0]["displayed_frames"])) / (t1 - t0)
        ends = [r for r in active if r.get("event") == "session_end"
                and _str(r.get("terminal_id")) == tid]
        lat["display_fps"] = fps
        lat["stall_count"] = sum(_int(x.get("stall_count")) or 0 for x in ends)
        lat["stall_ms"] = sum(_num(x.get("stall_ms")) or 0.0 for x in ends)
        lat_by_tid[tid] = lat

    # 人工刷新
    refresh = [r for r in active if r.get("event") == "client_event"
               and r.get("kind") == "manual_refresh"]
    if refresh:
        fatal.append("manual_refresh_present")

    # 数据质量（类型/负值/乱序/重复序号）
    dq: List[str] = []
    for r in active:
        if r.get("event") == "playback_heartbeat":
            if r.get("client_seq") is None or type(r.get("client_seq")) is not int:
                dq.append("client_seq_missing_or_bad_type")
            if _int(r.get("source_frame_seq")) is not None and _int(r.get("source_frame_seq")) < 0:
                dq.append("negative_source_frame_seq")
    last_ts: Dict[Tuple[str, str], float] = {}
    for r in active:
        if r.get("event") != "playback_heartbeat":
            continue
        k = (_str(r.get("terminal_id")) or "", _str(r.get("connection_id")) or "")
        ts = _num(r.get("ts_mono"))
        if ts is None:
            dq.append("non_finite_ts")
            continue
        if k in last_ts and ts < last_ts[k]:
            dq.append("out_of_order_records")
        last_ts[k] = ts
    if dq:
        fatal.append("data_quality:" + ",".join(sorted(set(dq))))

    # 结论
    if fatal:
        alg = "FAIL"
    elif blocked:
        alg = "BLOCKED"
    else:
        alg = "PASS"
    dedup_iv = []
    seen_iv = set()
    for v in result.get("integrity_violations", []):
        key = (v.get("terminal_id"), v.get("batch_id"),
               tuple(v.get("codes", [])), tuple(v.get("lines", [])))
        if key in seen_iv:
            continue
        seen_iv.add(key)
        dedup_iv.append(v)
    result["integrity_violations"] = dedup_iv
    result["devices"] = device_info
    result["network"] = net_by_tid
    result["latency"] = lat_by_tid
    result["fatal_reasons"] = sorted(set(fatal))
    result["blocked_reasons"] = sorted(set(blocked))
    result["data_quality_issues"] = sorted(set(dq))
    result["algorithm_verdict"] = alg

    scenario = man.get("scenario")
    rec_scen = sorted({r.get("scenario") for r in active if r.get("scenario")})
    real_evidence = (environment_kind == "real" and scenario == "real"
                     and declared.get("scenario") in (None, "real")
                     and rec_scen == ["real"])
    if alg == "PASS" and not real_evidence:
        result["status"] = "BLOCKED"
        result["formal_note"] = "模拟样例：算法预期通过；正式 A2 仍为 BLOCKED"
    elif alg == "PASS" and real_evidence:
        result["status"] = "PASS"
        result["formal_note"] = "实机证据满足 A2 门槛"
    else:
        result["status"] = alg
    result["overlap_duration_s"] = overlap_s
    return result


# ---------------------------------------------------------------------------
# 与主结果差异表
# ---------------------------------------------------------------------------

def diff_with_main(ind: Dict[str, Any], main: Dict[str, Any]) -> Dict[str, Any]:
    """按终端汇总差异；不修改任一结果。

    main 可以是 `evtest.adapters.acceptance` 产出的 acceptance.json（含 A2）
    或 `evtest a2 --out` 的 a2_result.json。
    """
    diff: Dict[str, Any] = {"ok": True, "items": [], "per_terminal": {}}

    def add(item: str, ind_v: Any, main_v: Any, ok: bool, note: str = ""):
        diff["items"].append({"item": item, "independent": ind_v,
                              "main": main_v, "ok": ok, "note": note})
        if not ok:
            diff["ok"] = False

    # 归一化主结果（兼容 acceptance.json 的 A2 项 / a2_result.json / detail）
    det = main.get("detail") if isinstance(main.get("detail"), dict) else {}
    if "observed" in main and isinstance(main.get("observed"), dict):
        obs = main.get("observed") or {}
        m_status = main.get("status")
        m_alg = obs.get("algorithm_verdict")
        m_overlap = ((obs.get("overlap") or {}).get("duration_s")
                     if isinstance(obs.get("overlap"), dict) else None)
        m_lat = obs.get("latency") or {}
    else:
        m_status = main.get("status")
        m_alg = main.get("algorithm_verdict")
        if "overlap_duration_s" in det:
            m_overlap = det.get("overlap_duration_s")
        else:
            ov = det.get("overlap") if isinstance(det.get("overlap"), dict) else main.get("overlap")
            m_overlap = ov.get("duration_s") if isinstance(ov, dict) else None
        m_lat = det.get("latency") or main.get("latency") or {}

    i_overlap = ind.get("overlap_duration_s")
    ov_ok = (i_overlap is None and m_overlap is None) or (
        i_overlap is not None and m_overlap is not None
        and abs(i_overlap - m_overlap) <= 0.001 + 1e-12)
    if i_overlap is None and m_overlap is not None or i_overlap is not None and m_overlap is None:
        ov_ok = False
    add("overlap_duration_s", i_overlap, m_overlap, ov_ok,
        "差 ≤0.001s" if ov_ok else "差超 0.001s")

    add("algorithm_verdict", ind.get("algorithm_verdict"), m_alg,
        ind.get("algorithm_verdict") == m_alg)
    add("status", ind.get("status"), m_status, ind.get("status") == m_status)

    # 逐端对比
    for tid, d in (ind.get("devices") or {}).items():
        li = (ind.get("latency") or {}).get(tid, {})
        mi = (m_lat or {}).get(tid, {})
        ind_p95 = (li.get("p95") or {})
        m_p95_raw = mi.get("p95_ms")
        if isinstance(m_p95_raw, dict):
            m_mid, m_lo, m_hi = (m_p95_raw.get("mid"), m_p95_raw.get("lower"),
                                 m_p95_raw.get("upper"))
        else:
            m_mid, m_lo, m_hi = m_p95_raw, None, None
        ind_mid, ind_lo, ind_hi = (ind_p95.get("mid"), ind_p95.get("lower"),
                                   ind_p95.get("upper"))
        p95_ok = True
        for a, b in ((ind_mid, m_mid), (ind_lo, m_lo), (ind_hi, m_hi)):
            if a is None and b is None:
                continue
            if a is None or b is None or abs(a - b) > 1.0:
                p95_ok = False
        ind_ids = sorted(x["sf"] for x in li.get("valid", []))
        m_ids = mi.get("valid_frame_ids")
        if m_ids is None:
            m_ids = mi.get("valid_unique_frames")
        ids_ok = True if m_ids is None else sorted(m_ids) == ind_ids
        ind_ff = d.get("first_frame_ms")
        m_ff = mi.get("first_frame_ms") if "first_frame_ms" in mi else None
        ff_ok = True if m_ff is None else (
            (ind_ff is None and m_ff is None) or
            (ind_ff is not None and m_ff is not None and abs(ind_ff - m_ff) <= 1e-6))
        row = {"p95_ok": p95_ok, "valid_frames_ok": ids_ok,
               "first_frame_ok": ff_ok,
               "ind_valid_n": len(ind_ids), "ind_p95": ind_p95,
               "main_p95": {"lower": m_lo, "mid": m_mid, "upper": m_hi},
               "ind_first_frame_ms": ind_ff, "main_first_frame_ms": m_ff}
        diff["per_terminal"][tid] = row
        add(f"{tid}.p95", ind_p95, {"lower": m_lo, "mid": m_mid, "upper": m_hi},
            p95_ok, "差 ≤1ms" if p95_ok else "P95 差异 >1ms 或缺值不一致")
        add(f"{tid}.valid_frames", ind_ids, m_ids, ids_ok)
        if not ff_ok:
            add(f"{tid}.first_frame", ind_ff, m_ff, False)
    return diff
