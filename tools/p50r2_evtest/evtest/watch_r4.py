"""Phase 5.0-R4 formal watch-page acceptance verifier (watch_r4 mode).

Reads the sealed evidence tree only; never writes inside it. This module is the
main algorithm. The independent recomputation lives in watch_r4_independent.py
and implements its own loader / statistics; both import only the frozen spec
constants from watch_r4_spec.py.

Verdict statuses (frozen): PASS | FAIL | BLOCKED | NOT_RUN | INTERRUPTED.
  * missing / insufficient required evidence -> BLOCKED (check records reason)
  * evidence present but contradicting the contract -> FAIL
  * simulated scenario can never upgrade the formal A2 verdict to PASS.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import watch_r4_spec as S

PASS, FAIL, BLOCKED, NOT_RUN, INTERRUPTED = "PASS", "FAIL", "BLOCKED", "NOT_RUN", "INTERRUPTED"
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RUNID = re.compile(r"^run_[0-9a-f]{16}$")
_CLOCKID = re.compile(r"^gwc_[0-9a-f]{16}$")
_CONN = re.compile(r"^con_[0-9a-f]{16}$")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _num(v: Any, default: Optional[float] = None) -> Optional[float]:
    return float(v) if _finite(v) else default


def _int(v: Any, default: Optional[int] = None) -> Optional[int]:
    return int(v) if type(v) is int else default


def _str(v: Any, default: str = "") -> str:
    return v if isinstance(v, str) else default


def _pct(values: List[float]) -> float:
    """Linear-interpolated 95th percentile (main implementation)."""
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = 0.95 * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def _read_json(path: Path) -> Tuple[Any, Optional[str]]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"unparseable:{path.name}:{type(exc).__name__}"


def _read_jsonl(path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        return None, f"unreadable:{path.name}:{type(exc).__name__}"
    rows: List[Dict[str, Any]] = []
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            return None, f"parse_error:{path.name}:line{ln}"
        if not isinstance(obj, dict):
            return None, f"parse_error:{path.name}:line{ln}:not_object"
        rows.append(obj)
    if not rows:
        return None, f"empty:{path.name}"
    return rows, None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mk(cid: str, status: str, expected: str, observed: Any = None,
        notes: Optional[List[str]] = None, evidence: Optional[List[str]] = None,
        numerator: Optional[int] = None, denominator: Optional[int] = None) -> Dict[str, Any]:
    return {
        "check_id": cid, "status": status, "expected": expected,
        "observed": observed, "notes": notes or [], "evidence": evidence or [],
        "numerator": numerator, "denominator": denominator,
    }


def _png_dims(data: bytes) -> Optional[Tuple[int, int]]:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    if w <= 0 or h <= 0 or w > 10000 or h > 10000:
        return None
    return w, h


# ---------------------------------------------------------------------------
# main verifier
# ---------------------------------------------------------------------------

def judge_watch_r4(evidence_root: str, environment_kind: str = "simulated",
                   declared: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    root = Path(evidence_root)
    checks: List[Dict[str, Any]] = []
    detail: Dict[str, Any] = {"root": str(root.resolve()), "mode": S.R4_MODE}

    def add(ck: Dict[str, Any]):
        checks.append(ck)
        return ck

    # ---------------- run manifest ----------------
    manifest, err = _read_json(root / "run_manifest.json")
    manifest_problems: List[str] = []
    if err:
        manifest_problems.append(err)
        manifest = {}
    else:
        if manifest.get("schema_revision") != S.R4_SCHEMA:
            manifest_problems.append(f"schema_revision:{manifest.get('schema_revision')}")
        if manifest.get("mode") != S.R4_MODE:
            manifest_problems.append(f"mode:{manifest.get('mode')}")
        if not _RUNID.match(_str(manifest.get("run_id"))):
            manifest_problems.append("run_id")
        if not _HEX40.match(_str(manifest.get("candidate_sha"))):
            manifest_problems.append("candidate_sha")
        if manifest.get("scenario") not in ("simulated", "real"):
            manifest_problems.append("scenario")
        if not _CLOCKID.match(_str(manifest.get("gateway_clock_id"))):
            manifest_problems.append("gateway_clock_id")
        inp = manifest.get("input") or {}
        if (inp.get("width"), inp.get("height"), inp.get("fps")) != (1280, 720, 25):
            manifest_problems.append("input_geometry")
        if not _HEX64.match(_str(inp.get("fixture_sha256"))):
            manifest_problems.append("fixture_sha256")
        if _int(inp.get("fixture_frames"), 0) < 30:
            manifest_problems.append("fixture_frames")
        ok_thr, bad_thr = S.frozen_thresholds_match(manifest.get("thresholds"))
        if not ok_thr:
            manifest_problems.append("thresholds=" + ",".join(bad_thr[:3]))
        mterms = manifest.get("terminals")
        if not isinstance(mterms, list) or len(mterms) != len(S.TERMINAL_PLAN):
            manifest_problems.append("terminals")
            mterms = []
        for plan in S.TERMINAL_PLAN:
            found = [t for t in mterms if isinstance(t, dict) and t.get("terminal_id") == plan["terminal_id"]]
            if not found:
                manifest_problems.append(f"terminal_missing:{plan['terminal_id']}")
                continue
            t = found[0]
            for k in ("tier", "client_kind", "network_kind", "expected_width", "expected_height"):
                if t.get(k) != plan[k]:
                    manifest_problems.append(f"terminal:{plan['terminal_id']}:{k}")
    scenario = _str(manifest.get("scenario"), "simulated")
    run_id = _str(manifest.get("run_id"))
    candidate_sha = _str(manifest.get("candidate_sha"))
    gateway_clock_id = _str(manifest.get("gateway_clock_id"))
    inp = manifest.get("input") if isinstance(manifest.get("input"), dict) else {}
    fixture_frames = _int(inp.get("fixture_frames"), 0) or 0
    fps = _int(inp.get("fps"), 25) or 25
    add(_mk("R4.input_manifest", PASS if not manifest_problems else FAIL,
            "R4 run manifest / frozen thresholds / three-terminal plan",
            {"problems": manifest_problems},
            notes=manifest_problems[:8], evidence=["run_manifest.json"]))
    manifest_ok = not manifest_problems

    # ---------------- browser summary ----------------
    bs_path = root / "browser" / "browser_summary.json"
    summary, err = _read_json(bs_path)
    bs_problems: List[str] = []
    bs_missing = False
    if err:
        bs_missing = True
        bs_problems.append("browser_evidence_missing:" + err)
        summary = {}
    else:
        if summary.get("schema_revision") != S.R4_SCHEMA:
            bs_problems.append("schema_revision")
        if summary.get("run_id") != run_id:
            bs_problems.append("run_id_mismatch")
        if summary.get("candidate_sha") != candidate_sha:
            bs_problems.append("candidate_sha_mismatch")
        if summary.get("scenario") != scenario:
            bs_problems.append("scenario_mismatch")
        if summary.get("page") != "watch.html":
            bs_problems.append("not_watch_page")
        if summary.get("entry_path") not in ("/", "/index.html"):
            bs_problems.append("entry_path")
        if summary.get("login_path") != "/login.html":
            bs_problems.append("login_path")
        if summary.get("used_accept_page") is not False:
            bs_problems.append("used_accept_page")
        if summary.get("used_debug_player") is not False:
            bs_problems.append("used_debug_player")
        if not summary.get("browser") or not _str((summary.get("browser") or {}).get("version")):
            bs_problems.append("browser_version_missing")
        if summary.get("telemetry_enabled") is not True:
            bs_problems.append("telemetry_not_enabled")
        sterms = summary.get("terminals")
        if not isinstance(sterms, dict):
            sterms = {}
            bs_problems.append("terminals_missing")
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            t = sterms.get(tid)
            if not isinstance(t, dict):
                bs_problems.append(f"terminal_missing:{tid}")
                continue
            if t.get("tier") != plan["tier"]:
                bs_problems.append(f"tier:{tid}")
            if t.get("client_kind") != plan["client_kind"] or t.get("network_kind") != plan["network_kind"]:
                bs_problems.append(f"kind_or_network:{tid}")
            if t.get("page_marker") != "watch.html":
                bs_problems.append(f"page_marker:{tid}")
            if t.get("final_url_path") not in ("/", "/index.html"):
                bs_problems.append(f"final_url_path:{tid}")
            if t.get("after_login_url_path") not in ("/", "/index.html", None):
                if t.get("after_login_url_path") is not None:
                    bs_problems.append(f"after_login_path:{tid}")
            if t.get("tier_switches") != 0:
                bs_problems.append(f"tier_switches_not_zero:{tid}")
            if not _CONN.match(_str(t.get("connection_id"))):
                bs_problems.append(f"connection_id:{tid}")
            vp = t.get("viewport") or {}
            if not (_int(vp.get("width"), 0) > 0 and _int(vp.get("height"), 0) > 0):
                bs_problems.append(f"viewport:{tid}")
            fd = t.get("first_display") or {}
            if not (_finite(fd.get("latency_ms")) and 0 <= fd["latency_ms"] <= S.THRESHOLDS["first_frame_ms"]):
                bs_problems.append(f"first_frame_ms:{tid}")
            if t.get("page_errors"):
                bs_problems.append(f"page_errors:{tid}")
    if bs_missing:
        add(_mk("R4.browser_summary", BLOCKED,
                "browser_summary.json from formal watch.html run on three contexts",
                {"problems": bs_problems}, notes=["browser_evidence_missing"],
                evidence=["browser/browser_summary.json"]))
    else:
        add(_mk("R4.browser_summary", PASS if not bs_problems else FAIL,
                "browser_summary.json: watch.html, viewer login, three contexts, no accept/debug",
                {"problems": bs_problems}, notes=bs_problems[:8],
                evidence=["browser/browser_summary.json"]))
    sterms = (summary.get("terminals") if isinstance(summary.get("terminals"), dict) else {})

    # ---------------- gateway sessions ----------------
    gw_problems: List[str] = []
    gw_blocked = False
    access_rows, aerr = _read_jsonl(root / "logs" / "access.jsonl")
    cs_rows, cerr = _read_jsonl(root / "logs" / "client_sessions.jsonl")
    if aerr or cerr:
        gw_blocked = True
        gw_problems.append("gateway_log_missing:" + str(aerr or cerr))
    else:
        open_by_conn: Dict[str, Dict[str, Any]] = {}
        for r in cs_rows or []:
            if r.get("event") == "stream_open":
                cid = _str(r.get("connection_id"))
                open_by_conn[cid] = r
        def _norm_path(x):
            return _str(x).split("?", 1)[0]
        streams_200 = [r for r in access_rows or []
                       if _norm_path(r.get("path", "")).startswith("/api/v1/stream/")
                       and r.get("status") == 200 and r.get("role") == "viewer"]
        bad_tiers = [_norm_path(r.get("path")) for r in streams_200
                     if _norm_path(r.get("path")) not in ("/api/v1/stream/raw", "/api/v1/stream/sd", "/api/v1/stream/live")]
        if bad_tiers:
            gw_problems.append("unknown_stream_path")
        used_paths = {_norm_path(r.get("path")) for r in streams_200}
        if "/api/v1/stream/live" in used_paths and scenario:
            # formal long run uses raw for T01/T02 and sd for T03; live only allowed
            # if a terminal plan asked for it (none does)
            gw_problems.append("live_tier_requested_in_formal_run")
        login_rows = [r for r in access_rows or []
                      if r.get("path") == "/api/v1/auth/login" and r.get("status") == 200
                      and r.get("role") == "viewer"]
        if not login_rows:
            gw_problems.append("viewer_login_not_seen")
        page_rows = [r for r in access_rows or []
                     if _norm_path(r.get("path")) in ("/", "/index.html") and r.get("status") == 200
                     and r.get("role") == "viewer"]
        if not page_rows:
            gw_problems.append("watch_page_not_served")
        if any(_norm_path(r.get("path")) == "/accept.html" for r in access_rows or []):
            gw_problems.append("accept_page_used")
        if any(_norm_path(r.get("path", "")).startswith("/api/v1/test/enroll") for r in access_rows or []):
            gw_problems.append("terminal_enroll_used")
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            cid = _str(t.get("connection_id"))
            srec = open_by_conn.get(cid)
            if srec is None:
                gw_problems.append(f"stream_open_missing:{tid}")
                continue
            if srec.get("run_id") != run_id or srec.get("candidate_sha") != candidate_sha or \
                    srec.get("gateway_clock_id") != gateway_clock_id:
                gw_problems.append(f"stream_open_identity:{tid}")
            if srec.get("tier") != plan["tier"]:
                gw_problems.append(f"stream_open_tier:{tid}")
            if srec.get("role") != "viewer" or srec.get("username") != "viewer1":
                gw_problems.append(f"stream_open_role:{tid}")
            expected_path = "/api/v1/stream/" + plan["tier"]
            if expected_path not in used_paths:
                gw_problems.append(f"tier_request_not_logged:{plan['tier']}")
    if gw_blocked:
        add(_mk("R4.gateway_sessions", BLOCKED, "gateway access/session logs with tier requests",
                {"problems": gw_problems}, notes=gw_problems[:8],
                evidence=["logs/access.jsonl", "logs/client_sessions.jsonl"]))
    else:
        add(_mk("R4.gateway_sessions", PASS if not gw_problems else FAIL,
                "gateway sessions: viewer login -> watch page -> expected tier per terminal",
                {"problems": gw_problems}, notes=gw_problems[:8],
                evidence=["logs/access.jsonl", "logs/client_sessions.jsonl"]))

    # ---------------- per-terminal files ----------------
    probes: Dict[str, List[Dict[str, Any]]] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    hbs: Dict[str, List[Dict[str, Any]]] = {}
    clocks: Dict[str, List[Dict[str, Any]]] = {}
    file_problems: Dict[str, List[str]] = {}
    file_blocked: Dict[str, bool] = {}
    for plan in S.TERMINAL_PLAN:
        tid = plan["terminal_id"]
        file_problems[tid] = []
        file_blocked[tid] = False
        for key, suffix, dest in (
                ("probes", "probes", probes), ("samples", "samples", samples),
                ("buckets", "buckets", buckets), ("heartbeats", "heartbeats", hbs),
                ("clocks", "clock", clocks)):
            p = root / "browser" / "raw" / f"{tid}_{suffix}.jsonl"
            rows, e = _read_jsonl(p)
            if e:
                file_blocked[tid] = True
                file_problems[tid].append(f"{suffix}:{e}")
                dest[tid] = []
            else:
                dest[tid] = rows or []

    # ---------------- probes: existence / coverage / OCR / dims ----------------
    probe_checks_notes: List[str] = []
    evidence_missing_any = bs_missing or any(file_blocked.values())
    valid_probes: Dict[str, List[Dict[str, Any]]] = {}
    probe_problems: List[str] = []
    ocr_problems: List[str] = []
    dim_problems: List[str] = []
    render_problems: List[str] = []
    offsets_seen: Dict[str, set] = {p["terminal_id"]: set() for p in S.TERMINAL_PLAN}
    global_offsets: set = set()
    for plan in S.TERMINAL_PLAN:
        tid = plan["terminal_id"]
        rows = probes.get(tid, [])
        if file_blocked.get(tid) and not rows:
            probe_problems.append(f"{tid}:probes_missing")
            continue
        vp = []
        for idx, r in enumerate(rows):
            if (r.get("event") != "watch_probe" or r.get("run_id") != run_id or
                    r.get("candidate_sha") != candidate_sha or r.get("terminal_id") != tid):
                probe_problems.append(f"{tid}:identity_line{idx + 1}")
                continue
            if r.get("ok") is not True or r.get("error") not in (None, ""):
                continue
            if r.get("page") != "watch.html" or r.get("url_path") not in ("/", "/index.html"):
                probe_problems.append(f"{tid}:page_or_url_line{idx + 1}")
                continue
            req = ("gw_unix", "tier_selected", "tier_active", "connection_id",
                   "decoded_width", "decoded_height", "header_width", "header_height",
                   "canvas_width", "canvas_height", "layout", "stream_tier_header",
                   "received_frames", "decoded_frames", "displayed_frames",
                   "render_callbacks", "last_source_seq", "frame_fresh", "ocr")
            if any(k not in r for k in req):
                probe_problems.append(f"{tid}:fields_missing_line{idx + 1}")
                continue
            vp.append(r)
        valid_probes[tid] = vp
        if not vp:
            probe_problems.append(f"{tid}:no_valid_probes")
        # OCR + mapping + dimensions for valid probes
        exp_w, exp_h = plan["expected_width"], plan["expected_height"]
        ocr_ok = ocr_total = 0
        for r in vp:
            ocr = r.get("ocr") if isinstance(r.get("ocr"), dict) else {}
            ocr_total += 1
            if ocr.get("ok") is True and _int(ocr.get("frame"), -1) >= 0 and _str(ocr.get("timecode")):
                ocr_ok += 1
                if ocr.get("timecode") != S.expected_timecode(ocr["frame"], fps):
                    ocr_problems.append(f"{tid}:timecode_mismatch:{ocr['frame']}")
                if (ocr.get("w"), ocr.get("h")) != (exp_w, exp_h):
                    ocr_problems.append(f"{tid}:ocr_canvas_dims:{ocr.get('w')}x{ocr.get('h')}")
                seq = _int(r.get("last_source_seq"), -1)
                if fixture_frames and seq >= 0:
                    res = (seq - 1 - ocr["frame"]) % fixture_frames
                    offsets_seen[tid].add(res)
                    global_offsets.add(res)
            # tier/dimension/header/layout strict per probe
            bad = []
            if r.get("tier_selected") != plan["tier"] or r.get("tier_active") != plan["tier"]:
                bad.append("tier_selected")
            rs_conn = _str((sterms.get(tid) or {}).get("connection_id")) \
                if isinstance(sterms.get(tid), dict) else ""
            if rs_conn and r.get("connection_id") != rs_conn:
                bad.append("connection_id")
            if r.get("stream_tier_header") != plan["tier"]:
                bad.append("header_tier")
            if (_int(r.get("decoded_width")), _int(r.get("decoded_height"))) != (exp_w, exp_h):
                bad.append("decoded_dims")
            if (_int(r.get("header_width")), _int(r.get("header_height"))) != (exp_w, exp_h):
                bad.append("header_dims")
            if (_int(r.get("canvas_width")), _int(r.get("canvas_height"))) != (exp_w, exp_h):
                bad.append("canvas_dims")
            if not S.layout_ok(plan["tier"], r.get("layout")):
                bad.append("layout")
            if _int(r.get("dimension_mismatches"), 1) != 0 or _int(r.get("header_mismatches"), 1) != 0:
                bad.append("client_dimension_mismatch_counter")
            if _int(r.get("decode_errors"), 0) != 0:
                bad.append("decode_errors")
            if bad:
                dim_problems.append(f"{tid}:{','.join(bad)}:seq{r.get('last_source_seq')}")
            # render evidence counters
            rc = _int(r.get("render_callbacks"), 0) or 0
            df = _int(r.get("displayed_frames"), 0) or 0
            if rc <= 0 or df <= 0 or rc > df * 1.05 + 2:
                render_problems.append(f"{tid}:render_callbacks={rc}:displayed={df}")
        if ocr_total and (ocr_ok / ocr_total) < S.THRESHOLDS["ocr_success_min"]:
            ocr_problems.append(f"{tid}:ocr_rate={ocr_ok}/{ocr_total}")
        rs = (sterms.get(tid) or {}) if isinstance(sterms.get(tid), dict) else {}
        fd = rs.get("first_display") or {}
        if not (_finite(fd.get("latency_ms")) and fd["latency_ms"] <= S.THRESHOLDS["first_frame_ms"]):
            probe_problems.append(f"{tid}:first_display_latency")
    # global OCR mapping must be one constant residue across every probe/terminal
    if len(global_offsets) != 1:
        ocr_problems.append(f"global_loop_offset_not_constant:{sorted(global_offsets)[:6]}")
    else:
        detail["fixture_loop"] = {"residue": next(iter(global_offsets)),
                                  "fixture_frames": fixture_frames}

    # probe coverage is evaluated inside the continuity module after overlap is known;
    # keep the raw valid lists for that step.

    # ---------------- tier / dimensions across samples & buckets ---------------
    sample_bad_identity: List[str] = []
    for plan in S.TERMINAL_PLAN:
        tid = plan["terminal_id"]
        ew, eh, et = plan["expected_width"], plan["expected_height"], plan["tier"]
        for idx, s in enumerate(samples.get(tid, [])):
            if (s.get("event") != "watch_latency_sample" or s.get("run_id") != run_id or
                    s.get("candidate_sha") != candidate_sha or s.get("terminal_id") != tid):
                sample_bad_identity.append(f"{tid}:line{idx + 1}")
            else:
                sbad = []
                if s.get("stream_tier") != et:
                    sbad.append("tier")
                if (s.get("decoded_width"), s.get("decoded_height")) != (ew, eh) or \
                        (s.get("header_width"), s.get("header_height")) != (ew, eh) or \
                        (s.get("canvas_width"), s.get("canvas_height")) != (ew, eh):
                    sbad.append("dims")
                if not S.layout_ok(et, s.get("layout")):
                    sbad.append("layout")
                if sbad:
                    dim_problems.append(f"{tid}:sample:{','.join(sbad)}")
        for idx, b in enumerate(buckets.get(tid, [])):
            if (b.get("event") != "watch_bucket" or b.get("run_id") != run_id or
                    b.get("candidate_sha") != candidate_sha or b.get("terminal_id") != tid):
                sample_bad_identity.append(f"{tid}:bucket_line{idx + 1}")
            else:
                bbad = []
                if b.get("tier") != et or b.get("expected_tier") != et or b.get("stream_tier") != et:
                    bbad.append("tier")
                if (b.get("decoded_width"), b.get("decoded_height")) != (ew, eh) or \
                        (b.get("header_width"), b.get("header_height")) != (ew, eh) or \
                        (b.get("canvas_width"), b.get("canvas_height")) != (ew, eh):
                    bbad.append("dims")
                if not S.layout_ok(et, b.get("layout")):
                    bbad.append("layout")
                if _int(b.get("dimension_mismatches"), 0) not in (0, None):
                    bbad.append("dimension_mismatches")
                if bbad:
                    dim_problems.append(f"{tid}:bucket:{','.join(bbad)}")

    # ---------------- continuity / overlap / fps / probes coverage -------------
    cont_notes: List[str] = []
    cont_blocked = any((not valid_probes.get(p["terminal_id"])) and file_blocked.get(p["terminal_id"], False)
                       for p in S.TERMINAL_PLAN)
    cont_fail = False
    term_runs: Dict[str, List[Tuple[int, int]]] = {}
    term_seconds: Dict[str, Dict[int, Dict[str, Any]]] = {}
    overlap_s = 0.0
    overlap_window: Optional[Tuple[float, float]] = None
    fps_stats: Dict[str, Any] = {}
    probe_coverage: Dict[str, Any] = {}
    heartbeat_stats: Dict[str, Any] = {}
    start_sec = end_sec = None

    if any(not valid_probes.get(p["terminal_id"]) for p in S.TERMINAL_PLAN):
        cont_blocked = True
        cont_notes.append("probe_evidence_missing")
    if not cont_blocked:
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            exp_tier = plan["tier"]
            exp_w, exp_h = plan["expected_width"], plan["expected_height"]
            rs = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            main_conn = _str(rs.get("connection_id"))
            bmap: Dict[int, Dict[str, Any]] = {}
            for b in buckets.get(tid, []):
                if (b.get("event") != "watch_bucket" or b.get("run_id") != run_id or
                        b.get("candidate_sha") != candidate_sha or b.get("terminal_id") != tid):
                    continue
                key = _int(b.get("gw_unix"))
                if key is None:
                    cont_notes.append(f"{tid}:bucket_without_gw_unix")
                    continue
                if key in bmap:
                    cont_notes.append(f"{tid}:duplicate_bucket_second:{key}")
                    cont_fail = True
                bmap[key] = b
            term_seconds[tid] = bmap
            good_secs: Dict[int, Dict[str, Any]] = {}
            for k, b in bmap.items():
                reasons = []
                if b.get("visible") is not True:
                    reasons.append("hidden")
                if b.get("tier") != exp_tier or b.get("expected_tier") != exp_tier or \
                        b.get("stream_tier") != exp_tier:
                    reasons.append("tier")
                if (_int(b.get("decoded_width")), _int(b.get("decoded_height"))) != (exp_w, exp_h) or \
                        (_int(b.get("header_width")), _int(b.get("header_height"))) != (exp_w, exp_h) or \
                        (_int(b.get("canvas_width")), _int(b.get("canvas_height"))) != (exp_w, exp_h):
                    reasons.append("dims")
                if not S.layout_ok(exp_tier, b.get("layout")):
                    reasons.append("layout")
                if _str(b.get("connection_id")) != main_conn:
                    reasons.append("connection")
                vf = _int(b.get("valid_frames"), 0) or 0
                df = _int(b.get("distinct_frames"), 0) or 0
                if vf <= 0 or df != vf:
                    reasons.append("no_valid_draw_or_duplicate")
                if vf > 40:
                    reasons.append("valid_frames_implausible")
                gap = _num(b.get("max_draw_gap_ms"), 0.0) or 0.0
                if gap >= S.THRESHOLDS["stall_ms_threshold"]:
                    reasons.append("stall_in_bucket")
                if _int(b.get("dimension_mismatches"), 0) not in (0, None):
                    reasons.append("dimension_mismatch")
                if reasons:
                    continue
                good_secs[k] = b
            # probe-based cuts: hidden page / wrong tier / not fresh visible state
            cut_secs = set()
            for pr in valid_probes.get(tid, []):
                if pr.get("visibility") != "visible":
                    cut_secs.add(int(math.floor(_num(pr.get("gw_unix"), 0.0) or 0.0)))
                if pr.get("tier_selected") != exp_tier or pr.get("stream_tier_header") != exp_tier:
                    cut_secs.add(int(math.floor(_num(pr.get("gw_unix"), 0.0) or 0.0)))
            # event cuts: stall / disconnect / reconnect / manual refresh / visibility hidden
            # build runs of consecutive qualifying seconds with identical connection
            runs: List[Tuple[int, int]] = []
            cur_start = cur_end = None
            prev = None
            for k in sorted(good_secs):
                if k in cut_secs:
                    if cur_start is not None:
                        runs.append((cur_start, cur_end))
                        cur_start = cur_end = None
                    prev = None
                    continue
                b = good_secs[k]
                ok_link = True
                if prev is not None:
                    if k != prev + 1:
                        ok_link = False
                    else:
                        pb = good_secs[prev]
                        ld = _num(pb.get("last_draw_gw_unix"))
                        fd = _num(b.get("first_draw_gw_unix"))
                        if ld is None or fd is None or (fd - ld) * 1000.0 >= S.THRESHOLDS["stall_ms_threshold"]:
                            ok_link = False
                        if _str(pb.get("connection_id")) != _str(b.get("connection_id")):
                            ok_link = False
                if not ok_link:
                    if cur_start is not None:
                        runs.append((cur_start, cur_end))
                    cur_start = k
                if cur_start is None:
                    cur_start = k
                cur_end = k + 1
                prev = k
            if cur_start is not None:
                runs.append((cur_start, cur_end))
            term_runs[tid] = runs
        # intersection of the three terminal run sets
        def intersect(a: List[Tuple[int, int]], b: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            out = []
            i = j = 0
            while i < len(a) and j < len(b):
                lo = max(a[i][0], b[j][0])
                hi = min(a[i][1], b[j][1])
                if hi > lo:
                    out.append((lo, hi))
                if a[i][1] < b[j][1]:
                    i += 1
                else:
                    j += 1
            return out
        common = intersect(intersect(term_runs.get("T01", []), term_runs.get("T02", [])),
                           term_runs.get("T03", []))
        if common:
            best = max(common, key=lambda iv: iv[1] - iv[0])
            start_sec, end_sec = best
            overlap_s = float(end_sec - start_sec)
            overlap_window = (float(start_sec), float(end_sec))
        else:
            start_sec = end_sec = None
            overlap_s = 0.0
        detail["overlap"] = {"start": start_sec, "end": end_sec,
                             "duration_s": overlap_s,
                             "runs": {t: [[a, b] for a, b in v] for t, v in term_runs.items()}}
        if overlap_s < S.THRESHOLDS["overlap_s"]:
            cont_fail = True
            cont_notes.append(f"overlap_{overlap_s:.3f}s_below_{S.THRESHOLDS['overlap_s']}")
        if start_sec is not None:
            for plan in S.TERMINAL_PLAN:
                tid = plan["terminal_id"]
                total = seconds = min_ok = 0
                for k in range(start_sec, end_sec):
                    b = term_seconds.get(tid, {}).get(k)
                    vf = _int(b.get("valid_frames"), 0) if b else 0
                    total += vf
                    seconds += 1
                    if vf >= S.THRESHOLDS["second_frames_min"]:
                        min_ok += 1
                mean_fps = (total / seconds) if seconds else 0.0
                ratio = (min_ok / seconds) if seconds else 0.0
                fps_stats[tid] = {"seconds": seconds, "valid_frames": total,
                                  "mean_fps": mean_fps, "seconds_ge_23": min_ok,
                                  "ratio_ge_23": ratio}
                if mean_fps < S.THRESHOLDS["mean_display_fps"] or ratio < S.THRESHOLDS["second_fraction_min"]:
                    cont_fail = True
                    cont_notes.append(f"{tid}:fps_mean={mean_fps:.2f}:ratio23={ratio:.4f}")
                # probe coverage per terminal inside overlap window
                vp = [p for p in valid_probes.get(tid, [])
                      if start_sec - 1.0 <= (_num(p.get("gw_unix"), -1e9) or -1e9) <= end_sec + 1.0]
                dur = float(end_sec - start_sec)
                expected_n = max(1, int(math.floor(dur / S.THRESHOLDS["probe_interval_s"])))
                ratio_p = len(vp) / expected_n
                gaps = []
                if vp:
                    pts = sorted(_num(p.get("gw_unix"), 0.0) for p in vp)
                    for a, b2 in zip(pts, pts[1:]):
                        gaps.append(b2 - a)
                    gaps.append(max(0.0, pts[0] - start_sec))
                    gaps.append(max(0.0, end_sec - pts[-1]))
                max_gap = max(gaps) if gaps else float("inf")
                probe_coverage[tid] = {"probes": len(vp), "expected": expected_n,
                                       "ratio": ratio_p, "max_gap_s": max_gap}
                if ratio_p < S.THRESHOLDS["probe_coverage_min"] or \
                        max_gap > S.THRESHOLDS["probe_max_gap_s"]:
                    cont_fail = True
                    cont_notes.append(f"{tid}:probe_coverage={ratio_p:.3f}:gap={max_gap:.2f}")
                # heartbeats: ~1 s cadence, gap <= 3 s, all visible, fresh
                hb = hbs.get(tid, [])
                hb_pts = []
                hb_bad = 0
                for h in hb:
                    if (h.get("event") != "watch_heartbeat" or h.get("run_id") != run_id or
                            h.get("candidate_sha") != candidate_sha or
                            h.get("terminal_id") != tid):
                        hb_bad += 1
                        continue
                    g = _num(h.get("gw_unix"))
                    if g is None or g < start_sec - 2.0 or g > end_sec + 2.0:
                        continue
                    if h.get("visible") is not True or h.get("tier") != plan["tier"]:
                        hb_bad += 1
                    if h.get("frame_fresh") is not True:
                        hb_bad += 1
                    hb_pts.append(g)
                hb_pts.sort()
                hb_gaps = [b2 - a for a, b2 in zip(hb_pts, hb_pts[1:])] if len(hb_pts) >= 2 else []
                hb_max_gap = max(hb_gaps) if hb_gaps else float("inf")
                heartbeat_stats[tid] = {"count": len(hb_pts), "max_gap_s": hb_max_gap,
                                        "bad": hb_bad}
                if len(hb_pts) < dur / 3.0 or hb_max_gap > S.THRESHOLDS["probe_max_gap_s"] or hb_bad:
                    cont_fail = True
                    cont_notes.append(f"{tid}:heartbeat_bad:count={len(hb_pts)}:gap={hb_max_gap:.2f}:bad={hb_bad}")
        else:
            cont_fail = True
            cont_notes.append("no_common_overlap")

    if cont_blocked:
        add(_mk("R4.terminal_probes", BLOCKED, "per-terminal raw probes present",
                {"problems": probe_problems}, notes=(probe_problems or ["probes_missing"])[:8],
                evidence=[f"browser/raw/{p['terminal_id']}_probes.jsonl" for p in S.TERMINAL_PLAN]))
        add(_mk("R4.display_continuity", BLOCKED, "three-terminal continuous overlap >=1800 s",
                {"notes": cont_notes}, notes=cont_notes[:8],
                evidence=["browser/raw/*_buckets.jsonl", "browser/raw/*_heartbeats.jsonl"]))
    else:
        add(_mk("R4.terminal_probes", PASS if not (probe_problems or sample_bad_identity) else FAIL,
                "per-terminal raw probes with identity and required fields",
                {"problems": probe_problems + sample_bad_identity},
                notes=(probe_problems + sample_bad_identity)[:8],
                evidence=[f"browser/raw/{p['terminal_id']}_probes.jsonl" for p in S.TERMINAL_PLAN]))
        add(_mk("R4.display_continuity", PASS if not cont_fail else FAIL,
                "overlap >=1800 s; mean >=24 FPS; >=95% seconds >=23 frames; probes/heartbeats",
                {"overlap_s": overlap_s, "fps": fps_stats, "probe_coverage": probe_coverage,
                 "heartbeats": heartbeat_stats, "notes": cont_notes},
                notes=cont_notes[:8],
                evidence=["browser/raw/*_buckets.jsonl", "browser/raw/*_probes.jsonl",
                          "browser/raw/*_heartbeats.jsonl"],
                numerator=int(round(overlap_s)), denominator=int(S.THRESHOLDS["overlap_s"])))
    detail["display"] = {"overlap_s": overlap_s, "fps": fps_stats,
                         "probe_coverage": probe_coverage, "heartbeats": heartbeat_stats}

    # OCR / tier dimension / render checks
    add(_mk("R4.ocr_identity", PASS if not ocr_problems else FAIL,
            "OCR frame/timecode recognition >=99%; loop frame mapping constant; timecode matches",
            {"problems": ocr_problems, "global_offsets": sorted(global_offsets)},
            notes=ocr_problems[:8],
            evidence=[f"browser/raw/{p['terminal_id']}_probes.jsonl" for p in S.TERMINAL_PLAN]))
    add(_mk("R4.tier_dimensions", PASS if not dim_problems else FAIL,
            "all probes/samples/buckets: expected tier, decoded==header==canvas==expected dims, layout",
            {"problems": dim_problems + sample_bad_identity},
            notes=(dim_problems + sample_bad_identity)[:8],
            evidence=[f"browser/raw/{p['terminal_id']}_probes.jsonl" for p in S.TERMINAL_PLAN]))
    add(_mk("R4.render_evidence", PASS if not render_problems else FAIL,
            "draw commits have following rAF render callbacks; sample stage fields present",
            {"problems": render_problems}, notes=render_problems[:8],
            evidence=[f"browser/raw/{p['terminal_id']}_probes.jsonl" for p in S.TERMINAL_PLAN]))

    # ---------------- latency measurement + provenance --------------------------
    lat_notes: List[str] = []
    prov_notes: List[str] = []
    lat_blocked = any(file_blocked.get(p["terminal_id"], False) for p in S.TERMINAL_PLAN)
    lat_status = PASS
    term_latency: Dict[str, Any] = {}
    if lat_blocked:
        lat_status = BLOCKED
        lat_notes.append("samples_file_missing")
    else:
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            exp_tier, exp_w, exp_h = plan["tier"], plan["expected_width"], plan["expected_height"]
            rows = samples.get(tid, [])
            in_window = []
            invalid = []
            for s in rows:
                du, off, sgd = _num(s.get("draw_unix")), _num(s.get("clock_offset_ms")), _num(s.get("source_gateway_draw_unix"))
                if du is not None and off is not None and sgd is not None:
                    if abs((du + off / 1000.0) - sgd) > 0.05:
                        invalid.append(f"{tid}:seq{s.get('source_frame_seq')}:clock_epoch_inconsistent")
            for idx, s in enumerate(rows):
                t = _num(s.get("source_gateway_draw_unix"))
                if t is None:
                    # derive from draw_unix + offset if present
                    du = _num(s.get("draw_unix"))
                    off = _num(s.get("clock_offset_ms"))
                    if du is not None and off is not None:
                        t = du + off / 1000.0
                if start_sec is None or t is None or not (start_sec <= t < end_sec):
                    # samples outside the overlap window are reported, not counted
                    continue
                in_window.append((t, s))
            if not in_window:
                lat_status = BLOCKED
                lat_notes.append(f"{tid}:no_samples_in_overlap")
                term_latency[tid] = {"samples": 0}
                continue
            vals, lows, highs, raf_vals, raf_highs, seqs = [], [], [], [], [], set()
            seg_counts = [0] * S.THRESHOLDS["segments"]
            dur = float(end_sec - start_sec)
            for t, s in in_window:
                bad = []
                if s.get("measurement_basis") != "calibrated_clock" or s.get("e2e_basis") != "calibrated_clock":
                    bad.append("basis_not_calibrated")
                for k in ("source_frame_seq", "source_publish_unix", "publish_to_draw_ms",
                          "publish_to_raf_ms", "draw_to_raf_ms", "e2e_latency_ms",
                          "e2e_error_ms", "clock_offset_ms", "clock_error_ms",
                          "clock_rtt_ms", "clock_updated_unix", "clock_drift_ms_per_s",
                          "draw_unix", "raf_unix"):
                    if not _finite(s.get(k)):
                        bad.append("missing:" + k)
                if bad:
                    invalid.append(f"{tid}:seq{s.get('source_frame_seq')}:{','.join(bad)}")
                    continue
                pub = float(s["source_publish_unix"])
                draw = float(s["draw_unix"])
                raf = float(s["raf_unix"])
                off_s = float(s["clock_offset_ms"]) / 1000.0
                err = float(s["e2e_error_ms"])
                p2d = float(s["publish_to_draw_ms"])
                # e2e must be the calibrated publish->canvas commit latency
                calc = (draw + off_s - pub) * 1000.0
                if abs(calc - p2d) > 0.5 or abs(float(s["e2e_latency_ms"]) - p2d) > 0.5:
                    bad.append("e2e_consistency")
                if abs(calc - float(s["e2e_latency_ms"])) > 0.5:
                    bad.append("e2e_field_consistency")
                if p2d < 0 or p2d > 60000.0 or err < 0 or err > 500:
                    bad.append("value_out_of_range")
                # error bound formula: rtt/2 + 2 + drift*age + 1
                age_cal = draw - float(s["clock_updated_unix"])
                if age_cal < -1.0 or age_cal * 1000.0 > S.THRESHOLDS["clock_max_age_ms"]:
                    bad.append(f"clock_stale:{age_cal:.2f}s")
                base_err = float(s["clock_rtt_ms"]) / 2.0 + 2.0
                drift = max(0.0, float(s["clock_drift_ms_per_s"]))
                est_err = base_err + drift * max(0.0, age_cal) + 1.0
                if abs(err - est_err) > S.THRESHOLDS["clock_error_delta_ms"] + 2.0:
                    bad.append(f"error_bound_mismatch:{err:.3f}!={est_err:.3f}")
                # render callback latency after draw
                if float(s["publish_to_raf_ms"]) + 0.5 < p2d:
                    bad.append("raf_before_draw")
                if float(s["draw_to_raf_ms"]) < 0 or float(s["raf_unix"]) + 1e-6 < draw:
                    bad.append("raf_timestamp")
                # identity/dimensions/tier
                if s.get("decoded_width") != exp_w or s.get("decoded_height") != exp_h or \
                        s.get("header_width") != exp_w or s.get("header_height") != exp_h:
                    bad.append("dims")
                if s.get("stream_tier") != exp_tier or s.get("visible") is not True or \
                        s.get("frame_fresh") is not True:
                    bad.append("tier_or_visibility")
                if bad:
                    invalid.append(f"{tid}:seq{s.get('source_frame_seq')}:{','.join(bad)}")
                    continue
                vals.append(p2d)
                lows.append(max(0.0, p2d - err))
                highs.append(p2d + err)
                raf_vals.append(float(s["publish_to_raf_ms"]))
                raf_highs.append(max(0.0, float(s["publish_to_raf_ms"]) - err) + err)
                seqs.add(int(s["source_frame_seq"]))
                seg = min(S.THRESHOLDS["segments"] - 1,
                          max(0, int((t - start_sec) / dur * S.THRESHOLDS["segments"])))
                seg_counts[seg] += 1
            if invalid:
                lat_status = FAIL
                lat_notes.extend(invalid[:5])
            if len(seqs) < S.THRESHOLDS["samples_per_terminal_min"]:
                lat_status = FAIL if lat_status != FAIL else lat_status
                lat_notes.append(f"{tid}:distinct_samples={len(seqs)}<20")
            if min(seg_counts) < S.THRESHOLDS["samples_per_segment_min"] or len(vals) == 0:
                lat_status = FAIL if lat_status != FAIL else lat_status
                lat_notes.append(f"{tid}:segment_counts={seg_counts}")
            if vals:
                p95_mid = _pct(vals)
                p95_low = _pct(lows)
                p95_up = _pct(highs)
                if p95_low > S.THRESHOLDS["latency_p95_upper_ms"]:
                    lat_status = FAIL
                    lat_notes.append(f"{tid}:p95_lower={p95_low:.2f}>2000")
                elif p95_up > S.THRESHOLDS["latency_p95_upper_ms"]:
                    if lat_status == PASS:
                        lat_status = BLOCKED
                    lat_notes.append(f"{tid}:p95_upper={p95_up:.2f}>2000(crosses)")
                term_latency[tid] = {
                    "samples": len(vals), "distinct_frames": len(seqs),
                    "segments": seg_counts,
                    "p95_lower_ms": p95_low, "p95_mid_ms": p95_mid, "p95_upper_ms": p95_up,
                    "p95_render_mid_ms": _pct(raf_vals),
                    "p95_render_upper_ms": _pct(raf_highs),
                    "invalid": len(invalid),
                }
            else:
                term_latency[tid] = {"samples": 0, "segments": seg_counts, "invalid": len(invalid)}
                if lat_status == PASS:
                    lat_status = FAIL
    add(_mk("R4.latency_measurement", lat_status,
            "per terminal >=20 distinct frames, 6 segments x>=3, upper P95 <=2000 ms (calibrated)",
            term_latency, notes=lat_notes[:8],
            evidence=[f"browser/raw/{p['terminal_id']}_samples.jsonl" for p in S.TERMINAL_PLAN]))
    detail["latency"] = term_latency

    # provenance: optional independent measurements must be genuinely independent
    indep_path = root / "browser" / "independent_measurements.jsonl"
    prov_blocked = lat_blocked
    if not prov_blocked:
        if indep_path.is_file():
            rows, e = _read_jsonl(indep_path)
            if e:
                prov_notes.append("independent_measurements_parse:" + str(e))
                prov_blocked = True
            else:
                auto_vals = set()
                for plan in S.TERMINAL_PLAN:
                    for s in samples.get(plan["terminal_id"], []):
                        v = _num(s.get("publish_to_draw_ms"))
                        if v is not None:
                            auto_vals.add(round(v, 3))
                for i, r in enumerate(rows or []):
                    basis = _str(r.get("method") or r.get("basis"))
                    if basis not in ("external_same_screen", "independent_wall_clock"):
                        prov_notes.append(f"independent_bad_method:line{i + 1}")
                        continue
                    if not _str(r.get("external_observer")) or not _finite(r.get("independent_wall_unix")):
                        prov_notes.append(f"independent_missing_external_fields:line{i + 1}")
                        continue
                    cap = _str(r.get("capture_sha256"))
                    ref = r.get("capture_ref")
                    if not (_HEX64.match(cap) and isinstance(ref, str) and ref and
                            (root / "browser" / ref).is_file()):
                        prov_notes.append(f"independent_missing_external_capture:line{i + 1}")
                        continue
                    if _finite(r.get("latency_ms")) and \
                            round(float(r["latency_ms"]), 3) in auto_vals and \
                            basis == "external_same_screen" and not r.get("independent_wall_unix"):
                        prov_notes.append("copied_auto_value_as_independent")
                    if basis == "external_same_screen" and _finite(r.get("latency_ms")) and \
                            round(float(r["latency_ms"]), 3) in auto_vals:
                        # identical to an automatic calibrated value -> cannot be a copy
                        prov_notes.append(f"independent_value_copies_automatic:line{i + 1}")
        else:
            prov_notes.append("no_independent_measurement_claimed")
    prov_status = BLOCKED if prov_blocked else (FAIL if any(
        n for n in prov_notes if n.startswith("independent") or n.startswith("copied")) else PASS)
    add(_mk("R4.measurement_provenance", prov_status,
            "latency provenance explicit: calibrated browser measure, no fabricated independent copy",
            {"notes": prov_notes}, notes=prov_notes[:8],
            evidence=["browser/raw/*_samples.jsonl", "browser/independent_measurements.jsonl"]
            if indep_path.is_file() else ["browser/raw/*_samples.jsonl"]))

    # ---------------- captures identity ----------------------------------------
    cap_problems: List[str] = []
    cap_blocked = False
    cap_path = root / "browser" / "captures" / "captures_index.json"
    cap_index, cerr2 = _read_json(cap_path)
    cap_entries: List[Dict[str, Any]] = []
    if cerr2:
        cap_blocked = True
        cap_problems.append("captures_index_missing:" + cerr2)
    else:
        if isinstance(cap_index, dict):
            cap_list = cap_index.get("captures")
        elif isinstance(cap_index, list):
            cap_list = cap_index
        else:
            cap_list = None
        if not isinstance(cap_list, list):
            cap_problems.append("captures_index_invalid")
            cap_list = []
        for rec in cap_list:
            if not isinstance(rec, dict):
                cap_problems.append("capture_entry_not_object")
                continue
            tid = _str(rec.get("terminal_id"))
            plan = S.expected_terminal(tid)
            if not plan:
                cap_problems.append(f"capture_unknown_terminal:{tid}")
                continue
            png_rel = _str(rec.get("png"))
            if not png_rel.startswith("browser/captures/") or ".." in png_rel.split("/"):
                cap_problems.append(f"{tid}:capture_path_invalid:{png_rel[:60]}")
                continue
            png_path = root / png_rel
            if not png_path.is_file():
                cap_problems.append(f"{tid}:capture_file_missing:{png_rel}")
                continue
            data = png_path.read_bytes()
            if _sha256_file(png_path) != _str(rec.get("sha256")).lower():
                cap_problems.append(f"{tid}:capture_hash_mismatch:{png_rel}")
                continue
            dims = _png_dims(data)
            if dims is None:
                cap_problems.append(f"{tid}:capture_corrupt_png:{png_rel}")
                continue
            if dims != (plan["expected_width"], plan["expected_height"]):
                cap_problems.append(f"{tid}:capture_dims:{dims}:{png_rel}")
                continue
            if rec.get("capture_basis") != "identity_only":
                cap_problems.append(f"{tid}:capture_basis_not_identity_only:{png_rel}")
            if rec.get("ocr_agree") is not True:
                cap_problems.append(f"{tid}:capture_ocr_not_agreed:{png_rel}")
            elif rec.get("ocr_py_frame") is not None and rec.get("ocr_py_frame") != rec.get("ocr_frame"):
                cap_problems.append(f"{tid}:capture_py_frame_mismatch:{png_rel}")
            if _int(rec.get("ocr_frame"), -1) < 0 or not _str(rec.get("timecode")):
                cap_problems.append(f"{tid}:capture_ocr_fields_missing:{png_rel}")
            else:
                if rec.get("timecode") != S.expected_timecode(int(rec["ocr_frame"]), fps):
                    cap_problems.append(f"{tid}:capture_timecode_mismatch:{png_rel}")
            seq = _int(rec.get("source_frame_seq"), -1)
            if seq < 0 or fixture_frames <= 0:
                cap_problems.append(f"{tid}:capture_seq_missing:{png_rel}")
            elif global_offsets and len(global_offsets) == 1:
                off = next(iter(global_offsets))
                if (seq - 1 - _int(rec.get("ocr_frame"), -1)) % fixture_frames != off:
                    cap_problems.append(f"{tid}:capture_frame_seq_mismatch:{png_rel}")
            rec = dict(rec)
            rec["_ok"] = True
            cap_entries.append(rec)
        # coverage: each terminal x 6 segments inside common overlap
        if start_sec is not None and end_sec is not None:
            dur = float(end_sec - start_sec)
            for plan in S.TERMINAL_PLAN:
                tid = plan["terminal_id"]
                seg_hits = [0] * S.THRESHOLDS["segments"]
                for rec in cap_entries:
                    if rec.get("terminal_id") != tid:
                        continue
                    t = _num(rec.get("gw_unix"))
                    if t is None or not (start_sec <= t < end_sec):
                        continue
                    seg = min(S.THRESHOLDS["segments"] - 1,
                              max(0, int((t - start_sec) / dur * S.THRESHOLDS["segments"])))
                    rec["_segment"] = seg
                    seg_hits[seg] += 1
                if min(seg_hits) < S.THRESHOLDS["capture_per_segment_min"]:
                    cap_problems.append(f"{tid}:capture_segment_coverage:{seg_hits}")
                # each referenced frame must correspond to a sample/bucket draw in window
                for rec in cap_entries:
                    if rec.get("terminal_id") != tid:
                        continue
                    t = _num(rec.get("gw_unix"))
                    if t is None or not (start_sec <= t < end_sec):
                        cap_problems.append(f"{tid}:capture_outside_overlap:{rec.get('png')}")
        else:
            cap_problems.append("capture_without_overlap_window")
    if cap_blocked:
        add(_mk("R4.captures_identity", BLOCKED, "per-terminal PNG captures, 6 segments, hash/frame match",
                {"problems": cap_problems}, notes=cap_problems[:8],
                evidence=["browser/captures/captures_index.json"]))
    else:
        add(_mk("R4.captures_identity", PASS if not cap_problems else FAIL,
                "per-terminal PNG captures, 6 segments, hash/frame/timecode match, real pixels",
                {"problems": cap_problems, "count": len(cap_entries)},
                notes=cap_problems[:8],
                evidence=["browser/captures/captures_index.json"]))

    # ---------------- bandwidth SD vs HD from buckets --------------------------
    bw_status = BLOCKED if (cont_blocked or start_sec is None) else PASS
    bw_notes: List[str] = []
    bw_detail: Dict[str, Any] = {}
    if bw_status != BLOCKED:
        dur = float(end_sec - start_sec)
        per_t = {}
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            total = 0
            secs = 0
            for k in range(start_sec, end_sec):
                b = term_seconds.get(tid, {}).get(k)
                if not b:
                    continue
                total += _int(b.get("recv_bytes"), 0) or 0
                secs += 1
            mbps = (total * 8.0 / dur / 1e6) if dur > 0 else 0.0
            per_t[tid] = {"bytes": total, "mean_mbps": mbps, "seconds_with_bytes": secs}
        hd1 = per_t.get("T01", {}).get("mean_mbps", 0.0)
        hd2 = per_t.get("T02", {}).get("mean_mbps", 0.0)
        sd = per_t.get("T03", {}).get("mean_mbps", 0.0)
        hd_min = min(hd1, hd2) if hd1 > 0 and hd2 > 0 else 0.0
        if sd <= 0 or hd_min <= 0:
            bw_status = BLOCKED
            bw_notes.append("bandwidth_bytes_missing")
        else:
            ratio_to_min = sd / hd_min
            bw_detail = {"per_terminal": per_t, "sd_over_hd_min": ratio_to_min,
                         "duration_s": dur}
            if ratio_to_min > S.THRESHOLDS["bandwidth_sd_over_hd_max"]:
                bw_status = FAIL
                bw_notes.append(f"sd_hd_ratio={ratio_to_min:.3f}>0.60")
    add(_mk("R4.bandwidth_sd_hd", bw_status,
            "SD mean stream bytes <=60% of HD under same scene/time",
            bw_detail, notes=bw_notes[:8],
            evidence=["browser/raw/*_buckets.jsonl"]))

    # ---------------- quality B2 evidence --------------------------------------
    q_path = root / "quality" / "b2_summary.json"
    q, qerr = _read_json(q_path)
    q_problems: List[str] = []
    q_blocked = False
    if qerr:
        q_blocked = True
        q_problems.append("quality_evidence_missing:" + qerr)
        q = {}
    else:
        if q.get("schema_revision") != S.R4_SCHEMA:
            q_problems.append("schema_revision")
        if q.get("candidate_sha") != candidate_sha:
            q_problems.append("candidate_sha_mismatch")
        if q.get("run_id") != run_id:
            q_problems.append("run_id_mismatch")
        dims = q.get("dims") or {}
        raw_d = dims.get("raw") or {}
        sd_d = dims.get("sd") or {}
        live_d = dims.get("live") or {}
        if (raw_d.get("width"), raw_d.get("height")) != (1280, 720) or not raw_d.get("decoded_ok") or not raw_d.get("jpeg_ok"):
            q_problems.append("dims_raw")
        if (sd_d.get("width"), sd_d.get("height")) != (640, 360) or not sd_d.get("decoded_ok") or not sd_d.get("jpeg_ok"):
            q_problems.append("dims_sd")
        if (live_d.get("total") != [1280, 360] or live_d.get("color") != [640, 360] or
                live_d.get("event") != [640, 360] or not live_d.get("decoded_ok")):
            q_problems.append("dims_live")
        if dims.get("passed") is not True:
            q_problems.append("dims_passed_false")
        fov = q.get("fov") or {}
        marks = fov.get("marks") or {}
        for m in ("corners", "center", "frame_text", "timecode", "left_right_motion", "orientation"):
            if marks.get(m) is not True:
                q_problems.append("fov_" + m)
        if fov.get("passed") is not True or fov.get("raw_has_overlay") is not False or \
                fov.get("sd_has_overlay") is not False:
            q_problems.append("fov_overlay_or_failed")
        li = q.get("live_isolation") or {}
        for k in ("passed", "detection_on_off_tested", "deterministic_overlay_seen",
                  "live_differs_from_raw", "raw_sd_no_overlay_with_detection"):
            if li.get(k) is not True:
                q_problems.append("live_isolation_" + k)
        if not (_int(li.get("frames"), 0) and _int(li.get("frames"), 0) > 0):
            q_problems.append("live_isolation_frames")
        det = q.get("detail") or {}
        # The B2 producer writes the HD frame count as "frames_raw"; older
        # evidence used "frames_hd". Both names denote the same measured
        # quantity, so either is accepted (the threshold itself is unchanged).
        det_hd_frames = det.get("frames_hd")
        if det_hd_frames is None:
            det_hd_frames = det.get("frames_raw")
        if (_int(det_hd_frames, 0) or 0) < S.THRESHOLDS["quality_frames_min"] or \
                (_int(det.get("frames_neg"), 0) or 0) < S.THRESHOLDS["quality_frames_min"]:
            q_problems.append("detail_frames")
        hd_med = _num(det.get("hd_retention_median"))
        neg_med = _num(det.get("neg_retention_median"))
        if hd_med is None or neg_med is None or hd_med < S.THRESHOLDS["detail_hd_median_min"]:
            q_problems.append("detail_hd_median")
        else:
            margin_pp = (hd_med - neg_med) * 100.0
            if margin_pp < S.THRESHOLDS["detail_margin_pp_min"]:
                q_problems.append(f"detail_margin={margin_pp:.1f}pp")
        if (_num(det.get("hd_frame_pass_ratio")) or 0.0) < S.THRESHOLDS["detail_frame_pass_ratio_min"]:
            q_problems.append("detail_frame_pass_ratio")
        if det.get("passed") is not True:
            q_problems.append("detail_passed_false")
        qb = q.get("bandwidth") or {}
        if (_num(qb.get("duration_s")) or 0.0) < S.THRESHOLDS["quality_bandwidth_min_s"]:
            q_problems.append("quality_bandwidth_duration")
        hd_bw = _num(qb.get("hd_mean_mbps"))
        sd_bw = _num(qb.get("sd_mean_mbps"))
        if not hd_bw or not sd_bw or hd_bw <= 0 or sd_bw <= 0:
            q_problems.append("quality_bandwidth_values")
        elif sd_bw > S.THRESHOLDS["bandwidth_sd_over_hd_max"] * hd_bw:
            q_problems.append(f"quality_bandwidth_ratio={sd_bw / hd_bw:.3f}")
        if qb.get("passed") is not True:
            q_problems.append("quality_bandwidth_passed_false")
        if q.get("passed") is not True:
            q_problems.append("quality_overall_passed_false")
    add(_mk("R4.quality_b2", BLOCKED if q_blocked else (PASS if not q_problems else FAIL),
            "B2: native HD/SD dims, FoV, live isolation, HD detail >=70% & +20pp vs negative, 120s BW",
            {"problems": q_problems}, notes=q_problems[:8],
            evidence=["quality/b2_summary.json"]))

    # ---------------- terminal end state ---------------------------------------
    end_problems: List[str] = []
    end_blocked = bs_missing
    if not bs_missing:
        for plan in S.TERMINAL_PLAN:
            tid = plan["terminal_id"]
            t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            es = t.get("end_state")
            if not isinstance(es, dict):
                end_problems.append(f"{tid}:end_state_missing")
                continue
            if es.get("reason") not in ("harness_stop", "user_logout", "closed_after_run", "interrupted"):
                end_problems.append(f"{tid}:end_reason={es.get('reason')}")
            if not _finite(es.get("ended_unix")):
                end_problems.append(f"{tid}:ended_unix")
            fs = t.get("final_state") or {}
            if not (_int(fs.get("displayed_frames"), -1) >= 0 and _int(fs.get("received_frames"), -1) >= 0):
                end_problems.append(f"{tid}:final_state")
        if summary.get("interrupted") is True:
            end_blocked = True
            end_problems.append("run_interrupted")
    add(_mk("R4.terminal_end_state", BLOCKED if end_blocked else (PASS if not end_problems else FAIL),
            "per-terminal final counters and terminal end state recorded",
            {"problems": end_problems}, notes=end_problems[:8],
            evidence=["browser/browser_summary.json"]))

    # ---------------- aggregate ------------------------------------------------
    status_of = {c["check_id"]: c["status"] for c in checks}
    fatal = [c for c in checks if c["status"] == FAIL]
    blocked = [c for c in checks if c["status"] == BLOCKED]
    fatal_reasons = [{"check_id": c["check_id"], "notes": c["notes"][:4]} for c in fatal]
    blocked_reasons = [{"check_id": c["check_id"], "notes": c["notes"][:4]} for c in blocked]
    if fatal:
        software_status = FAIL
    elif blocked:
        software_status = INTERRUPTED if "R4.terminal_end_state" in status_of and \
            status_of["R4.terminal_end_state"] == BLOCKED and summary.get("interrupted") else BLOCKED
    elif any(status_of.get(cid) != PASS for cid in S.REQUIRED_CHECKS):
        software_status = NOT_RUN
    else:
        software_status = PASS
    evidence_complete = not (bs_missing) and all(
        not file_blocked.get(p["terminal_id"], False) for p in S.TERMINAL_PLAN) and not cap_blocked and not q_blocked
    browser_playback_ok = all(status_of.get(cid) == PASS for cid in (
        "R4.browser_summary", "R4.gateway_sessions", "R4.terminal_probes", "R4.ocr_identity",
        "R4.tier_dimensions", "R4.render_evidence", "R4.display_continuity",
        "R4.captures_identity", "R4.terminal_end_state"))
    latency_ok = status_of.get("R4.latency_measurement") == PASS and \
        status_of.get("R4.measurement_provenance") == PASS
    software_preflight_ok = software_status == PASS and evidence_complete
    formal_status = "PASS" if (software_preflight_ok and scenario == "real" and
                               environment_kind == "real") else \
        ("BLOCKED" if software_preflight_ok else
         ("FAIL" if software_status == FAIL else
          ("INTERRUPTED" if software_status == INTERRUPTED else "BLOCKED")))
    env_kind = "real" if environment_kind == "real" else "simulated"

    return {
        "tool": "evtest.watch_r4",
        "version": "1.0.0-r4",
        "mode": S.R4_MODE,
        "evidence_root": str(root.resolve()),
        "run_id": run_id,
        "candidate_sha": candidate_sha,
        "scenario": scenario,
        "environment_kind": env_kind,
        "checks": checks,
        "status": software_status,
        "software_status": software_status,
        "software_preflight_ok": software_preflight_ok,
        "evidence_complete": evidence_complete,
        "browser_playback_ok": browser_playback_ok,
        "latency_comparable_ok": latency_ok,
        "formal_a2_status": formal_status,
        "fatal_reasons": fatal_reasons,
        "blocked_reasons": blocked_reasons,
        "checks_statuses": status_of,
        "detail": detail,
        "overlap_duration_s": overlap_s,
        "overlap_start": start_sec,
        "overlap_end": end_sec,
        "terminals": term_latency,
        "display": detail.get("display"),
        "bandwidth": bw_detail,
        "summary": {
            "status": software_status,
            "evidence_complete": evidence_complete,
            "browser_playback_ok": browser_playback_ok,
            "latency_comparable_ok": latency_ok,
            "software_preflight_ok": software_preflight_ok,
            "formal_status": formal_status,
            "fatal_reasons": fatal_reasons,
            "blocked_reasons": blocked_reasons,
        },
    }
