"""Phase 5.0-R4 independent recomputation of watch_r4 evidence.

Separate implementation: reads the raw JSON/JSONL files itself, implements its
own percentile, interval and aggregation logic, and never imports or calls the
main watch_r4 verifier or its statistics. Only the frozen input specification
(constants) is shared via watch_r4_spec.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import watch_r4_spec as S

P, F, B, N, I = "PASS", "FAIL", "BLOCKED", "NOT_RUN", "INTERRUPTED"
_RE40 = re.compile(r"^[0-9a-f]{40}$")
_RE64 = re.compile(r"^[0-9a-f]{64}$")
_RUN = re.compile(r"^run_[0-9a-f]{16}$")
_CLK = re.compile(r"^gwc_[0-9a-f]{16}$")
_CON = re.compile(r"^con_[0-9a-f]{16}$")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _json_file(path: Path):
    if not path.is_file():
        return None, "missing:" + path.name
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as e:
        return None, f"unparseable:{path.name}:{type(e).__name__}"


def _jsonl_file(path: Path):
    if not path.is_file():
        return None, "missing:" + path.name
    out = []
    try:
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                return None, f"parse_error:{path.name}:line{ln}"
            if not isinstance(obj, dict):
                return None, f"parse_error:{path.name}:line{ln}:not_object"
            out.append(obj)
    except Exception as e:
        return None, f"unreadable:{path.name}:{type(e).__name__}"
    if not out:
        return None, "empty:" + path.name
    return out, None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _p95_indep(vals: List[float]) -> float:
    """Independent implementation of the frozen linear-interpolation P95."""
    n = len(vals)
    if n == 0:
        return float("nan")
    a = sorted(vals)
    if n == 1:
        return a[0]
    pos = 19.0 * (n - 1) / 20.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return a[lo]
    return a[lo] * (hi - pos) + a[hi] * (pos - lo)


def _png_size(path: Path) -> Optional[Tuple[int, int]]:
    try:
        b = path.read_bytes()[:24]
    except OSError:
        return None
    if len(b) < 24 or b[:8] != b"\x89PNG\r\n\x1a\n" or b[12:16] != b"IHDR":
        return None
    w = int.from_bytes(b[16:20], "big")
    h = int.from_bytes(b[20:24], "big")
    return (w, h) if 0 < w <= 9999 and 0 < h <= 9999 else None


def recompute_watch_r4(evidence_root: str, environment_kind: str = "simulated") -> Dict[str, Any]:
    root = Path(evidence_root)
    st: Dict[str, str] = {}
    notes: Dict[str, List[str]] = {}

    def put(cid: str, status: str, note: Optional[str] = None):
        st[cid] = status
        if note:
            notes.setdefault(cid, []).append(note)

    # ---------- manifest ----------
    man, e = _json_file(root / "run_manifest.json")
    mprob = []
    if e:
        mprob.append(e)
        man = {}
    else:
        if man.get("schema_revision") != S.R4_SCHEMA:
            mprob.append("schema")
        if man.get("mode") != S.R4_MODE:
            mprob.append("mode")
        if not _RUN.match(str(man.get("run_id", ""))):
            mprob.append("run_id")
        if not _RE40.match(str(man.get("candidate_sha", ""))):
            mprob.append("candidate_sha")
        if man.get("scenario") not in ("simulated", "real"):
            mprob.append("scenario")
        if not _CLK.match(str(man.get("gateway_clock_id", ""))):
            mprob.append("clock_id")
        inp = man.get("input") if isinstance(man.get("input"), dict) else {}
        if (inp.get("width"), inp.get("height"), inp.get("fps")) != (1280, 720, 25):
            mprob.append("input_geometry")
        if not _RE64.match(str(inp.get("fixture_sha256", ""))):
            mprob.append("fixture_sha256")
        if not (isinstance(inp.get("fixture_frames"), int) and inp.get("fixture_frames") >= 30):
            mprob.append("fixture_frames")
        thr = man.get("thresholds")
        if not isinstance(thr, dict):
            mprob.append("thresholds")
        else:
            for k, v in S.THRESHOLDS.items():
                if thr.get(k) != v:
                    mprob.append("threshold:" + k)
            for k in thr:
                if k not in S.THRESHOLDS:
                    mprob.append("threshold_unknown:" + k)
        mt = man.get("terminals") if isinstance(man.get("terminals"), list) else []
        if len(mt) != len(S.TERMINAL_PLAN):
            mprob.append("terminals")
        for pl in S.TERMINAL_PLAN:
            hit = [x for x in mt if isinstance(x, dict) and x.get("terminal_id") == pl["terminal_id"]]
            if not hit:
                mprob.append("missing:" + pl["terminal_id"])
                continue
            for k in ("tier", "client_kind", "network_kind", "expected_width", "expected_height"):
                if hit[0].get(k) != pl[k]:
                    mprob.append(f"{pl['terminal_id']}:{k}")
    put("R4.input_manifest", P if not mprob else F, ";".join(mprob[:4]) or None)
    run_id = str(man.get("run_id", ""))
    sha = str(man.get("candidate_sha", ""))
    clock_id = str(man.get("gateway_clock_id", ""))
    scenario = str(man.get("scenario", "simulated"))
    inp = man.get("input") if isinstance(man.get("input"), dict) else {}
    nloop = inp.get("fixture_frames") if isinstance(inp.get("fixture_frames"), int) else 0
    fps_in = inp.get("fps") if isinstance(inp.get("fps"), int) else 25

    # ---------- browser summary ----------
    summ, e = _json_file(root / "browser" / "browser_summary.json")
    sb = []
    smissing = False
    if e:
        smissing = True
        sb.append("browser_evidence_missing:" + e)
        summ = {}
    else:
        if summ.get("schema_revision") != S.R4_SCHEMA:
            sb.append("schema")
        if summ.get("run_id") != run_id:
            sb.append("run_id")
        if summ.get("candidate_sha") != sha:
            sb.append("candidate_sha")
        if summ.get("scenario") != scenario:
            sb.append("scenario")
        if summ.get("page") != "watch.html":
            sb.append("page")
        if summ.get("entry_path") not in ("/", "/index.html"):
            sb.append("entry_path")
        if summ.get("login_path") != "/login.html":
            sb.append("login")
        if summ.get("used_accept_page") is not False:
            sb.append("used_accept_page")
        if summ.get("used_debug_player") is not False:
            sb.append("used_debug_player")
        if not isinstance(summ.get("browser"), dict) or not summ["browser"].get("version"):
            sb.append("browser_version")
        if summ.get("telemetry_enabled") is not True:
            sb.append("telemetry")
        sterms = summ.get("terminals") if isinstance(summ.get("terminals"), dict) else {}
        for pl in S.TERMINAL_PLAN:
            tid = pl["terminal_id"]
            t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else None
            if not t:
                sb.append("missing:" + tid)
                continue
            if t.get("tier") != pl["tier"]:
                sb.append("tier:" + tid)
            if t.get("client_kind") != pl["client_kind"] or t.get("network_kind") != pl["network_kind"]:
                sb.append("kind:" + tid)
            if t.get("page_marker") != "watch.html" or t.get("final_url_path") not in ("/", "/index.html"):
                sb.append("page_marker:" + tid)
            if t.get("tier_switches") != 0:
                sb.append("switches:" + tid)
            if not _CON.match(str(t.get("connection_id", ""))):
                sb.append("conn:" + tid)
            vp = t.get("viewport") if isinstance(t.get("viewport"), dict) else {}
            if not (isinstance(vp.get("width"), int) and vp.get("width") > 0 and
                    isinstance(vp.get("height"), int) and vp.get("height") > 0):
                sb.append("viewport:" + tid)
            fd = t.get("first_display") if isinstance(t.get("first_display"), dict) else {}
            if not (_is_num(fd.get("latency_ms")) and 0 <= float(fd["latency_ms"]) <= S.THRESHOLDS["first_frame_ms"]):
                sb.append("first_frame:" + tid)
            if t.get("page_errors"):
                sb.append("page_errors:" + tid)
    put("R4.browser_summary", B if smissing else (P if not sb else F), (sb[0] if sb else None))
    sterms = summ.get("terminals") if isinstance(summ.get("terminals"), dict) else {}

    # ---------- gateway logs ----------
    acc, ea = _jsonl_file(root / "logs" / "access.jsonl")
    cs, ec = _jsonl_file(root / "logs" / "client_sessions.jsonl")
    gb = []
    gblocked = bool(ea or ec)
    if gblocked:
        gb.append(str(ea or ec))
    else:
        opens = {str(r.get("connection_id")): r for r in cs if r.get("event") == "stream_open"}
        npath = lambda x: str(x or "").split("?", 1)[0]
        s200 = [r for r in acc if npath(r.get("path", "")).startswith("/api/v1/stream/") and
                r.get("status") == 200 and r.get("role") == "viewer"]
        paths = {npath(r.get("path")) for r in s200}
        if any(p not in ("/api/v1/stream/raw", "/api/v1/stream/sd", "/api/v1/stream/live") for p in paths):
            gb.append("unknown_stream_path")
        if "/api/v1/stream/live" in paths:
            gb.append("live_requested")
        if not any(r.get("path") == "/api/v1/auth/login" and r.get("status") == 200 and
                   r.get("role") == "viewer" for r in acc):
            gb.append("login_missing")
        if not any(r.get("path") in ("/", "/index.html") and r.get("status") == 200 and
                   r.get("role") == "viewer" for r in acc):
            gb.append("watch_missing")
        if any(r.get("path") == "/accept.html" for r in acc):
            gb.append("accept_used")
        if any(str(r.get("path", "")).startswith("/api/v1/test/enroll") for r in acc):
            gb.append("enroll_used")
        for pl in S.TERMINAL_PLAN:
            tid = pl["terminal_id"]
            t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            cid = str(t.get("connection_id", ""))
            rec = opens.get(cid)
            if not rec:
                gb.append("open_missing:" + tid)
                continue
            if (rec.get("run_id"), rec.get("candidate_sha"), rec.get("gateway_clock_id")) != (run_id, sha, clock_id):
                gb.append("open_identity:" + tid)
            if rec.get("tier") != pl["tier"] or rec.get("role") != "viewer" or rec.get("username") != "viewer1":
                gb.append("open_tier_role:" + tid)
            if ("/api/v1/stream/" + pl["tier"]) not in paths:
                gb.append("path_missing:" + pl["tier"])
    put("R4.gateway_sessions", B if gblocked else (P if not gb else F), (gb[0] if gb else None))

    # ---------- load per terminal files ----------
    seq_files = {}
    blocked_file = {pl["terminal_id"]: False for pl in S.TERMINAL_PLAN}
    for pl in S.TERMINAL_PLAN:
        tid = pl["terminal_id"]
        seq_files[tid] = {}
        for key, suf in (("probes", "probes"), ("samples", "samples"), ("buckets", "buckets"),
                         ("heartbeats", "heartbeats"), ("clocks", "clock")):
            rows, err = _jsonl_file(root / "browser" / "raw" / f"{tid}_{suf}.jsonl")
            seq_files[tid][key] = rows if rows is not None else []
            if err:
                blocked_file[tid] = True
                seq_files[tid][key + "_err"] = err

    # ---------- probes / OCR / dimensions / render ----------
    vprobes: Dict[str, List[Dict[str, Any]]] = {}
    pp, op, dp, rp = [], [], [], []
    offsets = set()
    identity_bad = []
    for pl in S.TERMINAL_PLAN:
        tid = pl["terminal_id"]
        rows = seq_files[tid]["probes"]
        if blocked_file[tid] and not rows:
            pp.append("probes_missing:" + tid)
            vprobes[tid] = []
            continue
        vp = []
        t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
        for i, r in enumerate(rows):
            if (r.get("event") != "watch_probe" or r.get("run_id") != run_id or
                    r.get("candidate_sha") != sha or r.get("terminal_id") != tid):
                pp.append(f"{tid}:identity:{i + 1}")
                continue
            if r.get("ok") is not True or r.get("error") not in (None, ""):
                continue
            if r.get("page") != "watch.html" or r.get("url_path") not in ("/", "/index.html"):
                pp.append(tid + ":page")
                continue
            need = ("gw_unix", "tier_selected", "tier_active", "connection_id", "decoded_width",
                    "decoded_height", "header_width", "header_height", "canvas_width",
                    "canvas_height", "layout", "stream_tier_header", "received_frames",
                    "decoded_frames", "displayed_frames", "render_callbacks",
                    "last_source_seq", "frame_fresh", "ocr")
            if any(k not in r for k in need):
                pp.append(tid + ":fields")
                continue
            vp.append(r)
        vprobes[tid] = vp
        if not vp:
            pp.append("no_valid_probes:" + tid)
        exp_w, exp_h, exp_t = pl["expected_width"], pl["expected_height"], pl["tier"]
        okc = 0
        for r in vp:
            ocr = r.get("ocr") if isinstance(r.get("ocr"), dict) else {}
            if ocr.get("ok") is True and isinstance(ocr.get("frame"), int) and ocr["frame"] >= 0 and ocr.get("timecode"):
                okc += 1
                if ocr["timecode"] != S.expected_timecode(ocr["frame"], fps_in):
                    op.append(tid + ":timecode")
                if (ocr.get("w"), ocr.get("h")) != (exp_w, exp_h):
                    op.append(tid + ":ocr_dims")
                seq = r.get("last_source_seq")
                if isinstance(seq, int) and seq >= 0 and nloop:
                    offsets.add((seq - 1 - ocr["frame"]) % nloop)
            bad = []
            if r.get("tier_selected") != exp_t or r.get("tier_active") != exp_t:
                bad.append("tier")
            sm_conn = str(t.get("connection_id", "")) if isinstance(t, dict) else ""
            if sm_conn and r.get("connection_id") != sm_conn:
                bad.append("connection_id")
            if r.get("stream_tier_header") != exp_t:
                bad.append("htier")
            if (r.get("decoded_width"), r.get("decoded_height")) != (exp_w, exp_h):
                bad.append("dec")
            if (r.get("header_width"), r.get("header_height")) != (exp_w, exp_h):
                bad.append("hdr")
            if (r.get("canvas_width"), r.get("canvas_height")) != (exp_w, exp_h):
                bad.append("canvas")
            if not S.layout_ok(exp_t, r.get("layout")):
                bad.append("layout")
            if r.get("dimension_mismatches") != 0 or r.get("header_mismatches") != 0 or r.get("decode_errors") != 0:
                bad.append("mismatch_counters")
            if bad:
                dp.append(f"{tid}:{','.join(bad)}")
            rc = r.get("render_callbacks") if isinstance(r.get("render_callbacks"), int) else 0
            df = r.get("displayed_frames") if isinstance(r.get("displayed_frames"), int) else 0
            if rc <= 0 or df <= 0 or rc > df * 1.05 + 2:
                rp.append(f"{tid}:render:{rc}/{df}")
        if vp and okc / len(vp) < S.THRESHOLDS["ocr_success_min"]:
            op.append(f"{tid}:ocr_rate")
        t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
        fd = t.get("first_display") if isinstance(t.get("first_display"), dict) else {}
        if not (_is_num(fd.get("latency_ms")) and float(fd["latency_ms"]) <= S.THRESHOLDS["first_frame_ms"]):
            pp.append(tid + ":first_frame")
    if len(offsets) != 1:
        op.append("loop_offset_not_constant")

    # ---------- sample / bucket basic identity ----------
    for pl in S.TERMINAL_PLAN:
        tid = pl["terminal_id"]
        for i, s in enumerate(seq_files[tid]["samples"]):
            if (s.get("event") != "watch_latency_sample" or s.get("run_id") != run_id or
                    s.get("candidate_sha") != sha or s.get("terminal_id") != tid):
                identity_bad.append(f"{tid}:sample:{i + 1}")
        ew, eh, et = pl["expected_width"], pl["expected_height"], pl["tier"]
        for i, b in enumerate(seq_files[tid]["buckets"]):
            if (b.get("event") != "watch_bucket" or b.get("run_id") != run_id or
                    b.get("candidate_sha") != sha or b.get("terminal_id") != tid):
                identity_bad.append(f"{tid}:bucket:{i + 1}")
            else:
                if b.get("tier") != et or b.get("expected_tier") != et or b.get("stream_tier") != et:
                    dp.append(f"{tid}:bucket:tier")
                if (b.get("decoded_width"), b.get("decoded_height")) != (ew, eh) or \
                        (b.get("header_width"), b.get("header_height")) != (ew, eh) or \
                        (b.get("canvas_width"), b.get("canvas_height")) != (ew, eh):
                    dp.append(f"{tid}:bucket:dims")
                if not S.layout_ok(et, b.get("layout")):
                    dp.append(f"{tid}:bucket:layout")
                if b.get("dimension_mismatches") not in (0, None):
                    dp.append(f"{tid}:bucket:dimension_mismatches")
        for i, s in enumerate(seq_files[tid]["samples"]):
            if (s.get("event") == "watch_latency_sample" and s.get("run_id") == run_id
                    and s.get("candidate_sha") == sha and s.get("terminal_id") == tid):
                if s.get("stream_tier") != et:
                    dp.append(f"{tid}:sample:tier")
                if (s.get("decoded_width"), s.get("decoded_height")) != (ew, eh) or \
                        (s.get("header_width"), s.get("header_height")) != (ew, eh) or \
                        (s.get("canvas_width"), s.get("canvas_height")) != (ew, eh):
                    dp.append(f"{tid}:sample:dims")
                if not S.layout_ok(et, s.get("layout")):
                    dp.append(f"{tid}:sample:layout")

    # ---------- continuity & overlap (independent interval algebra) ----------
    cont_blocked = smissing or any(not vprobes.get(pl["terminal_id"]) for pl in S.TERMINAL_PLAN)
    cont_fail = False
    cnotes = []
    runs_by_t: Dict[str, List[Tuple[int, int]]] = {}
    secs_by_t: Dict[str, Dict[int, Dict[str, Any]]] = {}
    fps_stats: Dict[str, Any] = {}
    probe_cov: Dict[str, Any] = {}
    hb_stats: Dict[str, Any] = {}
    overlap_s = 0.0
    start_sec = end_sec = None
    if not cont_blocked:
        for pl in S.TERMINAL_PLAN:
            tid = pl["terminal_id"]
            ew, eh, et = pl["expected_width"], pl["expected_height"], pl["tier"]
            sm = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            main_conn = str(sm.get("connection_id", ""))
            bysec: Dict[int, Dict[str, Any]] = {}
            for b in seq_files[tid]["buckets"]:
                if (b.get("event") != "watch_bucket" or b.get("run_id") != run_id or
                        b.get("candidate_sha") != sha or b.get("terminal_id") != tid):
                    continue
                key = b.get("gw_unix")
                if type(key) is not int:
                    cnotes.append(tid + ":bucket_key")
                    continue
                if key in bysec:
                    cont_fail = True
                    cnotes.append(tid + ":dup_second")
                bysec[key] = b
            secs_by_t[tid] = bysec
            cuts = set()
            for pr in vprobes[tid]:
                if pr.get("visibility") != "visible" or pr.get("tier_selected") != et or pr.get("stream_tier_header") != et:
                    g = pr.get("gw_unix")
                    if _is_num(g):
                        cuts.add(int(math.floor(float(g))))
            good: Dict[int, Dict[str, Any]] = {}
            for k, b in bysec.items():
                ok = True
                if b.get("visible") is not True:
                    ok = False
                if b.get("tier") != et or b.get("expected_tier") != et or b.get("stream_tier") != et:
                    ok = False
                if (b.get("decoded_width"), b.get("decoded_height")) != (ew, eh):
                    ok = False
                if (b.get("header_width"), b.get("header_height")) != (ew, eh):
                    ok = False
                if (b.get("canvas_width"), b.get("canvas_height")) != (ew, eh):
                    ok = False
                if not S.layout_ok(et, b.get("layout")):
                    ok = False
                if b.get("connection_id") != main_conn:
                    ok = False
                vf = b.get("valid_frames") if isinstance(b.get("valid_frames"), int) else 0
                df = b.get("distinct_frames") if isinstance(b.get("distinct_frames"), int) else 0
                if vf <= 0 or df != vf or vf > 40:
                    ok = False
                if _is_num(b.get("max_draw_gap_ms")) and float(b["max_draw_gap_ms"]) >= S.THRESHOLDS["stall_ms_threshold"]:
                    ok = False
                if b.get("dimension_mismatches") not in (0, None):
                    ok = False
                if ok and k not in cuts:
                    good[k] = b
            runs = []
            cs = ce = None
            prev = None
            for k in sorted(good):
                b = good[k]
                link = True
                if prev is not None:
                    if k != prev + 1 or b.get("connection_id") != good[prev].get("connection_id"):
                        link = False
                    else:
                        ld = good[prev].get("last_draw_gw_unix")
                        fd = b.get("first_draw_gw_unix")
                        if not _is_num(ld) or not _is_num(fd) or (float(fd) - float(ld)) * 1000.0 >= S.THRESHOLDS["stall_ms_threshold"]:
                            link = False
                if not link:
                    if cs is not None:
                        runs.append((cs, ce))
                    cs = k
                if cs is None:
                    cs = k
                ce = k + 1
                prev = k
            if cs is not None:
                runs.append((cs, ce))
            runs_by_t[tid] = runs
        # pairwise intersection (explicit pair merge)
        def merge_overlap(rs: List[Tuple[int, int]], qs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
            res = []
            for a0, a1 in rs:
                for b0, b1 in qs:
                    x, y = (a0, a1) if a0 >= b0 else (b0, b1)
                    # compute max start/min end directly
                    lo = a0 if a0 > b0 else b0
                    hi = a1 if a1 < b1 else b1
                    if hi > lo:
                        res.append((lo, hi))
            res.sort()
            return res
        common = merge_overlap(merge_overlap(runs_by_t.get("T01", []), runs_by_t.get("T02", [])),
                               runs_by_t.get("T03", []))
        if common:
            start_sec, end_sec = max(common, key=lambda z: z[1] - z[0])
            overlap_s = float(end_sec - start_sec)
        if overlap_s < S.THRESHOLDS["overlap_s"]:
            cont_fail = True
            cnotes.append(f"overlap={overlap_s:.3f}")
        if start_sec is not None:
            for pl in S.TERMINAL_PLAN:
                tid = pl["terminal_id"]
                tot = sec_n = ge23 = 0
                for k in range(start_sec, end_sec):
                    b = secs_by_t[tid].get(k)
                    vf = b.get("valid_frames") if b and isinstance(b.get("valid_frames"), int) else 0
                    tot += vf
                    sec_n += 1
                    ge23 += 1 if vf >= S.THRESHOLDS["second_frames_min"] else 0
                mfps = tot / sec_n if sec_n else 0.0
                rat = ge23 / sec_n if sec_n else 0.0
                fps_stats[tid] = {"seconds": sec_n, "valid_frames": tot, "mean_fps": mfps,
                                  "ratio_ge_23": rat}
                if mfps < S.THRESHOLDS["mean_display_fps"] or rat < S.THRESHOLDS["second_fraction_min"]:
                    cont_fail = True
                    cnotes.append(f"{tid}:fps:{mfps:.2f}/{rat:.4f}")
                # probe coverage
                wprobes = [p for p in vprobes[tid] if _is_num(p.get("gw_unix")) and
                           start_sec - 1.0 <= float(p["gw_unix"]) <= end_sec + 1.0]
                dur = float(end_sec - start_sec)
                exp_n = max(1, int(math.floor(dur / S.THRESHOLDS["probe_interval_s"])))
                cov = len(wprobes) / exp_n
                ts = sorted(float(p["gw_unix"]) for p in wprobes)
                gaps = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
                if ts:
                    gaps += [max(0.0, ts[0] - start_sec), max(0.0, end_sec - ts[-1])]
                mg = max(gaps) if gaps else float("inf")
                probe_cov[tid] = {"probes": len(wprobes), "expected": exp_n, "ratio": cov, "max_gap_s": mg}
                if cov < S.THRESHOLDS["probe_coverage_min"] or mg > S.THRESHOLDS["probe_max_gap_s"]:
                    cont_fail = True
                    cnotes.append(f"{tid}:probe:{cov:.3f}/{mg:.2f}")
                # heartbeats
                hpts = []
                hbad = 0
                for h in seq_files[tid]["heartbeats"]:
                    if (h.get("event") != "watch_heartbeat" or h.get("run_id") != run_id or
                            h.get("candidate_sha") != sha or h.get("terminal_id") != tid):
                        hbad += 1
                        continue
                    g = h.get("gw_unix")
                    if not _is_num(g) or float(g) < start_sec - 2.0 or float(g) > end_sec + 2.0:
                        continue
                    if h.get("visible") is not True or h.get("tier") != pl["tier"] or h.get("frame_fresh") is not True:
                        hbad += 1
                    hpts.append(float(g))
                hpts.sort()
                hgaps = [hpts[i] - hpts[i - 1] for i in range(1, len(hpts))]
                hmax = max(hgaps) if hgaps else float("inf")
                hb_stats[tid] = {"count": len(hpts), "max_gap_s": hmax, "bad": hbad}
                if len(hpts) < dur / 3.0 or hmax > S.THRESHOLDS["probe_max_gap_s"] or hbad:
                    cont_fail = True
                    cnotes.append(f"{tid}:heartbeat")
        else:
            cont_fail = True
            cnotes.append("no_overlap")

    if cont_blocked:
        put("R4.terminal_probes", B, "probes blocked")
        put("R4.display_continuity", B, "continuity blocked")
    else:
        put("R4.terminal_probes", P if not (pp or identity_bad) else F,
            (pp + identity_bad)[0] if (pp or identity_bad) else None)
        put("R4.display_continuity", P if not cont_fail else F, cnotes[0] if cnotes else None)
    put("R4.ocr_identity", P if not op else F, op[0] if op else None)
    put("R4.tier_dimensions", P if not (dp or identity_bad) else F, (dp + identity_bad)[0] if (dp or identity_bad) else None)
    put("R4.render_evidence", P if not rp else F, rp[0] if rp else None)

    # ---------- latency ----------
    lat_blocked = any(blocked_file[pl["terminal_id"]] for pl in S.TERMINAL_PLAN)
    lat_status = B if lat_blocked else P
    lnotes = []
    term_lat: Dict[str, Any] = {}
    if not lat_blocked:
        if start_sec is None:
            lat_status = F
            lnotes.append("no_overlap")
        else:
            dur = float(end_sec - start_sec)
            for pl in S.TERMINAL_PLAN:
                tid = pl["terminal_id"]
                ew, eh, et = pl["expected_width"], pl["expected_height"], pl["tier"]
                chosen = []
                pre_bad = []
                for s in seq_files[tid]["samples"]:
                    du0, off0, sg0 = s.get("draw_unix"), s.get("clock_offset_ms"), s.get("source_gateway_draw_unix")
                    if _is_num(du0) and _is_num(off0) and _is_num(sg0):
                        if abs((float(du0) + float(off0) / 1000.0) - float(sg0)) > 0.05:
                            pre_bad.append(1)
                for s in seq_files[tid]["samples"]:
                    du = s.get("draw_unix")
                    off = s.get("clock_offset_ms")
                    t = s.get("source_gateway_draw_unix")
                    if not _is_num(t) and _is_num(du) and _is_num(off):
                        t = float(du) + float(off) / 1000.0
                    if _is_num(t) and start_sec <= float(t) < end_sec:
                        chosen.append((float(t), s))
                if pre_bad:
                    lat_status = F
                    lnotes.append(f"{tid}:clock_epoch_inconsistent")
                if not chosen:
                    if lat_status == P:
                        lat_status = B
                    lnotes.append(tid + ":no_samples")
                    term_lat[tid] = {"samples": 0}
                    continue
                vs, lo, hi, rv, rh, seqset = [], [], [], [], [], set()
                segs = [0] * 6
                bad_n = 0
                for t, s in chosen:
                    ok = True
                    if s.get("measurement_basis") != "calibrated_clock" or s.get("e2e_basis") != "calibrated_clock":
                        ok = False
                    for k in ("source_frame_seq", "source_publish_unix", "publish_to_draw_ms",
                              "publish_to_raf_ms", "draw_to_raf_ms", "e2e_latency_ms",
                              "e2e_error_ms", "clock_offset_ms", "clock_error_ms",
                              "clock_rtt_ms", "clock_updated_unix", "clock_drift_ms_per_s",
                              "draw_unix", "raf_unix"):
                        if not _is_num(s.get(k)):
                            ok = False
                    if not ok:
                        bad_n += 1
                        lnotes.append(f"{tid}:sample_invalid")
                        continue
                    pub, draw, raf = float(s["source_publish_unix"]), float(s["draw_unix"]), float(s["raf_unix"])
                    offs = float(s["clock_offset_ms"]) / 1000.0
                    err = float(s["e2e_error_ms"])
                    p2d = float(s["publish_to_draw_ms"])
                    calc = (draw + offs - pub) * 1000.0
                    if abs(calc - p2d) > 0.5 or abs(float(s["e2e_latency_ms"]) - p2d) > 0.5:
                        bad_n += 1
                        lnotes.append(f"{tid}:e2e_consistency")
                        continue
                    if p2d < 0 or p2d > 60000.0 or err < 0 or err > 500:
                        bad_n += 1
                        lnotes.append(f"{tid}:range")
                        continue
                    age = draw - float(s["clock_updated_unix"])
                    if age < -1.0 or age * 1000.0 > S.THRESHOLDS["clock_max_age_ms"]:
                        bad_n += 1
                        lnotes.append(f"{tid}:clock_stale")
                        continue
                    exp_err = float(s["clock_rtt_ms"]) / 2.0 + 2.0 + max(0.0, float(s["clock_drift_ms_per_s"])) * max(0.0, age) + 1.0
                    if abs(err - exp_err) > S.THRESHOLDS["clock_error_delta_ms"] + 2.0:
                        bad_n += 1
                        lnotes.append(f"{tid}:err_bound")
                        continue
                    if float(s["publish_to_raf_ms"]) + 0.5 < p2d or float(s["draw_to_raf_ms"]) < 0 or raf + 1e-6 < draw:
                        bad_n += 1
                        lnotes.append(f"{tid}:raf")
                        continue
                    if (s.get("decoded_width"), s.get("decoded_height")) != (ew, eh) or \
                            (s.get("header_width"), s.get("header_height")) != (ew, eh) or \
                            s.get("stream_tier") != et or s.get("visible") is not True or s.get("frame_fresh") is not True:
                        bad_n += 1
                        lnotes.append(f"{tid}:dims_or_state")
                        continue
                    vs.append(p2d)
                    lo.append(max(0.0, p2d - err))
                    hi.append(p2d + err)
                    rv.append(float(s["publish_to_raf_ms"]))
                    rh.append(float(s["publish_to_raf_ms"]) + err)
                    seqset.add(int(s["source_frame_seq"]))
                    idx = int((t - start_sec) / dur * 6)
                    idx = 0 if idx < 0 else (5 if idx > 5 else idx)
                    segs[idx] += 1
                if bad_n:
                    lat_status = F
                if len(seqset) < S.THRESHOLDS["samples_per_terminal_min"]:
                    if lat_status != F:
                        lat_status = F
                    lnotes.append(f"{tid}:distinct<20")
                if min(segs) < S.THRESHOLDS["samples_per_segment_min"]:
                    if lat_status != F:
                        lat_status = F
                    lnotes.append(f"{tid}:segments")
                if vs:
                    p_lo, p_mid, p_hi = _p95_indep(lo), _p95_indep(vs), _p95_indep(hi)
                    if p_lo > S.THRESHOLDS["latency_p95_upper_ms"]:
                        lat_status = F
                        lnotes.append(f"{tid}:p95_low>2000")
                    elif p_hi > S.THRESHOLDS["latency_p95_upper_ms"] and lat_status == P:
                        lat_status = B
                        lnotes.append(f"{tid}:p95_cross")
                    term_lat[tid] = {"samples": len(vs), "distinct_frames": len(seqset), "segments": segs,
                                     "p95_lower_ms": p_lo, "p95_mid_ms": p_mid, "p95_upper_ms": p_hi,
                                     "p95_render_mid_ms": _p95_indep(rv), "p95_render_upper_ms": _p95_indep(rh)}
                else:
                    term_lat[tid] = {"samples": 0, "segments": segs}
                    if lat_status == P:
                        lat_status = F
    put("R4.latency_measurement", lat_status, lnotes[0] if lnotes else None)

    # provenance (independent check of optional independent measurements)
    indep = root / "browser" / "independent_measurements.jsonl"
    pnotes = []
    pblocked = lat_blocked
    if not pblocked:
        if indep.is_file():
            rows, err = _jsonl_file(indep)
            if err:
                pblocked = True
                pnotes.append("independent_parse")
            else:
                autos = set()
                for pl in S.TERMINAL_PLAN:
                    for s in seq_files[pl["terminal_id"]]["samples"]:
                        if _is_num(s.get("publish_to_draw_ms")):
                            autos.add(round(float(s["publish_to_draw_ms"]), 3))
                for r in rows:
                    method = r.get("method") or r.get("basis")
                    if method not in ("external_same_screen", "independent_wall_clock"):
                        pnotes.append("bad_method")
                        continue
                    if not r.get("external_observer") or not _is_num(r.get("independent_wall_unix")):
                        pnotes.append("missing_external_fields")
                        continue
                    ref = r.get("capture_ref")
                    capsha = r.get("capture_sha256")
                    if not (isinstance(ref, str) and ref and (root / "browser" / ref).is_file()
                            and isinstance(capsha, str) and _RE64.match(capsha)):
                        pnotes.append("missing_external_capture")
                        continue
                    if method == "external_same_screen" and _is_num(r.get("latency_ms")) and \
                            round(float(r["latency_ms"]), 3) in autos:
                        pnotes.append("copied_auto_value")
        else:
            pnotes.append("no_independent_claimed")
    put("R4.measurement_provenance", B if pblocked else (F if any(
        n.startswith("independent") or n.startswith("bad_") or n.startswith("missing_") or n.startswith("copied")
        for n in pnotes) else P), pnotes[0] if pnotes else None)

    # ---------- captures ----------
    cprob = []
    cblocked = False
    ci, e = _json_file(root / "browser" / "captures" / "captures_index.json")
    good_caps = []
    if e:
        cblocked = True
        cprob.append("captures_missing")
    else:
        lst = ci.get("captures") if isinstance(ci, dict) else ci
        if not isinstance(lst, list):
            cprob.append("captures_invalid")
            lst = []
        for rec in lst:
            if not isinstance(rec, dict):
                cprob.append("entry_not_object")
                continue
            tid = str(rec.get("terminal_id", ""))
            pl = S.expected_terminal(tid)
            if not pl:
                cprob.append("unknown_terminal:" + tid)
                continue
            rel = str(rec.get("png", ""))
            if not rel.startswith("browser/captures/") or ".." in rel.split("/"):
                cprob.append(tid + ":path")
                continue
            fp = root / rel
            if not fp.is_file():
                cprob.append(tid + ":missing:" + rel)
                continue
            if _sha256(fp) != str(rec.get("sha256", "")).lower():
                cprob.append(tid + ":hash:" + rel)
                continue
            dims = _png_size(fp)
            if dims is None:
                cprob.append(tid + ":corrupt:" + rel)
                continue
            if dims != (pl["expected_width"], pl["expected_height"]):
                cprob.append(tid + ":dims:" + rel)
                continue
            if rec.get("capture_basis") != "identity_only":
                cprob.append(tid + ":basis")
            if rec.get("ocr_agree") is not True:
                cprob.append(tid + ":ocr_agree")
            elif rec.get("ocr_py_frame") is not None and rec.get("ocr_py_frame") != rec.get("ocr_frame"):
                cprob.append(tid + ":py_frame")
            fr = rec.get("ocr_frame")
            if not (isinstance(fr, int) and fr >= 0 and rec.get("timecode") == S.expected_timecode(fr, fps_in)):
                cprob.append(tid + ":timecode_or_frame")
            seq = rec.get("source_frame_seq")
            if not (isinstance(seq, int) and seq >= 0) or not nloop:
                cprob.append(tid + ":seq")
            elif len(offsets) == 1:
                if (seq - 1 - fr) % nloop != next(iter(offsets)):
                    cprob.append(tid + ":seq_frame_mismatch")
            good_caps.append(rec)
        if start_sec is None:
            cprob.append("no_overlap")
        else:
            dur = float(end_sec - start_sec)
            for pl in S.TERMINAL_PLAN:
                tid = pl["terminal_id"]
                hits = [0] * 6
                for rec in good_caps:
                    if rec.get("terminal_id") != tid:
                        continue
                    t = rec.get("gw_unix")
                    if not _is_num(t) or not (start_sec <= float(t) < end_sec):
                        cprob.append(tid + ":outside_window")
                        continue
                    idx = int((float(t) - start_sec) / dur * 6)
                    idx = 0 if idx < 0 else (5 if idx > 5 else idx)
                    hits[idx] += 1
                if min(hits) < S.THRESHOLDS["capture_per_segment_min"]:
                    cprob.append(f"{tid}:segments:{hits}")
    put("R4.captures_identity", B if cblocked else (P if not cprob else F), cprob[0] if cprob else None)

    # ---------- bandwidth ----------
    bw_status = B
    bw = {}
    bwn = []
    if not cont_blocked and start_sec is not None:
        dur = float(end_sec - start_sec)
        per = {}
        for pl in S.TERMINAL_PLAN:
            tid = pl["terminal_id"]
            tot = 0
            for k in range(start_sec, end_sec):
                b = secs_by_t[tid].get(k)
                if b and isinstance(b.get("recv_bytes"), int):
                    tot += b["recv_bytes"]
            per[tid] = {"bytes": tot, "mean_mbps": tot * 8.0 / dur / 1e6 if dur > 0 else 0.0}
        hdmin = min(per["T01"]["mean_mbps"], per["T02"]["mean_mbps"])
        sd = per["T03"]["mean_mbps"]
        if hdmin <= 0 or sd <= 0:
            bw_status = B
            bwn.append("bytes_missing")
        else:
            ratio = sd / hdmin
            bw = {"per_terminal": per, "sd_over_hd_min": ratio, "duration_s": dur}
            bw_status = P if ratio <= S.THRESHOLDS["bandwidth_sd_over_hd_max"] else F
            if bw_status == F:
                bwn.append(f"ratio={ratio:.3f}")
    put("R4.bandwidth_sd_hd", bw_status, bwn[0] if bwn else None)

    # ---------- quality ----------
    q, e = _json_file(root / "quality" / "b2_summary.json")
    qp = []
    qb = False
    if e:
        qb = True
        qp.append("quality_missing")
        q = {}
    else:
        if q.get("schema_revision") != S.R4_SCHEMA or q.get("candidate_sha") != sha or q.get("run_id") != run_id:
            qp.append("identity")
        d = q.get("dims") if isinstance(q.get("dims"), dict) else {}
        r = d.get("raw") if isinstance(d.get("raw"), dict) else {}
        sdd = d.get("sd") if isinstance(d.get("sd"), dict) else {}
        lv = d.get("live") if isinstance(d.get("live"), dict) else {}
        if (r.get("width"), r.get("height")) != (1280, 720) or r.get("decoded_ok") is not True or r.get("jpeg_ok") is not True:
            qp.append("raw_dims")
        if (sdd.get("width"), sdd.get("height")) != (640, 360) or sdd.get("decoded_ok") is not True or sdd.get("jpeg_ok") is not True:
            qp.append("sd_dims")
        if lv.get("total") != [1280, 360] or lv.get("color") != [640, 360] or lv.get("event") != [640, 360] or lv.get("decoded_ok") is not True:
            qp.append("live_dims")
        if d.get("passed") is not True:
            qp.append("dims_passed")
        fov = q.get("fov") if isinstance(q.get("fov"), dict) else {}
        mk = fov.get("marks") if isinstance(fov.get("marks"), dict) else {}
        if fov.get("passed") is not True or fov.get("raw_has_overlay") is not False or fov.get("sd_has_overlay") is not False:
            qp.append("fov")
        for m in ("corners", "center", "frame_text", "timecode", "left_right_motion", "orientation"):
            if mk.get(m) is not True:
                qp.append("fov_" + m)
        li = q.get("live_isolation") if isinstance(q.get("live_isolation"), dict) else {}
        for k in ("passed", "detection_on_off_tested", "deterministic_overlay_seen", "live_differs_from_raw", "raw_sd_no_overlay_with_detection"):
            if li.get(k) is not True:
                qp.append("live_" + k)
        if not (isinstance(li.get("frames"), int) and li["frames"] > 0):
            qp.append("live_frames")
        det = q.get("detail") if isinstance(q.get("detail"), dict) else {}
        det_hd_frames = det.get("frames_hd")
        if det_hd_frames is None:
            det_hd_frames = det.get("frames_raw")
        if not (isinstance(det_hd_frames, int) and det_hd_frames >= S.THRESHOLDS["quality_frames_min"] and
                isinstance(det.get("frames_neg"), int) and det["frames_neg"] >= S.THRESHOLDS["quality_frames_min"]):
            qp.append("detail_frames")
        hdm, ngm = det.get("hd_retention_median"), det.get("neg_retention_median")
        if not _is_num(hdm) or not _is_num(ngm) or float(hdm) < S.THRESHOLDS["detail_hd_median_min"]:
            qp.append("detail_median")
        elif (float(hdm) - float(ngm)) * 100.0 < S.THRESHOLDS["detail_margin_pp_min"]:
            qp.append("detail_margin")
        if not _is_num(det.get("hd_frame_pass_ratio")) or float(det["hd_frame_pass_ratio"]) < S.THRESHOLDS["detail_frame_pass_ratio_min"]:
            qp.append("detail_ratio")
        if det.get("passed") is not True:
            qp.append("detail_passed")
        qbw = q.get("bandwidth") if isinstance(q.get("bandwidth"), dict) else {}
        if not _is_num(qbw.get("duration_s")) or float(qbw["duration_s"]) < S.THRESHOLDS["quality_bandwidth_min_s"]:
            qp.append("q_bw_duration")
        hbw, sbw = qbw.get("hd_mean_mbps"), qbw.get("sd_mean_mbps")
        if not _is_num(hbw) or not _is_num(sbw) or float(hbw) <= 0 or float(sbw) <= 0 or float(sbw) > S.THRESHOLDS["bandwidth_sd_over_hd_max"] * float(hbw):
            qp.append("q_bw_ratio")
        if qbw.get("passed") is not True or q.get("passed") is not True:
            qp.append("q_passed")
    put("R4.quality_b2", B if qb else (P if not qp else F), qp[0] if qp else None)

    # ---------- end state ----------
    ep = []
    eb = smissing
    if not smissing:
        for pl in S.TERMINAL_PLAN:
            tid = pl["terminal_id"]
            t = sterms.get(tid) if isinstance(sterms.get(tid), dict) else {}
            es = t.get("end_state") if isinstance(t.get("end_state"), dict) else None
            if not es:
                ep.append(tid + ":end_missing")
                continue
            if es.get("reason") not in ("harness_stop", "user_logout", "closed_after_run", "interrupted"):
                ep.append(tid + ":reason")
            if not _is_num(es.get("ended_unix")):
                ep.append(tid + ":ended_unix")
            fs = t.get("final_state") if isinstance(t.get("final_state"), dict) else {}
            if not (isinstance(fs.get("displayed_frames"), int) and fs["displayed_frames"] >= 0 and
                    isinstance(fs.get("received_frames"), int) and fs["received_frames"] >= 0):
                ep.append(tid + ":final_state")
        if summ.get("interrupted") is True:
            eb = True
            ep.append("interrupted")
    put("R4.terminal_end_state", B if eb else (P if not ep else F), ep[0] if ep else None)

    # ---------- aggregate ----------
    missing_status = [cid for cid in S.CHECK_IDS if st.get(cid) == F]
    blocked_status = [cid for cid in S.CHECK_IDS if st.get(cid) == B]
    if missing_status:
        software = F
    elif blocked_status:
        software = I if (st.get("R4.terminal_end_state") == B and summ.get("interrupted") is True) else B
    elif all(st.get(cid) == P for cid in S.REQUIRED_CHECKS):
        software = P
    else:
        software = N
    evidence_complete = (not smissing) and all(not blocked_file[pl["terminal_id"]] for pl in S.TERMINAL_PLAN) and not cblocked and not qb
    bp_ok = all(st.get(c) == P for c in ("R4.browser_summary", "R4.gateway_sessions",
                                         "R4.terminal_probes", "R4.ocr_identity",
                                         "R4.tier_dimensions", "R4.render_evidence",
                                         "R4.display_continuity", "R4.captures_identity",
                                         "R4.terminal_end_state"))
    lat_ok = st.get("R4.latency_measurement") == P and st.get("R4.measurement_provenance") == P
    sw_ok = software == P and evidence_complete
    formal = "PASS" if (sw_ok and scenario == "real" and environment_kind == "real") else (
        "BLOCKED" if sw_ok else ("FAIL" if software == F else ("INTERRUPTED" if software == I else "BLOCKED")))
    return {
        "tool": "evtest.watch_r4_independent",
        "algorithm": "watch_r4_independent/1.0",
        "mode": S.R4_MODE,
        "run_id": run_id,
        "candidate_sha": sha,
        "scenario": scenario,
        "environment_kind": "real" if environment_kind == "real" else "simulated",
        "status": software,
        "software_status": software,
        "software_preflight_ok": sw_ok,
        "evidence_complete": evidence_complete,
        "browser_playback_ok": bp_ok,
        "latency_comparable_ok": lat_ok,
        "formal_a2_status": formal,
        "checks_statuses": {cid: st.get(cid) for cid in S.CHECK_IDS},
        "notes": notes,
        "overlap_duration_s": overlap_s,
        "terminals": term_lat,
        "display": {"overlap_s": overlap_s, "fps": fps_stats, "probe_coverage": probe_cov,
                    "heartbeats": hb_stats},
        "bandwidth": bw,
    }
