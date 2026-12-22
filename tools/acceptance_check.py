#!/usr/bin/env python3
"""Phase 4.7 rework W17 reusable streaming recheck script.

Usage:
  python3 check.py --input-dir <batch_or_run_dir> [--out recheck.csv]

Features:
- Strict handoff verification when READY/manifest/SHA256SUMS present: verifies READY, manifest,
  run_id, full 40-hex candidate SHA, file existence and SHA-256; missing/corrupt evidence never passes.
- Single-directory diagnostic mode (no READY/manifest/SHA) is explicitly marked UNVERIFIED.
- Reads frames.csv or frames.csv.gz; declared runs with missing files are listed, never skipped.
- Primary definition: exclude first 30 frames; frame31 completion as zero; [k,k+1) complete seconds;
  missing seconds filled 0; trailing incomplete second excluded; FPS=(N_steady-1)/(t_last-t_first);
  P95 numpy linear interpolation.
- Requests reconciled by (run_id, trigger_id): exactly one written, exactly one terminal, no duplicate
  evidence; duplicate writes, missing writes, missing/multiple terminals, duplicate evidence counted.
- Outputs separate parse_status, evidence_status, partition_valid, independent criteria_passed.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TERMINAL_STAGES = {"vlm_succeeded", "vlm_failed", "failed", "overwritten", "dropped", "incomplete"}
WARMUP = 30
NA = "N/A"
HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")


def pct_linear(vals, q):
    a = sorted(float(v) for v in vals if v is not None)
    if not a:
        return None
    idx = (len(a) - 1) * q / 100.0
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (idx - lo)


def fmt(x, nd=6):
    if x is None:
        return NA
    if isinstance(x, bool):
        return "是" if x else "否"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return NA
        s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s
    return str(x)


def parse_float(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.upper() == "N/A":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ready(path: Path):
    """Support JSON READY or key=value READY."""
    txt = path.read_text(encoding="utf-8")
    try:
        d = json.loads(txt)
        if isinstance(d, dict):
            return d
    except Exception:
        pass
    out = {}
    for line in txt.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def verify_handoff(input_dir: Path):
    """Return (handoff_mode, evidence_status, details)."""
    batch_like = (input_dir / "manifest.json").is_file() or (input_dir / "READY").is_file() or (input_dir / "SHA256SUMS").is_file()
    if not batch_like:
        raw_like = ((input_dir / "trace.csv").is_file() or (input_dir / "runtime_manifest.json").is_file()
                    or (input_dir / "stats.log").is_file())
        if raw_like:
            errors, missing = [], []
            rm_p = input_dir / "runtime_manifest.json"
            if not rm_p.is_file():
                errors.append("raw_runtime_manifest_missing")
            else:
                try:
                    rm = json.loads(rm_p.read_text(encoding="utf-8"))
                    if not HEX40.fullmatch(str(rm.get("git_commit", ""))):
                        errors.append("raw_git_commit_not_full40")
                    if rm.get("git_dirty") is True:
                        errors.append("raw_git_dirty")
                except Exception as e:
                    errors.append(f"raw_runtime_manifest_unreadable:{e}")
            if not (input_dir / "trace.csv").is_file() and frames_path(input_dir)[0] is None:
                errors.append("raw_trace_missing")
            if not (input_dir / "run" / "trigger_accounting.jsonl").is_file() and not (input_dir / "requests.csv").is_file():
                errors.append("raw_requests_missing")
            if not (input_dir / "stats.log").is_file() and not (input_dir / "telemetry.csv").is_file():
                missing.append("telemetry")
            if not (input_dir / "logs" / "alerts.jsonl").is_file():
                missing.append("alerts.jsonl")
            if not (input_dir / "soak_summary.json").is_file() and not (input_dir / "summary.json").is_file():
                missing.append("summary.json")
            note = "raw run dir verified (trace.csv + runtime_manifest + raw requests)" + (
                "; missing:" + ",".join(missing) if missing else "")
            if errors:
                return "raw", "INVALID_RAW:" + ",".join(errors), "; ".join(errors)
            return "raw", "VERIFIED_RAW", note
        return "diagnostic", "UNVERIFIED_DIAGNOSTIC", "single-directory diagnostic mode; READY/manifest/SHA256SUMS not verified"
    errors = []
    if not (input_dir / "READY").is_file():
        errors.append("READY_missing")
        ready = {}
    else:
        try:
            ready_raw = (input_dir / "READY").read_text(encoding="utf-8")
            if not ready_raw.strip():
                errors.append("READY_empty")
            ready = parse_ready(input_dir / "READY")
        except Exception as e:
            errors.append(f"READY_unreadable:{e}")
            ready = {}
    manifest = {}
    if not (input_dir / "manifest.json").is_file():
        errors.append("manifest_missing")
    else:
        try:
            manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"manifest_unreadable:{e}")
    if manifest:
        if manifest.get("run_id") != input_dir.name:
            errors.append("manifest_run_id_mismatch")
        if ready and ready.get("run_id") != input_dir.name:
            errors.append("ready_run_id_mismatch")
        csha = str(manifest.get("candidate_sha", ""))
        if not HEX40.fullmatch(csha):
            errors.append("candidate_sha_not_full40")
        bsha = str(manifest.get("base_sha", ""))
        if not HEX40.fullmatch(bsha):
            errors.append("base_sha_not_full40")
        mfiles = manifest.get("files")
        if not isinstance(mfiles, list) or not mfiles:
            errors.append("manifest_files_missing")
        if HEX40.fullmatch(csha):
            runs_decl = manifest.get("runs")
            if isinstance(runs_decl, list):
                for x in runs_decl:
                    sub = x.get("subdir") if isinstance(x, dict) else str(x)
                    if not sub:
                        continue
                    rm = input_dir / sub / "runtime_manifest.json"
                    if rm.is_file():
                        try:
                            rjm = json.loads(rm.read_text(encoding="utf-8"))
                            gc = str(rjm.get("git_commit", ""))
                            if gc != csha:
                                errors.append(f"run_git_commit_mismatch:{sub}")
                            if rjm.get("git_dirty") is True:
                                errors.append(f"run_git_dirty:{sub}")
                        except Exception as e:
                            errors.append(f"run_runtime_manifest_unreadable:{sub}:{e}")
    sums = {}
    if not (input_dir / "SHA256SUMS").is_file():
        errors.append("SHA256SUMS_missing")
    else:
        try:
            for line in (input_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    errors.append("SHA256SUMS_bad_line")
                    continue
                sums[parts[1].strip()] = parts[0].strip()
        except Exception as e:
            errors.append(f"SHA256SUMS_unreadable:{e}")
    if manifest and isinstance(manifest.get("files"), list):
        for fn in manifest["files"]:
            if fn not in sums:
                errors.append(f"manifest_file_not_in_sums:{fn}")
            if not (input_dir / fn).is_file():
                errors.append(f"manifest_file_missing:{fn}")
    for rel, digest in sorted(sums.items()):
        p = input_dir / rel
        if not p.is_file():
            errors.append(f"sum_file_missing:{rel}")
            continue
        if sha256_file(p) != digest:
            errors.append(f"sum_mismatch:{rel}")
    if errors:
        return "strict", "INVALID:" + ",".join(errors), "; ".join(errors)
    return "strict", "VERIFIED", f"READY/manifest/run_id/candidate_full_sha/files/SHA256SUMS verified ({len(sums)} entries)"


def frames_path(run_dir: Path):
    if (run_dir / "frames.csv").is_file():
        return run_dir / "frames.csv", False
    if (run_dir / "frames.csv.gz").is_file():
        return run_dir / "frames.csv.gz", True
    return None, False


def discover_runs(input_dir: Path):
    """Return list of (run_name, run_dir, missing_flag)."""
    manifest_p = input_dir / "manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            runs = m.get("runs")
            if isinstance(runs, list) and runs:
                out = []
                for x in runs:
                    sub = x.get("subdir") if isinstance(x, dict) else str(x)
                    if not sub:
                        continue
                    d = input_dir / sub
                    fp, _ = frames_path(d)
                    has_raw = (d / "trace.csv").is_file()
                    out.append((sub, d, (fp is None and not has_raw)))
                if out:
                    return out
        except Exception:
            pass
    fp, _ = frames_path(input_dir)
    if fp is not None or (input_dir / "trace.csv").is_file():
        return [(input_dir.name, input_dir, False)]
    out = []
    for d in sorted(input_dir.iterdir()):
        if d.is_dir():
            f, _ = frames_path(d)
            if f is not None or (d / "trace.csv").is_file():
                out.append((d.name, d, False))
    if out:
        return out
    return [(input_dir.name, input_dir, True)]


def _norm_frame(row, kind):
    def pf(k):
        return parse_float(row.get(k))
    return {
        "wall_ts_ms": pf("wall_ts_ms"),
        "event_ms": pf("event_ms"),
        "det_total_ms": pf("det_total_ms"),
        "det_action": (row.get("det_action") or "").strip() if kind else "",
        "roi_infers": pf("roi_infers"),
        "hi_infers": pf("hi_infers"),
        "hi_det_ms": pf("hi_det_ms"),
        "raw_events": pf("raw_events"),
        "filtered_events": pf("filtered_events"),
        "candidate_events": pf("candidate_events"),
        "triggered": pf("triggered"),
        "track_ms": pf("track_ms"),
        "frame_total_ms": pf("frame_total_ms"),
        "det_pre_ms": pf("det_pre_ms"),
        "det_infer_ms": pf("det_infer_ms"),
        "det_post_ms": pf("det_post_ms"),
        "decode_fails": pf("decode_fails"),
        "loop_boundary": pf("is_loop_boundary"),
    }


def open_normalized_frames(run_dir: Path):
    fp, is_gz = frames_path(run_dir)
    if fp is not None:
        opener = (lambda p: gzip.open(p, "rt", encoding="utf-8", newline="")) if is_gz else (
            lambda p: open(p, "r", encoding="utf-8", newline=""))
        with opener(fp) as f:
            rdr = csv.DictReader(f)
            fields = set(rdr.fieldnames or [])
        def gen():
            with opener(fp) as f:
                for row in csv.DictReader(f):
                    yield _norm_frame(row, "frames")
        return {"source": "frames.csv.gz" if is_gz else "frames.csv", "fields": fields, "kind": "frames"}, gen()
    tp = run_dir / "trace.csv"
    if tp.is_file():
        with open(tp, "r", encoding="utf-8", newline="") as f:
            rdr = csv.DictReader(f)
            fields = set(rdr.fieldnames or [])
        def gen2():
            with open(tp, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    yield _norm_frame(row, "trace")
        return {"source": "trace.csv", "fields": fields, "kind": "trace"}, gen2()
    return None, None


def _load_request_rows(run_dir: Path, run_name: str):
    req_p = run_dir / "requests.csv"
    if req_p.is_file():
        with open(req_p, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f)), "requests.csv"
    acct = run_dir / "run" / "trigger_accounting.jsonl"
    if acct.is_file():
        e2e_by_id = {}
        alerts_p = run_dir / "logs" / "alerts.jsonl"
        if alerts_p.is_file():
            for ln in alerts_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if rec.get("id") is not None:
                        e2e_by_id[int(rec["id"])] = rec.get("end_to_end_s")
                except Exception:
                    pass
        rows = []
        for ln in acct.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            stage = str(r.get("stage", ""))
            row = {
                "run_id": str(r.get("run_id", run_name)),
                "trigger_id": str(r.get("trigger_id", "")),
                "stage": stage,
                "ts_mono_ms": r.get("ts_mono_ms", ""),
                "replaced_by": r.get("replaced_by", ""),
                "attempt_id": r.get("attempt_id", 1),
                "end_to_end_s": "",
            }
            if stage in ("vlm_succeeded", "vlm_failed"):
                tid = int(r.get("trigger_id", -1))
                if tid in e2e_by_id and e2e_by_id[tid] is not None:
                    row["end_to_end_s"] = e2e_by_id[tid]
            rows.append(row)
        return rows, "run/trigger_accounting.jsonl"
    return None, "missing"


def _load_alerts(run_dir: Path):
    p = run_dir / "logs" / "alerts.jsonl"
    alerts = []
    if p.is_file():
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    alerts.append(json.loads(ln))
                except Exception:
                    pass
    return alerts


def load_telemetry(run_dir: Path):
    samples = []
    tel = run_dir / "telemetry.csv"
    if tel.is_file():
        with open(tel, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                samples.append({
                    "sample_idx": len(samples),
                    "ram_mib": parse_float(row.get("ram_mib")),
                    "swap_mib": parse_float(row.get("swap_mib")),
                    "power_w": parse_float(row.get("power_w")),
                    "cpu_temp_c": parse_float(row.get("cpu_temp_c")),
                    "gpu_temp_c": parse_float(row.get("gpu_temp_c")),
                    "gpu_freq_pct": parse_float(row.get("gpu_freq_pct")),
                    "cpu_load_pct": parse_float(row.get("cpu_load_pct")),
                })
        return samples, "telemetry.csv"
    st = run_dir / "stats.log"
    if st.is_file():
        for line in st.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            if not m:
                continue
            ram = float(m.group(1))
            sw = re.search(r"SWAP\s+(\d+)/(\d+)MB", line)
            pw = re.search(r"VDD_IN\s+(\d+)mW", line)
            ct = re.search(r"cpu@([0-9.]+)C", line)
            gt = re.search(r"gpu@([0-9.]+)C", line)
            gf = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            cpu = re.search(r"CPU\s+\[([^\]]+)\]", line)
            cpu_load = None
            if cpu:
                pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%@", cpu.group(1))]
                if pcts:
                    cpu_load = sum(pcts) / len(pcts)
            samples.append({
                "sample_idx": len(samples),
                "ram_mib": ram,
                "swap_mib": float(sw.group(1)) if sw else None,
                "power_w": float(pw.group(1)) / 1000.0 if pw else None,
                "cpu_temp_c": float(ct.group(1)) if ct else None,
                "gpu_temp_c": float(gt.group(1)) if gt else None,
                "gpu_freq_pct": float(gf.group(1)) if gf else None,
                "cpu_load_pct": cpu_load,
            })
        return samples, "stats.log"
    return [], "missing"


def _segments(samples, size=300):
    out = []
    for si in range(0, len(samples), size):
        chunk = samples[si:si + size]
        rams = [s["ram_mib"] for s in chunk if s.get("ram_mib") is not None]
        pows = [s["power_w"] for s in chunk if s.get("power_w") is not None]
        cts = [s["cpu_temp_c"] for s in chunk if s.get("cpu_temp_c") is not None]
        gts = [s["gpu_temp_c"] for s in chunk if s.get("gpu_temp_c") is not None]
        gfs = [s["gpu_freq_pct"] for s in chunk if s.get("gpu_freq_pct") is not None]
        out.append({
            "segment": si // size,
            "start_s": si,
            "end_s": si + len(chunk) - 1,
            "n": len(chunk),
            "ram_max_mib": max(rams) if rams else None,
            "ram_mean_mib": round(sum(rams) / len(rams), 2) if rams else None,
            "power_mean_w": round(sum(pows) / len(pows), 3) if pows else None,
            "cpu_temp_max_c": max(cts) if cts else None,
            "gpu_temp_max_c": max(gts) if gts else None,
            "gpu_freq_mean_pct": round(sum(gfs) / len(gfs), 2) if gfs else None,
            "gpu_freq_max_pct": max(gfs) if gfs else None,
        })
    return out


def analyze_run(run_name: str, run_dir: Path, missing_input: bool = False):
    notes = []
    if missing_input:
        return {"run_id": run_name, "parse_status": "MISSING_INPUT", "notes": "declared run missing frames.csv/frames.csv.gz/trace.csv"}
    meta_f, stream = open_normalized_frames(run_dir)
    if stream is None:
        return {"run_id": run_name, "parse_status": "MISSING_INPUT", "notes": "frames.csv/frames.csv.gz/trace.csv not found"}
    fields = meta_f["fields"]
    has_wall = "wall_ts_ms" in fields
    has_event = "event_ms" in fields
    has_det = "det_total_ms" in fields
    has_action = "det_action" in fields
    has_roi = "roi_infers" in fields
    total = 0
    steady_ts = []
    event_vals = []
    det_vals = []
    hi_det_vals = []
    track_vals = []
    frame_total_vals = []
    det_pre_vals = []
    det_infer_vals = []
    det_post_vals = []
    missing_event = 0
    det_action_counts = Counter()
    first_ts = None
    prev_ts = None
    ts_regressions = 0
    det_frame_count = 0
    full_infer_count = 0
    roi_infer_count = 0
    hi_infer_count = 0
    triggered_count = 0
    all_raw_events = 0.0
    all_filtered_events = 0.0
    all_candidate_events = 0.0
    steady_raw_events = 0.0
    steady_filtered_events = 0.0
    max_decode_fails = 0.0
    loop_boundaries = 0
    for r in stream:
        total += 1
        if r["raw_events"] is not None:
            all_raw_events += r["raw_events"]
        if r["filtered_events"] is not None:
            all_filtered_events += r["filtered_events"]
        if r["candidate_events"] is not None:
            all_candidate_events += r["candidate_events"]
        if r["triggered"] is not None:
            triggered_count += int(r["triggered"])
        if r["decode_fails"] is not None:
            max_decode_fails = max(max_decode_fails, r["decode_fails"])
        if r["loop_boundary"] is not None:
            loop_boundaries += int(r["loop_boundary"])
        ts = r["wall_ts_ms"] if has_wall else None
        if total <= WARMUP:
            if ts is not None:
                prev_ts = ts
            continue
        if ts is not None:
            if prev_ts is not None and ts < prev_ts:
                ts_regressions += 1
            prev_ts = ts
            if first_ts is None:
                first_ts = ts
            steady_ts.append(ts)
        if has_event:
            ev = r["event_ms"]
            if ev is None:
                missing_event += 1
            else:
                event_vals.append(ev)
        if r["raw_events"] is not None:
            steady_raw_events += r["raw_events"]
        if r["filtered_events"] is not None:
            steady_filtered_events += r["filtered_events"]
        dt = r["det_total_ms"] if has_det else None
        roi = r["roi_infers"] if has_roi else None
        action = (r["det_action"] or "").strip() if has_action else ""
        if action:
            det_action_counts[action] += 1
        is_real_det = dt is not None and dt > 0 and action.upper() not in ("CACHE", "SKIP", "NONE")
        is_roi = roi is not None and roi > 0
        if is_real_det or is_roi:
            det_frame_count += 1
        if is_real_det:
            det_vals.append(dt)
            if action.upper() != "ROI":
                full_infer_count += 1
        if r["hi_infers"] is not None and r["hi_infers"] > 0:
            hi_infer_count += int(r["hi_infers"])
            if r["hi_det_ms"] is not None and r["hi_det_ms"] > 0:
                hi_det_vals.append(r["hi_det_ms"])
        if has_roi and roi is not None and roi > 0:
            roi_infer_count += int(roi) if float(roi).is_integer() else roi
        if r["track_ms"] is not None:
            track_vals.append(r["track_ms"])
        if r["frame_total_ms"] is not None:
            frame_total_vals.append(r["frame_total_ms"])
        if r["det_pre_ms"] is not None:
            det_pre_vals.append(r["det_pre_ms"])
        if r["det_infer_ms"] is not None:
            det_infer_vals.append(r["det_infer_ms"])
        if r["det_post_ms"] is not None:
            det_post_vals.append(r["det_post_ms"])

    n_steady = len(steady_ts) if has_wall else max(0, total - WARMUP)
    complete_seconds = missing_seconds = ge30_seconds = None
    compliance_pct = below_pct = fps_fencepost = window_mean = None
    trailing_excluded = None
    sec_eq29 = sec_eq30 = sec_eq31 = sec_lt29 = None
    longest_low_run = None
    sec_histogram = None
    if has_wall and len(steady_ts) >= 2 and first_ts is not None:
        rel = [(t - first_ts) / 1000.0 for t in steady_ts]
        last_rel = rel[-1]
        if last_rel > 0:
            n_complete = int(math.floor(last_rel))
            if n_complete >= 1:
                bins = [0] * n_complete
                for x in rel:
                    k = int(math.floor(x))
                    if 0 <= k < n_complete:
                        bins[k] += 1
                complete_seconds = n_complete
                missing_seconds = sum(1 for c in bins if c == 0)
                ge30_seconds = sum(1 for c in bins if c >= 30)
                compliance_pct = 100.0 * ge30_seconds / n_complete
                below_pct = 100.0 - compliance_pct
                window_mean = statistics.fmean(bins)
                trailing_excluded = sum(1 for x in rel if int(math.floor(x)) >= n_complete)
                # Phase 4.8 G: per-second frame-count distribution for the pacing diagnosis.
                sec_eq29 = sum(1 for c in bins if c == 29)
                sec_eq30 = sum(1 for c in bins if c == 30)
                sec_eq31 = sum(1 for c in bins if c == 31)
                sec_lt29 = sum(1 for c in bins if c < 29)
                _run = _best = 0
                for c in bins:
                    if c < 30:
                        _run += 1
                        _best = max(_best, _run)
                    else:
                        _run = 0
                longest_low_run = _best
                sec_histogram = {str(k): int(v) for k, v in sorted(Counter(bins).items())}
            fps_fencepost = (len(steady_ts) - 1) / last_rel
        else:
            notes.append("non-positive steady duration; FPS/complete seconds N/A")
        if ts_regressions:
            notes.append(f"timestamp regressions={ts_regressions}")
    elif has_wall:
        notes.append("insufficient steady frames (<2); FPS/complete seconds N/A")
    else:
        notes.append("wall_ts_ms column missing; FPS/complete seconds N/A")

    event_p95 = pct_linear(event_vals, 95) if event_vals else None
    if has_event and not event_vals:
        notes.append("event_ms column present but no valid values; N/A")
    if not has_event:
        notes.append("event_ms column missing; N/A")
    if missing_event:
        notes.append(f"event_ms missing values={missing_event}")

    det_p95 = pct_linear(det_vals, 95) if det_vals else None
    if not has_det:
        notes.append("det_total_ms column missing; detection N/A")
    elif det_frame_count == 0:
        notes.append("no real detection calls; detection P95 N/A")
    roi_count_out = roi_infer_count if has_roi else NA
    total_infer_out = (full_infer_count + roi_infer_count) if has_roi else NA

    # requests reconciled by (run_id, trigger_id), attempt-aware
    trig_keys = trig_written_ok = trig_dup_write = trig_missing_write = None
    trig_missing_term = trig_multi_term = trig_dup_evidence = trig_missing_evidence = trig_dup_stage = None
    trig_success = trig_failed = trig_overwritten = trig_incomplete = trig_unique_terminal = None
    partition_valid = None
    vlm_p95 = None
    over3 = None
    http_request_count = retry_trigger_count = retry_recovered_count = first_attempt_success_count = None
    vlm_all_terminal_p95 = None
    req_rows, req_source = _load_request_rows(run_dir, run_name)
    if req_rows is not None:
        by_key = defaultdict(list)
        for row in req_rows:
            tid = (row.get("trigger_id") or "").strip()
            if not tid:
                continue
            rid = (row.get("run_id") or "").strip() or run_name
            by_key[(rid, tid)].append(row)
        trig_keys = len(by_key)
        written_ok = dup_write = missing_write = missing_term = multi_term = dup_evid = missing_evid = dup_stage = 0
        counts = Counter()
        e2e = []
        all_term_e2e = []
        http_requests = 0
        retry_ids = set()
        first_success = 0
        retry_recovered = 0
        for key, recs in by_key.items():
            stages = [(r.get("stage") or "").strip() for r in recs]
            attempts = []
            for r in recs:
                try:
                    attempts.append(int(parse_float(r.get("attempt_id")) or 1))
                except Exception:
                    attempts.append(1)
            w = stages.count("written")
            terms = [s for s in stages if s in TERMINAL_STAGES]
            evid = stages.count("evidence_written")
            if w == 1:
                written_ok += 1
            elif w > 1:
                dup_write += 1
            else:
                missing_write += 1
            if len(terms) == 1:
                counts[terms[0]] += 1
            elif len(terms) == 0:
                missing_term += 1
            else:
                multi_term += 1
            if evid > 1:
                dup_evid += 1
            elif evid == 0:
                missing_evid += 1
            sa = Counter(zip(stages, attempts))
            if any(v > 1 for v in sa.values()):
                dup_stage += 1
            http_attempts = [at for st, at in zip(stages, attempts) if st == "http_sent"]
            http_requests += len(http_attempts)
            if len(set(http_attempts)) >= 2:
                retry_ids.add(key)
            if len(terms) == 1 and terms[0] == "vlm_succeeded":
                if max(http_attempts) >= 2 if http_attempts else False:
                    retry_recovered += 1
                else:
                    first_success += 1
                for r in recs:
                    if (r.get("stage") or "").strip() == "vlm_succeeded":
                        v = parse_float(r.get("end_to_end_s"))
                        if v is not None:
                            e2e.append(v)
                        break
            if len(terms) == 1:
                for r in recs:
                    if (r.get("stage") or "").strip() in ("vlm_succeeded", "vlm_failed", "failed"):
                        v = parse_float(r.get("end_to_end_s"))
                        if v is not None:
                            all_term_e2e.append(v)
                        break
        trig_written_ok = written_ok
        trig_dup_write = dup_write
        trig_missing_write = missing_write
        trig_missing_term = missing_term
        trig_multi_term = multi_term
        trig_dup_evidence = dup_evid
        trig_missing_evidence = missing_evid
        trig_dup_stage = dup_stage
        trig_success = counts.get("vlm_succeeded", 0)
        trig_failed = counts.get("vlm_failed", 0) + counts.get("failed", 0)
        trig_overwritten = counts.get("overwritten", 0) + counts.get("dropped", 0)
        trig_incomplete = counts.get("incomplete", 0)
        trig_unique_terminal = sum(counts.values())
        partition_valid = (
            trig_keys > 0
            and written_ok == trig_keys
            and dup_write == 0
            and missing_write == 0
            and missing_term == 0
            and multi_term == 0
            and dup_evid == 0
            and dup_stage == 0
        )
        vlm_p95 = pct_linear(e2e, 95) if e2e else None
        over3 = sum(1 for x in e2e if x > 3.0) if e2e else None
        http_request_count = http_requests
        retry_trigger_count = len(retry_ids)
        retry_recovered_count = retry_recovered
        first_attempt_success_count = first_success
        vlm_all_terminal_p95 = pct_linear(all_term_e2e, 95) if all_term_e2e else None
    else:
        notes.append("requests.csv/run/trigger_accounting.jsonl missing; trigger N/A")

    tele_samples, tele_source = load_telemetry(run_dir)
    ram_mib_max = swap_mib_max = power_w_mean = cpu_temp_max_c = gpu_temp_max_c = None
    gpu_freq_mean_pct = gpu_freq_max_pct = cpu_load_mean_pct = None
    if tele_samples:
        rams = [s["ram_mib"] for s in tele_samples if s.get("ram_mib") is not None]
        swaps = [s["swap_mib"] for s in tele_samples if s.get("swap_mib") is not None]
        pows = [s["power_w"] for s in tele_samples if s.get("power_w") is not None]
        ctemps = [s["cpu_temp_c"] for s in tele_samples if s.get("cpu_temp_c") is not None]
        gtemps = [s["gpu_temp_c"] for s in tele_samples if s.get("gpu_temp_c") is not None]
        gfreqs = [s["gpu_freq_pct"] for s in tele_samples if s.get("gpu_freq_pct") is not None]
        cloads = [s["cpu_load_pct"] for s in tele_samples if s.get("cpu_load_pct") is not None]
        if rams:
            ram_mib_max = max(rams)
        if swaps:
            swap_mib_max = max(swaps)
        if pows:
            power_w_mean = statistics.fmean(pows)
        if ctemps:
            cpu_temp_max_c = max(ctemps)
        if gtemps:
            gpu_temp_max_c = max(gtemps)
        if gfreqs:
            gpu_freq_mean_pct = round(statistics.fmean(gfreqs), 2)
            gpu_freq_max_pct = max(gfreqs)
        if cloads:
            cpu_load_mean_pct = round(statistics.fmean(cloads), 2)
    else:
        notes.append("telemetry.csv/stats.log missing; RAM/swap/power/temp N/A")
    telemetry_samples = len(tele_samples)

    alerts = _load_alerts(run_dir)
    alert_error_count = None
    json_final_parse_failures = None
    if alerts or (run_dir / "logs" / "alerts.jsonl").is_file():
        alert_error_count = 0
        json_final_parse_failures = 0
        for rec in alerts:
            failed = rec.get("vlm_succeeded") is False or rec.get("level") == "error"
            if not failed:
                continue
            alert_error_count += 1
            alog = rec.get("attempt_log") or []
            errs = [str(a.get("error", "")) for a in alog if isinstance(a, dict) and not a.get("ok")]
            if any("json_parse_error" in e for e in errs) or "JSON 解析失败" in str(rec.get("description", "")) or "JSON 解析失败" in str(rec.get("text", "")):
                json_final_parse_failures += 1
    else:
        notes.append("logs/alerts.jsonl missing; error/JSON-failure counts N/A")

    summary = {}
    summary_p = run_dir / "summary.json"
    if not summary_p.is_file():
        summary_p = run_dir / "soak_summary.json"
    if summary_p.is_file():
        try:
            s = json.loads(summary_p.read_text(encoding="utf-8"))
            sw = s.get("steady_window_fps", {}) or {}
            ta = s.get("trigger_accounting", {}) or {}
            summary = {
                "summary_complete_seconds": sw.get("complete_seconds"),
                "summary_pct_below_30fps": sw.get("pct_seconds_below_30fps"),
                "summary_yolo_p95_ms": s.get("yolo_det_p95_ms"),
                "summary_vlm_p95_s": ta.get("vlm_e2e_p95_s"),
                "summary_criteria_passed": s.get("criteria_passed"),
                "program_exit_status": s.get("status") if s.get("status") is not None else s.get("script_status"),
                "summary_failure_reason": s.get("failure_reason", ""),
            }
        except Exception:
            notes.append("summary.json unreadable; summary fields N/A")
    else:
        notes.append("summary.json missing; summary fields N/A")

    runtime_manifest = {}
    rm_p = run_dir / "runtime_manifest.json"
    if rm_p.is_file():
        try:
            runtime_manifest = json.loads(rm_p.read_text(encoding="utf-8"))
        except Exception:
            notes.append("runtime_manifest.json unreadable")
    engine_name = runtime_manifest.get("engine_name")
    engine_sha256 = runtime_manifest.get("engine_sha256")
    engine_input_size = runtime_manifest.get("input_size")
    git_commit = runtime_manifest.get("git_commit")
    git_dirty = runtime_manifest.get("git_dirty")
    if engine_name is None:
        notes.append("runtime_manifest engine fields missing; engine hash/input N/A")

    core_ok = (fps_fencepost is not None and complete_seconds is not None and event_p95 is not None
               and det_p95 is not None and partition_valid is not None)
    parse_status = "OK" if core_ok else "PARTIAL"
    event_pass_rate = (100.0 * all_filtered_events / all_raw_events) if all_raw_events > 0 else NA
    event_pass_rate_steady = (100.0 * steady_filtered_events / steady_raw_events) if steady_raw_events > 0 else NA
    skip_rate = (100.0 * (total - det_frame_count) / total) if total > 0 else NA
    yolo_ratio = (100.0 * (full_infer_count + roi_infer_count) / total) if total > 0 else NA
    row = {
        "run_id": run_name,
        "parse_status": parse_status,
        "total_frames": total,
        "steady_frames": n_steady,
        "complete_seconds": complete_seconds if complete_seconds is not None else NA,
        "missing_seconds": missing_seconds if missing_seconds is not None else NA,
        "ge30_seconds": ge30_seconds if ge30_seconds is not None else NA,
        "complete_second_ge30_pct": compliance_pct if compliance_pct is not None else NA,
        "pct_below_30fps": below_pct if below_pct is not None else NA,
        "fps_fencepost": fps_fencepost if fps_fencepost is not None else NA,
        "fps_window_mean": window_mean if window_mean is not None else NA,
        "sec_count_eq29": sec_eq29 if sec_eq29 is not None else NA,
        "sec_count_eq30": sec_eq30 if sec_eq30 is not None else NA,
        "sec_count_eq31": sec_eq31 if sec_eq31 is not None else NA,
        "sec_count_lt29": sec_lt29 if sec_lt29 is not None else NA,
        "longest_consecutive_below30_seconds": longest_low_run if longest_low_run is not None else NA,
        "sec_frame_count_histogram": json.dumps(sec_histogram, ensure_ascii=False) if sec_histogram is not None else NA,
        "event_p95_ms": event_p95 if event_p95 is not None else NA,
        "detection_frame_count": det_frame_count,
        "full_frame_infer_count": full_infer_count,
        "roi_infer_count": roi_count_out,
        "total_infer_count": total_infer_out,
        "detection_p95_ms": det_p95 if det_p95 is not None else NA,
        "vlm_e2e_p95_s": vlm_p95 if vlm_p95 is not None else NA,
        "vlm_over_3s_count": over3 if over3 is not None else NA,
        "trigger_unique_ids": trig_keys if trig_keys is not None else NA,
        "trigger_written_ok_ids": trig_written_ok if trig_written_ok is not None else NA,
        "trigger_duplicate_write_count": trig_dup_write if trig_dup_write is not None else NA,
        "trigger_missing_write_count": trig_missing_write if trig_missing_write is not None else NA,
        "trigger_missing_terminal_count": trig_missing_term if trig_missing_term is not None else NA,
        "trigger_multi_terminal_count": trig_multi_term if trig_multi_term is not None else NA,
        "trigger_duplicate_evidence_count": trig_dup_evidence if trig_dup_evidence is not None else NA,
        "trigger_missing_evidence_count": trig_missing_evidence if trig_missing_evidence is not None else NA,
        "trigger_duplicate_stage_count": trig_dup_stage if trig_dup_stage is not None else NA,
        "trigger_success_count": trig_success if trig_success is not None else NA,
        "trigger_failed_count": trig_failed if trig_failed is not None else NA,
        "trigger_overwritten_count": trig_overwritten if trig_overwritten is not None else NA,
        "trigger_incomplete_count": trig_incomplete if trig_incomplete is not None else NA,
        "trigger_unique_terminal_per_id": trig_unique_terminal if trig_unique_terminal is not None else NA,
        "partition_valid": partition_valid if partition_valid is not None else NA,
        "summary_complete_seconds": summary.get("summary_complete_seconds", NA) if summary else NA,
        "summary_pct_below_30fps": summary.get("summary_pct_below_30fps", NA) if summary else NA,
        "summary_yolo_p95_ms": summary.get("summary_yolo_p95_ms", NA) if summary else NA,
        "summary_vlm_p95_s": summary.get("summary_vlm_p95_s", NA) if summary else NA,
        "summary_criteria_passed": summary.get("summary_criteria_passed", NA) if summary else NA,
        "program_exit_status": summary.get("program_exit_status", NA) if summary else NA,
        "telemetry_samples": telemetry_samples,
        "ram_mib_max": ram_mib_max if ram_mib_max is not None else NA,
        "swap_mib_max": swap_mib_max if swap_mib_max is not None else NA,
        "power_w_mean": power_w_mean if power_w_mean is not None else NA,
        "cpu_temp_max_c": cpu_temp_max_c if cpu_temp_max_c is not None else NA,
        "gpu_temp_max_c": gpu_temp_max_c if gpu_temp_max_c is not None else NA,
        "notes": "; ".join(notes),
        # ---- Phase 4.8 extended observability (append-only) ----
        "event_raw_total": all_raw_events,
        "event_filtered_total": all_filtered_events,
        "event_candidate_total": all_candidate_events,
        "event_pass_rate_pct": event_pass_rate,
        "event_raw_steady": steady_raw_events,
        "event_filtered_steady": steady_filtered_events,
        "event_pass_rate_steady_pct": event_pass_rate_steady,
        "trigger_event_count": triggered_count,
        "trigger_source": req_source,
        "http_request_count": http_request_count if http_request_count is not None else NA,
        "retry_trigger_count": retry_trigger_count if retry_trigger_count is not None else NA,
        "retry_recovered_count": retry_recovered_count if retry_recovered_count is not None else NA,
        "first_attempt_success_count": first_attempt_success_count if first_attempt_success_count is not None else NA,
        "vlm_all_terminal_p95_s": vlm_all_terminal_p95 if vlm_all_terminal_p95 is not None else NA,
        "vlm_error_alert_count": alert_error_count if alert_error_count is not None else NA,
        "json_final_parse_failure_count": json_final_parse_failures if json_final_parse_failures is not None else NA,
        "yolo_full_infer_count": full_infer_count,
        "yolo_roi_infer_count": roi_infer_count if has_roi else NA,
        "yolo_hi_infer_count": hi_infer_count if "hi_infers" in fields else NA,
        "yolo_call_ratio_pct": yolo_ratio,
        "yolo_skip_rate_pct": skip_rate,
        "engine_name": engine_name if engine_name is not None else NA,
        "engine_sha256": engine_sha256 if engine_sha256 is not None else NA,
        "engine_input_size": engine_input_size if engine_input_size is not None else NA,
        "run_git_commit": git_commit if git_commit is not None else NA,
        "run_git_dirty": git_dirty if git_dirty is not None else NA,
        "gpu_freq_mean_pct": gpu_freq_mean_pct if gpu_freq_mean_pct is not None else NA,
        "gpu_freq_max_pct": gpu_freq_max_pct if gpu_freq_max_pct is not None else NA,
        "cpu_load_mean_pct": cpu_load_mean_pct if cpu_load_mean_pct is not None else NA,
        "track_p95_ms": round(pct_linear(track_vals, 95), 4) if track_vals else NA,
        "frame_total_p95_ms": round(pct_linear(frame_total_vals, 95), 4) if frame_total_vals else NA,
        "det_pre_mean_ms": round(statistics.fmean(det_pre_vals), 4) if det_pre_vals else NA,
        "det_infer_mean_ms": round(statistics.fmean(det_infer_vals), 4) if det_infer_vals else NA,
        "det_post_mean_ms": round(statistics.fmean(det_post_vals), 4) if det_post_vals else NA,
        "hi_det_p95_ms": round(pct_linear(hi_det_vals, 95), 4) if hi_det_vals else NA,
        "decode_fails": int(max_decode_fails),
        "loop_boundary_count": loop_boundaries,
    }
    detail = {
        "run_id": run_name,
        "frame_source": meta_f["source"],
        "request_source": req_source,
        "telemetry_source": tele_source,
        "five_min_segments": _segments(tele_samples, 300),
        "module_timings": {
            "event_ms": {"p50": pct_linear(event_vals, 50), "p95": event_p95, "p99": pct_linear(event_vals, 99)},
            "det_total_ms": {"p50": pct_linear(det_vals, 50), "p95": det_p95, "p99": pct_linear(det_vals, 99), "n": len(det_vals)},
            "hi_det_ms": {"p50": pct_linear(hi_det_vals, 50), "p95": pct_linear(hi_det_vals, 95), "n": len(hi_det_vals)},
            "track_ms": {"p50": pct_linear(track_vals, 50), "p95": pct_linear(track_vals, 95)},
            "frame_total_ms": {"p50": pct_linear(frame_total_vals, 50), "p95": pct_linear(frame_total_vals, 95)},
            "det_stage_mean_ms": {
                "pre": round(statistics.fmean(det_pre_vals), 4) if det_pre_vals else None,
                "infer": round(statistics.fmean(det_infer_vals), 4) if det_infer_vals else None,
                "post": round(statistics.fmean(det_post_vals), 4) if det_post_vals else None,
            },
            "vlm_success_e2e_s": {"p50": pct_linear(e2e, 50) if trig_keys is not None else None,
                                  "p95": vlm_p95},
            "note": "telemetry RAM/GPU/power are whole-device; never attribute them to one module",
        },
        "engine": {
            "name": engine_name, "sha256": engine_sha256, "input_size": engine_input_size,
            "path": runtime_manifest.get("engine_path"), "git_commit": git_commit, "git_dirty": git_dirty,
        },
    }
    row["_detail"] = detail
    return row


FIELDS = [
    "run_id", "handoff_mode", "evidence_status", "parse_status", "total_frames", "steady_frames",
    "complete_seconds", "missing_seconds", "ge30_seconds", "complete_second_ge30_pct", "pct_below_30fps",
    "fps_fencepost", "fps_window_mean", "sec_count_eq29", "sec_count_eq30", "sec_count_eq31",
    "sec_count_lt29", "longest_consecutive_below30_seconds", "sec_frame_count_histogram",
    "event_p95_ms", "detection_frame_count", "full_frame_infer_count",
    "roi_infer_count", "total_infer_count", "detection_p95_ms", "vlm_e2e_p95_s", "vlm_over_3s_count",
    "trigger_unique_ids", "trigger_written_ok_ids", "trigger_duplicate_write_count", "trigger_missing_write_count",
    "trigger_missing_terminal_count", "trigger_multi_terminal_count", "trigger_duplicate_evidence_count",
    "trigger_missing_evidence_count", "trigger_duplicate_stage_count", "trigger_success_count",
    "trigger_failed_count", "trigger_overwritten_count", "trigger_incomplete_count",
    "trigger_unique_terminal_per_id", "partition_valid", "summary_complete_seconds", "summary_pct_below_30fps",
    "summary_yolo_p95_ms", "summary_vlm_p95_s", "summary_criteria_passed", "program_exit_status",
    "telemetry_samples", "ram_mib_max", "swap_mib_max", "power_w_mean", "cpu_temp_max_c", "gpu_temp_max_c",
    "request_success_rate", "performance_criteria_passed",
    "criteria_fps_ge_30", "criteria_sec_ge_30_ge_95pct", "criteria_event_p95_le_5ms",
    "criteria_det_p95_le_20ms", "criteria_vlm_p95_le_3s",
    "criteria_ram_le_5632mib", "criteria_partition_valid", "criteria_passed", "notes",
    # Phase 4.8 extended fields
    "event_raw_total", "event_filtered_total", "event_candidate_total", "event_pass_rate_pct",
    "event_raw_steady", "event_filtered_steady", "event_pass_rate_steady_pct", "trigger_event_count",
    "trigger_source", "http_request_count", "retry_trigger_count", "retry_recovered_count",
    "first_attempt_success_count", "vlm_all_terminal_p95_s", "vlm_error_alert_count",
    "json_final_parse_failure_count", "yolo_full_infer_count", "yolo_roi_infer_count", "yolo_hi_infer_count",
    "yolo_call_ratio_pct", "yolo_skip_rate_pct", "engine_name", "engine_sha256", "engine_input_size",
    "run_git_commit", "run_git_dirty", "gpu_freq_mean_pct", "gpu_freq_max_pct", "cpu_load_mean_pct",
    "track_p95_ms", "frame_total_p95_ms", "det_pre_mean_ms", "det_infer_mean_ms", "det_post_mean_ms",
    "hi_det_p95_ms", "decode_fails", "loop_boundary_count",
    "criteria_success_rate_ge_99_9pct", "criteria_json_final_failures_eq_0",
    "criteria_program_exit_ok", "reliability_criteria_passed", "all_criteria_passed",
]


def _crit_bool(val, cond):
    return NA if val in (None, NA) else bool(cond(val))


def finalize_row(row, handoff_mode, evidence_status, evidence_note):
    row["handoff_mode"] = handoff_mode
    row["evidence_status"] = evidence_status
    if row.get("parse_status") == "MISSING_INPUT":
        for k in FIELDS:
            row.setdefault(k, NA)
        row["parse_status"] = "MISSING_INPUT"
        row["notes"] = (row.get("notes", "") + "; " + evidence_note).strip("; ")
        return row
    fps = parse_float(row.get("fps_fencepost"))
    comp = parse_float(row.get("complete_second_ge30_pct"))
    ev = parse_float(row.get("event_p95_ms"))
    det = parse_float(row.get("detection_p95_ms"))
    vlm = parse_float(row.get("vlm_e2e_p95_s"))
    ram = parse_float(row.get("ram_mib_max"))
    row["criteria_fps_ge_30"] = _crit_bool(fps, lambda v: v >= 30.0)
    row["criteria_sec_ge_30_ge_95pct"] = _crit_bool(comp, lambda v: v >= 95.0)
    row["criteria_event_p95_le_5ms"] = _crit_bool(ev, lambda v: v <= 5.0)
    row["criteria_det_p95_le_20ms"] = _crit_bool(det, lambda v: v <= 20.0)
    row["criteria_vlm_p95_le_3s"] = _crit_bool(vlm, lambda v: v <= 3.0)
    row["criteria_ram_le_5632mib"] = _crit_bool(ram, lambda v: v <= 5632.0)
    pv = row.get("partition_valid")
    row["criteria_partition_valid"] = pv if pv in (True, False) else NA
    tk = parse_float(row.get("trigger_unique_ids"))
    ts_ok = parse_float(row.get("trigger_success_count"))
    row["request_success_rate"] = (100.0 * ts_ok / tk) if (tk and ts_ok is not None and tk > 0) else NA
    perf_flags = [row["criteria_fps_ge_30"], row["criteria_sec_ge_30_ge_95pct"], row["criteria_event_p95_le_5ms"],
                  row["criteria_det_p95_le_20ms"], row["criteria_vlm_p95_le_3s"], row["criteria_ram_le_5632mib"]]
    if any(c is False for c in perf_flags):
        perf = False
    elif any(c == NA for c in perf_flags):
        perf = NA
    else:
        perf = True
    row["performance_criteria_passed"] = perf
    if perf is False or row["criteria_partition_valid"] is False:
        passed = False
    elif perf == NA or row["criteria_partition_valid"] == NA:
        passed = NA
    elif evidence_status not in ("VERIFIED", "VERIFIED_RAW"):
        passed = NA
    else:
        passed = True
    row["criteria_passed"] = passed

    # reliability criteria (two-hour reliability target)
    row["criteria_success_rate_ge_99_9pct"] = _crit_bool(row.get("request_success_rate"), lambda v: v >= 99.9)
    jf = parse_float(row.get("json_final_parse_failure_count"))
    row["criteria_json_final_failures_eq_0"] = _crit_bool(jf, lambda v: v == 0)
    pe = row.get("program_exit_status")
    row["criteria_program_exit_ok"] = _crit_bool(pe if pe not in (None, NA, "") else NA, lambda v: str(v).upper() in ("PASS", "OK"))
    rel_flags = [row["criteria_success_rate_ge_99_9pct"], row["criteria_json_final_failures_eq_0"], row["criteria_program_exit_ok"]]
    if any(c is False for c in rel_flags):
        rel = False
    elif any(c == NA for c in rel_flags):
        rel = NA
    else:
        rel = True
    row["reliability_criteria_passed"] = rel
    if passed is False or rel is False:
        overall = False
    elif passed is True and rel is True:
        overall = True
    else:
        overall = NA
    row["all_criteria_passed"] = overall

    note = f"evidence={evidence_status}"
    if row.get("summary_criteria_passed") != NA:
        note += f"; summary_criteria_passed={row.get('summary_criteria_passed')} (not used for independent decision)"
    if row["criteria_ram_le_5632mib"] == NA:
        note += "; telemetry RAM missing (N/A, cannot pass)"
    if row["criteria_event_p95_le_5ms"] == NA:
        note += "; event_ms missing (N/A, cannot pass)"
    row["notes"] = (row.get("notes", "") + "; " + note + ("; " + evidence_note if evidence_note else "")).strip("; ")
    return row


def run_check(input_dir: Path, out_path: Path, json_detail_path: Path = None):
    handoff_mode, evidence_status, evidence_note = verify_handoff(input_dir)
    runs = discover_runs(input_dir)
    rows = []
    details = []
    for name, d, missing in runs:
        r = analyze_run(name, d, missing)
        if isinstance(r, dict) and "_detail" in r:
            details.append(r.pop("_detail"))
        rows.append(finalize_row(r, handoff_mode, evidence_status, evidence_note))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, NA) for k in FIELDS})
    if json_detail_path is not None:
        payload = {
            "input_dir": str(input_dir),
            "handoff_mode": handoff_mode,
            "evidence_status": evidence_status,
            "evidence_note": evidence_note,
            "runs": [{k: (r.get(k, NA)) for k in FIELDS} for r in rows],
            "details": details,
        }
        Path(json_detail_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, handoff_mode, evidence_status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="READY batch directory, single exported run, or raw run directory")
    ap.add_argument("--out", default="recheck.csv", help="output CSV path")
    ap.add_argument("--json-out", default="", help="optional detailed JSON output path")
    args = ap.parse_args()
    jp = Path(args.json_out) if args.json_out else Path(args.out).with_suffix(".json")
    rows, mode, ev = run_check(Path(args.input_dir), Path(args.out), jp)
    print(f"input={args.input_dir} mode={mode} evidence_status={ev} runs={len(rows)}")
    for r in rows:
        print(f"{r['run_id']}: parse={r['parse_status']} evidence={r['evidence_status']} complete_seconds={r['complete_seconds']} "
              f"ge30_pct={r['complete_second_ge30_pct']} fps={r['fps_fencepost']} event_p95={r['event_p95_ms']} "
              f"det_p95={r['detection_p95_ms']} vlm_p95={r['vlm_e2e_p95_s']} partition={r['partition_valid']} criteria={r['criteria_passed']} "
              f"all={r['all_criteria_passed']}")


if __name__ == "__main__":
    main()
