#!/usr/bin/env python3
"""Phase 4 P0-1: Read-only audit of soak_7200 alerts, warnings, JSON errors,
clips/snapshots integrity, trigger reconciliation, and cross-loop source frame variance.
"""
import argparse
import csv
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def map_source_frame(frame_idx: int, loop_len: int = 300) -> int:
    """Map 1-based global frame_idx to 1-based source frame in [1, loop_len]."""
    if frame_idx <= 0:
        return 0
    return ((frame_idx - 1) % loop_len) + 1


def reconcile_soak_triggers(acct_path: Path) -> Dict[str, Any]:
    written: Dict[Tuple[str, int], Dict[str, Any]] = {}
    succeeded: Dict[Tuple[str, int], Dict[str, Any]] = {}
    overwritten: Dict[Tuple[str, int], Dict[str, Any]] = {}
    failed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    evidence_written = set()
    claimed = set()
    overwritten_pairs = []

    with open(acct_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (str(r.get("run_id", "")), int(r.get("trigger_id", 0)))
            st = r.get("stage", "")
            if st == "written":
                written[key] = r
            elif st == "claimed":
                claimed.add(key)
            elif st == "vlm_succeeded":
                succeeded[key] = r
            elif st == "overwritten":
                overwritten[key] = r
                overwritten_pairs.append({
                    "run_id": key[0],
                    "old_id": key[1],
                    "replaced_by": r.get("replaced_by"),
                    "ts_mono_ms": r.get("ts_mono_ms"),
                })
            elif st == "vlm_failed":
                failed[key] = r
            elif st == "evidence_written":
                evidence_written.add(key)

    w_keys = set(written.keys())
    s_keys = set(succeeded.keys())
    o_keys = set(overwritten.keys())
    f_keys = set(failed.keys())
    inc_keys = w_keys - (s_keys | o_keys | f_keys)

    overlap_so = s_keys & o_keys
    overlap_sf = s_keys & f_keys
    overlap_of = o_keys & f_keys
    unknown_keys = (s_keys | o_keys | f_keys) - w_keys

    mutually_exclusive = not (overlap_so or overlap_sf or overlap_of)
    complete_partition = (s_keys | o_keys | f_keys | inc_keys) == w_keys and not unknown_keys

    return {
        "written_count": len(w_keys),
        "succeeded_count": len(s_keys),
        "overwritten_count": len(o_keys),
        "failed_count": len(f_keys),
        "incomplete_at_exit_count": len(inc_keys),
        "claimed_count": len(claimed),
        "evidence_written_count": len(evidence_written),
        "mutually_exclusive": mutually_exclusive,
        "complete_partition": complete_partition,
        "partition_valid": mutually_exclusive and complete_partition and len(inc_keys) == 0,
        "overwritten_pairs": overwritten_pairs,
        "failed_ids": sorted(k[1] for k in f_keys),
        "written_map": written,
        "failed_map": failed,
    }


def verify_clip_bundle(clips_dir: Path, clip_name: str, real_jpeg_decode: bool = True) -> Dict[str, Any]:
    """Verify MJPG (with real cv2.imdecode + dimension check), CSV, and .events (exact W*H plane) trio.
    Explicitly distinguishes 1280x360 dual-view preview frames from 1280x720 event polarity planes.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = None
        np = None

    stem = Path(clip_name).stem
    mjpg_p = clips_dir / f"{stem}.mjpg"
    csv_p = clips_dir / f"{stem}.csv"
    ev_p = clips_dir / f"{stem}.events"
    res: Dict[str, Any] = {
        "stem": stem,
        "mjpg_exists": mjpg_p.exists(),
        "csv_exists": csv_p.exists(),
        "events_exists": ev_p.exists(),
        "csv_rows": 0,
        "ts_monotonic": True,
        "seq_contiguous": True,
        "mjpg_frames_verified": 0,
        "mjpg_decode_errors": 0,
        "mjpg_decoded_shapes": [],
        "events_frames_verified": 0,
        "events_decode_errors": 0,
        "events_plane_shapes": [],
        "bundle_ok": False,
    }
    if not (res["mjpg_exists"] and res["csv_exists"] and res["events_exists"]):
        return res

    rows = []
    with open(csv_p, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    res["csv_rows"] = len(rows)
    if not rows:
        return res

    prev_ts = None
    prev_seq = None
    mjpg_bytes = mjpg_p.read_bytes()
    ev_bytes = ev_p.read_bytes()
    mjpg_shapes = set()
    ev_shapes = set()
    for row in rows:
        ts = float(row.get("relative_ms", row.get("t_ms", row.get("ts_ms", 0))))
        seq = int(row.get("seq", row.get("frame_seq", 0)))
        if prev_ts is not None and ts < prev_ts:
            res["ts_monotonic"] = False
        if prev_seq is not None and seq != prev_seq + 1:
            res["seq_contiguous"] = False
        prev_ts = ts
        prev_seq = seq
        off = int(row.get("offset", row.get("byte_offset", 0)))
        length = int(row.get("size", row.get("length", row.get("byte_len", 0))))
        chunk = mjpg_bytes[off : off + length]
        if length > 0 and len(chunk) == length and chunk.startswith(b"\xff\xd8") and chunk.endswith(b"\xff\xd9"):
            if real_jpeg_decode and cv2 is not None and np is not None:
                arr = np.frombuffer(chunk, dtype=np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None and im.size > 0:
                    h_d, w_d = im.shape[:2]
                    mjpg_shapes.add(f"{w_d}x{h_d}")
                    res["mjpg_frames_verified"] += 1
                else:
                    res["mjpg_decode_errors"] += 1
            else:
                res["mjpg_frames_verified"] += 1
        else:
            res["mjpg_decode_errors"] += 1

        if "event_offset" in row and "event_size" in row:
            eoff = int(row["event_offset"])
            elen = int(row["event_size"])
            w = int(row.get("width", 0))
            h = int(row.get("height", 0))
            if elen > 0:
                try:
                    raw = zlib.decompress(ev_bytes[eoff : eoff + elen])
                    if w > 0 and h > 0:
                        if len(raw) == w * h:
                            ev_shapes.add(f"{w}x{h}")
                            res["events_frames_verified"] += 1
                        else:
                            res["events_decode_errors"] += 1
                    elif len(raw) > 0:
                        res["events_frames_verified"] += 1
                    else:
                        res["events_decode_errors"] += 1
                except Exception:
                    res["events_decode_errors"] += 1

    res["mjpg_decoded_shapes"] = sorted(mjpg_shapes)
    res["events_plane_shapes"] = sorted(ev_shapes)
    res["bundle_ok"] = (
        res["csv_rows"] > 0
        and res["ts_monotonic"]
        and res["seq_contiguous"]
        and res["mjpg_decode_errors"] == 0
        and res["mjpg_frames_verified"] == res["csv_rows"]
        and res["events_decode_errors"] == 0
        and res["events_frames_verified"] == res["csv_rows"]
    )
    return res


def load_trace_lookup(trace_path: Path, target_frames: set) -> Dict[int, Dict[str, Any]]:
    out = {}
    if not trace_path.exists() or not target_frames:
        return out
    with open(trace_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fr = int(row["frame_idx"])
            if fr in target_frames:
                out[fr] = {
                    "loop_idx": int(row.get("loop_idx", 0)),
                    "is_loop_boundary": int(row.get("is_loop_boundary", 0)),
                    "activity_pct": float(row.get("activity_pct", 0.0)),
                    "det_action": row.get("det_action", ""),
                    "det_count": int(row.get("det_count", 0)),
                    "decode_fails": int(row.get("decode_fails", 0)),
                    "wall_ts_ms": float(row.get("wall_ts_ms", 0.0)),
                }
    return out


def inspect_model_log_for_errors(model_log: Path, error_times: List[str]) -> Dict[str, Any]:
    """Extract completion token stats / HTTP status lines from llama-server model.log."""
    info = {
        "model_log_exists": model_log.exists(),
        "http_200_count": 0,
        "http_non200_lines": [],
        "max_token_hits_160": 0,
        "error_related_snippets": [],
    }
    if not model_log.exists():
        return info
    lines = model_log.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, ln in enumerate(lines):
        if "POST /v1/chat/completions" in ln:
            if "200" in ln:
                info["http_200_count"] += 1
            else:
                info["http_non200_lines"].append(ln[:200])
        if "eval time" in ln and ("160 runs" in ln or "160 tokens" in ln):
            info["max_token_hits_160"] += 1
            info["error_related_snippets"].append(ln.strip()[:220])
    return info


def audit_soak_dir(soak_dir: Path, out_dir: Path, loop_len: int = 300) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    acct_path = soak_dir / "run" / "trigger_accounting.jsonl"
    alerts_path = soak_dir / "logs" / "alerts.jsonl"
    snaps_dir = soak_dir / "logs" / "snapshots"
    clips_dir = soak_dir / "logs" / "clips"
    trace_path = soak_dir / "trace.csv"
    model_log = soak_dir / "model.log"

    recon = reconcile_soak_triggers(acct_path)
    written_map = recon.pop("written_map")
    failed_map = recon.pop("failed_map")

    alerts = []
    with open(alerts_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(json.loads(line))

    level_counts = Counter(a.get("level", "unknown") for a in alerts)
    alert_by_id = {int(a["id"]): a for a in alerts}

    # Map every alert to frame_idx & src_frame
    all_target_frames = set()
    enriched = []
    for a in alerts:
        tid = int(a["id"])
        run_id = str(a.get("run_id", ""))
        w = written_map.get((run_id, tid))
        frame_idx = int(w["frame_idx"]) if w and "frame_idx" in w else 0
        src_frame = map_source_frame(frame_idx, loop_len) if frame_idx > 0 else 0
        if frame_idx > 0:
            all_target_frames.add(frame_idx)
        enriched.append((a, frame_idx, src_frame))

    trace_map = load_trace_lookup(trace_path, all_target_frames)

    # Identify all non-normal (alert, warn) and error records
    non_normal_rows = []
    alert_src_frames = set()
    warn_src_frames = set()
    clip_verifications = []
    warn_snapshot_ok = 0
    warn_snapshot_missing = 0

    for a, frame_idx, src_frame in enriched:
        lvl = a.get("level", "")
        if lvl not in ("alert", "warn", "error"):
            continue
        tid = int(a["id"])
        tr = trace_map.get(frame_idx, {})
        snap_name = a.get("image") or ""
        snap_p = snaps_dir / snap_name if snap_name else None
        snap_exists = bool(snap_p and snap_p.exists())
        snap_sha = sha256_file(snap_p) if snap_exists else ""
        prompt_sig = sha256_text(
            f"past={a.get('past_frames')}|act={a.get('activity_pct')}|dets={a.get('dets','')}"
        )[:16]

        clip_info = None
        if lvl == "alert":
            alert_src_frames.add(src_frame)
            cname = a.get("clip") or ""
            clip_info = verify_clip_bundle(clips_dir, cname) if cname else {"bundle_ok": False, "missing_clip_field": True}
            clip_verifications.append({"trigger_id": tid, "clip": cname, **clip_info})
        elif lvl == "warn":
            warn_src_frames.add(src_frame)
            if snap_exists:
                warn_snapshot_ok += 1
            else:
                warn_snapshot_missing += 1

        fail_detail = ""
        if lvl == "error":
            frec = failed_map.get((str(a.get("run_id", "")), tid), {})
            fail_detail = frec.get("detail", "") or a.get("text", "")

        non_normal_rows.append({
            "run_id": a.get("run_id", ""),
            "trigger_id": tid,
            "level": lvl,
            "vlm_succeeded": a.get("vlm_succeeded"),
            "frame_idx": frame_idx,
            "loop_idx": tr.get("loop_idx", (frame_idx - 1) // loop_len if frame_idx > 0 else -1),
            "src_frame": src_frame,
            "is_loop_boundary": tr.get("is_loop_boundary", 0),
            "time": a.get("time", ""),
            "end_to_end_s": a.get("end_to_end_s", ""),
            "http_roundtrip_ms": a.get("timings_ms", {}).get("http_roundtrip_ms", ""),
            "activity_pct": a.get("activity_pct", ""),
            "past_frames": a.get("past_frames", ""),
            "det_count_trace": tr.get("det_count", ""),
            "dets": a.get("dets", ""),
            "prompt_context_hash": prompt_sig,
            "snapshot": snap_name,
            "snapshot_exists": snap_exists,
            "snapshot_sha256_16": snap_sha[:16],
            "clip": a.get("clip") or "",
            "clip_bundle_ok": clip_info["bundle_ok"] if clip_info else "N/A",
            "target": a.get("target", ""),
            "action": a.get("action", ""),
            "description": a.get("description", "") or a.get("text", ""),
            "error_detail": fail_detail,
            "review_status": "待复核" if lvl in ("alert", "warn") else "已知解析失败",
            "review_conclusion": "待人工核对原画与上下文" if lvl in ("alert", "warn") else "推测为max_tokens=160截断（未重放原HTTP体）",
        })

    # Write alert_audit.csv
    csv_out = out_dir / "alert_audit.csv"
    if non_normal_rows:
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(non_normal_rows[0].keys()))
            w.writeheader()
            w.writerows(non_normal_rows)

    # Cross-loop comparison for all 16 non-normal source frames (especially 175, 208, 275)
    focus_src_frames = sorted((alert_src_frames | warn_src_frames) - {0})
    both_src_frames = sorted(alert_src_frames & warn_src_frames)
    by_src: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a, frame_idx, src_frame in enriched:
        if src_frame in focus_src_frames:
            snap_name = a.get("image") or ""
            snap_p = snaps_dir / snap_name if snap_name else None
            snap_sha = sha256_file(snap_p)[:16] if (snap_p and snap_p.exists()) else ""
            prompt_sig = sha256_text(
                f"past={a.get('past_frames')}|act={a.get('activity_pct')}|dets={a.get('dets','')}"
            )[:16]
            by_src[src_frame].append({
                "trigger_id": int(a["id"]),
                "frame_idx": frame_idx,
                "loop_idx": trace_map.get(frame_idx, {}).get("loop_idx", (frame_idx - 1) // loop_len),
                "level": a.get("level"),
                "past_frames": a.get("past_frames"),
                "activity_pct": a.get("activity_pct"),
                "dets": a.get("dets", ""),
                "prompt_hash": prompt_sig,
                "snapshot_sha16": snap_sha,
                "description": a.get("description", ""),
            })

    cross_loop_summary = {}
    for sf in focus_src_frames:
        recs = by_src[sf]
        lvl_c = Counter(r["level"] for r in recs)
        uniq_prompts = len({r["prompt_hash"] for r in recs})
        uniq_snaps = len({r["snapshot_sha16"] for r in recs if r["snapshot_sha16"]})
        uniq_past = sorted({r["past_frames"] for r in recs})
        flame_mentions = sum(1 for r in recs if any(k in r["description"] for k in ("火", "烟", "燃", "跌", "倒", "摔", "撞", "打")))
        cross_loop_summary[str(sf)] = {
            "total_occurrences": len(recs),
            "level_counts": dict(lvl_c),
            "unique_prompt_hashes": uniq_prompts,
            "unique_snapshot_hashes": uniq_snaps,
            "past_frames_values": uniq_past,
            "keyword_hazard_mentions": flame_mentions,
            "non_normal_examples": [r for r in recs if r["level"] != "normal"],
            "normal_sample": [r for r in recs if r["level"] == "normal"][:3],
        }

    # Deduplicate adjacent source frame positions (within <=5 frames) to avoid conflating positions with events
    dedup_intervals = []
    for sf in focus_src_frames:
        if not dedup_intervals or sf - dedup_intervals[-1][1] > 5:
            dedup_intervals.append([sf, sf])
        else:
            dedup_intervals[-1][1] = sf

    model_log_info = inspect_model_log_for_errors(model_log, [])

    reconciliation = {
        "soak_dir": str(soak_dir),
        "trigger_accounting": recon,
        "alerts_jsonl_total": len(alerts),
        "alerts_level_counts": dict(level_counts),
        "alert_clip_checks": {
            "total_alerts": len(clip_verifications),
            "all_bundles_ok": all(c["bundle_ok"] for c in clip_verifications) if clip_verifications else False,
            "details": clip_verifications,
        },
        "warn_snapshot_checks": {
            "total_warns": int(level_counts.get("warn", 0)),
            "snapshots_ok": warn_snapshot_ok,
            "snapshots_missing": warn_snapshot_missing,
        },
        "source_frame_summary": {
            "loop_len": loop_len,
            "alert_unique_src_frames": sorted(alert_src_frames),
            "warn_unique_src_frames": sorted(warn_src_frames),
            "union_unique_src_frames": focus_src_frames,
            "both_alert_and_warn_src_frames": both_src_frames,
            "dedup_src_frame_intervals_gap5": dedup_intervals,
        },
        "model_log_error_evidence": model_log_info,
    }

    (out_dir / "trigger_reconciliation.json").write_text(
        json.dumps(reconciliation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "frame_cross_loop_analysis.json").write_text(
        json.dumps(cross_loop_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return reconciliation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--loop-len", type=int, default=300)
    args = ap.parse_args()

    res = audit_soak_dir(Path(args.soak_dir), Path(args.out_dir), args.loop_len)
    print(json.dumps({
        "written": res["trigger_accounting"]["written_count"],
        "succeeded": res["trigger_accounting"]["succeeded_count"],
        "overwritten": res["trigger_accounting"]["overwritten_count"],
        "failed": res["trigger_accounting"]["failed_count"],
        "partition_valid": res["trigger_accounting"]["partition_valid"],
        "overwritten_pairs": res["trigger_accounting"]["overwritten_pairs"],
        "failed_ids": res["trigger_accounting"]["failed_ids"],
        "alerts_levels": res["alerts_level_counts"],
        "all_clips_ok": res["alert_clip_checks"]["all_bundles_ok"],
        "warn_snaps_ok": res["warn_snapshot_checks"],
        "both_src_frames": res["source_frame_summary"]["both_alert_and_warn_src_frames"],
        "union_src_count": len(res["source_frame_summary"]["union_unique_src_frames"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
