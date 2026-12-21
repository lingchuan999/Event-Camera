#!/usr/bin/env python3
"""Phase 5.1-A4-R3: real-device object acceptance harness (consent-gated).

Subcommands
-----------
snapshot   read-only check that the running page API is reachable.
record     poll the page API while the operator performs the guided sequence
           (USB / shake / hold / rotate / brief occlusion / remove / phone);
           writes a sanitised timeline and summary (no images, no audio).
blind      record one independent blind segment (operator does not watch the
           page), append it to a JSONL file and register its manifest entry.
evaluate   aggregate blind records, write dataset_manifest.json + predictions
           and score them with the frozen R2/A4 thresholds.
selftest   offline self-test with a mock API server and synthetic in-memory
           records (never written to the repository results).

Privacy: only aggregated API fields are stored; frame pixels, audio, raw track
evidence payloads and any credentials are discarded. Real recording needs
``--consent-record``. No camera or service is started by this script.
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

EXPECTED_LABEL = {"usb": "U盘", "phone": "手机"}
LABEL_TO_CLASS = {"U盘": "usb", "手机": "phone"}
DEFAULT_API = "http://127.0.0.1:18080"
DEFAULT_OUT_DIR = "results/phase5_1_a4_r3/device"

STAT_KEYS = (
    "requests", "completed", "failed", "timeouts", "notifications",
    "candidates", "no_box_rows", "crops_decoded", "crops_rejected",
    "wait_deferred", "low_detail_deferred", "published", "label_changes",
    "discarded_stale", "queue_pending", "in_flight", "vlm_available",
    "model_http_requests", "evidence_rows_fps", "crop_buffer_bytes",
    "latency_ms_mean", "latency_ms_p95", "stage_latency_ms",
)

EVIDENCE_KEYS = (
    "reason", "status", "observed_frames", "usable_frames", "reject_reasons",
    "independent_frames", "selected_frames", "duplicate_frames",
    "gap_rejected_frames", "target_pixels_only", "native_pixels_only",
    "upscaled", "detail_score_min", "sharpness_mean", "sharpness_min",
    "context", "detail_class", "min_frame_gap_ms", "min_crop_side",
    "min_effective_pixels",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_json(url: str, timeout: float = 1.5):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get(api_base: str, path: str, timeout: float = 1.5):
    return _get_json(api_base.rstrip("/") + path, timeout=timeout)


# --------------------------------------------------------------------------
# Sanitisation
# --------------------------------------------------------------------------
def _sanitize_evidence(meta) -> dict:
    if not isinstance(meta, dict):
        return {}
    out: dict = {}
    for key in EVIDENCE_KEYS:
        if key in meta:
            out[key] = meta[key]
    frames = meta.get("frames")
    if isinstance(frames, list):
        out["frames"] = [{
            "ts_ms": f.get("ts_ms"),
            "px": f.get("px"),
            "sharpness": f.get("sharpness"),
            "detail_score": f.get("detail_score"),
        } for f in frames if isinstance(f, dict)]
    packet = meta.get("packet")
    if isinstance(packet, dict):
        out["packet"] = {k: packet.get(k) for k in
                         ("width", "height", "scale", "bytes", "frames")
                         if k in packet}
    return out


def _sanitize_track(tr: dict) -> dict:
    box = tr.get("box_px")
    if isinstance(box, list) and len(box) == 4:
        box = [int(v) for v in box]
    return {
        "track_id": tr.get("track_id"),
        "generation": tr.get("generation"),
        "lineage_replaced_track_id": tr.get("lineage_replaced_track_id"),
        "state": tr.get("state"),
        "label": tr.get("label"),
        "display_text": tr.get("display_text"),
        "box_px": box,
        "frame_w": tr.get("frame_w"),
        "frame_h": tr.get("frame_h"),
        "age_s": tr.get("age_s"),
        "occluded": tr.get("occluded"),
        "review_count": tr.get("review_count"),
        "review_pending": tr.get("review_pending"),
        "uncertainty_reason": tr.get("uncertainty_reason"),
        "yolo_hint": tr.get("yolo_hint"),
        "source": tr.get("source"),
        "notified_label": tr.get("notified_label"),
    }


def _sanitize_event(ev: dict) -> dict:
    return {
        "event": ev.get("event"),
        "track_id": ev.get("track_id"),
        "generation": ev.get("generation"),
        "track_key": str(ev.get("track_key") or ""),
        "label": ev.get("label"),
        "previous_label": ev.get("previous_label"),
        "notified_ms": ev.get("notified_ms"),
        "evidence": _sanitize_evidence(ev.get("evidence")),
    }


def _sanitize_stats(stats: dict) -> dict:
    return {k: stats.get(k) for k in STAT_KEYS if k in stats}


def _track_instance_key(tr: dict) -> str:
    return f"{tr.get('track_id')}:{tr.get('generation')}"


def _digest_of_tracks(tracks: list[dict]) -> tuple:
    return tuple(sorted(
        (_track_instance_key(t), t.get("state"), t.get("display_text"),
         t.get("review_count"), t.get("review_pending"),
         tuple(t.get("box_px") or ())[:4])
        for t in tracks))


def _record_poll(state: dict, payload_tracks: dict, events: list,
                 stats: dict, t_ms: float) -> None:
    tracks = [_sanitize_track(t) for t in (payload_tracks.get("tracks") or [])
              if isinstance(t, dict)]
    state["polls"] += 1
    state["last_t_ms"] = t_ms
    if tracks:
        state["ever_candidate"] = True
    # Track instance lifetime summary
    for tr in tracks:
        key = _track_instance_key(tr)
        inst = state["instances"].setdefault(key, {
            "track_id": tr["track_id"], "generation": tr["generation"],
            "first_seen_ms": t_ms, "last_seen_ms": t_ms,
            "box_px_min": tr["box_px"], "box_px_max": tr["box_px"],
            "box_sizes": set(), "states": [], "labels": [],
            "max_review_count": 0, "ever_confirmed": False,
            "lineage_replaced_track_id": tr.get("lineage_replaced_track_id"),
        })
        inst["last_seen_ms"] = t_ms
        box = tr.get("box_px")
        if isinstance(box, list) and len(box) == 4:
            if inst["box_px_min"] is None:
                inst["box_px_min"] = box
                inst["box_px_max"] = box
            else:
                inst["box_px_min"] = [min(a, b) for a, b in zip(inst["box_px_min"], box)]
                inst["box_px_max"] = [max(a, b) for a, b in zip(inst["box_px_max"], box)]
            inst["box_sizes"].add((box[2], box[3]))
        for fld, bucket in (("state", "states"), ("label", "labels")):
            val = tr.get(fld)
            if val is not None and val not in inst[bucket]:
                inst[bucket].append(val)
        inst["max_review_count"] = max(inst["max_review_count"], tr["review_count"] or 0)
        if tr.get("state") == "confirmed":
            inst["ever_confirmed"] = True
    # New events (page announcements)
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_key = (ev.get("event"), ev.get("track_id"), ev.get("generation"),
                  ev.get("label"), ev.get("previous_label"), ev.get("notified_ms"))
        if ev_key in state["event_keys"]:
            continue
        state["event_keys"].add(ev_key)
        state["events"].append(_sanitize_event(ev))
    # Stats delta / peak
    for key, val in stats.items():
        if key not in STAT_KEYS or not isinstance(val, (int, float)):
            continue
        if key in ("model_http_requests", "requests", "completed", "failed",
                   "notifications", "candidates", "no_box_rows",
                   "crops_decoded", "crops_rejected", "wait_deferred",
                   "low_detail_deferred"):
            if key not in state["stats_start"]:
                state["stats_start"][key] = val
            state["stats_end"][key] = val
            state["stats_max"][key] = max(state["stats_max"].get(key, val), val)
        elif key in ("vlm_available", "queue_pending", "in_flight"):
            state["stats_end"][key] = val
    state["last_tracks"] = tracks
    # Compact snapshot on change or every 1000 ms
    digest = _digest_of_tracks(tracks)
    if digest != state["last_digest"] or t_ms - state["last_snap_ms"] >= 1000.0:
        state["last_digest"] = digest
        state["last_snap_ms"] = t_ms
        state["snapshots"].append({
            "t_ms": round(t_ms, 1),
            "tracks": [{
                "track_id": t["track_id"], "generation": t["generation"],
                "state": t["state"], "label": t["label"],
                "display_text": t["display_text"], "box_px": t["box_px"],
                "review_count": t["review_count"],
                "review_pending": t["review_pending"],
                "uncertainty_reason": t["uncertainty_reason"],
            } for t in tracks],
        })


def _new_state() -> dict:
    return {
        "polls": 0, "last_t_ms": 0.0, "ever_candidate": False,
        "instances": {}, "events": [], "event_keys": set(),
        "snapshots": [], "last_digest": None, "last_snap_ms": -1e9,
        "last_tracks": [], "stats_start": {}, "stats_end": {}, "stats_max": {},
        "api_errors": [],
    }


def _finalize_state(state: dict, t0: float, started_iso: str,
                    api_base: str, seconds: float) -> dict:
    instances = []
    unnamed = 0
    id_switches = 0
    for key, inst in state["instances"].items():
        ever_correct = inst["ever_confirmed"]
        if not ever_correct:
            unnamed += 1
        instances.append({
            "instance": key,
            "track_id": inst["track_id"], "generation": inst["generation"],
            "first_seen_ms": round(inst["first_seen_ms"], 1),
            "last_seen_ms": round(inst["last_seen_ms"], 1),
            "box_px_min": inst["box_px_min"], "box_px_max": inst["box_px_max"],
            "box_sizes_px": sorted([list(x) for x in inst["box_sizes"]]),
            "states_observed": inst["states"],
            "labels_observed": inst["labels"],
            "max_review_count": inst["max_review_count"],
            "ever_confirmed": ever_correct,
            "lineage_replaced_track_id": inst["lineage_replaced_track_id"],
        })
        if inst["lineage_replaced_track_id"]:
            id_switches += 1
    events = list(state["events"])
    stats_delta = {}
    for key, end in state["stats_end"].items():
        if key in state["stats_start"]:
            stats_delta[key] = end - state["stats_start"][key]
        else:
            stats_delta[key] = end
    stages = {
        "candidate_detected": bool(state["ever_candidate"]),
        "track_created": bool(state["instances"]),
        "evidence_request": int(stats_delta.get("requests", 0)) > 0,
        "model_requested": int(stats_delta.get("model_http_requests", 0)) > 0,
        "model_parsed": int(stats_delta.get("completed", 0)) > 0,
        "label_confirmed": any(i["ever_confirmed"] for i in instances),
        "notified": int(stats_delta.get("notifications", 0)) > 0,
        "page_shows_label": any(
            s.get("display_text") in LABEL_TO_CLASS or s.get("label") in LABEL_TO_CLASS
            for snap in state["snapshots"] for s in snap["tracks"]),
    }
    order = ["candidate_detected", "track_created", "evidence_request",
             "model_requested", "model_parsed", "label_confirmed",
             "notified", "page_shows_label"]
    first_failed = next((name for name in order if not stages[name]), "none")
    return {
        "generated_utc": _utc_now(),
        "started_utc": started_iso,
        "api_base": api_base,
        "duration_requested_s": seconds,
        "duration_observed_s": round(state["last_t_ms"] / 1000.0, 2),
        "polls": state["polls"],
        "api_errors": state["api_errors"][:10],
        "api_error_count": len(state["api_errors"]),
        "candidate_seen": state["ever_candidate"],
        "track_instances": instances,
        "unnamed_instances": unnamed,
        "id_switches": id_switches,
        "notifications": events,
        "notification_count": len(events),
        "stats_delta": stats_delta,
        "stats_max": state["stats_max"],
        "stage_checks": stages,
        "first_failed_stage": first_failed,
        "snapshots": state["snapshots"],
        "sanitized": True,
        "raw_media_stored": False,
    }


def _poll_loop(api_base: str, seconds: float, poll_ms: float) -> tuple[dict, float, str]:
    """Poll the page API for ``seconds``. Only aggregate state is retained."""
    state = _new_state()
    started_iso = _utc_now()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        t_ms = (time.monotonic() - t0) * 1000.0
        try:
            tracks = _http_get(api_base, "/api/object_tracks")
            try:
                events = _http_get(api_base, "/api/object_events")
            except Exception:  # noqa: BLE001
                events = []
            stats = tracks.get("stats") if isinstance(tracks, dict) else {}
            if not isinstance(stats, dict):
                stats = {}
            _record_poll(state, tracks, events if isinstance(events, list) else [],
                         stats, t_ms)
        except Exception as exc:  # noqa: BLE001
            if len(state["api_errors"]) < 20:
                state["api_errors"].append({
                    "t_ms": round(t_ms, 1),
                    "error": f"{type(exc).__name__}: {exc}",
                })
        remaining = poll_ms / 1000.0 - ((time.monotonic() - t0) % (poll_ms / 1000.0))
        time.sleep(max(0.01, remaining))
    completed_iso = _utc_now()
    return state, time.monotonic() - t0, completed_iso


# --------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------
def cmd_snapshot(args) -> int:
    out = {"generated_utc": _utc_now(), "api_base": args.api_base}
    ok = True
    for name, path in (("stats", "/api/stats"),
                       ("object_tracks", "/api/object_tracks"),
                       ("object_events", "/api/object_events")):
        try:
            data = _http_get(args.api_base, path)
            summary = {}
            if name == "stats" and isinstance(data, dict):
                summary = {k: data.get(k) for k in
                           ("fps", "trigger_pct", "schedule", "stream_ok",
                            "persons", "alerts") if k in data}
            if name == "object_tracks" and isinstance(data, dict):
                summary = {"tracks": len(data.get("tracks") or []),
                           "vlm_available": data.get("vlm_available"),
                           "stats_keys": sorted((data.get("stats") or {}).keys())}
            if name == "object_events":
                summary = {"events": len(data) if isinstance(data, list) else None}
            out[name] = {"reachable": True, "summary": summary}
        except Exception as exc:  # noqa: BLE001
            ok = False
            out[name] = {"reachable": False,
                         "error": f"{type(exc).__name__}: {exc}"}
    out["ok"] = ok
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _require_consent(args) -> bool:
    if not getattr(args, "consent_record", False):
        print("REFUSED: recording needs explicit consent; pass --consent-record.",
              file=sys.stderr)
        return False
    return True


def cmd_record(args) -> int:
    if not _require_consent(args):
        return 2
    state, elapsed, completed_iso = _poll_loop(
        args.api_base, args.seconds, args.poll_ms)
    result = _finalize_state(state, 0.0, completed_iso, args.api_base, args.seconds)
    result["session_phase"] = args.phase
    result["operator_note"] = args.note
    result["auto_mode_no_manual_select"] = True
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "status": "RECORDED", "out": str(out),
        "duration_s": result["duration_observed_s"],
        "candidate_seen": result["candidate_seen"],
        "track_instances": len(result["track_instances"]),
        "unnamed_instances": result["unnamed_instances"],
        "notifications": result["notification_count"],
        "requests": result["stats_delta"].get("requests", 0),
        "model_requests": result["stats_delta"].get("model_http_requests", 0),
        "first_failed_stage": result["first_failed_stage"],
        "stage_checks": result["stage_checks"],
    }, ensure_ascii=False))
    return 0


def _primary_instance(instances: list[dict]) -> dict | None:
    if not instances:
        return None
    # The longest-lived track instance is the segment's primary object.
    return sorted(instances, key=lambda x: (x["last_seen_ms"] - x["first_seen_ms"],
                                            x["first_seen_ms"]))[-1]


def _label_from_state(state: dict, expected_label: str) -> dict:
    tracks = state["last_tracks"]
    predicted = "未知"
    first_presence = None
    named = None
    for snap in state["snapshots"]:
        for tr in snap["tracks"]:
            if first_presence is None:
                first_presence = snap["t_ms"]
            if tr.get("state") == "confirmed" and tr.get("label") not in (None, "未知"):
                predicted = tr["label"]
            if named is None and (
                    tr.get("display_text") == expected_label
                    or tr.get("label") == expected_label):
                named = snap["t_ms"]
    if predicted == "未知" and tracks:
        for tr in tracks:
            if tr.get("label") not in (None, "未知"):
                predicted = tr["label"]
                break
    return {
        "predicted": predicted,
        "first_presence_ms": first_presence,
        "page_named_ms": named,
    }


def build_blind_record(state: dict, args) -> dict:
    summary = _finalize_state(state, 0.0, _utc_now(), args.api_base, args.seconds)
    expected = EXPECTED_LABEL.get(args.object_class, args.ground_truth)
    lab = _label_from_state(state, expected)
    instances = summary["track_instances"]
    primary = _primary_instance(instances)
    predicted = lab["predicted"]
    frames = []
    for snap in state["snapshots"]:
        for tr in snap["tracks"]:
            frames.append({"track_id": tr.get("track_id"),
                           "generation": tr.get("generation"),
                           "t_ms": snap["t_ms"], "iou": None})
            if len(frames) >= 120:
                break
        if len(frames) >= 120:
            break
    first_presence = lab["first_presence_ms"]
    page_named = lab["page_named_ms"]
    notifications = []
    for ev in summary["notifications"]:
        notifications.append({
            "label": ev.get("label"),
            "t_ms": ev.get("notified_ms"),
            "track_key": ev.get("track_key"),
            "kind": ev.get("event"),
        })
    record = {
        "segment_id": args.segment_id,
        "object_class": args.object_class,
        "ground_truth_label": args.ground_truth,
        "physical_object_id": args.physical_object_id,
        "batch_id": args.batch_id,
        "clear": bool(args.clear),
        "predicted": predicted,
        "expected_label": expected,
        "correct": predicted == expected,
        "usb_reported_as_phone": bool(
            args.object_class == "usb" and predicted == "手机"),
        "unnamed": predicted == "未知",
        "has_candidate": bool(summary["candidate_seen"]),
        "primary_track": primary,
        "track_instance_count": len(instances),
        "track_id_switches": summary["id_switches"],
        "frames": frames,
        "first_stable_ms": first_presence,
        "page_named_ms": page_named,
        "first_stable_to_named_ms": (
            round(page_named - first_presence, 1)
            if page_named is not None and first_presence is not None else None),
        "notifications": notifications,
        "requests": summary["stats_delta"].get("requests", 0),
        "model_http_requests": summary["stats_delta"].get("model_http_requests", 0),
        "stage_checks": summary["stage_checks"],
        "first_failed_stage": summary["first_failed_stage"],
        "poll_ms": args.poll_ms,
        "duration_s": summary["duration_observed_s"],
        "captured_utc": summary["started_utc"],
        "blind_protocol": bool(args.blind),
        "real_capture": True,
        "synthetic": False,
        "sanitized": True,
        "raw_media_stored": False,
        "operator_note": args.note,
    }
    return record


def cmd_blind(args) -> int:
    if not _require_consent(args):
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "blind_results.jsonl"
    if results_path.exists() and not args.overwrite:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                if json.loads(line).get("segment_id") == args.segment_id:
                    print(f"REFUSED: segment_id already exists: {args.segment_id}",
                          file=sys.stderr)
                    return 2
            except ValueError:
                continue
    state, _elapsed, _iso = _poll_loop(args.api_base, args.seconds, args.poll_ms)
    record = build_blind_record(state, args)
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    # Per-segment sanitised summary (no timeline) for the report appendix.
    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    compact = {k: v for k, v in record.items()
               if k not in ("frames", "primary_track")}
    compact["primary_track_id"] = (
        record["primary_track"]["instance"] if record["primary_track"] else None)
    compact["frame_sample_count"] = len(record["frames"])
    (seg_dir / f"{args.segment_id}.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path = out_dir / "dataset_manifest.json"
    manifest = {"synthetic": False, "segments": []}
    if summary_path.exists():
        try:
            manifest = json.loads(summary_path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    manifest.setdefault("segments", [])
    manifest["segments"] = [s for s in manifest["segments"]
                            if s.get("segment_id") != args.segment_id]
    manifest["segments"].append({
        "segment_id": args.segment_id,
        "object_class": args.object_class,
        "batch_id": args.batch_id,
        "physical_object_id": args.physical_object_id,
        "clear": bool(args.clear),
        "capture_mode": "live_blind" if args.blind else "live_auto",
        "real_capture": True,
        "synthetic": False,
        "captured_utc": record["captured_utc"],
    })
    summary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    if args.quiet:
        print(json.dumps({"status": "RECORDED", "segment_id": args.segment_id,
                          "results": str(results_path)}, ensure_ascii=False))
        return 0
    print(json.dumps({
        "status": "RECORDED", "segment_id": args.segment_id,
        "predicted": record["predicted"], "expected": record["expected_label"],
        "correct": record["correct"], "has_candidate": record["has_candidate"],
        "unnamed": record["unnamed"],
        "first_stable_to_named_ms": record["first_stable_to_named_ms"],
        "requests": record["requests"],
        "model_http_requests": record["model_http_requests"],
        "notifications": len(record["notifications"]),
        "first_failed_stage": record["first_failed_stage"],
        "results": str(results_path),
    }, ensure_ascii=False))
    return 0


def _load_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def evaluate_records(records: list[dict], out_dir: Path) -> dict:
    """Aggregate records and run the frozen gate from tools/phase5_1_a4_eval.py."""
    import phase5_1_a4_eval as a4

    thresholds = dict(a4.FROZEN_THRESHOLDS)
    frozen = ROOT / "results/phase5_1_a4/thresholds_frozen.json"
    if frozen.is_file():
        thresholds = json.loads(frozen.read_text(encoding="utf-8"))
    segments = []
    pred_records = []
    for r in records:
        cls = r.get("object_class")
        segments.append({
            "segment_id": r.get("segment_id"),
            "object_class": cls,
            "batch_id": r.get("batch_id"),
            "physical_object_id": r.get("physical_object_id"),
            "clear": bool(r.get("clear", True)),
            "real_capture": bool(r.get("real_capture", True)),
            "synthetic": bool(r.get("synthetic", False)),
        })
        pred_records.append({
            "segment_id": r.get("segment_id"),
            "object_class": cls,
            "clear": bool(r.get("clear", True)),
            "predicted": r.get("predicted") or "未知",
            "has_candidate": bool(r.get("has_candidate")),
            "frames": [
                {"iou": f.get("iou"), "track_id": f.get("track_id")}
                for f in (r.get("frames") or []) if isinstance(f, dict)
            ],
            "first_stable_ms": r.get("first_stable_ms"),
            "page_named_ms": r.get("page_named_ms"),
            "notifications": r.get("notifications") or [],
        })
    manifest = {
        "phase": "5.1-A4-R3",
        "synthetic": False,
        "segments": segments,
        "note": ("Live captures recorded by tools/phase5_1_a4_r3_object_acceptance.py. "
                 "Static public images are not accepted as segments."),
    }
    predictions = {
        "phase": "5.1-A4-R3",
        "synthetic": False,
        "selection_mode": "auto_user_selected_false",
        "records": pred_records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scored = a4.score_predictions(predictions, thresholds, manifest)
    # Extra reporting: unnamed counts, wrong phone binds, ID switches, requests.
    extra = {
        "unnamed_total": sum(1 for r in records if r.get("unnamed")),
        "unnamed_by_class": {},
        "usb_reported_as_phone_total": sum(
            1 for r in records if r.get("object_class") == "usb"
            and r.get("predicted") == "手机"),
        "id_switch_total": sum(int(r.get("track_id_switches") or 0) for r in records),
        "requests_total": sum(int(r.get("requests") or 0) for r in records),
        "model_http_requests_total": sum(
            int(r.get("model_http_requests") or 0) for r in records),
        "segments_total": len(records),
        "per_class_denominator": {},
        "confusion": {},
        "first_failed_stage_counts": {},
    }
    for r in records:
        cls = r.get("object_class") or "unknown"
        extra["per_class_denominator"][cls] = extra["per_class_denominator"].get(cls, 0) + 1
        if r.get("unnamed"):
            extra["unnamed_by_class"][cls] = extra["unnamed_by_class"].get(cls, 0) + 1
        key = f"{cls}->{r.get('predicted') or '未知'}"
        extra["confusion"][key] = extra["confusion"].get(key, 0) + 1
        stage = r.get("first_failed_stage") or "unknown"
        extra["first_failed_stage_counts"][stage] = (
            extra["first_failed_stage_counts"].get(stage, 0) + 1)
    # Honesty guard: any BLOCKED gate (e.g. missing ground-truth IoU boxes) makes
    # the whole result BLOCKED instead of silently skipping that gate.
    blocked_gates = [k for k, v in (scored.get("gates") or {}).items()
                     if v.get("status") == "BLOCKED"]
    if scored.get("status") != "BLOCKED" and blocked_gates:
        scored = dict(scored)
        scored["status"] = "BLOCKED"
        scored["reasons"] = list(scored.get("reasons") or []) + [
            f"gate {name} has no samples (e.g. missing ground-truth IoU boxes)"
            for name in blocked_gates]
    result = {
        "generated_utc": _utc_now(),
        "phase": "5.1-A4-R3",
        "mode": "blind_live_auto",
        "thresholds_source": str(frozen) if frozen.is_file() else "FROZEN_THRESHOLDS",
        "status": scored.get("status"),
        "reasons": scored.get("reasons"),
        "gates": scored.get("gates"),
        "metrics": scored.get("metrics"),
        "manifest_check": scored.get("manifest_check"),
        "extra": extra,
        "records_path": str(out_dir / "blind_results.jsonl"),
        "sanitized": True,
    }
    return result


def cmd_evaluate(args) -> int:
    records_path = Path(args.results)
    if not records_path.is_file():
        print(f"ERROR: records not found: {records_path}", file=sys.stderr)
        return 2
    records = _load_records(records_path)
    out_dir = Path(args.out_dir)
    result = evaluate_records(records, out_dir)
    (out_dir / "eval_status.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "reasons": (result["reasons"] or [])[:8],
        "gates": {k: v.get("status") for k, v in (result.get("gates") or {}).items()},
        "counts_by_class": (result.get("metrics") or {}).get("counts_by_class"),
        "extra": result["extra"],
        "out": str(out_dir / "eval_status.json"),
    }, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


# --------------------------------------------------------------------------
# Offline self-test
# --------------------------------------------------------------------------
class _MockHandler(BaseHTTPRequestHandler):
    scenario = {"label": "U盘", "confirm_at": 1.0}
    state = {"requests": 0, "model": 0, "completed": 0, "notif": 0, "emitted": False}
    t0 = time.monotonic()

    def log_message(self, *args):  # silence
        return

    def _send(self, obj) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        elapsed = time.monotonic() - self.t0
        label = self.scenario["label"]
        confirm_at = self.scenario["confirm_at"]
        tracks = []
        events = []
        st = self.state
        if elapsed >= 0.4:
            state = "uncertain"
            display = "未确定"
            tr_label = "未知"
            review_count = 0
            if elapsed >= confirm_at:
                state = "confirmed"
                display = label
                tr_label = label
                review_count = 1
                if not st["emitted"]:
                    st["emitted"] = True
                    st["requests"] += 1
                    st["model"] += 1
                    st["completed"] += 1
                    st["notif"] += 1
                events.append({
                    "event": "confirmed", "track_id": 1, "generation": 1,
                    "track_key": "cam0:s1:1:1", "label": label,
                    "previous_label": None,
                    "notified_ms": round(confirm_at * 1000.0, 1),
                    "evidence": {"reason": "", "independent_frames": 2,
                                 "selected_frames": 2,
                                 "target_pixels_only": True,
                                 "frames": [{"ts_ms": 500.0, "px": [96, 72],
                                             "sharpness": 100.0,
                                             "detail_score": 0.1}],
                                 "packet": {"width": 336, "height": 302,
                                            "scale": 1.0}},
                })
            tracks.append({
                "track_key": "cam0:s1:1:1", "track_id": 1, "generation": 1,
                "state": state, "label": tr_label, "display_text": display,
                "box_px": [100, 100, 96, 72], "frame_w": 1280, "frame_h": 720,
                "age_s": round(elapsed, 2), "occluded": False,
                "review_count": review_count, "review_pending": False,
                "uncertainty_reason": "insufficient_independent_frames"
                if state == "uncertain" else "",
                "yolo_hint": "cell phone", "source": "hand_motion",
                "notified_label": label if state == "confirmed" else None,
            })
        path = self.path.split("?")[0]
        if path == "/api/object_tracks":
            self._send({
                "updated_mono_ms": round(elapsed * 1000.0, 1),
                "camera_id": "cam0", "session_id": "s1",
                "vlm_available": True, "tracks": tracks,
                "stats": {
                    "requests": st["requests"], "completed": st["completed"],
                    "model_http_requests": st["model"],
                    "notifications": st["notif"], "candidates": 1,
                    "no_box_rows": 0, "crops_decoded": 4, "crops_rejected": 0,
                    "wait_deferred": 0, "low_detail_deferred": 0,
                    "vlm_available": True, "evidence_rows_fps": 10.0,
                    "stage_latency_ms": {"ingest": 1.0},
                },
            })
        elif path == "/api/object_events":
            evs = []
            if st["emitted"]:
                evs.append({
                    "event": "confirmed", "track_id": 1, "generation": 1,
                    "track_key": "cam0:s1:1:1", "label": label,
                    "notified_ms": round(confirm_at * 1000.0, 1),
                    "evidence": {"reason": "", "independent_frames": 2,
                                 "frames": [{"ts_ms": 500.0, "px": [96, 72]}]},
                })
            self._send(evs)
        elif path == "/api/stats":
            self._send({"fps": 30.0, "stream_ok": True})
        else:
            self.send_response(404)
            self.end_headers()


def cmd_selftest(args) -> int:
    """Validate record/blind/evaluate logic without camera, audio or VLM."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api = f"http://127.0.0.1:{port}"
    try:
        _MockHandler.state.update({"requests": 0, "model": 0, "completed": 0,
                                   "notif": 0, "emitted": False})
        _MockHandler.t0 = time.monotonic()
        state, _el, _iso = _poll_loop(api, 1.8, 100.0)
        summary = _finalize_state(state, 0.0, _utc_now(), api, 1.8)
        assert summary["candidate_seen"], "mock track not recorded"
        assert summary["notification_count"] >= 1, "mock notification missing"
        ns = argparse.Namespace(
            api_base=api, seconds=1.8, poll_ms=100.0,
            object_class="usb", ground_truth="U盘",
            physical_object_id="usb_selftest", batch_id="batch_selftest",
            segment_id="selftest_usb", clear=True, blind=True, note="selftest")
        rec = build_blind_record(state, ns)
        assert rec["predicted"] == "U盘", rec["predicted"]
        assert rec["correct"] and rec["has_candidate"], rec
        assert rec["model_http_requests"] >= 1, rec
        assert rec["first_stable_to_named_ms"] is not None, rec
        # Evaluate: 60 synthetic records -> metrics math and gate decisions.
        records = []
        for i in range(30):
            records.append({
                "segment_id": f"u{i}", "object_class": "usb",
                "physical_object_id": f"usb_obj_{i % 6}",
                "batch_id": f"usb_batch_{i // 10}",
                "predicted": "U盘" if i else "手机",
                "clear": True, "has_candidate": True,
                "unnamed": False, "usb_reported_as_phone": i == 0,
                "requests": 1, "model_http_requests": 1,
                "track_id_switches": 0, "first_failed_stage": "none",
                "frames": [{"iou": 0.8, "track_id": 1}],
                "first_stable_ms": 1000.0, "page_named_ms": 1500.0,
                "notifications": [{"label": "U盘", "t_ms": 1500.0,
                                   "track_key": f"u{i}"}],
            })
        for i in range(30):
            records.append({
                "segment_id": f"p{i}", "object_class": "phone",
                "physical_object_id": f"phone_obj_{i % 6}",
                "batch_id": f"phone_batch_{i // 10}",
                "predicted": "手机" if i >= 3 else "未知",
                "clear": True, "has_candidate": True,
                "unnamed": i < 3, "usb_reported_as_phone": False,
                "requests": 1, "model_http_requests": 1,
                "track_id_switches": 0, "first_failed_stage": "none",
                "frames": [{"iou": 0.8, "track_id": 1}],
                "first_stable_ms": 1000.0,
                "page_named_ms": 1500.0 if i >= 3 else None,
                "notifications": ([{"label": "手机", "t_ms": 1500.0,
                                    "track_key": f"p{i}"}] if i >= 3 else []),
            })
        with tempfile.TemporaryDirectory(prefix="ec_r3_selftest_") as tmp:
            result = evaluate_records(records, Path(tmp))
        metrics = result["metrics"]
        assert abs(metrics["clear_usb_recall"] - 29 / 30) < 1e-6, metrics
        assert abs(metrics["usb_reported_as_phone_rate"] - 1 / 30) < 1e-6
        assert abs(metrics["true_phone_recall"] - 27 / 30) < 1e-6
        assert metrics["visible_box_iou_ge_0_5_ratio"] == 1.0
        assert metrics["duplicate_notifications_within_10s"] == 0
        assert result["status"] == "PASS", (result["status"], result["reasons"])
        # A small dataset (1+1) must remain BLOCKED, never PASS.
        with tempfile.TemporaryDirectory(prefix="ec_r3_selftest_small_") as tmp:
            small = evaluate_records(records[:1] + records[30:31], Path(tmp))
        assert small["status"] == "BLOCKED", small["status"]
        # Snapshot command reachability check.
        snap = {"stats": _http_get(api, "/api/stats"),
                "tracks": _http_get(api, "/api/object_tracks"),
                "events": _http_get(api, "/api/object_events")}
        assert snap["tracks"]["tracks"], snap
    finally:
        server.shutdown()
        server.server_close()
    print("SELFTEST OK: mock record, blind record shape, 30+30 gate math, "
          "small-dataset BLOCKED, snapshot reachable. "
          "Synthetic selftest records are not acceptance evidence.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("snapshot", help="read-only API reachability check")
    p.add_argument("--api-base", default=DEFAULT_API)
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("record", help="record guided auto-mode session timeline")
    p.add_argument("--api-base", default=DEFAULT_API)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--poll-ms", type=float, default=200.0)
    p.add_argument("--phase", default="guided_auto_flow")
    p.add_argument("--note", default="")
    p.add_argument("--out", default=f"{DEFAULT_OUT_DIR}/guided_auto_flow.json")
    p.add_argument("--consent-record", action="store_true")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("blind", help="record one independent blind segment")
    p.add_argument("--api-base", default=DEFAULT_API)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--poll-ms", type=float, default=100.0)
    p.add_argument("--segment-id", required=True)
    p.add_argument("--object-class", choices=["usb", "phone"], required=True)
    p.add_argument("--ground-truth", choices=["U盘", "手机"], required=True)
    p.add_argument("--physical-object-id", required=True)
    p.add_argument("--batch-id", required=True)
    p.add_argument("--clear", action="store_true", default=True)
    p.add_argument("--not-clear", dest="clear", action="store_false")
    p.add_argument("--blind", action="store_true", default=True)
    p.add_argument("--note", default="")
    p.add_argument("--out-dir", default=f"{DEFAULT_OUT_DIR}/blind")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--quiet", action="store_true",
                   help="do not print the prediction during a blind segment")
    p.add_argument("--consent-record", action="store_true")
    p.set_defaults(func=cmd_blind)

    p = sub.add_parser("evaluate", help="score recorded blind segments")
    p.add_argument("--results", default=f"{DEFAULT_OUT_DIR}/blind/blind_results.jsonl")
    p.add_argument("--out-dir", default=f"{DEFAULT_OUT_DIR}/blind")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("selftest", help="offline mock self-test")
    p.set_defaults(func=cmd_selftest)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
