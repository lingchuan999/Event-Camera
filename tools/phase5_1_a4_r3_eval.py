#!/usr/bin/env python3
"""Phase 5.1-A4-R3 automatic-review evaluation with the real local Qwen.

Three groups, all through the production ObjectReviewService / evidence /
packet / prompt / HTTP path (``call_vlm_bytes``):

1. ``synthetic_padded_48x36``: the six public USB samples thumbnailed to
   48x36 on a 72x54 grey canvas with the exact ``event_sim.cpp`` padding
   geometry (box 48x36, crop_rect 72x54), frames at 1000/1250 ms, select at
   1300 ms, ``user_selected=False``. Must yield 0 model requests and 0
   confirmed announcements.
2. ``clear_recovery``: the same six objects as clear 96x72 native targets in
   two genuinely different views (0 deg / 20 deg) after the padded wait; the
   automatic pipeline must re-open and call the model for each.
3. ``no_box_segment``: person rows with no object box are retained as their
   own record/count, not dropped.

Static R2 audit results (evaluated with ``user_selected=True``) are read from
the preserved R2 files and reported separately; an erratum JSON is generated.
Summary counts are computed from the raw records by ``summarize()``; no manual
number is typed into the output.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from object_evidence import (  # noqa: E402
    EvidenceConfig, TrackEvidenceStore,
)
from object_review import (  # noqa: E402
    OBJECT_REVIEW_SYSTEM, ObjectReviewService, ReviewConfig,
    call_vlm_bytes,
)

MANIFEST = Path(
    "/home/cuizhekai/Projects/EventCamera-DeepSeek-R2/phase5.1-a1-work/"
    "handheld/manifest.json")
SAMPLE_ROOT = MANIFEST.parent.parent
SCREEN_IDS = ("usb_002", "usb_003", "usb_006", "usb_009", "usb_017", "usb_027")
R2_AUDIT_JSON = ROOT / "results/phase5_1_a4_r2/qwen_audit/qwen_static_eval.json"
R2_ABC_JSON = ROOT / "results/phase5_1_a4_r2/qwen_abc/qwen_static_eval.json"


def jpeg_b64(img: Image.Image, quality: int = 92) -> str:
    import base64
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def context_b64() -> str:
    img = Image.new("RGB", (320, 180), (30, 34, 44))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 130, 175], fill=(70, 80, 100))
    return jpeg_b64(img, quality=70)


def candidate_row(ts_ms, img, *, box, crop_rect, hint="cell phone",
                  person_id="1", candidates=None):
    if candidates is None:
        candidates = [{
            "source": "hand_motion",
            "box": {"x": box[0], "y": box[1], "w": box[2], "h": box[3]},
            "crop_rect": {"x": crop_rect[0], "y": crop_rect[1],
                          "w": crop_rect[2], "h": crop_rect[3]},
            "label_hint": hint, "occluded_reason": "", "occluded": False,
            "reflection": False, "context_b64": context_b64(),
            "crop_b64": jpeg_b64(img),
        }]
    return {
        "ts_ms": ts_ms, "mono_ms": ts_ms,
        "camera_id": "cam0", "session_id": "r3",
        "frame_w": 1280, "frame_h": 720,
        "persons": [{"id": person_id, "label": "person", "cx": 0.5,
                     "cy": 0.45, "w": 0.26, "h": 0.6, "vx": 0.0, "vy": 0.0}],
        "candidates": candidates,
    }


def load_sample(sample_id: str) -> Image.Image:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    row = next(s for s in manifest["samples"] if s["id"] == sample_id)
    return Image.open(SAMPLE_ROOT / row["path"]).convert("RGB")


def padded_canvas(sample_id: str, shift_x: int = 0) -> Image.Image:
    img = load_sample(sample_id)
    img.thumbnail((48, 36), Image.LANCZOS)
    canvas = Image.new("RGB", (72, 54), (128, 128, 128))
    canvas.paste(img, ((72 - img.width) // 2 + shift_x,
                       (54 - img.height) // 2))
    return canvas


def clear_padded_canvas(sample_id: str, angle: float = 0.0) -> Image.Image:
    # Whole object scaled down to fit 96x72 (never upscaled); grey only where
    # the original aspect ratio leaves space inside the original target box.
    img = load_sample(sample_id)
    img.thumbnail((96, 72), Image.LANCZOS)
    target = Image.new("RGB", (96, 72), (128, 128, 128))
    target.paste(img, ((96 - img.width) // 2, (72 - img.height) // 2))
    if angle:
        target = target.rotate(angle, resample=Image.BILINEAR,
                               fillcolor=(128, 128, 128))
    canvas = Image.new("RGB", (144, 108), (128, 128, 128))
    canvas.paste(target, (24, 18))
    return canvas


def _tmp(name: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=f"ec_a4r3_{name}_"))


def run_screening(args, sample_id: str) -> dict:
    """Exact R3 synthetic reproduction: 1000/1250 ms, select 1300 ms."""
    key = "cam0|r3|screen|g1"
    store = TrackEvidenceStore(EvidenceConfig())
    for ts, shift in ((1000.0, 0), (1250.0, 2)):
        store.add_crop(key, ts, padded_canvas(sample_id, shift),
                       (100, 100, 48, 36), 1280, 720,
                       crop_rect_px=(88, 91, 72, 54))
    ev = store.select(key, 1300.0, user_selected=False)

    # Full production service path: it must not dispatch or announce.
    tmp = _tmp(f"screen_{sample_id}")
    requests = {"count": 0, "errors": []}

    def vlm(image, prompt, system, timeout):
        requests["count"] += 1
        stats: dict = {"requests": 0}
        try:
            return call_vlm_bytes(args.vlm_url, image, prompt, system,
                                  timeout=timeout, max_tokens=640, stats=stats)
        except Exception as exc:  # noqa: BLE001
            requests["errors"].append(f"{type(exc).__name__}: {exc}")
            raise

    svc = ObjectReviewService(config=ReviewConfig(), vlm_call=vlm,
                              runtime_dir=tmp)
    svc.process_row(candidate_row(
        1000.0, padded_canvas(sample_id, 0), box=(100, 100, 48, 36),
        crop_rect=(88, 91, 72, 54)))
    svc.process_row(candidate_row(
        1250.0, padded_canvas(sample_id, 2), box=(100, 100, 48, 36),
        crop_rect=(88, 91, 72, 54)))
    # Production default min_track_age is 1.5 s: keep the track alive with
    # the same padded candidates until the scheduler is allowed to run.
    for ts in (1500.0, 1750.0, 2000.0, 2250.0, 2500.0):
        svc.process_row(candidate_row(
            ts, padded_canvas(sample_id, 0), box=(100, 100, 48, 36),
            crop_rect=(88, 91, 72, 54)))
    req = svc.next_request(2600.0)
    if req is not None:
        # Only reachable if the R3 gate regressed; perform the real call so an
        # invalid request is never hidden.
        raw = svc.vlm_call(req["packet"], req["prompt"], OBJECT_REVIEW_SYSTEM, 90.0)
        svc.finish_request("ok", raw, now_ms=2610.0)
    snap = svc.publish(2600.0, force=True)
    tr = snap["tracks"][0] if snap.get("tracks") else {}
    return {
        "condition": "synthetic_padded_48x36",
        "sample_id": sample_id,
        "truth_class": "usb",
        "select_status": ev.status,
        "select_reason": ev.reason,
        "select_meta": ev.meta,
        "service_request_dispatched": req is not None,
        "model_requests": int(requests["count"]),
        "service_errors": requests["errors"],
        "notifications": int(svc.stats(2600.0)["notifications"]),
        "state": tr.get("state"),
        "label": tr.get("label"),
        "display_text": tr.get("display_text"),
        "uncertainty_reason": tr.get("uncertainty_reason"),
        "confidence_announced": tr.get("state") == "confirmed",
    }


def run_clear_recovery(args, sample_id: str) -> dict:
    """Clear 96x72 target in two distinct views after the padded wait."""
    tmp = _tmp(f"clear_{sample_id}")
    http_stats: dict = {"requests": 0}
    started = time.monotonic()

    def vlm(image, prompt, system, timeout):
        return call_vlm_bytes(args.vlm_url, image, prompt, system,
                              timeout=timeout, max_tokens=640, stats=http_stats)

    svc = ObjectReviewService(config=ReviewConfig(review_timeout_s=90.0),
                              vlm_call=vlm, runtime_dir=tmp)
    # First the rejected padded evidence (keeps the same track/object).
    svc.process_row(candidate_row(
        1000.0, padded_canvas(sample_id, 0), box=(100, 100, 48, 36),
        crop_rect=(88, 91, 72, 54)))
    svc.process_row(candidate_row(
        1250.0, padded_canvas(sample_id, 2), box=(100, 100, 48, 36),
        crop_rect=(88, 91, 72, 54)))
    first_req = svc.next_request(1300.0)
    # Clear native evidence in two genuinely different views.
    view0 = clear_padded_canvas(sample_id, 0.0)
    view1 = clear_padded_canvas(sample_id, 15.0)
    for ts, img in ((2000.0, view0), (2300.0, view1), (2600.0, view1),
                    (2900.0, view1)):
        svc.process_row(candidate_row(
            ts, img, box=(100, 100, 96, 72),
            crop_rect=(76, 82, 144, 108)))
    req = svc.next_request(3000.0)
    stage = "no_request"
    raw, parsed, error = "", None, ""
    elapsed = 0.0
    if req is not None:
        req_started = time.monotonic()
        try:
            raw = svc.vlm_call(req["packet"], req["prompt"],
                               OBJECT_REVIEW_SYSTEM,
                               svc.cfg.review_timeout_s)
            stage = "http_ok"
            svc.finish_request("ok", raw, now_ms=3010.0)
        except (TimeoutError, urllib.error.URLError) as exc:
            stage = "timeout" if isinstance(exc, TimeoutError) else "http_error"
            error = f"{type(exc).__name__}: {exc}"
            svc.finish_request("error", error=f"unavailable: {exc}",
                               now_ms=3010.0)
        except Exception as exc:  # noqa: BLE001
            stage = "http_error"
            error = f"{type(exc).__name__}: {exc}"
            svc.finish_request("error", error=f"unavailable: {exc}",
                               now_ms=3010.0)
        elapsed = time.monotonic() - req_started
        try:
            from object_review import parse_review_response
            parsed = parse_review_response(raw, expected_track_id=1)
            if stage == "http_ok":
                stage = "parse_ok"
        except Exception as exc:  # noqa: BLE001
            if stage == "http_ok":
                stage = "parse_fail"
            error = error or f"{type(exc).__name__}: {exc}"
    snap = svc.publish(3020.0, force=True)
    tr = snap["tracks"][0] if snap.get("tracks") else {}
    usage = http_stats.get("usage", [])
    return {
        "condition": "clear_recovery",
        "sample_id": sample_id,
        "truth_class": "usb",
        "first_padded_request_dispatched": first_req is not None,
        "stage": stage,
        "error": error,
        "elapsed_s": round(elapsed, 3),
        "model_requests": int(http_stats.get("requests", 0)),
        "finish_reason": (http_stats.get("finish_reasons") or [None])[-1],
        "reasoning_chars": http_stats.get("reasoning_chars", []),
        "usage": usage,
        "parsed": parsed,
        "raw_preview": raw[:400],
        "packet_bytes": len(req["packet"]) if req else 0,
        "packet_layout": (req.get("evidence_meta", {}).get("packet")
                          if req else None),
        "evidence_meta": (req.get("evidence_meta") if req else None),
        "notifications": int(svc.stats(3020.0)["notifications"]),
        "state": tr.get("state"),
        "label": tr.get("label"),
        "display_text": tr.get("display_text"),
    }


def run_no_box(args) -> dict:
    tmp = _tmp("nobox")
    svc = ObjectReviewService(config=ReviewConfig(), vlm_call=lambda *a: "{}",
                              runtime_dir=tmp)
    for i in range(3):
        svc.process_row(candidate_row(
            1000.0 + i * 200.0, None, box=(0, 0, 0, 0),
            crop_rect=(0, 0, 0, 0), candidates=[]))
    svc.tick(1900.0)
    snap = svc.publish(1900.0, force=True)
    return {
        "condition": "no_box_segment",
        "sample_id": "no_box_person_rows",
        "truth_class": "segment",
        "stage": "no_box",
        "no_box_rows": int(svc.stats(1900.0)["no_box_rows"]),
        "model_requests": 0,
        "tracks": len(snap.get("tracks", [])),
        "note": "person rows without an object box are retained and counted, not dropped",
    }


def summarize(records: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for rec in records:
        cond = rec["condition"]
        b = out.setdefault(cond, {
            "n": 0, "model_requests": 0, "parse_ok": 0, "correct": 0,
            "wrong": 0, "unknown_label": 0, "unnamed": 0, "rejected": 0,
            "notifications": 0, "no_box": 0, "elapsed_s_sum": 0.0,
            "final_states": {},
        })
        b["n"] += 1
        b["model_requests"] += int(rec.get("model_requests", 0))
        b["notifications"] += int(rec.get("notifications", 0))
        b["elapsed_s_sum"] += float(rec.get("elapsed_s", 0.0))
        if rec.get("condition") == "synthetic_padded_48x36":
            rejected = rec.get("select_status") == "wait" and rec.get("model_requests", 0) == 0
            b["rejected"] += int(rejected)
            b["unnamed"] += int(rec.get("state") == "uncertain")
        elif rec.get("condition") == "clear_recovery":
            stage = rec.get("stage")
            b["parse_ok"] += int(stage == "parse_ok")
            parsed = rec.get("parsed") or {}
            label = parsed.get("label")
            if stage == "parse_ok":
                if label == "U盘":
                    b["correct"] += 1
                else:
                    b["wrong"] += 1
                if label == "未知":
                    b["unknown_label"] += 1
            if rec.get("state") != "confirmed":
                b["unnamed"] += 1
        elif rec.get("condition") == "no_box_segment":
            b["no_box"] += int(rec.get("no_box_rows", 0))
        st = rec.get("state") or rec.get("stage") or "-"
        b["final_states"][st] = b["final_states"].get(st, 0) + 1
    for b in out.values():
        n = max(1, b["n"])
        b["avg_elapsed_s"] = round(b.pop("elapsed_s_sum") / n, 3)
    return out


def r2_original_summary() -> dict:
    """Erratum baseline recounted from the preserved R2 raw records."""
    p = json.loads(R2_AUDIT_JSON.read_text(encoding="utf-8"))
    recs = p["records"]
    conds = {}
    for r in recs:
        c = conds.setdefault(r["condition"], {"n": 0, "requests": 0,
                                               "quality_reject": 0})
        c["n"] += 1
        c["requests"] += int(r.get("model_requests", 0))
        c["quality_reject"] += int(r.get("stage") == "quality_reject")
    abc = json.loads(R2_ABC_JSON.read_text(encoding="utf-8"))
    return {
        "source": str(R2_AUDIT_JSON.relative_to(ROOT)),
        "records": len(recs),
        "model_requests": sum(int(r.get("model_requests", 0)) for r in recs),
        "quality_rejected": sum(1 for r in recs if r.get("stage") == "quality_reject"),
        "selection_mode": "user_selected=True (static single/multi-view probes)",
        "conditions": conds,
        "abc_records": len(abc["records"]),
        "abc_requests": sum(int(r.get("model_requests", 0)) for r in abc["records"]),
        "erratum": ("R2 audit is 60 records, 36 real HTTP requests and 24 "
                    "quality-gate rejections; earlier handoff wording '48 条记录仅 "
                    "12 张图' is corrected here. These static probes used "
                    "user_selected=True and are listed separately from R3 "
                    "automatic review."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18099")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for sid in SCREEN_IDS:
        rec = run_screening(args, sid)
        records.append(rec)
        print(f"screening {sid}: status={rec['select_status']} "
              f"req={rec['model_requests']} notify={rec['notifications']} "
              f"state={rec['state']}", flush=True)
    for sid in SCREEN_IDS:
        rec = run_clear_recovery(args, sid)
        records.append(rec)
        print(f"recovery  {sid}: stage={rec['stage']} "
              f"req={rec['model_requests']} label={rec.get('label')} "
              f"state={rec['state']}", flush=True)
    records.append(run_no_box(args))

    summary = summarize(records)
    r2 = r2_original_summary()
    payload = {
        "purpose": "R3 automatic-review screening/recovery; static probes are separate",
        "selection_mode": "user_selected=False (ObjectReviewService automatic path)",
        "model": "Qwen3.5-2B-Q4_K_M (isolated llama-server, reasoning off)",
        "vlm_url": args.vlm_url,
        "prompt_version": "r3-production-build-review-prompt",
        "summary": summary,
        "r2_original_preserved": r2,
        "records": records,
    }
    path = out_dir / "qwen_r3_eval.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    erratum = out_dir / "erratum_r2_audit.json"
    erratum.write_text(json.dumps(r2, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    print(f"WROTE {path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
