#!/usr/bin/env python3
"""Phase 5.1-A4-R2: real Qwen static regression using the production packet.

This script never invents a model answer. Every accepted case performs a real
HTTP request through ``src.object_review.call_vlm_bytes``. Tiny legacy-audit
conditions are passed through the production native-pixel gate: when detail is
insufficient the case is recorded as ``quality_reject`` with zero model calls.

The 12 public images and the 48-row R1 audit are regression probes only. They
are not independent video segments and cannot satisfy the frozen thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from object_evidence import (  # noqa: E402
    EvidenceConfig, TrackEvidenceStore, build_review_packet, image_sharpness,
)
from object_review import (  # noqa: E402
    OBJECT_REVIEW_SYSTEM, ObjectTrack, build_review_prompt, call_vlm_bytes,
    parse_review_response,
)

AUDIT_PATH = Path(
    "/home/cuizhekai/Projects/EventCamera-Handoff-DeepSeek-A3/Qwen-R1-audit.json")
MANIFEST_PATH = Path(
    "/home/cuizhekai/Projects/EventCamera-DeepSeek-R2/phase5.1-a1-work/handheld/manifest.json")
SAMPLE_ROOT = MANIFEST_PATH.parent.parent

CONDITIONS = ("neutral", "packet", "mid", "small", "small_nohint", "A", "B", "C")


def _fit(image: Image.Image, box: tuple[int, int]) -> Image.Image:
    out = image.convert("RGB").copy()
    out.thumbnail(box, Image.LANCZOS)
    return out


def _center_patch(image: Image.Image) -> Image.Image:
    w, h = image.size
    return image.crop((w // 5, h // 5, w * 4 // 5, h * 4 // 5))


def _views(image: Image.Image, condition: str) -> list[Image.Image]:
    if condition in ("neutral", "A", "B"):
        return [_fit(image, (640, 640))]
    if condition in ("packet",):
        base = _fit(image, (240, 180))
    elif condition == "mid":
        base = _fit(image, (96, 72))
    elif condition in ("small", "small_nohint"):
        base = _fit(image, (48, 36))
    elif condition == "C":
        base = _fit(image, (640, 640))
        return [base, ImageChops.offset(base, 8, 0), _center_patch(base)]
    else:
        raise ValueError(f"unknown condition {condition}")
    # Mirror/centre views reproduce the R1 audit inputs. They are NOT counted
    # as independent production evidence by the native-pixel gate.
    return [base, ImageOps.mirror(base), _center_patch(base)]


def _track(sample_id: str, condition: str, hint: bool, now_ms: float) -> ObjectTrack:
    return ObjectTrack(
        camera_id="probe", session_id="static", track_id=1, generation=1,
        box=(0.5, 0.5, 0.3, 0.3), px_box=(0, 0, 10, 10),
        frame_w=1280, frame_h=720, first_seen_ms=now_ms - 1000.0,
        last_seen_ms=now_ms, last_source_ms=now_ms,
        yolo_hint="cell phone" if hint else "",
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_audit() -> list[dict]:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    samples = {}
    for row in audit["rows"]:
        condition, sample_id = row[0], row[1]
        samples.setdefault(sample_id, set()).add(condition)
    return [{"sample_id": sid, "conditions": sorted(conds)} for sid, conds in sorted(samples.items())]


def _read_manifest() -> dict[str, dict]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {s["id"]: s for s in data["samples"]}


def run_case(args, sample: dict, condition: str) -> dict:
    image_path = SAMPLE_ROOT / sample["path"]
    raw_bytes = image_path.read_bytes()
    image = Image.open(io.BytesIO(raw_bytes))
    now_ms = 5000.0
    key = "probe|static|1|g1"
    store = TrackEvidenceStore(EvidenceConfig())
    views = _views(image, condition)
    for i, view in enumerate(views):
        store.add_crop(key, 4000.0 + i * 250.0, view,
                       (0, 0, view.width, view.height),
                       view.width, view.height,
                       sharpness=image_sharpness(view))
    ctx = _fit(image, (320, 180))
    store.add_context(key, 4200.0, ctx)
    # Legacy audit uses one image plus mirrored/cropped views and single-image
    # neutral cases. user_selected relaxes the independent-frame count to one,
    # but the native-pixel/sharpness/reflection gates still apply.
    ev = store.select(key, now_ms, user_selected=True)
    hint = condition not in ("neutral", "B", "small_nohint")
    track = _track(sample["id"], condition, hint, now_ms)
    rec = {
        "condition": condition,
        "sample_id": sample["id"],
        "truth_class": sample["id"].split("_", 1)[0],
        "source_path": sample["path"],
        "source_url": sample.get("source", ""),
        "license": sample.get("license", ""),
        "image_sha256": _sha(raw_bytes),
        "hint_used": hint,
        "views": len(views),
        "view_pixels": [[v.width, v.height] for v in views],
    }
    if ev.status != "ok":
        rec.update({
            "stage": "quality_reject", "reason": ev.reason,
            "elapsed_s": 0.0, "model_requests": 0, "parsed": None,
            "raw": "", "evidence_meta": ev.meta,
        })
        return rec

    packet, layout = build_review_packet(
        ev, max_width=args.max_width, jpeg_quality=args.jpeg_quality)
    prompt = build_review_prompt(track, ev, now_ms)
    stats: dict = {"requests": 0}
    started = time.monotonic()
    stage = "start"
    raw = ""
    parsed = None
    error = ""
    finish_reason = None
    try:
        raw = call_vlm_bytes(
            args.vlm_url, packet, prompt, OBJECT_REVIEW_SYSTEM,
            timeout=args.timeout, max_tokens=args.max_tokens, stats=stats)
        stage = "http_ok"
        try:
            parsed = parse_review_response(raw, expected_track_id=1)
            stage = "parse_ok"
        except Exception as exc:  # noqa: BLE001 - recorded verbatim
            stage = "parse_fail"
            error = f"{type(exc).__name__}: {exc}"
    except (TimeoutError, urllib.error.URLError) as exc:
        stage = "timeout" if isinstance(exc, TimeoutError) else "http_error"
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - recorded verbatim
        stage = "http_error"
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.monotonic() - started
    finish_reasons = stats.get("finish_reasons", [])
    rec.update({
        "stage": stage,
        "error": error,
        "elapsed_s": round(elapsed, 3),
        "model_requests": int(stats.get("requests", 0)),
        "finish_reason": finish_reasons[-1] if finish_reasons else None,
        "reasoning_chars": stats.get("reasoning_chars", []),
        "usage": stats.get("usage", []),
        "parsed": parsed,
        "raw": raw[:800],
        "prompt_sha256": _sha(prompt.encode("utf-8")),
        "prompt": prompt,
        "packet_sha256": _sha(packet),
        "packet_bytes": len(packet),
        "evidence_meta": ev.meta,
        "packet_layout": layout,
    })
    return rec


def _summarize(records: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for rec in records:
        cond = rec["condition"]
        bucket = out.setdefault(cond, {
            "n": 0, "quality_rejected": 0, "parse_ok": 0, "parse_fail": 0,
            "http_error": 0, "model_requests": 0, "correct": 0, "wrong": 0,
            "unknown": 0, "usb_as_phone": 0, "phone_as_usb": 0,
            "elapsed_s_sum": 0.0,
        })
        bucket["n"] += 1
        bucket["model_requests"] += rec.get("model_requests", 0)
        bucket["elapsed_s_sum"] += rec.get("elapsed_s", 0.0)
        stage = rec.get("stage")
        if stage == "quality_reject":
            bucket["quality_rejected"] += 1
            continue
        if stage == "parse_ok":
            bucket["parse_ok"] += 1
            label = (rec.get("parsed") or {}).get("label", "未知")
            truth = rec["truth_class"]
            expected = "U盘" if truth == "usb" else "手机"
            if label == "未知":
                bucket["unknown"] += 1
            elif label == expected:
                bucket["correct"] += 1
            else:
                bucket["wrong"] += 1
            if truth == "usb" and label == "手机":
                bucket["usb_as_phone"] += 1
            if truth == "phone" and label == "U盘":
                bucket["phone_as_usb"] += 1
        elif stage == "parse_fail":
            bucket["parse_fail"] += 1
        else:
            bucket["http_error"] += 1
    for bucket in out.values():
        n = max(1, bucket["n"])
        bucket["avg_elapsed_s"] = round(bucket.pop("elapsed_s_sum") / n, 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18099")
    ap.add_argument("--conditions", default=",".join(CONDITIONS[:5]))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--max-width", type=int, default=1600)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"unknown conditions: {bad}")
    samples = _read_audit()
    if args.limit:
        samples = samples[:args.limit]
    manifest = _read_manifest()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for sample in samples:
        meta = manifest[sample["sample_id"]]
        for condition in conditions:
            rec = run_case(args, meta, condition)
            print(f"{condition:12s} {sample['sample_id']:10s} "
                  f"{rec['stage']:14s} req={rec.get('model_requests', 0)} "
                  f"label={(rec.get('parsed') or {}).get('label', '-')}", flush=True)
            records.append(rec)

    payload = {
        "purpose": "R1 audit static-image regression; NOT frozen video acceptance",
        "model": "Qwen3.5-2B-Q4_K_M (isolated llama-server, reasoning off)",
        "vlm_url": args.vlm_url,
        "prompt_version": "r2-production-build-review-prompt",
        "conditions": conditions,
        "sample_count": len(samples),
        "audit_rows_used": len(records),
        "max_tokens": args.max_tokens,
        "summary": _summarize(records),
        "records": records,
    }
    path = out_dir / "qwen_static_eval.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
