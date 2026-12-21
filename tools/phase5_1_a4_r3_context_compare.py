#!/usr/bin/env python3
"""R3 context-window comparison: same formal packet at -c 1024 vs -c 4096.

Builds packets with the production ``build_review_packet`` / prompt path and
records packet layout (to prove the montage is not down-scaled/truncated by
our code), HTTP stage, finish_reason, usage, reasoning length and parsed
label. No answer is fabricated; failures are recorded verbatim.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from object_evidence import (  # noqa: E402
    EvidenceConfig, TrackEvidenceStore, build_review_packet, image_sharpness,
)
from object_review import (  # noqa: E402
    OBJECT_REVIEW_SYSTEM, ObjectTrack, build_review_prompt, call_vlm_bytes,
    parse_review_response,
)


def detailed_crop(size=(480, 360), variant=0) -> Image.Image:
    img = Image.new("RGB", size, (52, 58, 70))
    d = ImageDraw.Draw(img)
    w, h = size
    # USB-like body + connector + fine stripes; distinct per variant
    for i in range(0, w, 24):
        d.line([(i + variant * 5, 0), (i + variant * 5, h)], fill=(86, 96, 114), width=2)
    d.rounded_rectangle([w // 6, h // 3, w * 2 // 3, h * 2 // 3],
                        radius=max(3, w // 40), fill=(26, 30, 44))
    d.rectangle([w * 2 // 3, h // 3 + h // 16, w * 5 // 6, h * 2 // 3 - h // 16],
                fill=(188, 192, 200))
    for j in range(3):
        yy = h // 3 + h // 12 + j * h // 10
        d.rectangle([w * 11 // 16, yy, w * 4 // 5, yy + max(2, h // 40)],
                    fill=(58, 60, 66))
    if variant:
        img = img.rotate(variant * 17.0, resample=Image.BILINEAR,
                         fillcolor=(52, 58, 70))
    return img


def make_evidence(size, n_crops=3):
    cfg = EvidenceConfig()
    store = TrackEvidenceStore(cfg)
    key = "ctx|probe|1|g1"
    for i in range(n_crops):
        img = detailed_crop(size, i)
        store.add_crop(key, 1000.0 + i * 250.0, img,
                       (100, 100, img.width, img.height),
                       img.width, img.height)
    ctx = detailed_crop((320, 180), 0)
    store.add_context(key, 1200.0, ctx)
    ev = store.select(key, 1900.0)
    if ev.status != "ok":
        raise SystemExit(f"probe evidence not ok: {ev.reason} {ev.meta}")
    return ev


def make_track(now_ms):
    return ObjectTrack(
        camera_id="probe", session_id="ctx", track_id=1, generation=1,
        box=(0.5, 0.5, 0.2, 0.2), px_box=(100, 100, 480, 360),
        frame_w=1280, frame_h=720, first_seen_ms=now_ms - 2000.0,
        last_seen_ms=now_ms, last_source_ms=now_ms,
        yolo_hint="cell phone",
    )


def run_probe(url, label, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, size in (("standard_3x96x72", (96, 72)),
                       ("large_3x480x360", (480, 360)),
                       ("max_3x480x480", (480, 480))):
        ev = make_evidence(size)
        packet, layout = build_review_packet(
            ev, max_width=1600, jpeg_quality=90)
        prompt = build_review_prompt(make_track(1900.0), ev, 1900.0)
        stats: dict = {"requests": 0}
        stage, raw, parsed, error = "start", "", None, ""
        started = time.monotonic()
        try:
            raw = call_vlm_bytes(
                url, packet, prompt, OBJECT_REVIEW_SYSTEM,
                timeout=90.0, max_tokens=640, stats=stats)
            stage = "http_ok"
            try:
                parsed = parse_review_response(raw, expected_track_id=1)
                stage = "parse_ok"
            except Exception as exc:  # noqa: BLE001
                stage = "parse_fail"
                error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            stage = "http_error"
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        results.append({
            "probe": name,
            "context_label": label,
            "packet_size": [packet.width if hasattr(packet, "width") else layout["width"],
                            layout["height"]],
            "packet_layout": layout,
            "packet_bytes": len(packet),
            "packet_sha256": __import__("hashlib").sha256(packet).hexdigest(),
            "stage": stage,
            "error": error,
            "elapsed_s": round(elapsed, 3),
            "model_requests": int(stats.get("requests", 0)),
            "finish_reason": (stats.get("finish_reasons") or [None])[-1],
            "reasoning_chars": stats.get("reasoning_chars", []),
            "usage": stats.get("usage", []),
            "raw_preview": raw[:400],
            "parsed": parsed,
        })
        print(f"{label} {name}: stage={stage} req={stats.get('requests', 0)} "
              f"usage={stats.get('usage')} parsed={parsed}", flush=True)
    payload = {"context_label": label, "vlm_url": url,
               "records": results}
    path = out_dir / f"context_probe_{label}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print(f"WROTE {path}")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18099")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    run_probe(args.vlm_url, args.label, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
