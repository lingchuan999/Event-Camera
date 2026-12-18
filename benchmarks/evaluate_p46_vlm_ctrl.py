#!/usr/bin/env python3
"""Phase 4.6 A4: Controlled VLM re-check on soak_7200 frames 175, 208, 275
(reconstructed original prompt vs velocity-stripped vs simplified vs masked-event, 3 reps each)
with real serialized HTTP request-body SHA-256 computed immediately before sending.
"""
import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import vlm_worker as vw

SYSTEM_PROMPT = (
    "你是边缘安防视觉语义研判助手。请根据画面内容客观判断是否存在明确安全异常"
    "（如人员跌倒倒地、碰撞打斗、火焰烟雾等）。若仅为正常行走、弯腰、坐下、取物或背景变化，"
    "请判为 normal；若存在疑似风险需关注判为 warn；若确认发生明确危险异常判为 alert。"
    "严格输出合法 JSON，包含 target、action、description、level 四个字段。"
)
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string"},
        "action": {"type": "string"},
        "description": {"type": "string"},
        "level": {"type": "string", "enum": ["normal", "warn", "alert"]},
    },
    "required": ["target", "action", "description", "level"],
    "additionalProperties": False,
}


def mask_bottom_right(img_bytes: bytes) -> bytes:
    im = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    im[h // 2 :, w // 2 :] = (32, 32, 32)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    return buf.tobytes()


def strip_velocity_numbers(dets_str: str) -> str:
    return re.sub(r"\s*dx=-?\d+\s+dy=-?\d+\s*px/s", "", dets_str).strip()


def build_serialized_request(img_bytes: bytes | None, prompt_text: str, max_tokens: int = 160) -> tuple[bytes, str]:
    """Build exact serialized JSON HTTP request body and compute its SHA-256 prior to send."""
    content: List[Dict[str, Any]] = []
    if img_bytes is not None:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt_text})
    payload = {
        "model": "qwen3.5-2b",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object", "schema": JSON_SCHEMA},
    }
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return body, hashlib.sha256(body).hexdigest()


def send_serialized(vlm_url: str, body: bytes, req_sha: str, timeout_s: float = 30.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            http_status = resp.status
            raw = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.monotonic() - t0) * 1000.0
        txt = raw["choices"][0]["message"]["content"]
        fr = raw["choices"][0].get("finish_reason", "")
        usage = raw.get("usage", {})
        parsed = vw.parse_alert(txt)
        return {
            "ok": True,
            "http_status": http_status,
            "request_body_sha256": req_sha,
            "level": parsed["level"],
            "description": parsed.get("description", ""),
            "finish_reason": fr,
            "completion_tokens": usage.get("completion_tokens"),
            "latency_ms": round(dt_ms, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "http_status": None,
            "request_body_sha256": req_sha,
            "level": "error",
            "description": str(exc),
            "finish_reason": "exception",
            "completion_tokens": None,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak-dir", required=True)
    ap.add_argument("--audit-csv", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    soak_dir = Path(args.soak_dir)
    snaps = soak_dir / "logs" / "snapshots"
    # Pick one alert-producing record for each of 175, 208, 275
    picked = {}
    with open(args.audit_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sf = int(row["src_frame"])
            if sf in (175, 208, 275) and row["level"] == "alert" and sf not in picked:
                picked[sf] = row

    out_frames = {}
    for sf in (175, 208, 275):
        row = picked.get(sf)
        if not row:
            continue
        orig_b = (snaps / row["snapshot"]).read_bytes()
        mask_b = mask_bottom_right(orig_b)
        dets_orig = row["dets"]
        dets_no_vel = strip_velocity_numbers(dets_orig)
        act = row["activity_pct"]

        p_recon = f"四格图（前两格历史、左下当前、右下事件）。活跃度={act}%，检测目标={dets_orig}。请判断是否存在明确危险异常并输出 JSON。"
        p_novel = f"四格图（前两格历史、左下当前、右下事件）。活跃度={act}%，检测目标={dets_no_vel}。请判断是否存在明确危险异常并输出 JSON。"
        p_simple = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"

        conds = [
            ("C1_reconstructed_orig_prompt", orig_b, p_recon, "reconstructed_from_alerts_jsonl"),
            ("C2_velocity_numbers_removed", orig_b, p_novel, "velocity_stripped"),
            ("C3_simplified_prompt", orig_b, p_simple, "simplified"),
            ("C4_masked_event_reconstructed_prompt", mask_b, p_recon, "reconstructed_prompt_no_color_event"),
            ("C5_masked_event_simplified_prompt", mask_b, p_simple, "simplified_no_color_event"),
        ]
        fres = {
            "source_trigger_id": int(row["trigger_id"]),
            "snapshot": row["snapshot"],
            "historical_soak_level": row["level"],
            "historical_soak_desc": row["description"],
            "provenance_note": "Original runtime HTTP request body was not logged in soak_7200; C1/C4 prompts are explicitly reconstructed from alerts.jsonl fields.",
            "conditions": {},
        }
        for cname, img_b, prm, prov in conds:
            body, req_sha = build_serialized_request(img_b, prm, max_tokens=160)
            reps = [send_serialized(args.vlm_url, body, req_sha) for _ in range(3)]
            fres["conditions"][cname] = {
                "prompt_provenance": prov,
                "request_body_sha256": req_sha,
                "levels_3reps": [r["level"] for r in reps],
                "deterministic": len({r["level"] for r in reps}) == 1,
                "reps": reps,
            }
            print(f"[A4 sf={sf}] {cname:36s} sha={req_sha[:12]} levels={[r['level'] for r in reps]}", flush=True)
        out_frames[str(sf)] = fres

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"frames": out_frames}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A4 controlled VLM study to {out_p}")


if __name__ == "__main__":
    main()
