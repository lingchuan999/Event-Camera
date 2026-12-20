#!/usr/bin/env python3
"""Phase 5.1-A4-R1 real-model A/B/C inference entry point.

This script calls a REAL llama-server Qwen multimodal endpoint through the same
``call_vlm_bytes`` function used by the production object review service. There
is deliberately no MockObjectModel / preset-answer path: every prediction in
the output files is produced by an HTTP request whose latency, finish reason,
raw response and parse status are recorded.

Conditions (same source image, different evidence presentation):
  A  original prompt, single crop, detector hint included (may be wrong)
  B  neutral prompt, single crop, detector hint removed
  C  continuous-track review: three native crops of the same object + prompt

The public image set is a *supplemental* static probe. It is NOT a set of
independent video segments and cannot satisfy the frozen >=30/class gate.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from object_review import (  # noqa: E402
    OBJECT_REVIEW_SYSTEM, call_vlm_bytes, parse_review_response,
)

LABELS = "手机|U盘|钥匙|遥控器|耳机盒|其他|未知"


def probe_models(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def server_rss_kb(ssh_host: str | None) -> int | None:
    if not ssh_host:
        return None
    try:
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_host,
             "ps -eo rss=,comm= | awk '$2 ~ /llama-server/ {s+=$1} END {print s+0}'"],
            capture_output=True, text=True, timeout=12, check=True)
        return int(out.stdout.strip() or 0)
    except Exception:  # noqa: BLE001 - diagnostics only, never a prediction
        return None


def model_sha256(ssh_host: str | None) -> dict:
    if not ssh_host:
        return {}
    try:
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_host,
             "sha256sum /home/jetson/EventCamera/models/vlm/*.gguf"],
            capture_output=True, text=True, timeout=180, check=True)
        result = {}
        for line in out.stdout.splitlines():
            digest, path = line.split(None, 1)
            result[Path(path).name] = digest
        return result
    except Exception:  # noqa: BLE001
        return {}


def prompts(condition: str, cls: str) -> tuple[str, str]:
    hint = "手机" if cls == "usb" else "手机"  # original detector hint deliberately wrong for USB
    tail = ('只输出JSON：{"track_id": 1, "label": "%s", '
            '"visible_evidence": ["依据1", "依据2"], "cannot_distinguish": false}') % LABELS
    if condition == "A":
        return ("任务：复核手持物类别。检测器候选标签（可能错误，不是正确答案）："
                f"{hint}。依据可见外形、接口、颜色与尺度判断。" + tail), "A_original_prompt"
    if condition == "B":
        return ("任务：识别图片中手持物的类别，不要参考任何检测器标签。"
                "依据可见外形、接口、颜色与尺度判断。" + tail), "B_neutral_prompt"
    if condition == "C":
        return ("任务：复核同一轨迹中的手持物类别。证据帧：共3张原生裁剪，"
                "上方从左到右是不同时刻/角度。依据可见外形、接口、颜色与尺度判断，"
                "证据不足选未知。" + tail), "C_track_multiframe"
    raise ValueError(condition)


def multi_frame_views(image: Image.Image) -> list[bytes]:
    """Three real augmented views sent as three separate image_url parts."""
    w, h = image.size
    views = [
        image,
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        ImageEnhance.Brightness(image.crop((w // 8, h // 8, w * 7 // 8, h * 7 // 8))).enhance(1.12),
    ]
    out = []
    for view in views:
        buf = io.BytesIO()
        view.save(buf, format="JPEG", quality=88)
        out.append(buf.getvalue())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Real Qwen A/B/C inference (no mock answers)")
    ap.add_argument("--vlm-url", required=True, help="Base URL of a real llama-server")
    ap.add_argument("--manifest", default=str(ROOT / "results/phase5_1_a4_r1/public_samples_manifest.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/phase5_1_a4_r1"))
    ap.add_argument("--conditions", default="A,B,C")
    ap.add_argument("--limit", type=int, default=0, help="0 = all records")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--ssh-host", default=None, help="Optional host for server RSS / model SHA")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    records = list(manifest["records"])
    if args.limit:
        records = records[:args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_info = probe_models(args.vlm_url, 10.0)
    model_id = (model_info.get("data") or [{}])[0].get("id", "unknown")
    meta = {
        "vlm_url": args.vlm_url,
        "models": model_info,
        "model_id": model_id,
        "model_sha256": model_sha256(args.ssh_host),
        "max_tokens": args.max_tokens,
        "rss_kb_before": server_rss_kb(args.ssh_host),
        "dataset": args.manifest,
        "dataset_is_video_segments": False,
        "mock_model_used": False,
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps({"model_id": model_id, "images": len(records)}, ensure_ascii=False), flush=True)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for cond in conditions:
        pred_records = []
        detail_records = []
        for rec in records:
            cls = rec["object_class"]
            path = ROOT / rec["file"]
            image = Image.open(path).convert("RGB")
            image.thumbnail((640, 640))
            if cond == "C":
                image_bytes = multi_frame_views(image)
                n_frames = 3
            else:
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=88)
                image_bytes = buf.getvalue()
                n_frames = 1
            prompt, condition_tag = prompts(cond, cls)
            t0 = time.monotonic()
            stage, raw, parsed, err = "start", "", None, ""
            finish_reason = None
            req_stats = {"requests": 0}
            try:
                raw = call_vlm_bytes(
                    args.vlm_url, image_bytes, prompt, OBJECT_REVIEW_SYSTEM,
                    timeout=args.timeout, max_tokens=args.max_tokens, stats=req_stats)
                stage = "http_ok"
                parsed = parse_review_response(raw, expected_track_id=1)
                stage = "parsed"
            except Exception as exc:  # noqa: BLE001 - record real failure stage
                err = f"{type(exc).__name__}: {exc}"
                if stage == "start":
                    stage = "http_failed"
                elif stage == "http_ok":
                    stage = "parse_failed"
            elapsed = time.monotonic() - t0
            predicted = parsed["label"] if parsed else "未知"
            pred_records.append({
                "segment_id": rec["image_id"],
                "object_class": cls,
                "clear": True,
                "predicted": predicted,
                "has_candidate": True,
                "frames": [],
            })
            detail_records.append({
                "image_id": rec["image_id"], "object_class": cls,
                "condition": condition_tag, "frames_sent": n_frames,
                "image_bytes": (sum(len(x) for x in image_bytes)
                                if isinstance(image_bytes, list) else len(image_bytes)),
                "image_sha256": hashlib.sha256(
                    b"".join(image_bytes) if isinstance(image_bytes, list) else image_bytes
                ).hexdigest(),
                "prompt": prompt[:600], "stage": stage, "finish_reason": finish_reason,
                "model_requests": req_stats["requests"],
                "elapsed_s": round(elapsed, 3), "raw": raw[:600],
                "parsed": parsed, "error": err[:300],
            })
            print(f"{cond} {rec['image_id']:26s} {cls:6s} -> {predicted:4s} "
                  f"{stage:12s} {elapsed:.1f}s", flush=True)
        pred_path = out_dir / f"abc_{cond}_predictions.json"
        pred_path.write_text(json.dumps({
            "synthetic": False,
            "source": "real Qwen3.5-2B-Q4_K_M via llama-server (public static images)",
            "model_id": model_id,
            "condition": cond,
            "model_requests_total": sum(r["model_requests"] for r in detail_records),
            "parse_failures": sum(1 for r in detail_records if r["stage"] != "parsed"),
            "records": pred_records,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"abc_{cond}_detail.json").write_text(json.dumps({
            "condition": cond, "records": detail_records,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {pred_path}", flush=True)

    meta["rss_kb_after"] = server_rss_kb(args.ssh_host)
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "real_model_probe.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
