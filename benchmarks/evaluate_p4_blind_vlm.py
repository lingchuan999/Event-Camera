#!/usr/bin/env python3
"""Phase 4 P1-3: 7-Mode Blind VLM Evaluation on Unseen Held-Out Real Videos (40 sources).
Modes:
  A: 4-panel montage (2 past RGB + current RGB + event) + neutral motion meta
  B: Full current RGB + neutral motion meta
  C: Auto motion ROI + neutral motion meta (zero GT fallback)
  D: Full RGB + Auto ROI + past RGB + event + neutral motion meta
  E: Text-only (neutral motion meta only, no image)
  F: Image-only (Mode D image, no motion meta)
  G: Shuffled image-text pairing (Mode D image paired with another sample's meta)

Strictly separates inference (inference_manifest.json only) from scoring (gt_sealed.json).
"""
import argparse
import base64
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def call_vlm(vlm_url: str, img_bytes: bytes | None, prompt_text: str, max_tokens: int = 160, timeout_s: float = 30.0) -> Dict[str, Any]:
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
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.monotonic() - t0) * 1000.0
        txt = raw["choices"][0]["message"]["content"]
        finish_reason = raw["choices"][0].get("finish_reason", "")
        try:
            parsed = vw.parse_alert(txt)
            return {
                "ok": True,
                "level": parsed["level"],
                "target": parsed.get("target", ""),
                "action": parsed.get("action", ""),
                "description": parsed.get("description", ""),
                "latency_ms": round(dt_ms, 2),
                "finish_reason": finish_reason,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "level": "error",
                "target": "",
                "action": "",
                "description": "",
                "latency_ms": round(dt_ms, 2),
                "finish_reason": finish_reason,
                "error": f"parse_error:{exc}",
            }
    except Exception as exc:
        dt_ms = (time.monotonic() - t0) * 1000.0
        return {
            "ok": False,
            "level": "error",
            "target": "",
            "action": "",
            "description": "",
            "latency_ms": round(dt_ms, 2),
            "finish_reason": "http_error",
            "error": f"http_error:{exc}",
        }


def score_mode(preds: List[Dict[str, Any]], gt_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    cm = Counter()
    lats = []
    n_err = 0
    n_alert_gt = 0
    n_alert_strict_tp = 0
    n_alert_bin_tp = 0
    n_norm_gt = 0
    n_norm_fp_any = 0
    n_norm_fp_alert = 0

    for p in preds:
        sid = p["sample_id"]
        gt = gt_map[sid]["gt_level"]
        pr = p["level"]
        cm[f"{gt}->{pr}"] += 1
        lats.append(p["latency_ms"])
        if pr == "error":
            n_err += 1
        if gt == "alert":
            n_alert_gt += 1
            if pr == "alert":
                n_alert_strict_tp += 1
            if pr in ("alert", "warn"):
                n_alert_bin_tp += 1
        elif gt == "normal":
            n_norm_gt += 1
            if pr in ("alert", "warn"):
                n_norm_fp_any += 1
            if pr == "alert":
                n_norm_fp_alert += 1

    strict_rec = n_alert_strict_tp / max(1, n_alert_gt)
    bin_rec = n_alert_bin_tp / max(1, n_alert_gt)
    fpr_any = n_norm_fp_any / max(1, n_norm_gt)
    fpr_alert = n_norm_fp_alert / max(1, n_norm_gt)
    bin_acc = (n_alert_bin_tp + (n_norm_gt - n_norm_fp_any)) / max(1, n_alert_gt + n_norm_gt)

    return {
        "total": len(preds),
        "n_alert_gt": n_alert_gt,
        "n_normal_gt": n_norm_gt,
        "n_warn_gt": 0,
        "strict_alert_recall": round(strict_rec, 4),
        "strict_alert_recall_ci95": wilson_ci_95(n_alert_strict_tp, n_alert_gt),
        "binary_anomaly_recall_incl_warn": round(bin_rec, 4),
        "binary_anomaly_recall_ci95": wilson_ci_95(n_alert_bin_tp, n_alert_gt),
        "hard_neg_fpr_any_non_normal": round(fpr_any, 4),
        "hard_neg_fpr_any_ci95": wilson_ci_95(n_norm_fp_any, n_norm_gt),
        "hard_neg_fpr_strict_alert": round(fpr_alert, 4),
        "binary_accuracy": round(bin_acc, 4),
        "error_count": n_err,
        "error_rate": round(n_err / max(1, len(preds)), 4),
        "confusion_matrix": dict(sorted(cm.items())),
        "latency_ms": {
            "p50": round(float(np.percentile(lats, 50)), 1) if lats else 0.0,
            "p95": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
            "p99": round(float(np.percentile(lats, 99)), 1) if lats else 0.0,
        },
        "three_class_claim": "NOT_CLAIMED (warn_gt == 0)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--modes", default="A,B,C,D,E,F,G")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    pack = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Inference reads ONLY inference_manifest.json (strictly blind)
    inf_manifest = json.loads((pack / "inference_manifest.json").read_text(encoding="utf-8"))
    items = inf_manifest["items"]
    modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]

    preds_path = out_dir / "heldout_blind_preds.json"
    all_preds: Dict[str, List[Dict[str, Any]]] = {}
    if preds_path.exists():
        all_preds = json.loads(preds_path.read_text(encoding="utf-8"))

    # Deterministic shuffled meta mapping for Mode G
    rng = random.Random(42)
    metas = [it["neutral_meta"] for it in items]
    shuffled_metas = metas[:]
    rng.shuffle(shuffled_metas)
    if len(items) > 1:
        for i in range(len(items)):
            if shuffled_metas[i] == metas[i]:
                j = (i + 1) % len(items)
                shuffled_metas[i], shuffled_metas[j] = shuffled_metas[j], shuffled_metas[i]

    for mode in modes:
        if mode in all_preds and len(all_preds[mode]) == len(items):
            print(f"[SKIP-RESUME] Mode {mode} already complete ({len(items)} items)", flush=True)
            continue
        mode_preds = []
        print(f"[BLIND-VLM] Running Mode {mode} on {len(items)} unseen held-out videos...", flush=True)
        for idx, it in enumerate(items):
            sid = it["sample_id"]
            if mode in ("A", "B", "C", "D"):
                img_bytes = (pack / it["images"][mode]).read_bytes()
                prompt = f"实时运动监测事件上下文：{it['neutral_meta']}。请分析画面并输出 JSON。"
            elif mode == "E":
                img_bytes = None
                prompt = f"仅提供文本运动摘要（无图像）：{it['neutral_meta']}。请输出 JSON。"
            elif mode == "F":
                img_bytes = (pack / it["images"]["D"]).read_bytes()
                prompt = "请仅根据画面内容分析是否存在安全异常，并输出 JSON。"
            elif mode == "G":
                img_bytes = (pack / it["images"]["D"]).read_bytes()
                prompt = f"实时运动监测事件上下文：{shuffled_metas[idx]}。请分析画面并输出 JSON。"
            else:
                raise ValueError(f"Unknown mode: {mode}")

            r = call_vlm(args.vlm_url, img_bytes, prompt, max_tokens=args.max_tokens)
            mode_preds.append({"sample_id": sid, "mode": mode, **r})
        all_preds[mode] = mode_preds
        tmp = preds_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_preds, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(preds_path)

    # Unseal GT strictly AFTER inference completes
    gt_map = json.loads((pack / "gt_sealed.json").read_text(encoding="utf-8"))["gt"]
    summary = {
        "split": "heldout_test_unseen",
        "total_independent_videos": len(items),
        "modes": {},
    }
    for mode in modes:
        sc = score_mode(all_preds[mode], gt_map)
        summary["modes"][mode] = sc
        print(
            f"[MODE {mode}] strictAlertRec={sc['strict_alert_recall']*100:.1f}% "
            f"binRec={sc['binary_anomaly_recall_incl_warn']*100:.1f}% "
            f"hardNegFPR={sc['hard_neg_fpr_any_non_normal']*100:.1f}% "
            f"err={sc['error_count']} P95={sc['latency_ms']['p95']}ms | CM={sc['confusion_matrix']}",
            flush=True,
        )

    out_summary = out_dir / "heldout_blind_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved held-out blind VLM evaluation to {out_summary}")


if __name__ == "__main__":
    main()
