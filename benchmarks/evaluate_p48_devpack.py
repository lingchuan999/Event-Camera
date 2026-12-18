#!/usr/bin/env python3
"""Phase 4.8 C/D: run the 40-item development pack through structured-output candidates.

Development pack ONLY (never the independent blind set). For each candidate the exact
serialized request body SHA-256 is computed before sending. Raw content, finish_reason,
completion_tokens and latency are preserved for every item, including failures.

Outputs per candidate:
  * valid-output rate (schema + enum), first-attempt basis
  * strict alert recall, binary recall incl. warn, hard-negative FPR
  * confusion matrix, per-class precision/recall, macro F1
  * Wilson 95% intervals for the three headline ratios
"""
import argparse
import base64
import csv
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import vlm_worker as vw

BASE_SCHEMA = {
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

MAXLEN_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "maxLength": 8},
        "action": {"type": "string", "maxLength": 8},
        "description": {"type": "string", "maxLength": 24},
        "level": {"type": "string", "enum": ["normal", "warn", "alert"]},
    },
    "required": ["target", "action", "description", "level"],
    "additionalProperties": False,
}

# The exact system prompt used by src/vlm_worker.py at the time of the run.
WORKER_SYSTEM_PROMPT = (
    "只输出JSON。先描述再定级。普通运动、速度快、轨迹变化、运动器材均属normal。"
    "仅明确可见危险如人员倒地、碰撞或火情选alert，疑似危险选warn。"
    "target目标、action动作各限6个汉字，description用15字以内中文描述可见事实。"
    "不确定时写未知，不要臆测。"
)

# The Phase 4.6/4.7 control system prompt (benchmarks/evaluate_p46_vlm_ctrl.py).
# Required to reproduce the Phase 4.7 P4_MODE_A baseline (strict 9/15, incl-warn 12/15, FPR 8/25).
P46_SYSTEM_PROMPT = (
    "你是边缘安防视觉语义研判助手。请根据画面内容客观判断是否存在明确安全异常"
    "（如人员跌倒倒地、碰撞打斗、火焰烟雾等）。若仅为正常行走、弯腰、坐下、取物或背景变化，"
    "请判为 normal；若存在疑似风险需关注判为 warn；若确认发生明确危险异常判为 alert。"
    "严格输出合法 JSON，包含 target、action、description、level 四个字段。"
)

SYSTEM_PROMPTS = {"worker": WORKER_SYSTEM_PROMPT, "p46": P46_SYSTEM_PROMPT}

CANDIDATES: Dict[str, Dict[str, Any]] = {
    "baseline_160": {"schema": BASE_SCHEMA, "max_tokens": 160},
    "maxlen_160": {"schema": MAXLEN_SCHEMA, "max_tokens": 160},
    "repeat_160": {"schema": BASE_SCHEMA, "max_tokens": 160, "repeat_penalty": 1.15},
    "maxlen_repeat_160": {"schema": MAXLEN_SCHEMA, "max_tokens": 160, "repeat_penalty": 1.15},
}

# P4_MODE_A is the Phase 4.7 control user prompt; kept identical for comparability.
P4_MODE_A = "实时运动监测事件上下文：{neutral_meta}。请分析画面并输出 JSON。"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def build_payload(candidate: str, img_bytes: bytes, user_prompt: str,
                  system_prompt: str = WORKER_SYSTEM_PROMPT) -> Dict[str, Any]:
    spec = CANDIDATES[candidate]
    b64 = base64.b64encode(img_bytes).decode("ascii")
    payload: Dict[str, Any] = {
        "model": "local-vlm",
        "max_tokens": spec["max_tokens"],
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": user_prompt},
            ]},
        ],
        "response_format": {"type": "json_object", "schema": spec["schema"]},
    }
    if "repeat_penalty" in spec:
        payload["repeat_penalty"] = spec["repeat_penalty"]
    return payload


def send(vlm_url: str, payload: Dict[str, Any], timeout_s: float = 40.0) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    out: Dict[str, Any] = {
        "request_body_sha256": hashlib.sha256(body).hexdigest(),
        "request_bytes": len(body),
        "http_status": None, "http_error": "", "content": "",
        "finish_reason": "", "completion_tokens": None, "prompt_tokens": None,
        "valid": False, "level": "error", "validation_error": "",
    }
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            f"{vlm_url.rstrip('/')}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            out["http_status"] = resp.status
            raw = json.loads(resp.read().decode("utf-8"))
        choice = raw["choices"][0]
        usage = raw.get("usage", {}) or {}
        out["content"] = choice.get("message", {}).get("content", "")
        out["finish_reason"] = choice.get("finish_reason", "")
        out["completion_tokens"] = usage.get("completion_tokens")
        out["prompt_tokens"] = usage.get("prompt_tokens")
        try:
            parsed = vw.parse_alert(out["content"].strip())
            out.update({"valid": True, "level": parsed["level"], "validation_error": ""})
        except Exception as exc:
            out.update({"valid": False, "level": "error", "validation_error": str(exc)})
    except urllib.error.HTTPError as exc:
        out["http_status"] = exc.code
        try:
            out["http_error"] = exc.read().decode("utf-8", errors="ignore")[:300]
        except Exception:
            out["http_error"] = str(exc)
        out["validation_error"] = out["http_error"] or f"http_{exc.code}"
    except Exception as exc:
        out["http_error"] = str(exc)
        out["validation_error"] = str(exc)
    out["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    return out


def score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    valid = [r for r in rows if r["valid"]]
    invalid = [r for r in rows if not r["valid"]]
    gt_alert = [r for r in rows if r["gt_level"] == "alert"]
    gt_warn = [r for r in rows if r["gt_level"] == "warn"]
    gt_normal = [r for r in rows if r["gt_level"] == "normal"]

    strict_hits = sum(1 for r in gt_alert if r["valid"] and r["level"] == "alert")
    incl_warn_hits = sum(1 for r in gt_alert if r["valid"] and r["level"] in ("alert", "warn"))
    warn_hits = sum(1 for r in gt_warn if r["valid"] and r["level"] == "warn")
    fp_any = sum(1 for r in gt_normal if r["valid"] and r["level"] != "normal")
    fp_strict = sum(1 for r in gt_normal if r["valid"] and r["level"] == "alert")

    cm: Dict[str, int] = {}
    for r in rows:
        pred = r["level"] if r["valid"] else "error"
        cm[f"{r['gt_level']}->{pred}"] = cm.get(f"{r['gt_level']}->{pred}", 0) + 1

    per_class: Dict[str, Any] = {}
    f1s: List[float] = []
    for cls in ("normal", "warn", "alert"):
        tp = sum(1 for r in rows if r["valid"] and r["gt_level"] == cls and r["level"] == cls)
        fp = sum(1 for r in rows if r["valid"] and r["gt_level"] != cls and r["level"] == cls)
        fn = sum(1 for r in rows if r["gt_level"] == cls and not (r["valid"] and r["level"] == cls))
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else None
        if f1 is not None:
            f1s.append(f1)
        per_class[cls] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4),
            "support": tp + fn,
        }

    lats = sorted(r["latency_ms"] for r in rows)
    p95 = lats[min(len(lats) - 1, max(0, int(round(0.95 * (len(lats) - 1)))))] if lats else None
    return {
        "total": n,
        "valid_count": len(valid),
        "invalid_count": len(invalid),
        "valid_rate": round(len(valid) / n, 4) if n else None,
        "valid_rate_ci95": list(wilson(len(valid), n)),
        "n_alert_gt": len(gt_alert),
        "n_warn_gt": len(gt_warn),
        "n_normal_gt": len(gt_normal),
        "strict_alert_hits": strict_hits,
        "strict_alert_recall": round(strict_hits / len(gt_alert), 4) if gt_alert else None,
        "strict_alert_recall_ci95": list(wilson(strict_hits, len(gt_alert))),
        "binary_incl_warn_hits": incl_warn_hits,
        "binary_anomaly_recall_incl_warn": round(incl_warn_hits / len(gt_alert), 4) if gt_alert else None,
        "binary_anomaly_recall_ci95": list(wilson(incl_warn_hits, len(gt_alert))),
        "warn_hits": warn_hits,
        "warn_recall": round(warn_hits / len(gt_warn), 4) if gt_warn else None,
        "warn_recall_ci95": list(wilson(warn_hits, len(gt_warn))),
        "hard_neg_fp_any": fp_any,
        "hard_neg_fpr_any_non_normal": round(fp_any / len(gt_normal), 4) if gt_normal else None,
        "hard_neg_fpr_any_ci95": list(wilson(fp_any, len(gt_normal))),
        "hard_neg_fp_strict_alert": fp_strict,
        "hard_neg_fpr_strict_alert": round(fp_strict / len(gt_normal), 4) if gt_normal else None,
        "error_count": len(invalid),
        "error_rate": round(len(invalid) / n, 4) if n else None,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "per_class": per_class,
        "confusion_matrix": dict(sorted(cm.items())),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "latency_ms": {
            "p50": lats[len(lats) // 2] if lats else None,
            "p95": p95,
            "max": lats[-1] if lats else None,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    ap.add_argument("--image-key", default="A")
    ap.add_argument("--timeout", type=float, default=40.0)
    ap.add_argument("--system-prompt", choices=sorted(SYSTEM_PROMPTS), default="worker")
    args = ap.parse_args()

    pack = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pack / "inference_manifest.json").read_text(encoding="utf-8"))
    gt_map = json.loads((pack / "gt_sealed.json").read_text(encoding="utf-8"))["gt"]
    items = manifest["items"]
    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    for c in candidates:
        if c not in CANDIDATES:
            raise SystemExit(f"unknown candidate: {c}")

    meta = {
        "pack_dir": str(pack), "image_key": args.image_key,
        "pack_manifest_sha256": hashlib.sha256((pack / "inference_manifest.json").read_bytes()).hexdigest(),
        "gt_sha256": hashlib.sha256((pack / "gt_sealed.json").read_bytes()).hexdigest(),
        "system_prompt_variant": args.system_prompt,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPTS[args.system_prompt].encode()).hexdigest(),
        "base_schema_sha256": hashlib.sha256(json.dumps(BASE_SCHEMA, sort_keys=True).encode()).hexdigest(),
        "maxlen_schema_sha256": hashlib.sha256(json.dumps(MAXLEN_SCHEMA, sort_keys=True).encode()).hexdigest(),
        "candidates": {c: {k: v for k, v in CANDIDATES[c].items()} for c in candidates},
        "vlm_url": args.vlm_url,
        "note": "development pack only; not an independent blind set",
    }
    (out_dir / "devpack_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for cand in candidates:
        rows: List[Dict[str, Any]] = []
        for it in items:
            sid = it["sample_id"]
            img_path = pack / it["images"][args.image_key]
            img_bytes = img_path.read_bytes()
            user_prompt = P4_MODE_A.format(neutral_meta=it["neutral_meta"])
            r = send(args.vlm_url, build_payload(cand, img_bytes, user_prompt,
                                             SYSTEM_PROMPTS[args.system_prompt]), args.timeout)
            row = {
                "candidate": cand, "sample_id": sid,
                "source_video": gt_map[sid].get("source_video", ""),
                "gt_level": gt_map[sid]["gt_level"],
                "subcategory": gt_map[sid].get("subcategory", ""),
                "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
                "request_body_sha256": r["request_body_sha256"],
                "request_bytes": r["request_bytes"],
                "http_status": r["http_status"], "http_error": r["http_error"],
                "valid": r["valid"], "level": r["level"],
                "validation_error": r["validation_error"],
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r["prompt_tokens"],
                "latency_ms": r["latency_ms"],
                "content": r["content"],
            }
            rows.append(row)
            print(f"[DEV] {cand:20s} {sid} gt={row['gt_level']:6s} pred={row['level']:6s} "
                  f"valid={row['valid']} finish={row['finish_reason']:8s} "
                  f"tok={row['completion_tokens']} lat={row['latency_ms']:.0f}ms", flush=True)
        summary[cand] = score(rows)
        all_rows.extend(rows)
        s = summary[cand]
        print(f"[DEV-SUMMARY] {cand:20s} valid={s['valid_count']}/{s['total']} "
              f"strict={s['strict_alert_hits']}/{s['n_alert_gt']} "
              f"inclWarn={s['binary_incl_warn_hits']}/{s['n_alert_gt']} "
              f"FPR={s['hard_neg_fp_any']}/{s['n_normal_gt']} macroF1={s['macro_f1']}", flush=True)

    with open(out_dir / "devpack_raw.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["candidate", "sample_id", "source_video", "gt_level", "subcategory",
                  "image_sha256", "request_body_sha256", "request_bytes", "http_status",
                  "http_error", "valid", "level", "validation_error", "finish_reason",
                  "completion_tokens", "prompt_tokens", "latency_ms", "content"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    (out_dir / "devpack_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
