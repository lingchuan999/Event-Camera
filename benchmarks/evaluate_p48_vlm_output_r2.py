#!/usr/bin/env python3
"""Phase 4.8 C round 2: single-variable candidates against the repetition-loop root cause.

Round 1 findings (kept as evidence, not overwritten):
  * ``response_format`` json_schema IS honoured (field names/order correct) but the model
    degenerates into a repetition loop inside the ``description`` string and always ends with
    ``finish_reason=length``; raising max_tokens 160 -> 224 -> 256 does not help.
  * a top-level ``grammar`` payload returns HTTP 500 on this llama-server build
    ("Unexpected empty grammar stack after accepting piece").

Round 2 varies exactly one factor per candidate on top of the round-1 baseline:
  - maxlen_160 / maxlen_256 : JSON Schema string ``maxLength`` (forces the string to close)
  - repeat_160              : ``repeat_penalty`` 1.15
  - dry_160                 : ``dry_multiplier`` 0.8 (DRY anti-repetition sampler)
  - maxlen_repeat_160       : maxLength + repeat_penalty (only if both singles are insufficient)
  - gbnf_nows_160           : simplified GBNF without the optional-whitespace rule
"""
import argparse
import base64
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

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

GBNF_NOWS = (
    'root ::= "{\\"target\\":" jstring ",\\"action\\":" jstring '
    '",\\"description\\":" jstring ",\\"level\\":" level "}"\n'
    'level ::= "\\"normal\\"" | "\\"warn\\"" | "\\"alert\\""\n'
    'jstring ::= "\\"" ( [^"\\\\] | "\\\\" ["\\\\/bfnrt] )* "\\""\n'
)

SYSTEM_PROMPT = (
    "只输出JSON。先描述再定级。普通运动、速度快、轨迹变化、运动器材均属normal。"
    "仅明确可见危险如人员倒地、碰撞或火情选alert，疑似危险选warn。"
    "target目标、action动作各限6个汉字，description用15字以内中文描述可见事实。"
    "不确定时写未知，不要臆测。"
)

CANDIDATES = {
    "baseline_160": {"schema": BASE_SCHEMA, "max_tokens": 160},
    "maxlen_160": {"schema": MAXLEN_SCHEMA, "max_tokens": 160},
    "maxlen_256": {"schema": MAXLEN_SCHEMA, "max_tokens": 256},
    "repeat_160": {"schema": BASE_SCHEMA, "max_tokens": 160, "repeat_penalty": 1.15},
    "dry_160": {"schema": BASE_SCHEMA, "max_tokens": 160, "dry_multiplier": 0.8},
    "maxlen_repeat_160": {"schema": MAXLEN_SCHEMA, "max_tokens": 160, "repeat_penalty": 1.15},
    "gbnf_nows_160": {"grammar": GBNF_NOWS, "max_tokens": 160},
}


def build_prompt(dets: str, past: int) -> str:
    prompt = f"有效历史帧{past}张。目标与速度（右下为正）：{dets[:160]}。"
    if not past:
        prompt += "缺少历史，不推断运动方向。"
    return prompt


def encode_user_content(image_path: str, prompt: str) -> List[Dict[str, Any]]:
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ]


def build_payload(candidate: str, image_path: str, dets: str, past: int) -> Dict[str, Any]:
    spec = CANDIDATES[candidate]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": encode_user_content(image_path, build_prompt(dets, past))},
    ]
    payload: Dict[str, Any] = {
        "model": "local-vlm",
        "max_tokens": spec["max_tokens"],
        "temperature": 0.0,
        "messages": messages,
    }
    if "grammar" in spec:
        payload["grammar"] = spec["grammar"]
    else:
        payload["response_format"] = {"type": "json_object", "schema": spec["schema"]}
    for k in ("repeat_penalty", "dry_multiplier"):
        if k in spec:
            payload[k] = spec[k]
    return payload


def validate_content(content: str) -> Dict[str, Any]:
    try:
        parsed = vw.parse_alert(content.strip())
        return {"valid": True, "level": parsed["level"], "error": ""}
    except Exception as exc:
        return {"valid": False, "level": "error", "error": str(exc)}


def send(vlm_url: str, payload: Dict[str, Any], timeout_s: float = 40.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    out: Dict[str, Any] = {
        "request_body_sha256": hashlib.sha256(body).hexdigest(),
        "request_bytes": len(body),
        "http_status": None, "http_error": "", "content": "",
        "finish_reason": "", "completion_tokens": None, "prompt_tokens": None,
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
    except urllib.error.HTTPError as exc:
        out["http_status"] = exc.code
        try:
            out["http_error"] = exc.read().decode("utf-8", errors="ignore")[:500]
        except Exception:
            out["http_error"] = str(exc)
    except Exception as exc:
        out["http_error"] = str(exc)
    out["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    val = validate_content(out["content"]) if out["content"] else {
        "valid": False, "level": "error", "error": out["http_error"] or "empty_response"}
    out.update({"valid_json_schema": val["valid"], "level": val["level"],
                "validation_error": val["error"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    for c in candidates:
        if c not in CANDIDATES:
            raise SystemExit(f"unknown candidate: {c}")

    meta = {
        "vlm_url": args.vlm_url, "reps": args.reps, "candidates": candidates,
        "candidate_specs": {c: {k: (v if k != "schema" else "schema") for k, v in CANDIDATES[c].items()}
                            for c in candidates},
        "cases": cases,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "base_schema_sha256": hashlib.sha256(json.dumps(BASE_SCHEMA, sort_keys=True).encode()).hexdigest(),
        "maxlen_schema_sha256": hashlib.sha256(json.dumps(MAXLEN_SCHEMA, sort_keys=True).encode()).hexdigest(),
        "gbnf_nows_sha256": hashlib.sha256(GBNF_NOWS.encode()).hexdigest(),
    }
    (out_dir / "experiment_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for case in cases:
        cid = case["case_id"]
        for cand in candidates:
            payload = build_payload(cand, case["image"], case["dets"], int(case.get("past_frames", 2)))
            attempts = []
            for rep in range(1, args.reps + 1):
                r = send(args.vlm_url, payload)
                rows.append({
                    "case_id": cid, "candidate": cand, "rep": rep,
                    "image_sha256": hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest(),
                    "request_body_sha256": r["request_body_sha256"], "request_bytes": r["request_bytes"],
                    "http_status": r["http_status"], "http_error": r["http_error"],
                    "valid_json_schema": r["valid_json_schema"], "level": r["level"],
                    "validation_error": r["validation_error"], "finish_reason": r["finish_reason"],
                    "completion_tokens": r["completion_tokens"], "prompt_tokens": r["prompt_tokens"],
                    "latency_ms": r["latency_ms"], "content": r["content"],
                })
                attempts.append(r)
                print(f"[C2] {cid} {cand:20s} rep={rep:02d} valid={r['valid_json_schema']} "
                      f"finish={r['finish_reason']:8s} tok={r['completion_tokens']} "
                      f"lat={r['latency_ms']:.0f}ms level={r['level']}", flush=True)
            valid = [a for a in attempts if a["valid_json_schema"]]
            lats = sorted(a["latency_ms"] for a in attempts)
            summary[f"{cid}|{cand}"] = {
                "case_id": cid, "candidate": cand, "n": len(attempts),
                "valid_count": len(valid),
                "valid_rate": round(len(valid) / max(1, len(attempts)), 4),
                "invalid_count": len(attempts) - len(valid),
                "finish_reasons": dict(Counter(a["finish_reason"] for a in attempts)),
                "completion_tokens_min": min((a["completion_tokens"] or 0) for a in attempts),
                "completion_tokens_max": max((a["completion_tokens"] or 0) for a in attempts),
                "latency_p50_ms": lats[len(lats) // 2] if lats else None,
                "latency_p95_ms": lats[min(len(lats) - 1, max(0, int(round(0.95 * (len(lats) - 1)))))] if lats else None,
                "latency_max_ms": lats[-1] if lats else None,
                "levels": dict(Counter(a["level"] for a in attempts)),
                "http_statuses": dict(Counter(str(a["http_status"]) for a in attempts)),
            }

    with open(out_dir / "vlm_output_raw.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["case_id", "candidate", "rep", "image_sha256", "request_body_sha256", "request_bytes",
                  "http_status", "http_error", "valid_json_schema", "level", "validation_error",
                  "finish_reason", "completion_tokens", "prompt_tokens", "latency_ms", "content"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    (out_dir / "vlm_output_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
