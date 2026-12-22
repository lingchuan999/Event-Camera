#!/usr/bin/env python3
"""Phase 4.8 C: VLM structured-output reliability experiment.

Fixes model, image, user prompt, temperature=0, max_tokens and server (--reasoning-budget 0)
and varies ONLY the structured-output constraint / token budget per candidate:
  - current_160:      exact current vlm_worker payload (OpenAI wrapper json_schema, 160 tokens)
  - jsonschema_160:   legacy llama.cpp response_format {"type":"json_object","schema":...}, 160
  - jsonschema_224:   same schema, 224 tokens
  - jsonschema_256:   same schema, 256 tokens
  - grammar_160:      top-level GBNF `grammar` constraining the same JSON object, 160 tokens
  - grammar_256:      same GBNF grammar, 256 tokens
Each candidate is repeated >=10 times per recoverable case. Raw response text, finish_reason,
completion_tokens and request-body SHA-256 are preserved (no silent drops).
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

ALERT_SCHEMA = {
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

GBNF_ALERT = r'''root ::= "{" ws "\"target\"" ws ":" ws jstring ws "," ws "\"action\"" ws ":" ws jstring ws "," ws "\"description\"" ws ":" ws jstring ws "," ws "\"level\"" ws ":" ws level ws "}"
level ::= "\"normal\"" | "\"warn\"" | "\"alert\""
jstring ::= "\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
ws ::= [ \t\n]*
'''

SYSTEM_PROMPT = (
    "只输出JSON。先描述再定级。普通运动、速度快、轨迹变化、运动器材均属normal。"
    "仅明确可见危险如人员倒地、碰撞或火情选alert，疑似危险选warn。"
    "target目标、action动作各限6个汉字，description用15字以内中文描述可见事实。"
    "不确定时写未知，不要臆测。"
)
UPDATED_SYSTEM_PROMPT = SYSTEM_PROMPT + "严格输出仅含 target/action/description/level 四个字段的合法JSON。"


def build_prompt(dets: str, past: int) -> str:
    prompt = f"有效历史帧{past}张。目标与速度（右下为正）：{dets[:160]}。"
    if not past:
        prompt += "缺少历史，不推断运动方向。"
    return prompt


def encode_user_content(image_path: str, prompt: str) -> List[Dict[str, Any]]:
    img_b = Path(image_path).read_bytes()
    b64 = base64.b64encode(img_b).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ]


def build_payload(candidate: str, image_path: str, dets: str, past: int,
                  system_prompt: str = SYSTEM_PROMPT) -> Dict[str, Any]:
    prompt = build_prompt(dets, past)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": encode_user_content(image_path, prompt)},
    ]
    if candidate == "current_160":
        return {
            "model": "local-vlm", "max_tokens": 160, "temperature": 0.0,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "event_alert", "strict": True, "schema": ALERT_SCHEMA}},
            "messages": messages,
        }
    if candidate.startswith("jsonschema_"):
        mt = int(candidate.split("_")[1])
        return {
            "model": "local-vlm", "max_tokens": mt, "temperature": 0.0,
            "response_format": {"type": "json_object", "schema": ALERT_SCHEMA},
            "messages": messages,
        }
    if candidate.startswith("grammar_"):
        mt = int(candidate.split("_")[1])
        return {
            "model": "local-vlm", "max_tokens": mt, "temperature": 0.0,
            "grammar": GBNF_ALERT, "messages": messages,
        }
    raise ValueError(f"unknown candidate: {candidate}")


def validate_content(content: str) -> Dict[str, Any]:
    try:
        parsed = vw.parse_alert(content.strip())
        return {"valid": True, "level": parsed["level"], "error": ""}
    except Exception as exc:
        return {"valid": False, "level": "error", "error": str(exc)}


def send(vlm_url: str, payload: Dict[str, Any], timeout_s: float = 30.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_sha = hashlib.sha256(body).hexdigest()
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    out: Dict[str, Any] = {
        "request_body_sha256": req_sha, "request_bytes": len(body),
        "http_status": None, "http_error": "", "content": "", "finish_reason": "",
        "completion_tokens": None, "prompt_tokens": None,
    }
    try:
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
    val = validate_content(out["content"]) if out["content"] else {"valid": False, "level": "error", "error": out["http_error"] or "empty_response"}
    out.update({"valid_json_schema": val["valid"], "level": val["level"], "validation_error": val["error"]})
    return out


def constraint_probe(vlm_url: str, image_path: str, dets: str, past: int) -> Dict[str, Any]:
    """Verify the server really enforces response_format schema (extra required const field)."""
    probe_schema = {
        "type": "object",
        "properties": {
            **ALERT_SCHEMA["properties"],
            "probe": {"type": "string", "const": "P48_SCHEMA_ENFORCED"},
        },
        "required": ["target", "action", "description", "level", "probe"],
        "additionalProperties": False,
    }
    payload = {
        "model": "local-vlm", "max_tokens": 200, "temperature": 0.0,
        "response_format": {"type": "json_object", "schema": probe_schema},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": encode_user_content(image_path, build_prompt(dets, past))},
        ],
    }
    r = send(vlm_url, payload, 20.0)
    try:
        parsed = json.loads(r["content"]) if r["content"] else {}
    except Exception:
        parsed = {}
    return {
        "http_status": r["http_status"], "finish_reason": r["finish_reason"],
        "completion_tokens": r["completion_tokens"], "raw_content_head": r["content"][:200],
        "probe_field": parsed.get("probe"),
        "schema_enforced": parsed.get("probe") == "P48_SCHEMA_ENFORCED",
    }


def get_props(vlm_url: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{vlm_url.rstrip('/')}/props", timeout=3) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        gs = d.get("default_generation_settings", {}) or {}
        return {
            "n_ctx": gs.get("n_ctx") or d.get("total_slots", None),
            "model_path": d.get("model_path"),
            "total_slots": d.get("total_slots"),
            "default_generation_settings_keys": sorted(gs.keys())[:20],
        }
    except Exception as exc:
        return {"error": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="JSON list of {case_id,image,dets,past_frames}")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--candidates",
                    default="current_160,jsonschema_160,jsonschema_224,jsonschema_256,grammar_160,grammar_256")
    ap.add_argument("--system-prompt", choices=["worker", "updated"], default="worker")
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    sp = SYSTEM_PROMPT if args.system_prompt == "worker" else UPDATED_SYSTEM_PROMPT

    meta = {
        "vlm_url": args.vlm_url, "reps": args.reps, "candidates": candidates,
        "system_prompt_variant": args.system_prompt,
        "cases": cases, "props": get_props(args.vlm_url),
        "probe": constraint_probe(args.vlm_url, cases[0]["image"], cases[0]["dets"],
                                  int(cases[0].get("past_frames", 2))) if cases else None,
        "grammar_sha256": hashlib.sha256(GBNF_ALERT.encode()).hexdigest(),
        "alert_schema_sha256": hashlib.sha256(json.dumps(ALERT_SCHEMA, sort_keys=True).encode()).hexdigest(),
    }
    (out_dir / "experiment_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for case in cases:
        cid = case["case_id"]
        for cand in candidates:
            payload = build_payload(cand, case["image"], case["dets"], int(case.get("past_frames", 2)), sp)
            key = f"{cid}|{cand}"
            attempts = []
            for rep in range(1, args.reps + 1):
                r = send(args.vlm_url, payload, timeout_s=30.0)
                row = {
                    "case_id": cid, "candidate": cand, "rep": rep,
                    "image_sha256": hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest(),
                    "request_body_sha256": r["request_body_sha256"],
                    "request_bytes": r["request_bytes"],
                    "http_status": r["http_status"], "http_error": r["http_error"],
                    "valid_json_schema": r["valid_json_schema"], "level": r["level"],
                    "validation_error": r["validation_error"],
                    "finish_reason": r["finish_reason"],
                    "completion_tokens": r["completion_tokens"],
                    "prompt_tokens": r["prompt_tokens"],
                    "latency_ms": r["latency_ms"],
                    "content": r["content"],
                }
                rows.append(row)
                attempts.append(r)
                print(f"[C] {cid} {cand:16s} rep={rep:02d} valid={r['valid_json_schema']} "
                      f"finish={r['finish_reason']:8s} tok={r['completion_tokens']} "
                      f"lat={r['latency_ms']:.0f}ms", flush=True)
            valid = [a for a in attempts if a["valid_json_schema"]]
            lats = sorted(a["latency_ms"] for a in attempts)
            p95 = lats[min(len(lats) - 1, max(0, int(round(0.95 * (len(lats) - 1)))))] if lats else None
            summary[key] = {
                "case_id": cid, "candidate": cand, "n": len(attempts),
                "valid_count": len(valid), "valid_rate": round(len(valid) / max(1, len(attempts)), 4),
                "invalid_count": len(attempts) - len(valid),
                "finish_reasons": dict(Counter(a["finish_reason"] for a in attempts)),
                "completion_tokens_min": min((a["completion_tokens"] or 0) for a in attempts),
                "completion_tokens_max": max((a["completion_tokens"] or 0) for a in attempts),
                "latency_p50_ms": lats[len(lats) // 2] if lats else None,
                "latency_p95_ms": p95,
                "levels": dict(Counter(a["level"] for a in attempts)),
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


if __name__ == "__main__":
    main()
