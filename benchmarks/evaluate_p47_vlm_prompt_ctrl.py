#!/usr/bin/env python3
"""Phase 4.7 takeover: same-condition prompt control for the 40-video regression pack.

Compares image A with three user prompts under identical system prompt, temperature=0,
max_tokens=160, JSON schema and parsing:
  - P4_MODE_A: "实时运动监测事件上下文：{neutral_meta}。请分析画面并输出 JSON。"
  - P4_MODE_F: "请仅根据画面内容分析是否存在安全异常，并输出 JSON。"
  - A2_V0:     "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"
Only the user prompt changes; image bytes, system message, model and serialization are held fixed.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p46_vlm_ctrl import build_serialized_request, send_serialized
from evaluate_p4_blind_vlm import score_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", default="P4_MODE_A,P4_MODE_F,A2_V0")
    args = ap.parse_args()
    pack = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads((pack / "inference_manifest.json").read_text(encoding="utf-8"))["items"]
    gt_map = json.loads((pack / "gt_sealed.json").read_text(encoding="utf-8"))["gt"]

    rows_out = []
    summary = {}
    wanted = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for cname in ("P4_MODE_A", "P4_MODE_F", "A2_V0"):
        if cname not in wanted:
            continue
        preds = []
        cond_rows = []
        for it in items:
            sid = it["sample_id"]
            img_b = (pack / it["images"]["A"]).read_bytes()
            if cname == "P4_MODE_A":
                prompt = f"实时运动监测事件上下文：{it['neutral_meta']}。请分析画面并输出 JSON。"
            elif cname == "P4_MODE_F":
                prompt = "请仅根据画面内容分析是否存在安全异常，并输出 JSON。"
            else:
                prompt = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"
            body, req_sha = build_serialized_request(img_b, prompt, max_tokens=160)
            r = send_serialized(args.vlm_url, body, req_sha)
            preds.append({"sample_id": sid, **r})
            row = {
                "sample_id": sid,
                "source_video": gt_map[sid]["source_video"],
                "gt_level": gt_map[sid]["gt_level"],
                "condition": cname,
                "request_body_sha256": req_sha,
                "level": r["level"],
                "ok": r["ok"],
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
                "latency_ms": r["latency_ms"],
            }
            cond_rows.append(row)
        sc = score_mode(preds, gt_map)
        summary[cname] = sc
        rows_out.extend(cond_rows)
        print(f"[PROMPT-CTRL] {cname:10s} strictAlert={sc['strict_alert_recall']*100:.1f}% "
              f"binRec={sc['binary_anomaly_recall_incl_warn']*100:.1f}% "
              f"FPR={sc['hard_neg_fpr_any_non_normal']*100:.1f}% err={sc['error_count']} "
              f"P95={sc['latency_ms']['p95']}ms", flush=True)

    with open(out_dir / "vlm_prompt_ctrl.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    (out_dir / "vlm_prompt_ctrl_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] wrote {out_dir}")


if __name__ == "__main__":
    main()
