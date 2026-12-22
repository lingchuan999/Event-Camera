#!/usr/bin/env python3
"""Phase 4.5 A2-1: Single-factor VLM ablations on 40-video regression set +
controlled re-check of soak_7200 source frames 175, 208, 275 (fixed image & prompt, 3 repeats).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p4_blind_vlm import call_vlm, score_mode


def mask_bottom_right_quadrant(img_bytes: bytes) -> bytes:
    """Single-factor edit: replace bottom-right colored event quadrant with neutral dark gray."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    im[h // 2 :, w // 2 :] = (32, 32, 32)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    return buf.tobytes()


def compose_rgb_temporal_plus_roi(quad_bytes: bytes, roi_bytes: bytes) -> bytes:
    """Replace bottom-right colored event quadrant with auto-ROI (keeping 2 past RGB + curr RGB)."""
    im_q = cv2.imdecode(np.frombuffer(quad_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    im_r = cv2.imdecode(np.frombuffer(roi_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = im_q.shape[:2]
    im_q[h // 2 :, w // 2 :] = cv2.resize(im_r, (w - w // 2, h - h // 2))
    ok, buf = cv2.imencode(".jpg", im_q, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    return buf.tobytes()


def run_regression_ablations(pack: Path, vlm_url: str, out_dir: Path, max_tokens: int = 160) -> Dict[str, Any]:
    inf_items = json.loads((pack / "inference_manifest.json").read_text(encoding="utf-8"))["items"]
    gt_map = json.loads((pack / "gt_sealed.json").read_text(encoding="utf-8"))["gt"]

    preds_path = out_dir / "vlm_ablation_preds.json"
    all_preds: Dict[str, List[Dict[str, Any]]] = {}
    if preds_path.exists():
        all_preds = json.loads(preds_path.read_text(encoding="utf-8"))

    configs = [
        ("S0_baseline_quad", "四格图基线（含彩色事件图 + 运动摘要）"),
        ("S1_no_color_event", "单因素：去除右下角彩色事件图（保留 2 历史 RGB + 当前 RGB + 运动摘要）"),
        ("S2_simple_prompt", "单因素：简化提示词（保留原四格图，去除数值运动摘要）"),
        ("S3_rgb_temporal_roi", "组合：RGB 时序 + 自动 ROI（去除彩色事件图 + 简化提示词）"),
    ]

    summary = {"dataset": "40_video_regression_set (UR Fall fall-16..30 + adl-16..40)", "factors": {}}
    for cname, desc in configs:
        if cname in all_preds and len(all_preds[cname]) == len(inf_items):
            print(f"[SKIP-RESUME] {cname}", flush=True)
        else:
            print(f"[A2-1] Running {cname}: {desc}", flush=True)
            rows = []
            for it in inf_items:
                sid = it["sample_id"]
                quad_b = (pack / it["images"]["A"]).read_bytes()
                roi_b = (pack / it["images"]["C"]).read_bytes()
                if cname == "S0_baseline_quad":
                    img_b = quad_b
                    prompt = f"实时运动监测事件上下文：{it['neutral_meta']}。请分析画面并输出 JSON。"
                elif cname == "S1_no_color_event":
                    img_b = mask_bottom_right_quadrant(quad_b)
                    prompt = f"实时运动监测事件上下文：{it['neutral_meta']}。请分析画面并输出 JSON。"
                elif cname == "S2_simple_prompt":
                    img_b = quad_b
                    prompt = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"
                elif cname == "S3_rgb_temporal_roi":
                    img_b = compose_rgb_temporal_plus_roi(quad_b, roi_b)
                    prompt = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"
                else:
                    raise ValueError(cname)
                r = call_vlm(vlm_url, img_b, prompt, max_tokens=max_tokens)
                rows.append({"sample_id": sid, "factor": cname, **r})
            all_preds[cname] = rows
            tmp = preds_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(all_preds, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(preds_path)

        sc = score_mode(all_preds[cname], gt_map)
        summary["factors"][cname] = {"description": desc, **sc}
        print(
            f"  [{cname}] strictAlert={sc['strict_alert_recall']*100:.1f}% ({sc['confusion_matrix'].get('alert->alert',0)}/{sc['n_alert_gt']}) "
            f"binRec={sc['binary_anomaly_recall_incl_warn']*100:.1f}% "
            f"FPR={sc['hard_neg_fpr_any_non_normal']*100:.1f}% err={sc['error_count']} P95={sc['latency_ms']['p95']}ms",
            flush=True,
        )

    return summary


def run_controlled_frames_175_208_275(soak_dir: Path, audit_csv: Path, vlm_url: str, max_tokens: int = 160) -> Dict[str, Any]:
    """Controlled re-check of soak_7200 frames 175, 208, 275 with FIXED image & FIXED prompt (3 repeats each),
    comparing original 4-panel (with red/blue event quadrant) vs masked-event 4-panel.
    """
    import csv
    snaps_dir = soak_dir / "logs" / "snapshots"
    picked = {}
    with open(audit_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sf = int(row["src_frame"])
            if sf in (175, 208, 275) and sf not in picked and row["snapshot"]:
                picked[sf] = row

    fixed_prompt = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"
    out = {}
    for sf in (175, 208, 275):
        row = picked.get(sf)
        if not row:
            continue
        snap_p = snaps_dir / row["snapshot"]
        if not snap_p.exists():
            continue
        orig_b = snap_p.read_bytes()
        masked_b = mask_bottom_right_quadrant(orig_b)
        orig_reps = [call_vlm(vlm_url, orig_b, fixed_prompt, max_tokens=max_tokens) for _ in range(3)]
        mask_reps = [call_vlm(vlm_url, masked_b, fixed_prompt, max_tokens=max_tokens) for _ in range(3)]
        out[str(sf)] = {
            "source_trigger_id": int(row["trigger_id"]),
            "snapshot": row["snapshot"],
            "original_soak_level": row["level"],
            "original_soak_desc": row["description"],
            "fixed_prompt_orig_quad_3reps": [{"level": r["level"], "desc": r["description"], "ms": r["latency_ms"]} for r in orig_reps],
            "fixed_prompt_no_event_quad_3reps": [{"level": r["level"], "desc": r["description"], "ms": r["latency_ms"]} for r in mask_reps],
            "orig_deterministic": len({r["level"] for r in orig_reps}) == 1,
            "masked_deterministic": len({r["level"] for r in mask_reps}) == 1,
        }
        print(
            f"  [CTRL sf={sf}] orig_3x={[r['level'] for r in orig_reps]} | no_event_3x={[r['level'] for r in mask_reps]}",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--soak-dir", required=True)
    ap.add_argument("--audit-csv", required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = run_regression_ablations(Path(args.pack_dir), args.vlm_url, out_dir, args.max_tokens)
    ctrl = run_controlled_frames_175_208_275(Path(args.soak_dir), Path(args.audit_csv), args.vlm_url, args.max_tokens)
    final = {"regression_single_factor": reg, "controlled_frames_175_208_275": ctrl}
    (out_dir / "a2_vlm_ablation_summary.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A2-1 VLM ablation summary to {out_dir / 'a2_vlm_ablation_summary.json'}")


if __name__ == "__main__":
    main()
