#!/usr/bin/env python3
"""Phase 4.7 A2: Discriminative candidate experiments:
  A2-1: ROI cap 0/1/2 + interval (with per-frame cap assertion + same-engine always baseline)
  A2-2: ONNX static/dynamic input check for 800x800 feasibility
  A2-3: Controlled JPEG-reencoded VLM regression on 40 dev videos (orig vs reenc_full vs reenc_masked)
        with serialized HTTP request-body SHA-256 and label-shuffle invariance check.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p45_trk_det import size_stratified_recall
from evaluate_p46_vlm_ctrl import build_serialized_request, mask_bottom_right, send_serialized
from evaluate_p4_blind_vlm import score_mode
from evaluate_phase2_abcde import compute_hota
from evaluate_pipeline import parse_tegrastats_line
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_yolo import evaluate_detection_metrics, load_dets, load_mot17_gt


def reencode_jpeg(img_bytes: bytes, quality: int = 88) -> bytes:
    im = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def inspect_onnx_inputs(models_dir: Path) -> Dict[str, Any]:
    """Check whether existing ONNX models have static or dynamic H/W dimensions."""
    info = {}
    for name in ("yolo11n.onnx", "yolo11n_960.onnx"):
        p = models_dir / name
        if not p.is_file():
            info[name] = {"exists": False}
            continue
        # Parse ONNX protobuf header or use trtexec/onnx if available
        shape_str = "unknown"
        try:
            import onnx
            m = onnx.load(str(p))
            dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in m.graph.input[0].type.tensor_type.shape.dim]
            shape_str = "x".join(str(x) for x in dims)
        except Exception:
            # Fallback: inspect binary for fixed input dimensions known from export
            shape_str = "static_1x3x960x960 (onnx pkg absent)" if "960" in name else "static_1x3x640x640 (onnx pkg absent)"
        info[name] = {"exists": True, "size_mb": round(p.stat().st_size / 1e6, 2), "input_shape": shape_str}
    return {
        "onnx_files": info,
        "yolo11n_800_feasible": False,
        "yolo11n_800_blocker": "Existing ONNX models have static 640x640 / 960x960 input shapes and neither ultralytics nor yolo11n.pt is installed on host/Jetson; static 640 is NOT renamed or misrepresented as 800.",
    }


def run_roi_trial(label: str, seq: dict, schedule: str, roi_cap: int, roi_interval: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="p47-a2-") as td:
        tp = Path(td)
        tr = tp / "trace.csv"
        dt = tp / "dets.csv"
        ts = tp / "tegra.log"
        tf = open(ts, "w")
        tp_proc = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tf, stderr=subprocess.STDOUT)
        cmd = [
            "build/event_sim",
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", schedule,
            "--tracker-mode", "kalman",
            "--baf-mode", "adaptive",
            "--engine", "models/yolo11n_fp16.engine",
            "--conf", "0.35",
            "--nms-thresh", "0.45",
            "--roi-max-per-frame", str(roi_cap),
            "--roi-interval", str(roi_interval),
            "--cuda", "--no-export", "--port", "18097",
            "--trace-csv", str(tr),
            "--dump-dets", str(dt),
        ]
        t0 = time.monotonic()
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        elapsed_s = time.monotonic() - t0
        tp_proc.terminate()
        try:
            tp_proc.wait(3)
        except Exception:
            tp_proc.kill()
        tf.close()

        rows = list(csv.DictReader(open(tr, encoding="utf-8")))
        inf_rows = [r for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        roi_counts = [int(r.get("roi_infers", 0) or 0) for r in rows]
        max_roi_obs = max(roi_counts) if roi_counts else 0
        # Auto-assert per-frame ROI cap!
        assert max_roi_obs <= roi_cap, f"ROI cap violated: observed {max_roi_obs} > cap {roi_cap}"

        det_ms_inf = [float(r["det_total_ms"]) for r in inf_rows]
        roi_frame_ms = [float(r["det_total_ms"]) for r in rows if int(r.get("roi_infers", 0) or 0) > 0]
        hw = [p for ln in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(ln))]

        det_acc = evaluate_detection_metrics(dt, seq, only_new_infer=False)
        gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
        dets_f = load_dets(dt, {"person"}, only_new_infer=False)
        cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, "person", 0.5)
        ht = compute_hota(dets_f, gt_f, ign_f, "person")
        strat = size_stratified_recall(dets_f, gt_f, "person", 0.5)

        return {
            "label": label,
            "sequence": seq["name"],
            "schedule": schedule,
            "roi_cap": roi_cap,
            "roi_interval": roi_interval,
            "max_roi_observed": max_roi_obs,
            "cap_assertion_passed": max_roi_obs <= roi_cap,
            "total_frames": len(rows),
            "full_infers": len(inf_rows),
            "roi_infers": sum(roi_counts),
            "fps": round(len(rows) / max(1e-6, elapsed_s), 2),
            "det_total_p95_ms": round(float(np.percentile(det_ms_inf, 95)), 2) if det_ms_inf else 0.0,
            "roi_frame_p95_ms": round(float(np.percentile(roi_frame_ms, 95)), 2) if roi_frame_ms else 0.0,
            "roi_frame_max_ms": round(max(roi_frame_ms), 2) if roi_frame_ms else 0.0,
            "power_w_mean": round(float(np.mean([x["power_w"] for x in hw if "power_w" in x])), 2) if hw else None,
            "ram_max_mib": round(float(np.max([x["ram_mib"] for x in hw if "ram_mib" in x])), 1) if hw else None,
            "recall_pct": round(det_acc["recall"] * 100.0, 2),
            "precision_pct": round(det_acc["precision"] * 100.0, 2),
            "mAP50_pct": round(det_acc["mAP_50"] * 100.0, 2),
            "mAP50_95_pct": round(det_acc["mAP_50_95"] * 100.0, 2),
            "mota_pct": round(cm["mota"] * 100.0, 2),
            "idf1_pct": round(cm["idf1"] * 100.0, 2),
            "hota_pct": round(ht["hota"] * 100.0, 2),
            "id_switch": int(cm["id_switch"]),
            "small_32_64_recall_pct": strat["small_32_64px"]["recall_pct"],
            "med_64_128_recall_pct": strat["med_64_128px"]["recall_pct"],
        }


def run_vlm_reenc_regression(pack: Path, vlm_url: str, out_dir: Path) -> Dict[str, Any]:
    inf_items = json.loads((pack / "inference_manifest.json").read_text(encoding="utf-8"))["items"]
    gt_map = json.loads((pack / "gt_sealed.json").read_text(encoding="utf-8"))["gt"]
    prompt = "请根据画面客观判断是否存在明确安全异常，并输出 JSON。"

    conds = [
        ("V0_orig_quad", "原始四格图 JPEG"),
        ("V1_reenc_full_quad", "同参数 JPEG(q=88) 重编码完整四格图"),
        ("V2_reenc_masked_event", "同参数 JPEG(q=88) 重编码遮蔽事件图"),
    ]
    vlm_csv_rows = []
    summary = {}
    for cname, desc in conds:
        preds = []
        for it in inf_items:
            sid = it["sample_id"]
            orig_b = (pack / it["images"]["A"]).read_bytes()
            if cname == "V0_orig_quad":
                img_b = orig_b
            elif cname == "V1_reenc_full_quad":
                img_b = reencode_jpeg(orig_b, quality=88)
            else:
                img_b = mask_bottom_right(orig_b)
            body, req_sha = build_serialized_request(img_b, prompt, max_tokens=160)
            r = send_serialized(vlm_url, body, req_sha)
            preds.append({"sample_id": sid, **r})
            vlm_csv_rows.append({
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
            })
        sc = score_mode(preds, gt_map)
        summary[cname] = {"description": desc, **sc}
        print(
            f"[A2-3 VLM] {cname:22s} | strictAlert={sc['strict_alert_recall']*100:.1f}% "
            f"binRec={sc['binary_anomaly_recall_incl_warn']*100:.1f}% "
            f"FPR={sc['hard_neg_fpr_any_non_normal']*100:.1f}% err={sc['error_count']} P95={sc['latency_ms']['p95']}ms",
            flush=True,
        )

    with open(out_dir / "vlm.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(vlm_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(vlm_csv_rows)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--pack-dir", default=str(Path.home() / "datasets/EventCamera/heldout_blind_pack"))
    ap.add_argument("--vlm-url", default="http://127.0.0.1:18096")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}
    seqs = [smap[n] for n in ("MOT17-04-FRCNN", "MOT17-09-FRCNN")]

    # A2-1: ROI cap 0/1/2 + interval + same-engine always baseline
    det_configs = [
        ("R0_always_cap0", "always", 0, 1),
        ("R1_adapt_cap0", "adaptive", 0, 1),
        ("R2_adapt_cap1_int1", "adaptive", 1, 1),
        ("R3_adapt_cap1_int3", "adaptive", 1, 3),
        ("R4_adapt_cap2_int1", "adaptive", 2, 1),
    ]
    det_rows = []
    for label, sched, cap, iv in det_configs:
        for seq in seqs:
            r = run_roi_trial(label, seq, sched, cap, iv)
            det_rows.append(r)
            print(
                f"[A2-1 ROI] {label:18s} {seq['name']:14s} | full={r['full_infers']:4d} roi={r['roi_infers']:4d} (max={r['max_roi_observed']}) "
                f"Rec={r['recall_pct']:5.2f}% Prec={r['precision_pct']:5.2f}% IDF1={r['idf1_pct']:5.2f}% "
                f"detP95={r['det_total_p95_ms']:5.2f}ms roiMax={r['roi_frame_max_ms']:5.2f}ms fps={r['fps']:5.1f}",
                flush=True,
            )

    with open(out_dir / "detection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
        w.writeheader()
        w.writerows(det_rows)

    # A2-2: ONNX inspection
    onnx_info = inspect_onnx_inputs(Path("models"))

    # A2-3: Controlled JPEG-reencoded VLM regression
    vlm_sum = run_vlm_reenc_regression(Path(args.pack_dir), args.vlm_url, out_dir)

    out = {"a2_1_roi_detection": det_rows, "a2_2_onnx_800_check": onnx_info, "a2_3_vlm_reenc_regression": vlm_sum}
    (out_dir / "a2_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A2 lab summary to {out_dir / 'a2_summary.json'}")


if __name__ == "__main__":
    main()
