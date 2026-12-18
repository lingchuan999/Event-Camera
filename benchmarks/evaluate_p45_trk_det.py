#!/usr/bin/env python3
"""Phase 4.5 A2-2 (Tracking single-factor ablations) & A2-3 (Detection size-stratified
single-factor ablations with linked tracking verification) on Jetson.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_phase2_abcde import compute_hota
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_yolo import evaluate_detection_metrics, iou_xywh, load_dets, load_kitti_gt, load_mot17_gt


def size_stratified_recall(dets_by_frame, gt_by_frame, cls_name: str, iou_thr: float = 0.5) -> Dict[str, Any]:
    buckets = {"tiny_<32px": [0, 0], "small_32_64px": [0, 0], "med_64_128px": [0, 0], "large_>128px": [0, 0]}
    for fr, gts in gt_by_frame.items():
        dts = [d for d in dets_by_frame.get(fr, []) if d["cls"] == cls_name]
        for g in gts:
            if g["cls"] != cls_name:
                continue
            h = g["box"][3]
            b = "tiny_<32px" if h < 32 else ("small_32_64px" if h < 64 else ("med_64_128px" if h < 128 else "large_>128px"))
            buckets[b][1] += 1
            if any(iou_xywh(g["box"], d["box"]) >= iou_thr for d in dts):
                buckets[b][0] += 1
    return {
        k: {"tp": v[0], "gt": v[1], "recall_pct": round(100.0 * v[0] / max(1, v[1]), 2)}
        for k, v in buckets.items()
    }


def run_one(seq: dict, engine: str, tracker_mode: str, conf: float, nms: float, max_pred_age: float, low_conf: float, port: int = 18097) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="p45-td-") as td:
        tp = Path(td)
        trace_csv = tp / "trace.csv"
        dets_csv = tp / "dets.csv"
        cmd = [
            "build/event_sim",
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", "adaptive",
            "--tracker-mode", tracker_mode,
            "--baf-mode", "adaptive",
            "--engine", engine,
            "--conf", str(conf),
            "--nms-thresh", str(nms),
            "--max-pred-age", str(max_pred_age),
            "--low-conf", str(low_conf),
            "--cuda", "--no-export",
            "--port", str(port),
            "--trace-csv", str(trace_csv),
            "--dump-dets", str(dets_csv),
        ]
        t0 = time.monotonic()
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        elapsed_s = time.monotonic() - t0

        rows = list(csv.DictReader(open(trace_csv, encoding="utf-8")))
        det_ms = [float(r["det_total_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        trk_ms = [float(r["track_ms"]) for r in rows]
        n_total = len(rows)
        n_infer = len(det_ms)

        det_acc = evaluate_detection_metrics(dets_csv, seq, only_new_infer=False)
        if seq["dataset"] == "public_mot17":
            gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "person"
        else:
            gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "car"
        dets_f = load_dets(dets_csv, {cls}, only_new_infer=False)
        cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, cls, iou_thr=0.5)
        ht = compute_hota(dets_f, gt_f, ign_f, cls)
        strat = size_stratified_recall(dets_f, gt_f, cls, iou_thr=0.5)

        return {
            "sequence": seq["name"],
            "engine": Path(engine).name,
            "tracker_mode": tracker_mode,
            "conf": conf,
            "nms": nms,
            "max_pred_age": max_pred_age,
            "low_conf": low_conf,
            "fps": round(n_total / max(1e-6, elapsed_s), 2),
            "infer_count": n_infer,
            "total_frames": n_total,
            "det_p95_ms": round(float(np.percentile(det_ms, 95)), 2) if det_ms else 0.0,
            "track_p95_ms": round(float(np.percentile(trk_ms, 95)), 3) if trk_ms else 0.0,
            "recall_pct": round(det_acc["recall"] * 100.0, 2),
            "precision_pct": round(det_acc["precision"] * 100.0, 2),
            "mAP50_pct": round(det_acc["mAP_50"] * 100.0, 2),
            "mAP50_95_pct": round(det_acc["mAP_50_95"] * 100.0, 2),
            "mota_pct": round(cm["mota"] * 100.0, 2),
            "idf1_pct": round(cm["idf1"] * 100.0, 2),
            "hota_pct": round(ht["hota"] * 100.0, 2),
            "id_switch": int(cm["id_switch"]),
            "size_stratified_recall": strat,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}

    # A2-2: Tracking single-factor ablations on MOT17-02/04/09 & KITTI-0000
    trk_seqs = [smap[n] for n in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000")]
    trk_configs = [
        ("T0_legacy_C", "legacy", 0.30, 0.10),
        ("T1_kalman_D_base", "kalman", 0.30, 0.10),
        ("T2_kalman_age_015", "kalman", 0.15, 0.10),
        ("T3_kalman_age_050", "kalman", 0.50, 0.10),
        ("T4_kalman_lowconf_005", "kalman", 0.30, 0.05),
        ("T5_kalman_lowconf_015", "kalman", 0.30, 0.15),
    ]
    trk_results = []
    for label, tmode, age, lconf in trk_configs:
        for seq in trk_seqs:
            r = run_one(seq, "models/yolo11n_fp16.engine", tmode, 0.35, 0.45, age, lconf)
            r["experiment"] = label
            trk_results.append(r)
            print(
                f"[A2-2] {label:22s} {seq['name']:14s} | Rec={r['recall_pct']:5.2f}% "
                f"MOTA={r['mota_pct']:5.2f}% IDF1={r['idf1_pct']:5.2f}% HOTA={r['hota_pct']:5.2f}% "
                f"IDSW={r['id_switch']:3d} trkP95={r['track_p95_ms']:.2f}ms",
                flush=True,
            )
    (out_dir / "a2_tracking_ablation.json").write_text(json.dumps(trk_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # A2-3: Detection single-factor ablations on MOT17-04 & MOT17-09 (with size stratification + tracking)
    det_seqs = [smap[n] for n in ("MOT17-04-FRCNN", "MOT17-09-FRCNN")]
    det_configs = [
        ("D0_v11n_640_base", "models/yolo11n_fp16.engine", 0.35, 0.45),
        ("D1_conf_025", "models/yolo11n_fp16.engine", 0.25, 0.45),
        ("D2_conf_045", "models/yolo11n_fp16.engine", 0.45, 0.45),
        ("D3_nms_060", "models/yolo11n_fp16.engine", 0.35, 0.60),
        ("D4_v11n_960", "models/yolo11n_960_fp16.engine", 0.35, 0.45),
    ]
    det_results = []
    for label, eng, conf, nms in det_configs:
        for seq in det_seqs:
            r = run_one(seq, eng, "kalman", conf, nms, 0.30, 0.10)
            r["experiment"] = label
            det_results.append(r)
            s_tiny = r["size_stratified_recall"]["tiny_<32px"]["recall_pct"]
            s_small = r["size_stratified_recall"]["small_32_64px"]["recall_pct"]
            print(
                f"[A2-3] {label:18s} {seq['name']:14s} | Rec={r['recall_pct']:5.2f}% Prec={r['precision_pct']:5.2f}% "
                f"mAP50={r['mAP50_pct']:5.2f}% tiny={s_tiny:4.1f}% small={s_small:4.1f}% "
                f"IDF1={r['idf1_pct']:5.2f}% detP95={r['det_p95_ms']:5.2f}ms fps={r['fps']:5.1f}",
                flush=True,
            )
    (out_dir / "a2_detection_ablation.json").write_text(json.dumps(det_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A2-2 & A2-3 results to {out_dir}")


if __name__ == "__main__":
    main()
