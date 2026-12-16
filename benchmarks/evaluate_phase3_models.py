#!/usr/bin/env python3
"""
Phase 3 P1.3 Model & Resolution Comparison (M1-M6) and P1.4 Dev-Set Parameter Sweep
+ Independent Test-Set Validation (MOT17-09, MOT17-10, MOT17-11).
"""

import argparse
import csv
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from evaluate_yolo import compute_ap_at_iou, evaluate_detection_metrics, load_dets, load_mot17_gt
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_phase2_abcde import compute_hota
from evaluate_pipeline import parse_tegrastats_line, pct_stats


def eval_run(bin_path: str, engine: str, seq: dict, extra_args: list[str], max_frames: int = 300) -> dict:
    with tempfile.TemporaryDirectory(prefix="p3m-") as tmp:
        td = Path(tmp)
        tr = td / "tr.csv"
        dt = td / "dets.csv"
        ts = td / "ts.log"
        tf = open(ts, "w")
        tp = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tf, stderr=subprocess.STDOUT)

        cmd = [
            bin_path,
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--engine", engine,
            "--cuda",
            "--warmup", "20",
            "--max-frames", str(max_frames),
            "--no-export",
            "--port", "0",
            "--trace-csv", str(tr),
            "--dump-dets", str(dt),
        ] + extra_args

        t0 = time.monotonic()
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed = time.monotonic() - t0

        tp.terminate()
        try:
            tp.wait(3)
        except subprocess.TimeoutExpired:
            tp.kill()
        tf.close()

        rows = list(csv.DictReader(open(tr)))
        inf_rows = [r for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        n_tot = len(rows)
        n_inf = len(inf_rows)
        pre = [float(r["det_pre_ms"]) for r in inf_rows]
        inf = [float(r["det_infer_ms"]) for r in inf_rows]
        post = [float(r["det_post_ms"]) for r in inf_rows]
        tot = [float(r["det_total_ms"]) for r in inf_rows]
        hw = [p for line in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(line))]

        seq_sub = dict(seq)
        seq_sub["frames"] = min(max_frames, seq["frames"])
        det_acc = evaluate_detection_metrics(dt, seq_sub, only_new_infer=False)

        gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq_sub["frames"])
        dets_f = load_dets(dt, {"person"}, only_new_infer=False)
        cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, "person", 0.5)
        ht = compute_hota(dets_f, gt_f, ign_f, "person")

        # Small object recall & AP50 (<64px height)
        small_gt = {fr: [g for g in gts if g["box"][3] < 64.0] for fr, gts in gt_f.items()}
        small_ign = {fr: ign_f.get(fr, []) + [g["box"] for g in gts if g["box"][3] >= 64.0] for fr, gts in gt_f.items()}
        sm = compute_ap_at_iou(dets_f, small_gt, small_ign, "person", 0.50)

        all_det_ms = [float(r["det_total_ms"]) for r in rows]
        pwr_mean = float(np.mean([x["power_w"] for x in hw if "power_w" in x])) if hw else 0.0
        ram_max = float(np.max([x["ram_mib"] for x in hw if "ram_mib" in x])) if hw else 0.0
        loop_fps = n_tot / max(1e-6, elapsed)
        energy_per_frame_j = (pwr_mean * elapsed) / max(1, n_tot)

        return {
            "frames": n_tot,
            "infer_count": n_inf,
            "saved_pct": round(100.0 * (1.0 - n_inf / max(1, n_tot)), 2),
            "loop_fps": round(loop_fps, 2),
            "pre_ms_mean": round(float(np.mean(pre)), 2) if pre else 0.0,
            "infer_ms_mean": round(float(np.mean(inf)), 2) if inf else 0.0,
            "nms_ms_mean": round(float(np.mean(post)), 2) if post else 0.0,
            "det_total_ms_mean": round(float(np.mean(tot)), 2) if tot else 0.0,
            "det_total_ms_p95": round(float(np.percentile(tot, 95)), 2) if tot else 0.0,
            "avg_det_ms_per_frame": round(float(np.mean(all_det_ms)), 2) if all_det_ms else 0.0,
            "ram_max_mib": round(ram_max, 1),
            "power_w_mean": round(pwr_mean, 2),
            "energy_j_per_frame": round(energy_per_frame_j, 4),
            "precision": det_acc.get("precision"),
            "recall": det_acc.get("recall"),
            "small_recall": sm.get("recall"),
            "small_ap50": sm.get("ap"),
            "mAP50": det_acc.get("mAP_50"),
            "mAP50_95": det_acc.get("mAP_50_95"),
            "MOTA": cm["mota"] if cm else None,
            "IDF1": cm["idf1"] if cm else None,
            "HOTA": ht["hota"],
            "IDSW": cm["id_switch"] if cm else None,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--out-dir", default="results/phase3")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text())
    smap = {s["name"]: s for s in m["sequences"]}
    dev_seq = smap["MOT17-02-FRCNN"]

    # 1. Model Comparison M1-M6 across always & adaptive schedules
    model_rows = []
    model_specs = [
        ("M1_always", "YOLOv8n-640-FP16", "always", "models/yolov8n_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M1_adapt", "YOLOv8n-640-FP16", "adaptive", "models/yolov8n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M2_always", "YOLOv8n-960-FP16", "always", "models/yolov8n_960_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M3_always", "YOLO11n-640-FP16", "always", "models/yolo11n_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M3_adapt", "YOLO11n-640-FP16", "adaptive", "models/yolo11n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M4_always", "YOLO11n-960-FP16", "always", "models/yolo11n_960_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M5_always", "YOLOv8s-640-FP16", "always", "models/yolov8s_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M5_adapt", "YOLOv8s-640-FP16", "adaptive", "models/yolov8s_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M6_always", "YOLOv8n-640+ROI-Zoom-FP16", "always", "models/yolov8n_fp16.engine", ["--schedule", "always", "--roi-zoom", "1"]),
        ("M6_adapt", "YOLOv8n-640+ROI-Zoom-FP16", "adaptive", "models/yolov8n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "1"]),
    ]
    for gid, name, sched, eng_rel, extra in model_specs:
        eng = root / eng_rel
        if not eng.is_file():
            model_rows.append({"group": gid, "model": name, "schedule": sched, "status": "pending_960_onnx_export"})
            continue
        r = eval_run(args.bin, str(eng), dev_seq, extra, max_frames=300)
        row = {"group": gid, "model": name, "schedule": sched, "status": "measured",
               "engine_mb": round(eng.stat().st_size / (1024 * 1024), 2), **r}
        model_rows.append(row)
        print(f"[MODEL {gid:9s}] {name:25s} | FPS={r['loop_fps']:4.1f} detP95={r['det_total_ms_p95']:5.2f}ms "
              f"avgDet/f={r['avg_det_ms_per_frame']:5.2f}ms R={r['recall']*100:.1f}% "
              f"smallAP={(r['small_ap50'] or 0)*100:.1f}% mAP50={r['mAP50']*100:.1f}% "
              f"IDF1={r['IDF1']*100:.1f}% E={r['energy_j_per_frame']:.3f}J/f", flush=True)

    all_keys = []
    for mr in model_rows:
        for k in mr.keys():
            if k not in all_keys:
                all_keys.append(k)
    with open(out_dir / "model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(model_rows)

    # 2. Single-variable dev-set parameter sweep on MOT17-02 (300 frames)
    eng_v8n = str(root / "models/yolov8n_fp16.engine")
    sweep_rows = []
    sweep_specs = [
        ("baseline", "default", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.35", "--nms-thresh", "0.45", "--low-conf", "0.12", "--max-pred-age", "0.35", "--max-interval", "12"]),
        ("conf", "0.20", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.20"]),
        ("conf", "0.25", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.25"]),
        ("conf", "0.45", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.45"]),
        ("nms", "0.55", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--nms-thresh", "0.55"]),
        ("nms", "0.65", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--nms-thresh", "0.65"]),
        ("low_conf", "0.05", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--low-conf", "0.05"]),
        ("low_conf", "0.20", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--low-conf", "0.20"]),
        ("max_pred_age", "0.15", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--max-pred-age", "0.15"]),
        ("max_pred_age", "0.50", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--max-pred-age", "0.50"]),
        ("combo_best", "conf0.25_nms0.55", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.25", "--nms-thresh", "0.55", "--low-conf", "0.10", "--max-pred-age", "0.35"]),
    ]
    for param, val, extra in sweep_specs:
        r = eval_run(args.bin, eng_v8n, dev_seq, extra, max_frames=300)
        sweep_rows.append({"split": "dev_MOT17-02", "param": param, "value": val, **r})
        print(f"[SWEEP] {param:14s}={val:16s} | save={r['saved_pct']:4.1f}% P={r['precision']*100:.1f}% "
              f"R={r['recall']*100:.1f}% mAP50={r['mAP50']*100:.1f}% IDF1={r['IDF1']*100:.1f}% "
              f"HOTA={r['HOTA']*100:.1f}% IDSW={r['IDSW']}", flush=True)

    # 3. Frozen independent test set validation (MOT17-09, MOT17-10, MOT17-11)
    test_results = []
    for tname in ("MOT17-09-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN"):
        if tname not in smap:
            continue
        tseq = smap[tname]
        for label, extra in [
            ("always_default", ["--schedule", "always", "--tracker-mode", "kalman", "--conf", "0.35", "--nms-thresh", "0.45"]),
            ("adaptive_default", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.35", "--nms-thresh", "0.45"]),
            ("adaptive_tuned", ["--schedule", "adaptive", "--tracker-mode", "kalman", "--conf", "0.25", "--nms-thresh", "0.55", "--low-conf", "0.10"]),
        ]:
            r = eval_run(args.bin, eng_v8n, tseq, extra, max_frames=300)
            row = {"split": f"test_{tname}", "param": "frozen_eval", "value": label, **r}
            sweep_rows.append(row)
            test_results.append(row)
            print(f"[TEST] {tname:16s} {label:16s} | save={r['saved_pct']:4.1f}% R={r['recall']*100:.1f}% "
                  f"mAP50={r['mAP50']*100:.1f}% IDF1={r['IDF1']*100:.1f}% HOTA={r['HOTA']*100:.1f}% IDSW={r['IDSW']}", flush=True)

    with open(out_dir / "scheduling_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    (out_dir / "tracking_metrics.json").write_text(
        json.dumps({"dev_sweep": sweep_rows, "independent_tests": test_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] Saved model comparison and parameter sweep to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
