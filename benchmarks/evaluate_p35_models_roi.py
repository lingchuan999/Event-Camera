#!/usr/bin/env python3
"""Phase 3.5 T7 (M1-M6 including 960x960 FP16) + T8 (Connected-Component Multi-ROI)
Jetson evaluation script. Outputs model_comparison.csv and roi_small_object_eval.json.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_yolo import compute_ap_at_iou, evaluate_detection_metrics, load_dets, load_mot17_gt
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_phase2_abcde import compute_hota
from evaluate_pipeline import parse_tegrastats_line
from p35_common import atomic_write_json, collect_provenance, sha256_file


def run_one(bin_path: str, engine: str, seq: dict, extra: list[str], max_frames: int = 300) -> dict:
    with tempfile.TemporaryDirectory(prefix="p35m-") as tmp:
        td = Path(tmp)
        tr = td / "tr.csv"
        dt = td / "dets.csv"
        ts = td / "ts.log"
        tf = open(ts, "w")
        tp = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tf, stderr=subprocess.STDOUT)
        cmd = [
            bin_path, "--img-dir", seq["img_dir"], "--source-fps", str(seq["fps"]),
            "--pace", "unlimited", "--engine", engine, "--cuda",
            "--warmup", "15", "--max-frames", str(max_frames),
            "--no-export", "--port", "0", "--trace-csv", str(tr), "--dump-dets", str(dt),
        ] + extra
        t0 = time.monotonic()
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed = time.monotonic() - t0
        tp.terminate()
        try: tp.wait(3)
        except Exception: tp.kill()
        tf.close()

        rows = list(csv.DictReader(open(tr)))
        inf_rows = [r for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        n_tot = len(rows)
        n_inf = len(inf_rows)
        roi_inf_tot = sum(int(r.get("roi_infers", 0)) for r in rows)
        tot_ms = [float(r["det_total_ms"]) for r in inf_rows]
        all_det_ms = [float(r["det_total_ms"]) for r in rows]
        hw = [p for ln in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(ln))]

        seq_sub = dict(seq)
        seq_sub["frames"] = min(max_frames, seq["frames"])
        det_acc = evaluate_detection_metrics(dt, seq_sub, only_new_infer=False)
        gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq_sub["frames"])
        dets_f = load_dets(dt, {"person"}, only_new_infer=False)
        cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, "person", 0.5)
        ht = compute_hota(dets_f, gt_f, ign_f, "person")

        # Small object (<64px) and medium (64-128px) recall & AP50
        sm_gt = {fr: [g for g in gts if g["box"][3] < 64.0] for fr, gts in gt_f.items()}
        sm_ign = {fr: ign_f.get(fr, []) + [g["box"] for g in gts if g["box"][3] >= 64.0] for fr, gts in gt_f.items()}
        sm = compute_ap_at_iou(dets_f, sm_gt, sm_ign, "person", 0.50)

        pwr = float(np.mean([x["power_w"] for x in hw if "power_w" in x])) if hw else 0.0
        ram = float(np.max([x["ram_mib"] for x in hw if "ram_mib" in x])) if hw else 0.0
        fps = n_tot / max(1e-6, elapsed)
        return {
            "frames": n_tot,
            "full_infers": n_inf,
            "roi_infers": roi_inf_tot,
            "saved_pct": round(100.0 * (1.0 - n_inf / max(1, n_tot)), 2),
            "loop_fps": round(fps, 2),
            "det_p95_ms": round(float(np.percentile(tot_ms, 95)), 2) if tot_ms else 0.0,
            "avg_det_ms_per_frame": round(float(np.mean(all_det_ms)), 2) if all_det_ms else 0.0,
            "ram_max_mib": round(ram, 1),
            "power_w_mean": round(pwr, 2),
            "energy_j_per_frame": round((pwr * elapsed) / max(1, n_tot), 4),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text())
    smap = {s["name"]: s for s in m["sequences"]}
    dev_seq = smap["MOT17-02-FRCNN"]

    specs = [
        ("M1_always", "YOLOv8n-640-FP16", "always", "models/yolov8n_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M1_adapt",  "YOLOv8n-640-FP16", "adaptive", "models/yolov8n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M2_always", "YOLOv8n-960-FP16", "always", "models/yolov8n_960_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M2_adapt",  "YOLOv8n-960-FP16", "adaptive", "models/yolov8n_960_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M3_always", "YOLO11n-640-FP16", "always", "models/yolo11n_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M3_adapt",  "YOLO11n-640-FP16", "adaptive", "models/yolo11n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M4_always", "YOLO11n-960-FP16", "always", "models/yolo11n_960_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M4_adapt",  "YOLO11n-960-FP16", "adaptive", "models/yolo11n_960_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M5_always", "YOLOv8s-640-FP16", "always", "models/yolov8s_fp16.engine", ["--schedule", "always", "--roi-zoom", "0"]),
        ("M5_adapt",  "YOLOv8s-640-FP16", "adaptive", "models/yolov8s_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "0"]),
        ("M6_always", "YOLO11n-640+CC-ROI-FP16", "always", "models/yolo11n_fp16.engine", ["--schedule", "always", "--roi-zoom", "1"]),
        ("M6_adapt",  "YOLO11n-640+CC-ROI-FP16", "adaptive", "models/yolo11n_fp16.engine", ["--schedule", "adaptive", "--roi-zoom", "1"]),
    ]

    rows = []
    for gid, name, sched, eng_rel, extra in specs:
        eng = Path(eng_rel)
        if not eng.is_file():
            rows.append({"group": gid, "model": name, "schedule": sched, "status": "missing_engine"})
            continue
        r = run_one(args.bin, str(eng), dev_seq, extra, max_frames=300)
        row = {"group": gid, "model": name, "schedule": sched, "status": "measured",
               "engine_mb": round(eng.stat().st_size / (1024 * 1024), 2),
               "engine_sha256": sha256_file(eng)[:16], **r}
        rows.append(row)
        print(f"[{gid:9s}] {name:24s} | FPS={r['loop_fps']:4.1f} P95={r['det_p95_ms']:5.2f}ms roiInf={r['roi_infers']:3d} "
              f"R={r['recall']*100:4.1f}% smR={(r['small_recall'] or 0)*100:4.1f}% mAP50={r['mAP50']*100:4.1f}% "
              f"IDF1={r['IDF1']*100:4.1f}% E={r['energy_j_per_frame']:.3f}J/f", flush=True)

    keys = []
    for x in rows:
        for k in x.keys():
            if k not in keys:
                keys.append(k)
    with open(out_dir / "model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    atomic_write_json(out_dir / "model_roi_summary.json", {
        "provenance": collect_provenance(Path.cwd(), " ".join(sys.argv), {"seq": "MOT17-02-FRCNN", "frames": 300}),
        "models": rows,
    })
    print(f"[DONE] Saved M1-M6 + T8 ROI comparison to {out_dir}")


if __name__ == "__main__":
    main()
