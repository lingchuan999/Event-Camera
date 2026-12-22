#!/usr/bin/env python3
"""Phase 4.6 A3: Visual detection precision vs cost study on MOT17-04/09 (screen)
and MOT17-02 / KITTI-0000 (validation).
Compares:
  - D0: YOLO11n-640 conf=0.35 (baseline)
  - D1: YOLO11n-640 conf=0.25
  - D2: YOLO11n-640 conf=0.35 + runtime event ROI (--roi-zoom 1, zero GT)
  - D3: YOLO11n-960 conf=0.35 (high-res precision reference)
Reports full_infers, roi_infers, total det P95 (not just single-crop), Recall, Precision,
mAP50, mAP50:95, size-stratified Recall, IDF1, HOTA, FPS, power, and peak RAM.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p45_trk_det import size_stratified_recall
from evaluate_phase2_abcde import compute_hota
from evaluate_pipeline import parse_tegrastats_line
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_yolo import evaluate_detection_metrics, load_dets, load_kitti_gt, load_mot17_gt


def run_det_trial(label: str, seq: dict, engine: str, conf: float, roi_zoom: int, schedule: str = "adaptive") -> dict:
    with tempfile.TemporaryDirectory(prefix="p46-a3-") as td:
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
            "--engine", engine,
            "--conf", str(conf),
            "--nms-thresh", "0.45",
            "--roi-zoom", str(roi_zoom),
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
        n_tot = len(rows)
        n_full = len(inf_rows)
        n_roi = sum(int(r.get("roi_infers", 0) or 0) for r in rows)
        det_ms_inf = [float(r["det_total_ms"]) for r in inf_rows]
        det_ms_all = [float(r["det_total_ms"]) for r in rows]
        hw = [p for ln in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(ln))]

        det_acc = evaluate_detection_metrics(dt, seq, only_new_infer=False)
        if seq["dataset"] == "public_mot17":
            gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "person"
        else:
            gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "car"
        dets_f = load_dets(dt, {cls}, only_new_infer=False)
        cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, cls, 0.5)
        ht = compute_hota(dets_f, gt_f, ign_f, cls)
        strat = size_stratified_recall(dets_f, gt_f, cls, 0.5)

        return {
            "label": label,
            "sequence": seq["name"],
            "engine": Path(engine).name,
            "conf": conf,
            "roi_zoom": roi_zoom,
            "schedule": schedule,
            "total_frames": n_tot,
            "full_infers": n_full,
            "roi_infers": n_roi,
            "fps": round(n_tot / max(1e-6, elapsed_s), 2),
            "det_total_p95_ms": round(float(np.percentile(det_ms_inf, 95)), 2) if det_ms_inf else 0.0,
            "det_per_frame_mean_ms": round(float(np.mean(det_ms_all)), 2) if det_ms_all else 0.0,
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
            "size_stratified_recall": strat,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}
    seqs = [smap[n] for n in ("MOT17-04-FRCNN", "MOT17-09-FRCNN", "MOT17-02-FRCNN", "KITTI-0000")]
    configs = [
        ("D0_640_conf035", "models/yolo11n_fp16.engine", 0.35, 0),
        ("D1_640_conf025", "models/yolo11n_fp16.engine", 0.25, 0),
        ("D2_640_roi_zoom", "models/yolo11n_fp16.engine", 0.35, 1),
        ("D3_960_conf035_ref", "models/yolo11n_960_fp16.engine", 0.35, 0),
    ]
    rows = []
    for label, eng, conf, rz in configs:
        for seq in seqs:
            r = run_det_trial(label, seq, eng, conf, rz)
            rows.append(r)
            print(
                f"[A3] {label:18s} {seq['name']:14s} | full={r['full_infers']:4d} roi={r['roi_infers']:3d} "
                f"Rec={r['recall_pct']:5.2f}% Prec={r['precision_pct']:5.2f}% mAP50={r['mAP50_pct']:5.2f}% "
                f"IDF1={r['idf1_pct']:5.2f}% detP95={r['det_total_p95_ms']:5.2f}ms fps={r['fps']:5.1f} pwr={r['power_w_mean']}W",
                flush=True,
            )

    out = {
        "engine_800_status": "BLOCKED_NO_ULTRALYTICS_WEIGHTS_ON_HOST (no yolo11n.pt/ultralytics available; not fabricated)",
        "records": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved A3 detection precision/cost results to {args.out}")


if __name__ == "__main__":
    main()
