#!/usr/bin/env python3
"""
Phase 3 P1.1 Stratified Small-Object & Dense-Pedestrian Error Analysis.
Exports 3-stage detections (raw_detections.csv, filtered_detections.csv, tracked_detections.csv)
and stratifies MOT17-02 (normal light), MOT17-04 (low light / dense), MOT17-09 (independent test)
by height (<32, 32-64, 64-128, >128 px), visibility/occlusion, edge proximity, and miss attribution
(model/resolution vs conf/NMS vs tracker vs event scheduling).
"""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_yolo import compute_ap_at_iou, iou_xywh, load_dets


def load_mot17_gt_rich(gt_path: Path, max_frame: int, img_w: int, img_h: int):
    gt_by_frame = defaultdict(list)
    ign_by_frame = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            fr = int(float(parts[0]))
            if fr > max_frame:
                continue
            tid = int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            conf = int(float(parts[6]))
            cls = int(float(parts[7]))
            vis = float(parts[8])
            if conf == 1 and cls == 1 and vis >= 0.05:
                near_edge = (x < 0.05 * img_w) or (y < 0.05 * img_h) or (x + w > 0.95 * img_w) or (y + h > 0.95 * img_h)
                gt_by_frame[fr].append({
                    "id": tid, "box": (x, y, w, h), "cls": "person",
                    "height": h, "vis": vis, "near_edge": near_edge,
                })
            elif cls in (2, 7, 8, 12) or conf == 0:
                ign_by_frame[fr].append((x, y, w, h))
    return gt_by_frame, ign_by_frame


def height_bucket(h: float) -> str:
    if h < 32:
        return "<32px (tiny)"
    if h < 64:
        return "32-64px (small)"
    if h < 128:
        return "64-128px (medium)"
    return ">128px (large)"


def vis_bucket(v: float) -> str:
    if v < 0.3:
        return "heavy_occ (<0.3)"
    if v < 0.7:
        return "partial_occ (0.3-0.7)"
    return "clear (>=0.7)"


def eval_subset(dets_by_frame, gt_by_frame, ign_by_frame, pred_filter_fn, gt_filter_fn):
    sub_gt = defaultdict(list)
    sub_ign = defaultdict(list)
    for fr, gts in gt_by_frame.items():
        for g in gts:
            if gt_filter_fn(g):
                sub_gt[fr].append(g)
            else:
                # Out-of-bucket GTs are treated as ignore regions so matched preds aren't penalized as FP
                sub_ign[fr].append(g["box"])
        sub_ign[fr].extend(ign_by_frame.get(fr, []))

    sub_dets = defaultdict(list)
    for fr, ds in dets_by_frame.items():
        for d in ds:
            if pred_filter_fn(d):
                sub_dets[fr].append(d)

    r50 = compute_ap_at_iou(sub_dets, sub_gt, sub_ign, "person", 0.50)
    aps = []
    if r50["ap"] is not None:
        aps.append(r50["ap"])
        for k in range(1, 10):
            rk = compute_ap_at_iou(sub_dets, sub_gt, sub_ign, "person", round(0.50 + 0.05 * k, 2))
            if rk["ap"] is not None:
                aps.append(rk["ap"])
    ap5095 = round(float(np.mean(aps)), 4) if aps else None
    return {
        "samples": r50["total_gt"],
        "tp": r50["tp"],
        "fp": r50["fp"],
        "fn": r50["fn"],
        "precision": r50["precision"],
        "recall": r50["recall"],
        "ap50": r50["ap"],
        "ap50_95": ap5095,
    }


def analyze_sequence(bin_path: str, engine: str, seq: dict, max_frames: int = 300):
    with tempfile.TemporaryDirectory(prefix="err-") as tmp:
        td = Path(tmp)
        raw_csv = td / "raw_detections.csv"
        flt_csv = td / "filtered_detections.csv"
        trk_always_csv = td / "tracked_always.csv"
        trk_adapt_csv = td / "tracked_adaptive.csv"

        # 1. Always-inference pass exporting all 3 stages
        subprocess.run([
            bin_path, "--img-dir", seq["img_dir"], "--source-fps", str(seq["fps"]),
            "--pace", "unlimited", "--schedule", "always", "--tracker-mode", "kalman",
            "--engine", engine, "--cuda", "--no-export", "--port", "0",
            "--max-frames", str(max_frames),
            "--dump-raw-dets", str(raw_csv),
            "--dump-filtered-dets", str(flt_csv),
            "--dump-dets", str(trk_always_csv),
        ], capture_output=True, text=True, check=True)

        # 2. Adaptive-scheduling pass
        subprocess.run([
            bin_path, "--img-dir", seq["img_dir"], "--source-fps", str(seq["fps"]),
            "--pace", "unlimited", "--schedule", "adaptive", "--tracker-mode", "kalman",
            "--engine", engine, "--cuda", "--no-export", "--port", "0",
            "--max-frames", str(max_frames),
            "--dump-dets", str(trk_adapt_csv),
        ], capture_output=True, text=True, check=True)

        gt_f, ign_f = load_mot17_gt_rich(Path(seq["gt_path"]), max_frames, seq["width"], seq["height"])
        d_raw = load_dets(raw_csv, {"person"})
        d_flt = load_dets(flt_csv, {"person"})
        d_trk_a = load_dets(trk_always_csv, {"person"})
        d_trk_d = load_dets(trk_adapt_csv, {"person"})

        # Miss attribution across stages (IoU >= 0.5)
        stage_counts = {"total_gt": 0, "miss_at_raw_model": 0, "lost_at_conf_nms": 0,
                        "lost_at_tracker": 0, "lost_at_scheduler": 0, "recovered_final": 0}
        for fr, gts in gt_f.items():
            for g in gts:
                stage_counts["total_gt"] += 1
                in_raw = any(iou_xywh(g["box"], d["box"]) >= 0.5 for d in d_raw.get(fr, []))
                in_flt = any(iou_xywh(g["box"], d["box"]) >= 0.5 for d in d_flt.get(fr, []))
                in_ta = any(iou_xywh(g["box"], d["box"]) >= 0.5 for d in d_trk_a.get(fr, []))
                in_td = any(iou_xywh(g["box"], d["box"]) >= 0.5 for d in d_trk_d.get(fr, []))
                if not in_raw:
                    stage_counts["miss_at_raw_model"] += 1
                elif not in_flt:
                    stage_counts["lost_at_conf_nms"] += 1
                elif not in_ta:
                    stage_counts["lost_at_tracker"] += 1
                elif not in_td:
                    stage_counts["lost_at_scheduler"] += 1
                else:
                    stage_counts["recovered_final"] += 1

        # Stratified metrics on tracked_always (model+tracker) and filtered_dets (detector only)
        strata_rows = []
        for bname, fn in [
            ("<32px (tiny)", lambda g: g["height"] < 32),
            ("32-64px (small)", lambda g: 32 <= g["height"] < 64),
            ("64-128px (medium)", lambda g: 64 <= g["height"] < 128),
            (">128px (large)", lambda g: g["height"] >= 128),
            ("heavy_occ (<0.3)", lambda g: g["vis"] < 0.3),
            ("partial_occ (0.3-0.7)", lambda g: 0.3 <= g["vis"] < 0.7),
            ("clear (>=0.7)", lambda g: g["vis"] >= 0.7),
            ("near_edge (<5%)", lambda g: g["near_edge"]),
            ("interior", lambda g: not g["near_edge"]),
        ]:
            m_flt = eval_subset(d_flt, gt_f, ign_f, lambda d: True, fn)
            m_trk = eval_subset(d_trk_a, gt_f, ign_f, lambda d: True, fn)
            strata_rows.append({
                "sequence": seq["name"],
                "stratum": bname,
                "stage": "filtered_nms",
                **m_flt,
            })
            strata_rows.append({
                "sequence": seq["name"],
                "stratum": bname,
                "stage": "tracked_final",
                **m_trk,
            })

        # Stage-level overall metrics
        stage_overall = {
            "raw_candidates_conf001": compute_ap_at_iou(d_raw, gt_f, ign_f, "person", 0.50),
            "filtered_nms": compute_ap_at_iou(d_flt, gt_f, ign_f, "person", 0.50),
            "tracked_always": compute_ap_at_iou(d_trk_a, gt_f, ign_f, "person", 0.50),
            "tracked_adaptive": compute_ap_at_iou(d_trk_d, gt_f, ign_f, "person", 0.50),
        }

        print(f"[ERR] {seq['name']}: total_gt={stage_counts['total_gt']} | "
              f"miss_raw={stage_counts['miss_at_raw_model']} ({100*stage_counts['miss_at_raw_model']/max(1,stage_counts['total_gt']):.1f}%) | "
              f"lost_conf_nms={stage_counts['lost_at_conf_nms']} | lost_trk={stage_counts['lost_at_tracker']} | "
              f"lost_sched={stage_counts['lost_at_scheduler']}", flush=True)

        return {"sequence": seq["name"], "miss_attribution": stage_counts,
                "stage_overall": stage_overall, "strata": strata_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--out-json", default="results/phase3/detection_metrics.json")
    parser.add_argument("--out-csv", default="results/phase3/small_object_metrics.csv")
    args = parser.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    smap = {s["name"]: s for s in m["sequences"]}

    all_res = []
    csv_rows = []
    for name in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"):
        if name not in smap:
            continue
        r = analyze_sequence(args.bin, args.engine, smap[name], max_frames=300)
        all_res.append(r)
        csv_rows.extend(r["strata"])

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"sequences": all_res}, ensure_ascii=False, indent=2), encoding="utf-8")
    if csv_rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"[DONE] Saved stratified error analysis to {args.out_json} and {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
