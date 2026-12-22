#!/usr/bin/env python3
"""Phase 3 P1: Low-FPS time-bounded adaptive scheduling evaluation.
Tests 10, 15, 20, 25, 30, 60 FPS input rates + KITTI-0000 / KITTI-0001 before/after.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_yolo import load_kitti_gt, load_mot17_gt, load_dets, evaluate_detection_metrics
from evaluate_tracking import evaluate_clear_mot_and_idf1


def run_trial(bin_path, seq, schedule, max_gap_ms, source_fps, tmpdir, tag, engine):
    trace_csv = tmpdir / f"{tag}_trace.csv"
    dets_csv = tmpdir / f"{tag}_dets.csv"
    cmd = [
        bin_path,
        "--img-dir", seq["img_dir"],
        "--source-fps", str(source_fps),
        "--pace", "unlimited",
        "--schedule", schedule,
        "--tracker-mode", "kalman",
        "--baf-mode", "adaptive",
        "--max-gap-ms", str(max_gap_ms),
        "--cuda", "--engine", engine,
        "--no-export", "--port", "0",
        "--trace-csv", str(trace_csv),
        "--dump-dets", str(dets_csv),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_frames = 0
    yolo_infers = 0
    loop_ms = []
    with open(trace_csv) as f:
        for row in csv.DictReader(f):
            total_frames += 1
            if int(row.get("is_new_infer", row.get("yolo_ran", "0"))) == 1 or row.get("det_action", "") in ("ALWAYS", "MOTION", "CRUISE"):
                yolo_infers += 1
            loop_ms.append(float(row["frame_total_ms"]))

    saving_pct = round(100.0 * (1.0 - yolo_infers / max(1, total_frames)), 2)
    fps = round(1000.0 / max(1e-6, statistics.mean(loop_ms)), 2) if loop_ms else 0.0

    res = {
        "sequence": seq["name"],
        "source_fps": source_fps,
        "schedule": schedule,
        "max_gap_ms": max_gap_ms,
        "total_frames": total_frames,
        "yolo_infers": yolo_infers,
        "saving_pct": saving_pct,
        "loop_fps_mean": fps,
    }

    gt_path = seq.get("gt_path", "")
    if gt_path and Path(gt_path).is_file():
        is_kitti = (seq.get("dataset") == "public_kitti")
        seq_sub = dict(seq)
        seq_sub["frames"] = total_frames
        det = evaluate_detection_metrics(dets_csv, seq_sub, only_new_infer=False)
        gt_f, ign_f = load_kitti_gt(Path(gt_path), total_frames) if is_kitti else load_mot17_gt(Path(gt_path), total_frames)
        tlabels = {"car"} if is_kitti else {"person"}
        tcls = "car" if is_kitti else "person"
        preds = load_dets(dets_csv, tlabels, only_new_infer=False)
        trk = evaluate_clear_mot_and_idf1(preds, gt_f, ign_f, tcls, 0.5)
        res["recall"] = round((det.get("recall") or 0.0) * 100.0, 2)
        res["precision"] = round((det.get("precision") or 0.0) * 100.0, 2)
        res["f1"] = round((det.get("f1") or 0.0) * 100.0, 2)
        res["idf1"] = round((trk.get("idf1") or 0.0) * 100.0, 2) if trk else 0.0
        res["mota"] = round((trk.get("mota") or 0.0) * 100.0, 2) if trk else 0.0
        res["id_switches"] = trk.get("id_switch", 0) if trk else 0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--engine", default="models/yolov8n_fp16.engine")
    ap.add_argument("--out-json", default="results/phase3/low_fps_scheduling.json")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    seqs = {s["name"]: s for s in manifest["sequences"]}
    out = {"fps_sweep": [], "kitti_validation": []}

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        # 1. FPS sweep on MOT17-02 (10, 15, 20, 25, 30, 60 FPS) with Phase 2 (250ms) vs Phase 3 (100ms)
        if "MOT17-02-FRCNN" in seqs:
            seq = seqs["MOT17-02-FRCNN"]
            base_always = run_trial(args.bin, seq, "always", 100.0, 30.0, tmpdir, "mot02_always", args.engine)
            for fps in [10, 15, 20, 25, 30, 60]:
                r_p2 = run_trial(args.bin, seq, "adaptive", 250.0, float(fps), tmpdir, f"mot02_p2_{fps}", args.engine)
                r_p3 = run_trial(args.bin, seq, "adaptive", 100.0, float(fps), tmpdir, f"mot02_p3_{fps}", args.engine)
                r_p2["policy"] = "phase2_250ms"
                r_p3["policy"] = "phase3_100ms"
                r_p2["recall_delta_pp"] = round(r_p2["recall"] - base_always["recall"], 2)
                r_p3["recall_delta_pp"] = round(r_p3["recall"] - base_always["recall"], 2)
                r_p2["idf1_delta_pp"] = round(r_p2["idf1"] - base_always["idf1"], 2)
                r_p3["idf1_delta_pp"] = round(r_p3["idf1"] - base_always["idf1"], 2)
                out["fps_sweep"].extend([r_p2, r_p3])
                print(f"[FPS={fps:2d}] P2(250ms): save={r_p2['saving_pct']:5.1f}% dRec={r_p2['recall_delta_pp']:+5.2f}pp dIDF1={r_p2['idf1_delta_pp']:+5.2f}pp | "
                      f"P3(100ms): save={r_p3['saving_pct']:5.1f}% dRec={r_p3['recall_delta_pp']:+5.2f}pp dIDF1={r_p3['idf1_delta_pp']:+5.2f}pp")

        # 2. KITTI-0000 and KITTI-0001 (10 FPS) before/after comparison
        for kname in ["KITTI-0000", "KITTI-0001"]:
            if kname not in seqs:
                continue
            seq = seqs[kname]
            r_always = run_trial(args.bin, seq, "always", 100.0, 10.0, tmpdir, f"{kname}_always", args.engine)
            r_p2 = run_trial(args.bin, seq, "adaptive", 250.0, 10.0, tmpdir, f"{kname}_p2", args.engine)
            r_p3 = run_trial(args.bin, seq, "adaptive", 100.0, 10.0, tmpdir, f"{kname}_p3", args.engine)
            for tag, r in [("always", r_always), ("phase2_250ms", r_p2), ("phase3_100ms", r_p3)]:
                r["policy"] = tag
                r["recall_delta_pp"] = round(r["recall"] - r_always["recall"], 2)
                r["idf1_delta_pp"] = round(r["idf1"] - r_always["idf1"], 2)
                out["kitti_validation"].append(r)
            print(f"[{kname}] Always Rec={r_always['recall']}% IDF1={r_always['idf1']}% | "
                  f"P2(250ms): save={r_p2['saving_pct']}% dRec={r_p2['recall_delta_pp']:+.2f}pp dIDF1={r_p2['idf1_delta_pp']:+.2f}pp | "
                  f"P3(100ms): save={r_p3['saving_pct']}% dRec={r_p3['recall_delta_pp']:+.2f}pp dIDF1={r_p3['idf1_delta_pp']:+.2f}pp")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[DONE] Saved low-FPS scheduling results to {args.out_json}")


if __name__ == "__main__":
    main()
