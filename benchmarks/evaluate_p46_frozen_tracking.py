#!/usr/bin/env python3
"""Phase 4.6 A2: Frozen-detection tracking isolation on MOT17-02/04/09 & KITTI-0000.
1. Exports frozen pre-association detections (conf >= 0.05) + frozen schedule trace.csv
   once per sequence, computing SHA-256 of frozen inputs.
2. Replays the EXACT same frozen detection file through production C++ Tracker (build/replay_tracker)
   across legacy, kalman(0.10), kalman(0.05), kalman(age=0.15) with ZERO scheduling feedback.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_phase2_abcde import compute_hota
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_yolo import evaluate_detection_metrics, load_dets, load_kitti_gt, load_mot17_gt


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--engine", default="models/yolo11n_fp16.engine")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}
    seqs = [smap[n] for n in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000")]

    # Compile standalone production Tracker replay binary
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17", "-Isrc",
            "-I/usr/include/opencv4", "-I/usr/local/include/opencv4",
            "src/replay_tracker.cpp", "-o", "build/replay_tracker",
            "-lopencv_core", "-lopencv_imgproc", "-lopencv_video",
        ],
        check=True,
    )

    configs = [
        ("F0_legacy_hold", "legacy", 0.35, 0.10, 0.30),
        ("F1_kalman_base_010", "kalman", 0.35, 0.10, 0.30),
        ("F2_kalman_low_005", "kalman", 0.35, 0.05, 0.30),
        ("F3_kalman_age_015", "kalman", 0.35, 0.10, 0.15),
    ]

    frozen_meta = {}
    records = []
    for seq in seqs:
        sdir = out_dir / seq["name"]
        sdir.mkdir(parents=True, exist_ok=True)
        tr_p = sdir / "frozen_trace.csv"
        fd_p = sdir / "frozen_filtered_dets_005.csv"
        live_p = sdir / "live_baseline_tracked.csv"

        # Export frozen pre-association detections down to conf=0.05 once
        cmd = [
            "build/event_sim",
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", "adaptive",
            "--tracker-mode", "kalman",
            "--baf-mode", "adaptive",
            "--engine", args.engine,
            "--conf", "0.35",
            "--low-conf", "0.05",
            "--cuda", "--no-export", "--port", "18097",
            "--trace-csv", str(tr_p),
            "--dump-filtered-dets", str(fd_p),
            "--dump-dets", str(live_p),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        frozen_meta[seq["name"]] = {
            "trace_sha256": sha256_file(tr_p),
            "frozen_dets_sha256": sha256_file(fd_p),
            "frames": seq["frames"],
        }

        if seq["dataset"] == "public_mot17":
            gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "person"
        else:
            gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "car"

        # Evaluate live baseline for exact reproduction check
        live_dets = load_dets(live_p, {cls}, only_new_infer=False)
        live_cm = evaluate_clear_mot_and_idf1(live_dets, gt_f, ign_f, cls, 0.5)
        live_ht = compute_hota(live_dets, gt_f, ign_f, cls)
        frozen_meta[seq["name"]]["live_baseline_idf1_pct"] = round(live_cm["idf1"] * 100.0, 2)
        frozen_meta[seq["name"]]["live_baseline_hota_pct"] = round(live_ht["hota"] * 100.0, 2)

        for cname, tmode, hconf, lconf, age in configs:
            out_csv = sdir / f"{cname}_tracked.csv"
            cp = subprocess.run(
                [
                    "build/replay_tracker",
                    "--trace", str(tr_p),
                    "--dets", str(fd_p),
                    "--out", str(out_csv),
                    "--tracker-mode", tmode,
                    "--high-conf", str(hconf),
                    "--low-conf", str(lconf),
                    "--max-pred-age", str(age),
                    "--width", str(seq["width"]),
                    "--height", str(seq["height"]),
                ],
                check=True, capture_output=True, text=True,
            )
            tinfo = json.loads(cp.stdout.strip())
            dets_f = load_dets(out_csv, {cls}, only_new_infer=False)
            det_acc = evaluate_detection_metrics(out_csv, seq, only_new_infer=False)
            cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, cls, 0.5)
            ht = compute_hota(dets_f, gt_f, ign_f, cls)
            rec = {
                "sequence": seq["name"],
                "config": cname,
                "tracker_mode": tmode,
                "high_conf": hconf,
                "low_conf": lconf,
                "max_pred_age": age,
                "frozen_dets_sha256": frozen_meta[seq["name"]]["frozen_dets_sha256"],
                "recall_pct": round(det_acc["recall"] * 100.0, 2),
                "mota_pct": round(cm["mota"] * 100.0, 2),
                "idf1_pct": round(cm["idf1"] * 100.0, 2),
                "hota_pct": round(ht["hota"] * 100.0, 2),
                "id_switch": int(cm["id_switch"]),
                "track_mean_ms": round(tinfo["track_mean_ms"], 4),
                "track_p95_ms": round(tinfo["track_p95_ms"], 4),
            }
            records.append(rec)
            print(
                f"[A2-FROZEN] {seq['name']:14s} {cname:20s} | "
                f"MOTA={rec['mota_pct']:5.2f}% IDF1={rec['idf1_pct']:5.2f}% "
                f"HOTA={rec['hota_pct']:5.2f}% IDSW={rec['id_switch']:3d} "
                f"trkP95={rec['track_p95_ms']:.3f}ms",
                flush=True,
            )

    summary = {"frozen_inputs": frozen_meta, "records": records}
    (out_dir / "a2_frozen_tracking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved frozen-detection tracking summary to {out_dir / 'a2_frozen_tracking_summary.json'}")


if __name__ == "__main__":
    main()
