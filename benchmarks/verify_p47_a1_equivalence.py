#!/usr/bin/env python3
"""Lightweight Phase 4.7 takeover A1 equivalence verifier (no MOT/HOTA metrics).

For each of MOT17-02/04/09 & KITTI-0000: runs live event_sim (high=0.35, low=0.05,
max_pred_age=0.30, kalman, adaptive) then replays the same frozen detections through
replay_tracker with --img-dir, and compares per-frame tracked rows. Writes
live_replay_diff.csv and a1_detail_summary.json to --out-dir.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p47_a1_tracking import compare_live_vs_replay, sha256_file

SEQS = ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000")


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
    seqs = [smap[n] for n in SEQS]

    subprocess.run([
        "g++", "-O3", "-std=c++17", "-Isrc", "-I/usr/include/opencv4", "-I/usr/local/include/opencv4",
        "src/replay_tracker.cpp", "-o", "build/replay_tracker",
        "-lopencv_core", "-lopencv_imgproc", "-lopencv_imgcodecs", "-lopencv_video",
    ], check=True)

    diffs = []
    frozen = {}
    for seq in seqs:
        sdir = out_dir / seq["name"]
        sdir.mkdir(parents=True, exist_ok=True)
        tr_p = sdir / "trace.csv"
        fd_p = sdir / "filtered_dets_005.csv"
        live_p = sdir / "live_F2_tracked.csv"
        rp_p = sdir / "F2_kalman_low_005_tracked.csv"
        subprocess.run([
            "build/event_sim", "--img-dir", seq["img_dir"], "--source-fps", str(seq["fps"]),
            "--pace", "unlimited", "--schedule", "adaptive", "--tracker-mode", "kalman",
            "--baf-mode", "adaptive", "--engine", args.engine, "--conf", "0.35",
            "--low-conf", "0.05", "--max-pred-age", "0.30", "--cuda", "--no-export",
            "--port", "18097", "--trace-csv", str(tr_p), "--dump-filtered-dets", str(fd_p),
            "--dump-dets", str(live_p),
        ], check=True, capture_output=True, text=True)
        subprocess.run([
            "build/replay_tracker", "--trace", str(tr_p), "--dets", str(fd_p),
            "--img-dir", seq["img_dir"], "--out", str(rp_p), "--tracker-mode", "kalman",
            "--high-conf", "0.35", "--low-conf", "0.05", "--max-pred-age", "0.30",
            "--width", str(seq["width"]), "--height", str(seq["height"]),
        ], check=True, capture_output=True, text=True)
        diff = compare_live_vs_replay(seq["name"], live_p, rp_p)
        diffs.append(diff)
        frozen[seq["name"]] = {"trace_sha256": sha256_file(tr_p), "frozen_dets_sha256": sha256_file(fd_p), "live_F2_sha256": sha256_file(live_p), "frames": seq["frames"]}
        print(f"[A1-VERIFY] {seq['name']:14s} exact={diff['exact_equivalence']} {diff['exact_match_frames']}/{diff['total_frames_checked']} mismatch={diff['mismatched_frames']} max_box_diff={diff['max_box_diff_px']}px", flush=True)

    import csv
    with open(out_dir / "live_replay_diff.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["sequence", "total_frames_checked", "exact_match_frames", "mismatched_frames", "exact_equivalence", "max_box_diff_px", "first_diff"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in diffs:
            w.writerow({**r, "first_diff": json.dumps(r["first_diff"], ensure_ascii=False) if r["first_diff"] else ""})
    summary = {"all_exact_equivalent": all(r["exact_equivalence"] for r in diffs), "frozen_inputs": frozen, "live_replay_diff": diffs}
    (out_dir / "a1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] all_exact_equivalent={summary['all_exact_equivalent']}")


if __name__ == "__main__":
    main()
