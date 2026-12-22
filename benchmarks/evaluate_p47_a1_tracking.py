#!/usr/bin/env python3
"""Phase 4.7 A1: Verify bit-level / exact frame-by-frame equivalence between live event_sim
(high=0.35, low=0.05, max_pred_age=0.30, with color_bgr Appearance) and offline replay_tracker
on MOT17-02/04/09 & KITTI-0000, then run frozen-input comparison (legacy, kalman 0.10, kalman 0.05).
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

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


def load_raw_rows_by_frame(csv_path: Path) -> Dict[int, List[tuple]]:
    by_f: Dict[int, List[tuple]] = defaultdict(list)
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fr = int(r["frame_idx"])
            by_f[fr].append((
                int(r["track_id"]),
                int(r["class_id"]),
                r["label"],
                int(r["x"]),
                int(r["y"]),
                int(r["w"]),
                int(r["h"]),
                int(r["is_new_infer"]),
                int(r["is_predicted"]),
                int(r["is_cached"]),
            ))
    for fr in by_f:
        by_f[fr].sort()
    return by_f


def compare_live_vs_replay(seq_name: str, live_csv: Path, replay_csv: Path) -> Dict[str, Any]:
    lv = load_raw_rows_by_frame(live_csv)
    rp = load_raw_rows_by_frame(replay_csv)
    all_frames = sorted(set(lv.keys()) | set(rp.keys()))
    mismatched_frames = 0
    first_diff = None
    max_box_diff_px = 0
    for fr in all_frames:
        a = lv.get(fr, [])
        b = rp.get(fr, [])
        if a != b:
            mismatched_frames += 1
            if first_diff is None:
                first_diff = {"frame_idx": fr, "live_count": len(a), "replay_count": len(b), "live_sample": a[:2], "replay_sample": b[:2]}
            # Compare box diffs for matching track_ids
            ma = {x[0]: x for x in a}
            mb = {x[0]: x for x in b}
            for tid in set(ma.keys()) & set(mb.keys()):
                for k in (3, 4, 5, 6):
                    max_box_diff_px = max(max_box_diff_px, abs(ma[tid][k] - mb[tid][k]))
    return {
        "sequence": seq_name,
        "total_frames_checked": len(all_frames),
        "exact_match_frames": len(all_frames) - mismatched_frames,
        "mismatched_frames": mismatched_frames,
        "exact_equivalence": mismatched_frames == 0,
        "max_box_diff_px": max_box_diff_px,
        "first_diff": first_diff,
    }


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

    subprocess.run(
        [
            "g++", "-O3", "-std=c++17", "-Isrc",
            "-I/usr/include/opencv4", "-I/usr/local/include/opencv4",
            "src/replay_tracker.cpp", "-o", "build/replay_tracker",
            "-lopencv_core", "-lopencv_imgproc", "-lopencv_imgcodecs", "-lopencv_video",
        ],
        check=True,
    )

    diff_rows = []
    trk_rows = []
    frozen_meta = {}

    for seq in seqs:
        sdir = out_dir / seq["name"]
        sdir.mkdir(parents=True, exist_ok=True)
        tr_p = sdir / "frozen_trace.csv"
        fd_p = sdir / "frozen_filtered_dets_005.csv"
        live_p = sdir / "live_F2_tracked.csv"

        # 1. Run live event_sim with high=0.35, low=0.05, max_pred_age=0.30
        subprocess.run(
            [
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
                "--max-pred-age", "0.30",
                "--cuda", "--no-export", "--port", "18097",
                "--trace-csv", str(tr_p),
                "--dump-filtered-dets", str(fd_p),
                "--dump-dets", str(live_p),
            ],
            check=True, capture_output=True, text=True,
        )
        frozen_meta[seq["name"]] = {
            "trace_sha256": sha256_file(tr_p),
            "frozen_dets_sha256": sha256_file(fd_p),
            "live_F2_sha256": sha256_file(live_p),
            "frames": seq["frames"],
        }

        if seq["dataset"] == "public_mot17":
            gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "person"
        else:
            gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
            cls = "car"

        # 2. Replay F2 (exact same params + --img-dir for color_bgr Appearance!) and check exact equivalence
        configs = [
            ("F2_kalman_low_005", "kalman", 0.35, 0.05, 0.30),
            ("F0_legacy_hold", "legacy", 0.35, 0.10, 0.30),
            ("F1_kalman_base_010", "kalman", 0.35, 0.10, 0.30),
        ]
        for cname, tmode, hconf, lconf, age in configs:
            out_csv = sdir / f"{cname}_tracked.csv"
            cp = subprocess.run(
                [
                    "build/replay_tracker",
                    "--trace", str(tr_p),
                    "--dets", str(fd_p),
                    "--img-dir", seq["img_dir"],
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
            if cname == "F2_kalman_low_005":
                diff = compare_live_vs_replay(seq["name"], live_p, out_csv)
                diff_rows.append(diff)
                print(
                    f"[A1-EQUIV] {seq['name']:14s} exact={diff['exact_equivalence']} "
                    f"({diff['exact_match_frames']}/{diff['total_frames_checked']} frames, "
                    f"mismatched={diff['mismatched_frames']}, max_box_diff={diff['max_box_diff_px']}px)",
                    flush=True,
                )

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
                "with_color_bgr": True,
                "frozen_dets_sha256": frozen_meta[seq["name"]]["frozen_dets_sha256"],
                "recall_pct": round(det_acc["recall"] * 100.0, 2),
                "mota_pct": round(cm["mota"] * 100.0, 2),
                "idf1_pct": round(cm["idf1"] * 100.0, 2),
                "hota_pct": round(ht["hota"] * 100.0, 2),
                "id_switch": int(cm["id_switch"]),
                "track_mean_ms": round(tinfo["track_mean_ms"], 4),
                "track_p95_ms": round(tinfo["track_p95_ms"], 4),
            }
            trk_rows.append(rec)
            print(
                f"[A1-TRK]   {seq['name']:14s} {cname:18s} | "
                f"MOTA={rec['mota_pct']:5.2f}% IDF1={rec['idf1_pct']:5.2f}% "
                f"HOTA={rec['hota_pct']:5.2f}% IDSW={rec['id_switch']:3d} trkP95={rec['track_p95_ms']:.3f}ms",
                flush=True,
            )

    # Write live_replay_diff.csv and tracking.csv
    with open(out_dir / "live_replay_diff.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["sequence", "total_frames_checked", "exact_match_frames", "mismatched_frames", "exact_equivalence", "max_box_diff_px", "first_diff"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in diff_rows:
            w.writerow({**r, "first_diff": json.dumps(r["first_diff"], ensure_ascii=False) if r["first_diff"] else ""})

    with open(out_dir / "tracking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trk_rows[0].keys()))
        w.writeheader()
        w.writerows(trk_rows)

    summary = {"all_exact_equivalent": all(r["exact_equivalence"] for r in diff_rows), "frozen_inputs": frozen_meta, "live_replay_diff": diff_rows, "tracking": trk_rows}
    (out_dir / "a1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] A1 all_exact_equivalent={summary['all_exact_equivalent']}")


if __name__ == "__main__":
    main()
