#!/usr/bin/env python3
"""Detailed diagnostics for Phase 4.7 A1 live vs replay tracker diff.

Reads <out-dir>/<sequence>/live_F2_tracked.csv and F2_kalman_low_005_tracked.csv and writes:
- a1_frame_diff.csv (every mismatching frame with per-track diff sets and box deltas)
- a1_detail_summary.json (first mismatch frame + previous frame rows, aggregate consistency checks)
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

SEQS = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000"]
COLS = ["track_id", "class_id", "label", "x", "y", "w", "h", "is_new_infer", "is_predicted", "is_cached"]


def load_rows(p: Path):
    by = defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fr = int(r["frame_idx"])
            row = [int(r["track_id"]), int(r["class_id"]), r["label"], int(r["x"]), int(r["y"]),
                   int(r["w"]), int(r["h"]), int(r["is_new_infer"]), int(r["is_predicted"]), int(r["is_cached"])]
            by[fr].append(tuple(row))
    for fr in by:
        by[fr].sort()
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    rows_out = []
    summary = {}
    for seq in SEQS:
        d = out_dir / seq
        if not (d / "live_F2_tracked.csv").is_file():
            continue
        lv = load_rows(d / "live_F2_tracked.csv")
        rp = load_rows(d / "F2_kalman_low_005_tracked.csv")
        frames = sorted(set(lv) | set(rp))
        seq_mis = []
        for fr in frames:
            a = lv.get(fr, [])
            b = rp.get(fr, [])
            if a == b:
                continue
            ma = {x[0]: x for x in a}
            mb = {x[0]: x for x in b}
            live_only = sorted(set(ma) - set(mb))
            replay_only = sorted(set(mb) - set(ma))
            common = sorted(set(ma) & set(mb))
            max_box = 0
            flag_mis = 0
            for tid in common:
                for k in (3, 4, 5, 6):
                    max_box = max(max_box, abs(ma[tid][k] - mb[tid][k]))
                for k in (1, 2, 7, 8, 9):
                    if ma[tid][k] != mb[tid][k]:
                        flag_mis += 1
            seq_mis.append(fr)
            prev_mis = (fr - 1) in seq_mis if False else None
            rows_out.append({
                "sequence": seq, "frame_idx": fr, "live_count": len(a), "replay_count": len(b),
                "live_only_ids": ";".join(map(str, live_only)), "replay_only_ids": ";".join(map(str, replay_only)),
                "common_ids": len(common), "max_box_diff_px": max_box, "common_field_mismatch_count": flag_mis,
            })
        seq_summary = {
            "total_frames_checked": len(frames),
            "mismatch_frames": len(seq_mis),
            "first_mismatch_frame": seq_mis[0] if seq_mis else None,
            "mismatch_count_delta_frames": sum(1 for r in rows_out if r["sequence"] == seq and r["live_count"] != r["replay_count"]),
            "mismatch_box_only_frames": sum(1 for r in rows_out if r["sequence"] == seq and r["live_count"] == r["replay_count"]),
            "max_box_diff_px": max([r["max_box_diff_px"] for r in rows_out if r["sequence"] == seq] or [0]),
        }
        if seq_mis:
            f0 = seq_mis[0]
            prev = f0 - 1
            seq_summary["first_mismatch_detail"] = {
                "frame": f0,
                "live_rows": [dict(zip(COLS, x)) for x in lv.get(f0, [])],
                "replay_rows": [dict(zip(COLS, x)) for x in rp.get(f0, [])],
                "prev_frame": prev,
                "prev_live_rows": [dict(zip(COLS, x)) for x in lv.get(prev, [])],
                "prev_replay_rows": [dict(zip(COLS, x)) for x in rp.get(prev, [])],
                "prev_frame_equal": lv.get(prev, []) == rp.get(prev, []),
            }
        summary[seq] = seq_summary

    with open(out_dir / "a1_frame_diff.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["sequence", "frame_idx", "live_count", "replay_count", "live_only_ids", "replay_only_ids",
                "common_ids", "max_box_diff_px", "common_field_mismatch_count"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    (out_dir / "a1_detail_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for seq, s in summary.items():
        print(seq, "mismatch", s["mismatch_frames"], "/", s["total_frames_checked"],
              "count_delta", s["mismatch_count_delta_frames"], "box_only", s["mismatch_box_only_frames"],
              "max_box", s["max_box_diff_px"], "first", s["first_mismatch_frame"])
        if s.get("first_mismatch_detail"):
            fd = s["first_mismatch_detail"]
            print("  prev frame", fd["prev_frame"], "equal:", fd["prev_frame_equal"])


if __name__ == "__main__":
    main()
