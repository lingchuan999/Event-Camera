#!/usr/bin/env python3
"""
Evaluate Target Tracking Module (ByteTrack-style Kalman + Hungarian tracker)
on MOT17 and KITTI Tracking datasets.

Computes standard CLEAR MOT metrics (MOTA, MOTP, ID Switch, FP, FN, Recall, Precision)
and ID metrics (IDF1, IDP, IDR) without external dependencies beyond numpy.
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

from evaluate_yolo import iou_xywh, load_dets, load_kitti_gt, load_mot17_gt


def linear_sum_assignment_max(score_mat: np.ndarray):
    """Hungarian algorithm for maximizing total score (uses C-accelerated scipy if available)."""
    n, m = score_mat.shape
    if n == 0 or m == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(-score_mat)
        return [(int(r), int(c)) for r, c in zip(row_ind, col_ind)]
    except ImportError:
        pass
    transposed = False
    if n > m:
        score_mat = score_mat.T
        n, m = m, n
        transposed = True
    cost = -score_mat
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, 1e18, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = 1e18
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), int(j - 1)
            if transposed:
                pairs.append((c, r))
            else:
                pairs.append((r, c))
    return pairs


def evaluate_clear_mot_and_idf1(dets_by_frame, gt_by_frame, ignore_by_frame, cls_name: str, iou_thr: float = 0.5):
    frames = sorted(set(gt_by_frame.keys()) | set(dets_by_frame.keys()))
    last_gt_to_pred = {}
    total_gt = 0
    total_pred = 0
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    iou_sum = 0.0

    # For IDF1: track co-occurrence matrix between GT IDs and Pred IDs
    gt_counts = defaultdict(int)
    pred_counts = defaultdict(int)
    id_matches = defaultdict(int)

    for fr in frames:
        gts = [g for g in gt_by_frame.get(fr, []) if g["cls"] == cls_name]
        preds = [d for d in dets_by_frame.get(fr, []) if d["cls"] == cls_name]
        ignores = ignore_by_frame.get(fr, [])

        total_gt += len(gts)
        for g in gts:
            gt_counts[g["id"]] += 1

        matched_gt = set()
        matched_pred = set()

        if gts and preds:
            iou_mat = np.zeros((len(gts), len(preds)), dtype=np.float64)
            for i, g in enumerate(gts):
                for j, p in enumerate(preds):
                    v = iou_xywh(g["box"], p["box"])
                    if v >= iou_thr:
                        # Slight preference for keeping previous ID assignment
                        bonus = 1e-4 if last_gt_to_pred.get(g["id"]) == p["id"] else 0.0
                        iou_mat[i, j] = v + bonus

            pairs = linear_sum_assignment_max(iou_mat)
            for i, j in pairs:
                raw_iou = iou_xywh(gts[i]["box"], preds[j]["box"])
                if raw_iou < iou_thr:
                    continue
                matched_gt.add(i)
                matched_pred.add(j)
                tp += 1
                iou_sum += raw_iou
                gid = gts[i]["id"]
                pid = preds[j]["id"]
                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    idsw += 1
                last_gt_to_pred[gid] = pid
                id_matches[(gid, pid)] += 1

        # Unmatched predictions: exclude those overlapping ignore regions
        for j, p in enumerate(preds):
            if j in matched_pred:
                pred_counts[p["id"]] += 1
                total_pred += 1
                continue
            px, py, pw, ph = p["box"]
            p_area = max(1.0, pw * ph)
            ignored = False
            for ibox in ignores:
                ix1, iy1 = max(px, ibox[0]), max(py, ibox[1])
                ix2, iy2 = min(px + pw, ibox[0] + ibox[2]), min(py + ph, ibox[1] + ibox[3])
                if max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / p_area >= 0.5:
                    ignored = True
                    break
            if not ignored:
                fp += 1
                pred_counts[p["id"]] += 1
                total_pred += 1

        fn += len(gts) - len(matched_gt)

    if total_gt == 0:
        return None

    mota = 1.0 - (fn + fp + idsw) / max(1, total_gt)
    motp = iou_sum / max(1, tp)

    # Global bipartite match for IDF1
    gt_ids = sorted(gt_counts.keys())
    pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pred_ids:
        g_idx = {gid: i for i, gid in enumerate(gt_ids)}
        p_idx = {pid: j for j, pid in enumerate(pred_ids)}
        mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for (gid, pid), cnt in id_matches.items():
            if gid in g_idx and pid in p_idx:
                mat[g_idx[gid], p_idx[pid]] = float(cnt)
        for i, j in linear_sum_assignment_max(mat):
            idtp += int(mat[i, j])

    idp = idtp / max(1, total_pred)
    idr = idtp / max(1, total_gt)
    idf1 = (2.0 * idtp) / max(1, total_gt + total_pred)

    return {
        "total_gt": total_gt,
        "total_pred": total_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "id_switch": idsw,
        "mota": round(mota, 4),
        "motp": round(motp, 4),
        "idf1": round(idf1, 4),
        "idp": round(idp, 4),
        "idr": round(idr, 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, total_gt), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Target Tracking Module (MOTA, IDF1, IDSW)")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--out", default="results/tracking_eval.json")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--trigger-pct", type=float, default=2.0)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    runs = []
    for seq in manifest["sequences"]:
        if seq["dataset"] not in ("public_mot17", "public_kitti"):
            continue
        if not seq.get("gt_path") or not Path(seq["gt_path"]).is_file():
            continue
        for schedule in ("always", "event"):
            print(f"[TRACK] {seq['name']:18s} schedule={schedule}", flush=True)
            with tempfile.TemporaryDirectory(prefix="trk-bench-") as tmp:
                dets_csv = Path(tmp) / "dets.csv"
                trace_csv = Path(tmp) / "trace.csv"
                cmd = [
                    args.bin,
                    "--img-dir", seq["img_dir"],
                    "--source-fps", str(seq["fps"]),
                    "--pace", "unlimited",
                    "--schedule", schedule,
                    "--engine", args.engine,
                    "--conf", str(args.conf),
                    "--threshold", str(args.threshold),
                    "--trigger-pct", str(args.trigger_pct),
                    "--no-export",
                    "--port", "0",
                    "--cuda",
                    "--trace-csv", str(trace_csv),
                    "--dump-dets", str(dets_csv),
                ]
                subprocess.run(cmd, capture_output=True, text=True, check=True)

                if seq["dataset"] == "public_mot17":
                    gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
                    classes = ["person"]
                else:
                    gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
                    classes = ["car", "person"]

                dets_f = load_dets(dets_csv, set(classes), only_new_infer=False)
                per_class = {}
                for cls in classes:
                    m = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, cls, iou_thr=0.5)
                    if m:
                        per_class[cls] = m
                        print(
                            f"   [{cls}] MOTA={m['mota']*100:.2f}% IDF1={m['idf1']*100:.2f}% "
                            f"IDSW={m['id_switch']} TP={m['tp']} FP={m['fp']} FN={m['fn']}",
                            flush=True,
                        )
                runs.append({
                    "sequence": seq["name"],
                    "dataset": seq["dataset"],
                    "schedule": schedule,
                    "per_class": per_class,
                })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved tracking evaluation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
