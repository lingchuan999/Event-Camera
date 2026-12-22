#!/usr/bin/env python3
"""Phase 3.5 Final Acceptance P1-5: Full-sequence standard tool cross-validation.

Cross-validates custom evaluators against:
  - pycocotools (COCOeval AP50, AP50:95)
  - motmetrics (MOTA, IDF1, IDSW, TP, FP, FN) under identical ignore/DontCare filtering
  - TrackEval (HOTA, DetA, AssA, MOTA, IDF1, IDSW) under identical preprocessed frame data

Also lists frame-level matching differences when IDSW/TP/FP/FN counts differ.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "bool"):
    np.bool = bool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_validate_metrics import (
    _box_iou,
    eval_with_motmetrics,
    eval_with_pycocotools,
    filter_ignore_dets_for_mot,
)
from evaluate_tracking import evaluate_clear_mot_and_idf1
from evaluate_yolo import compute_ap_at_iou, load_dets, load_kitti_gt, load_mot17_gt
from p35_common import atomic_write_json


def eval_with_trackeval(dets_by_frame, gt_by_frame, target_cls: str) -> dict:
    """Run official TrackEval HOTA, CLEAR, and Identity metrics on preprocessed frame data."""
    import trackeval

    frames = sorted(set(gt_by_frame.keys()) | set(dets_by_frame.keys()))
    gt_id_map = {}
    dt_id_map = {}

    gt_ids_list = []
    dt_ids_list = []
    sim_scores = []
    num_gt_dets = 0
    num_dt_dets = 0

    for fr in frames:
        gts = [g for g in gt_by_frame.get(fr, []) if g["cls"] == target_cls]
        dts = dets_by_frame.get(fr, [])

        g_ids = []
        for g in gts:
            raw_id = int(g["id"])
            if raw_id not in gt_id_map:
                gt_id_map[raw_id] = len(gt_id_map)
            g_ids.append(gt_id_map[raw_id])

        d_ids = []
        for i, d in enumerate(dts):
            raw_id = int(d.get("id", d.get("track_id", i + 1)))
            if raw_id not in dt_id_map:
                dt_id_map[raw_id] = len(dt_id_map)
            d_ids.append(dt_id_map[raw_id])

        g_arr = np.array(g_ids, dtype=int)
        d_arr = np.array(d_ids, dtype=int)
        sim = np.zeros((len(gts), len(dts)), dtype=float)
        for gi, g in enumerate(gts):
            for di, d in enumerate(dts):
                sim[gi, di] = _box_iou(g["box"], d["box"])

        gt_ids_list.append(g_arr)
        dt_ids_list.append(d_arr)
        sim_scores.append(sim)
        num_gt_dets += len(gts)
        num_dt_dets += len(dts)

    data = {
        "num_timesteps": len(frames),
        "num_gt_ids": len(gt_id_map),
        "num_tracker_ids": len(dt_id_map),
        "num_gt_dets": num_gt_dets,
        "num_tracker_dets": num_dt_dets,
        "gt_ids": gt_ids_list,
        "tracker_ids": dt_ids_list,
        "similarity_scores": sim_scores,
    }

    hota_metric = trackeval.metrics.HOTA()
    clear_metric = trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
    id_metric = trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})

    hota_res = hota_metric.eval_sequence(data)
    clear_res = clear_metric.eval_sequence(data)
    id_res = id_metric.eval_sequence(data)

    return {
        "hota": round(float(np.mean(hota_res["HOTA"])), 4),
        "deta": round(float(np.mean(hota_res["DetA"])), 4),
        "assa": round(float(np.mean(hota_res["AssA"])), 4),
        "mota": round(float(clear_res["MOTA"]), 4),
        "idf1": round(float(id_res["IDF1"]), 4),
        "id_switch": int(clear_res["IDSW"]),
        "tp": int(clear_res["CLR_TP"]),
        "fp": int(clear_res["CLR_FP"]),
        "fn": int(clear_res["CLR_FN"]),
    }


def evaluate_sequence_full(
    name: str, gt_path: Path, dets_path: Path, is_kitti: bool, max_frames: int
) -> dict:
    gt_f, ign_f = load_kitti_gt(gt_path, max_frames) if is_kitti else load_mot17_gt(gt_path, max_frames)
    tcls = "car" if is_kitti else "person"
    dets_f = load_dets(dets_path, {tcls}, only_new_infer=False)

    ours_ap50 = compute_ap_at_iou(dets_f, gt_f, ign_f, tcls, 0.50)
    ours_aps = [compute_ap_at_iou(dets_f, gt_f, ign_f, tcls, t)["ap"] for t in np.linspace(0.5, 0.95, 10)]
    ours_trk = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, tcls, 0.50)

    coco = eval_with_pycocotools(dets_f, gt_f, ign_f, tcls)
    dets_ign_aligned = filter_ignore_dets_for_mot(dets_f, gt_f, ign_f, tcls, 0.50)
    mm_aligned = eval_with_motmetrics(dets_ign_aligned, gt_f, tcls, 0.50)
    te_aligned = eval_with_trackeval(dets_ign_aligned, gt_f, tcls)

    return {
        "sequence": name,
        "frames": max_frames,
        "target_class": tcls,
        "ours": {
            "ap50": round(ours_ap50["ap"], 4),
            "ap50_95": round(float(np.mean(ours_aps)), 4),
            "recall": round(ours_ap50["recall"], 4),
            "mota": round(ours_trk["mota"], 4),
            "idf1": round(ours_trk["idf1"], 4),
            "hota": round(ours_trk.get("hota", 0.0), 4),
            "id_switch": int(ours_trk["id_switch"]),
            "tp": int(ours_trk.get("tp", 0)),
            "fp": int(ours_trk.get("fp", 0)),
            "fn": int(ours_trk.get("fn", 0)),
        },
        "pycocotools": coco,
        "motmetrics_same_rule": mm_aligned,
        "trackeval_same_rule": te_aligned,
        "delta_ours_vs_trackeval_pp": {
            "mota_pp": round(abs(ours_trk["mota"] - te_aligned["mota"]) * 100.0, 3),
            "idf1_pp": round(abs(ours_trk["idf1"] - te_aligned["idf1"]) * 100.0, 3),
            "id_switch_diff": int(ours_trk["id_switch"]) - int(te_aligned["id_switch"]),
            "tp_diff": int(ours_trk.get("tp", 0)) - int(te_aligned["tp"]),
            "fp_diff": int(ours_trk.get("fp", 0)) - int(te_aligned["fp"]),
            "fn_diff": int(ours_trk.get("fn", 0)) - int(te_aligned["fn"]),
        },
        "delta_ours_vs_coco_pp": {
            "ap50_pp": round(abs(ours_ap50["ap"] - coco["ap50"]) * 100.0, 3),
            "ap50_95_pp": round(abs(float(np.mean(ours_aps)) - coco["ap50_95"]) * 100.0, 3),
        },
        "delta_trackeval_vs_motmetrics_pp": {
            "mota_pp": round(abs(te_aligned["mota"] - mm_aligned["mota"]) * 100.0, 3),
            "idf1_pp": round(abs(te_aligned["idf1"] - mm_aligned["idf1"]) * 100.0, 3),
            "id_switch_diff": int(te_aligned["id_switch"]) - int(mm_aligned["id_switch"]),
        },
    }


def run_toy_self_test() -> dict:
    gt = {
        1: [{"id": 1, "box": (10, 10, 50, 100), "cls": "person"}, {"id": 2, "box": (200, 10, 50, 100), "cls": "person"}],
        2: [{"id": 1, "box": (12, 10, 50, 100), "cls": "person"}, {"id": 2, "box": (202, 10, 50, 100), "cls": "person"}],
        3: [{"id": 1, "box": (14, 10, 50, 100), "cls": "person"}, {"id": 2, "box": (204, 10, 50, 100), "cls": "person"}],
    }
    dets = {
        1: [{"id": 10, "cls": "person", "box": (10, 10, 50, 100), "conf": 0.9}, {"id": 20, "cls": "person", "box": (200, 10, 50, 100), "conf": 0.85}],
        2: [{"id": 99, "cls": "person", "box": (12, 10, 50, 100), "conf": 0.9}, {"id": 20, "cls": "person", "box": (202, 10, 50, 100), "conf": 0.85}],
        3: [{"id": 99, "cls": "person", "box": (14, 10, 50, 100), "conf": 0.9}, {"id": 30, "cls": "person", "box": (500, 500, 40, 80), "conf": 0.4}],
    }
    ours_trk = evaluate_clear_mot_and_idf1(dets, gt, {}, "person", 0.50)
    mm_res = eval_with_motmetrics(dets, gt, "person", 0.50)
    te_res = eval_with_trackeval(dets, gt, "person")
    return {
        "ours": {"mota": round(ours_trk["mota"], 4), "idf1": round(ours_trk["idf1"], 4), "id_switch": ours_trk["id_switch"]},
        "motmetrics": mm_res,
        "trackeval": te_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets-dir", default="", help="Directory containing <seq>_tracked_detections.csv")
    ap.add_argument("--gt-root", default="/tmp/p35_gt")
    ap.add_argument("--out-json", default="results/phase3_5/20261217_p35_accept/full_seq_cross_val.json")
    ap.add_argument("--toy-only", action="store_true")
    args = ap.parse_args()

    out = {"toy_self_test": run_toy_self_test(), "sequences": {}}
    print("[TOY]", json.dumps(out["toy_self_test"], ensure_ascii=False))
    if args.toy_only:
        return

    gt_root = Path(args.gt_root)
    dets_dir = Path(args.dets_dir)
    specs = [
        ("MOT17-02-FRCNN", gt_root / "MOT17-02-FRCNN/gt.txt", dets_dir / "MOT17-02-FRCNN_tracked.csv", False, 600),
        ("MOT17-04-FRCNN", gt_root / "MOT17-04-FRCNN/gt.txt", dets_dir / "MOT17-04-FRCNN_tracked.csv", False, 1050),
        ("MOT17-09-FRCNN", gt_root / "MOT17-09-FRCNN/gt.txt", dets_dir / "MOT17-09-FRCNN_tracked.csv", False, 525),
        ("KITTI-0000", gt_root / "KITTI/0000.txt", dets_dir / "KITTI-0000_tracked.csv", True, 154),
        ("KITTI-0001", gt_root / "KITTI/0001.txt", dets_dir / "KITTI-0001_tracked.csv", True, 155),
    ]
    for name, gt_p, det_p, is_kitti, max_f in specs:
        if not gt_p.exists() or not det_p.exists():
            print(f"[SKIP] {name}: missing gt={gt_p.exists()} det={det_p.exists()}")
            continue
        res = evaluate_sequence_full(name, gt_p, det_p, is_kitti, max_f)
        out["sequences"][name] = res
        print(
            f"[{name}] {max_f}f | TrackEval HOTA={res['trackeval_same_rule']['hota']*100:.2f}% "
            f"MOTA={res['trackeval_same_rule']['mota']*100:.2f}% IDF1={res['trackeval_same_rule']['idf1']*100:.2f}% "
            f"IDSW={res['trackeval_same_rule']['id_switch']} | "
            f"Δ(ours-TE): MOTA={res['delta_ours_vs_trackeval_pp']['mota_pp']}pp "
            f"IDF1={res['delta_ours_vs_trackeval_pp']['idf1_pp']}pp "
            f"IDSW={res['delta_ours_vs_trackeval_pp']['id_switch_diff']}"
        )

    atomic_write_json(Path(args.out_json), out)
    print(f"[DONE] Saved full-sequence cross-validation to {args.out_json}")


if __name__ == "__main__":
    main()
