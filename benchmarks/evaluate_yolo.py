#!/usr/bin/env python3
"""
Evaluate Visual Detection Module (YOLOv8n TensorRT FP16):
- Collects inference counts (motion, cruise, always, cache, skipped, saving ratio)
- Collects per-stage timing (preprocess, TensorRT enqueueV3, NMS postprocess, total)
- Computes detection accuracy against MOT17 and KITTI Tracking ground truth:
  Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95, Miss Rate, False Positive Rate.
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


def pct_stats(arr: list[float]) -> dict:
    if not arr:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    a = np.array(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 4),
        "min": round(float(np.min(a)), 4),
        "max": round(float(np.max(a)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
    }


def iou_xywh(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def load_mot17_gt(gt_path: Path, max_frame: int):
    """
    Load MOT17 gt.txt.
    Format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility
    Valid pedestrian: conf == 1 and class == 1.
    Ignore regions: class in {2, 7, 8, 12} or conf == 0.
    """
    gt_by_frame = defaultdict(list)
    ignore_by_frame = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            fr = int(float(parts[0]))
            if fr > max_frame:
                continue
            tid = int(float(parts[1]))
            box = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            conf = int(float(parts[6]))
            cls = int(float(parts[7]))
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if conf == 1 and cls == 1 and vis >= 0.1:
                gt_by_frame[fr].append({"id": tid, "box": box, "cls": "person"})
            elif cls in (2, 7, 8, 12) or conf == 0:
                ignore_by_frame[fr].append(box)
    return gt_by_frame, ignore_by_frame


def load_kitti_gt(gt_path: Path, max_frame: int):
    """
    Load KITTI Tracking label_02/*.txt.
    frame track_id type truncated occluded alpha left top right bottom ...
    Note: KITTI frames are 0-indexed, our dump_dets frame_idx is 1-indexed -> fr + 1.
    """
    gt_by_frame = defaultdict(list)
    ignore_by_frame = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            fr = int(parts[0]) + 1
            if fr > max_frame:
                continue
            tid = int(parts[1])
            typ = parts[2]
            x1, y1, x2, y2 = map(float, parts[6:10])
            box = (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))
            if typ == "DontCare":
                ignore_by_frame[fr].append(box)
            elif typ in ("Car", "Van"):
                gt_by_frame[fr].append({"id": tid, "box": box, "cls": "car"})
            elif typ == "Pedestrian":
                gt_by_frame[fr].append({"id": tid, "box": box, "cls": "person"})
            elif typ in ("Truck", "Tram"):
                ignore_by_frame[fr].append(box)
    return gt_by_frame, ignore_by_frame


def load_dets(dets_csv: Path, target_classes: set[str], only_new_infer: bool = False):
    dets_by_frame = defaultdict(list)
    infer_frames = set()
    with open(dets_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            fr = int(r["frame_idx"])
            is_new = int(r.get("is_new_infer", 1)) == 1
            if is_new:
                infer_frames.add(fr)
            if only_new_infer and not is_new:
                continue
            lbl = r["label"]
            if lbl in ("truck", "bus") and "car" in target_classes:
                lbl = "car"
            if lbl not in target_classes:
                continue
            dets_by_frame[fr].append({
                "id": int(r["track_id"]),
                "cls": lbl,
                "conf": float(r["conf"]),
                "box": (float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])),
                "is_new_infer": is_new,
                "is_predicted": int(r.get("is_predicted", 0)) == 1,
                "is_cached": int(r.get("is_cached", 0)) == 1,
            })
    return dets_by_frame


def compute_ap_at_iou(dets_by_frame, gt_by_frame, ignore_by_frame, cls_name: str, iou_thr: float,
                      eval_frames: set[int] | None = None):
    all_dets = []
    gt_per_frame = {}
    total_gt = 0
    for fr, gts in gt_by_frame.items():
        if eval_frames is not None and fr not in eval_frames:
            continue
        c_gts = [g for g in gts if g["cls"] == cls_name]
        gt_per_frame[fr] = [{"box": g["box"], "matched": False} for g in c_gts]
        total_gt += len(c_gts)

    for fr, ds in dets_by_frame.items():
        if eval_frames is not None and fr not in eval_frames:
            continue
        for d in ds:
            if d["cls"] == cls_name:
                all_dets.append((d["conf"], fr, d["box"]))

    n_eval_frames = len(eval_frames) if eval_frames is not None else max(1, len(set(gt_by_frame.keys()) | set(dets_by_frame.keys())))
    if total_gt == 0:
        fp_empty = 0
        for _conf, fr, dbox in all_dets:
            dx1, dy1, dw, dh = dbox
            d_area = max(1.0, dw * dh)
            ignored = any(
                (max(0.0, min(dx1 + dw, ib[0] + ib[2]) - max(dx1, ib[0])) *
                 max(0.0, min(dy1 + dh, ib[1] + ib[3]) - max(dy1, ib[1]))) / d_area >= 0.5
                for ib in ignore_by_frame.get(fr, [])
            )
            if not ignored:
                fp_empty += 1
        return {
            "ap": None, "tp": 0, "fp": fp_empty, "fn": 0, "total_gt": 0,
            "precision": None, "recall": None, "f1": None,
            "miss_rate": None, "false_discovery_rate": 1.0 if fp_empty > 0 else 0.0,
            "fp_per_frame": round(fp_empty / max(1, n_eval_frames), 4),
        }

    all_dets.sort(key=lambda x: -x[0])
    tps = np.zeros(len(all_dets), dtype=np.float64)
    fps = np.zeros(len(all_dets), dtype=np.float64)

    for i, (_conf, fr, dbox) in enumerate(all_dets):
        gts = gt_per_frame.get(fr, [])
        best_iou = 0.0
        best_j = -1
        for j, g in enumerate(gts):
            if g["matched"]:
                continue
            v = iou_xywh(dbox, g["box"])
            if v > best_iou:
                best_iou = v
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            gts[best_j]["matched"] = True
            tps[i] = 1.0
        else:
            # Check ignore region overlap (IoA >= 0.5 -> ignore FP)
            ignored = False
            dx1, dy1, dw, dh = dbox
            d_area = max(1.0, dw * dh)
            for ibox in ignore_by_frame.get(fr, []):
                ix1, iy1 = max(dx1, ibox[0]), max(dy1, ibox[1])
                ix2, iy2 = min(dx1 + dw, ibox[0] + ibox[2]), min(dy1 + dh, ibox[1] + ibox[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / d_area >= 0.5:
                    ignored = True
                    break
            if not ignored:
                fps[i] = 1.0

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    rec = cum_tp / max(1, total_gt)
    prec = cum_tp / np.maximum(1.0, cum_tp + cum_fp)

    # All-point interpolation AP (COCO / VOC2010+)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    tp_tot = int(np.sum(tps))
    fp_tot = int(np.sum(fps))
    fn_tot = total_gt - tp_tot
    p_fin = tp_tot / max(1, tp_tot + fp_tot)
    r_fin = tp_tot / max(1, total_gt)
    f1 = (2 * p_fin * r_fin / (p_fin + r_fin)) if (p_fin + r_fin) > 0 else 0.0
    miss_rate = fn_tot / max(1, total_gt)
    fdr = fp_tot / max(1, tp_tot + fp_tot)
    fppi = fp_tot / max(1, n_eval_frames)

    return {
        "ap": round(ap, 4),
        "tp": tp_tot,
        "fp": fp_tot,
        "fn": fn_tot,
        "total_gt": total_gt,
        "precision": round(p_fin, 4),
        "recall": round(r_fin, 4),
        "f1": round(f1, 4),
        "miss_rate": round(miss_rate, 4),
        "false_discovery_rate": round(fdr, 4),
        "fp_per_frame": round(fppi, 4),
        "false_positive_rate": round(fdr, 4),  # legacy alias of FDR
    }


def evaluate_detection_metrics(dets_csv: Path, seq: dict, only_new_infer: bool = False,
                               eval_frames: set[int] | None = None) -> dict:
    gt_path = Path(seq["gt_path"]) if seq.get("gt_path") else None
    if not gt_path or not gt_path.is_file():
        return {}

    if seq["dataset"] == "public_mot17":
        gt_by_frame, ign_by_frame = load_mot17_gt(gt_path, seq["frames"])
        classes = ["person"]
    elif seq["dataset"] == "public_kitti":
        gt_by_frame, ign_by_frame = load_kitti_gt(gt_path, seq["frames"])
        classes = ["car", "person"]
    else:
        return {}

    dets_by_frame = load_dets(dets_csv, set(classes), only_new_infer=only_new_infer)
    if only_new_infer and eval_frames is None:
        # Synchronize GT frames to only the frames where real inference ran
        eval_frames = set(dets_by_frame.keys())
    iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]

    per_class = {}
    map50_list = []
    map5095_list = []
    for cls in classes:
        r50 = compute_ap_at_iou(dets_by_frame, gt_by_frame, ign_by_frame, cls, 0.50, eval_frames=eval_frames)
        if r50["ap"] is None:
            continue
        aps = [r50["ap"]]
        for thr in iou_thresholds[1:]:
            rk = compute_ap_at_iou(dets_by_frame, gt_by_frame, ign_by_frame, cls, thr, eval_frames=eval_frames)
            if rk["ap"] is not None:
                aps.append(rk["ap"])
        map5095 = float(np.mean(aps))
        per_class[cls] = {
            **r50,
            "ap50": r50["ap"],
            "ap50_95": round(map5095, 4),
        }
        map50_list.append(r50["ap"])
        map5095_list.append(map5095)

    # Micro-averaged precision/recall/F1 across evaluated classes
    tp = sum(v["tp"] for v in per_class.values())
    fp = sum(v["fp"] for v in per_class.values())
    fn = sum(v["fn"] for v in per_class.values())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    n_fr = len(eval_frames) if eval_frames is not None else max(1, seq["frames"])

    return {
        "per_class": per_class,
        "mAP_50": round(float(np.mean(map50_list)), 4) if map50_list else None,
        "mAP_50_95": round(float(np.mean(map5095_list)), 4) if map5095_list else None,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "miss_rate": round(fn / max(1, tp + fn), 4),
        "false_discovery_rate": round(fp / max(1, tp + fp), 4),
        "fp_per_frame": round(fp / max(1, n_fr), 4),
        "false_positive_rate": round(fp / max(1, tp + fp), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def run_yolo_seq(bin_path: str, engine: str, seq: dict, schedule: str, conf: float,
                 threshold: float, trigger_pct: float, warmup: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="yolo-bench-") as tmp:
        trace_csv = Path(tmp) / "trace.csv"
        dets_csv = Path(tmp) / "dets.csv"
        cmd = [
            bin_path,
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", schedule,
            "--engine", engine,
            "--conf", str(conf),
            "--threshold", str(threshold),
            "--trigger-pct", str(trigger_pct),
            "--warmup", str(warmup),
            "--no-export",
            "--port", "0",
            "--cuda",
            "--trace-csv", str(trace_csv),
            "--dump-dets", str(dets_csv),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        rows = list(csv.DictReader(open(trace_csv, "r", encoding="utf-8")))
        n_total = len(rows)
        n_motion = sum(1 for r in rows if r["det_action"] == "MOTION")
        n_cruise = sum(1 for r in rows if r["det_action"] == "CRUISE")
        n_always = sum(1 for r in rows if r["det_action"] == "ALWAYS")
        n_cache = sum(1 for r in rows if r["det_action"] == "CACHE")
        n_infer = n_motion + n_cruise + n_always
        n_skipped = n_cache

        infer_rows = [r for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        pre_ms = [float(r["det_pre_ms"]) for r in infer_rows]
        inf_ms = [float(r["det_infer_ms"]) for r in infer_rows]
        post_ms = [float(r["det_post_ms"]) for r in infer_rows]
        tot_ms = [float(r["det_total_ms"]) for r in infer_rows]
        trk_ms = [float(r["track_ms"]) for r in infer_rows]
        frm_ms = [float(r["frame_total_ms"]) for r in rows]

        wall_s = sum(frm_ms) / 1000.0
        actual_infer_fps = n_infer / wall_s if wall_s > 0 else 0.0
        loop_fps = n_total / wall_s if wall_s > 0 else 0.0

        acc_all = evaluate_detection_metrics(dets_csv, seq, only_new_infer=False)
        acc_new = evaluate_detection_metrics(dets_csv, seq, only_new_infer=True)

        return {
            "sequence": seq["name"],
            "dataset": seq["dataset"],
            "resolution": f"{seq['width']}x{seq['height']}",
            "schedule": schedule,
            "total_frames": n_total,
            "yolo_infer_count": n_infer,
            "motion_infer_count": n_motion,
            "cruise_infer_count": n_cruise,
            "always_infer_count": n_always,
            "cache_reuse_count": n_cache,
            "skipped_infer_count": n_skipped,
            "yolo_call_rate": round(n_infer / max(1, n_total), 4),
            "saved_infer_ratio": round(n_skipped / max(1, n_total), 4),
            "preprocess_ms": pct_stats(pre_ms),
            "trt_infer_ms": pct_stats(inf_ms),
            "nms_postprocess_ms": pct_stats(post_ms),
            "detect_total_ms": pct_stats(tot_ms),
            "track_ms": pct_stats(trk_ms),
            "frame_total_ms": pct_stats(frm_ms),
            "actual_infer_fps": round(actual_infer_fps, 2),
            "loop_throughput_fps": round(loop_fps, 2),
            "accuracy_all_frames": acc_all,
            "accuracy_new_infer_only": acc_new,
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Visual Detection Module (YOLOv8n TRT FP16)")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--out", default="results/yolo_eval.json")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--trigger-pct", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=30)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    results = []
    for seq in manifest["sequences"]:
        if not Path(seq["img_dir"]).is_dir() or seq["frames"] < 2:
            continue
        for schedule in ("always", "event"):
            print(f"[YOLO] {seq['name']:18s} schedule={schedule}", flush=True)
            r = run_yolo_seq(
                args.bin, args.engine, seq, schedule, args.conf,
                args.threshold, args.trigger_pct, args.warmup,
            )
            results.append(r)
            acc = r["accuracy_all_frames"]
            acc_str = (
                f"P={acc['precision']:.3f} R={acc['recall']:.3f} F1={acc['f1']:.3f} mAP50={acc['mAP_50']:.3f}"
                if acc and acc.get("mAP_50") is not None else "no-gt"
            )
            print(
                f"   infer={r['yolo_infer_count']}/{r['total_frames']} (saved {r['saved_infer_ratio']*100:.1f}%) "
                f"det={r['detect_total_ms']['mean']:.2f}ms (pre={r['preprocess_ms']['mean']:.2f}, "
                f"trt={r['trt_infer_ms']['mean']:.2f}, post={r['nms_postprocess_ms']['mean']:.2f}) "
                f"loop={r['loop_throughput_fps']:.1f}FPS | {acc_str}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"runs": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved YOLO evaluation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
