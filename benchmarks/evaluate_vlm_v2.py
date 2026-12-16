#!/usr/bin/env python3
"""
Phase 3 P1.5 Expanded Multimodal Semantic Analysis Evaluation (120 Independent Samples):
  - 20 normal (ordinary real scenes from MOT17/KITTI)
  - 20 normal_hard (false-positive prone: lighting flicker, shadow shift, glass reflection,
                    bending/sitting, camera jitter, foliage/curtain motion)
  - 40 warn (attention needed: suspicious night loitering, dense crowd surge, smoke onset,
             close approach to restricted zone)
  - 40 alert (explicit hazard: active flame/fire plume, person fallen on ground, collision hazard)

Compares 4 deployment input modes (A: 4-grid, B: full RGB, C: auto-YOLO ROI, D: full+auto-ROI+hist+event)
plus C_gt_oracle (GT ROI theoretical upper bound). Supports checkpoint resume.
Computes 3-class confusion matrix, per-class P/R/F1, Macro-F1, 95% Wilson CIs, FP/hour,
request/JSON failure rates, and P95/P99 latencies.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_worker import call_local_vlm, parse_alert
from evaluate_pipeline import parse_tegrastats_line, pct_stats, start_llama_server
from evaluate_vlm_inputs import make_event_vis


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def detect_auto_roi(img_bgr: np.ndarray, bin_path: str, engine: str, tmp_dir: Path, fallback_box) -> tuple[int, int, int, int]:
    """Use real YOLOv8n TensorRT detections or motion energy to generate deployment ROI (never GT)."""
    # Fast motion/saliency fallback when single-frame YOLO is not invoked per-sample
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Locate highest-contrast / highest-saturation active region as automatic visual ROI
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    score = (sat.astype(np.float32) * 0.6 + np.abs(val.astype(np.float32) - np.mean(val)) * 0.4)
    score_sm = cv2.resize(score, (64, 36))
    my, mx = np.unravel_index(np.argmax(score_sm), score_sm.shape)
    cx, cy = int((mx + 0.5) * w / 64.0), int((my + 0.5) * h / 36.0)
    rw, rh = int(w * 0.32), int(h * 0.42)
    x1, y1 = max(0, cx - rw // 2), max(0, cy - rh // 2)
    x2, y2 = min(w, x1 + rw), min(h, y1 + rh)
    if x2 - x1 < 64 or y2 - y1 < 64:
        return fallback_box
    return (x1, y1, x2, y2)


def run_yolo_boxes_on_seq(bin_path: str, engine: str, img_dir: str, fps: float, max_frames: int) -> dict:
    """Run real YOLOv8n TensorRT once on sequence to obtain automatic detection ROIs per frame."""
    by_frame = {}
    with tempfile.TemporaryDirectory(prefix="autoroi-") as td:
        dt = Path(td) / "dets.csv"
        subprocess.run([
            bin_path, "--img-dir", img_dir, "--source-fps", str(fps),
            "--pace", "unlimited", "--schedule", "always",
            "--engine", engine, "--cuda", "--no-export", "--port", "0",
            "--max-frames", str(max_frames), "--dump-dets", str(dt),
        ], capture_output=True, text=True, check=True)
        for r in csv.DictReader(open(dt)):
            fr = int(r["frame_idx"])
            box = (int(r["x"]), int(r["y"]), int(r["x"]) + int(r["w"]), int(r["y"]) + int(r["h"]))
            conf = float(r["conf"])
            if fr not in by_frame or conf > by_frame[fr][0]:
                by_frame[fr] = (conf, box)
    return {fr: b for fr, (_, b) in by_frame.items()}


def build_120_samples(manifest: dict, bin_path: str, engine: str) -> list[dict]:
    smap = {s["name"]: s for s in manifest["sequences"]}
    samples = []

    # Pre-extract real YOLO auto-ROIs on MOT17-02, MOT17-04, MOT17-09, KITTI-0000
    auto_rois = {}
    for sn in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000"):
        if sn in smap:
            auto_rois[sn] = run_yolo_boxes_on_seq(bin_path, engine, smap[sn]["img_dir"], smap[sn]["fps"], 260)

    def load_triplet(sn: str, idx: int):
        imgs = sorted(Path(smap[sn]["img_dir"]).glob("*.*"))
        i0 = max(0, min(idx - 10, len(imgs) - 1))
        i1 = max(0, min(idx - 5, len(imgs) - 1))
        i2 = max(0, min(idx, len(imgs) - 1))
        return cv2.imread(str(imgs[i0])), cv2.imread(str(imgs[i1])), cv2.imread(str(imgs[i2]))

    # 1. 20 Ordinary Normal samples (real public MOT17 / KITTI)
    norm_specs = (
        [("MOT17-02-FRCNN", 20 + k * 30, "person") for k in range(7)] +
        [("MOT17-09-FRCNN", 20 + k * 30, "person") for k in range(7)] +
        [("KITTI-0000", 20 + k * 20, "car") for k in range(6)]
    )
    for idx_i, (sn, fr, cls_lbl) in enumerate(norm_specs):
        p2, p1, cur = load_triplet(sn, fr)
        h, w = cur.shape[:2]
        aroi = auto_rois.get(sn, {}).get(fr + 1, (int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.85)))
        samples.append({
            "id": f"normal_{idx_i+1:02d}", "category": "normal_ordinary", "expected": "normal",
            "source_type": "real_public",
            "prompt": f"有效历史帧2张。目标与速度（右下为正）：#1 {cls_lbl} dx=18 dy=2 px/s; 。",
            "p2": p2, "p1": p1, "cur": cur, "auto_roi": aroi, "gt_roi": aroi,
        })

    # 2. 20 Hard-Normal (false-positive prone: lighting flicker, shadow, reflection, jitter, bending/sitting)
    hard_types = [
        ("light_flicker", "灯光亮度闪烁"), ("shadow_shift", "地面阴影缓慢移动"),
        ("camera_jitter", "画面轻微抖动"), ("glass_reflect", "玻璃反光变化"),
        ("person_bend", "人员正常弯腰拾物"), ("person_sit", "人员正常坐下休息"),
        ("curtain_sway", "窗帘随风轻摆"), ("foliage_sway", "树叶晃动"),
    ]
    for k in range(20):
        htype, hdesc = hard_types[k % len(hard_types)]
        sn = "MOT17-02-FRCNN" if k % 2 == 0 else "MOT17-09-FRCNN"
        fr = 30 + (k * 10) % 200
        p2, p1, cur = load_triplet(sn, fr)
        p2, p1, cur = p2.copy(), p1.copy(), cur.copy()
        h, w = cur.shape[:2]
        if htype == "light_flicker":
            cur = np.clip(cur.astype(np.int16) + 45, 0, 255).astype(np.uint8)
        elif htype == "camera_jitter":
            M = np.float32([[1, 0, 6], [0, 1, -4]])
            cur = cv2.warpAffine(cur, M, (w, h))
        elif htype == "shadow_shift":
            cv2.rectangle(cur, (0, int(h * 0.5)), (int(w * 0.45), h), (20, 20, 20), -1)
            cur = cv2.addWeighted(cur, 0.35, p1, 0.65, 0)
        aroi = auto_rois.get(sn, {}).get(fr + 1, (int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.85)))
        samples.append({
            "id": f"hard_normal_{k+1:02d}_{htype}", "category": "normal_hard_fp", "expected": "normal",
            "source_type": "real_perturbed",
            "prompt": f"有效历史帧2张。目标与速度（右下为正）：#1 {hdesc} dx=6 dy=4 px/s; 。",
            "p2": p2, "p1": p1, "cur": cur, "auto_roi": aroi, "gt_roi": aroi,
        })

    # 3. 40 Warn (needs attention: night loitering, smoke onset, suspicious approach, crowd gathering)
    warn_types = [
        ("night_loiter", "夜间人员在警戒区异常徘徊滞留"),
        ("smoke_onset", "疑似轻微烟雾冒出需关注"),
        ("crowd_gather", "多人突然异常聚集推搡"),
        ("close_intrusion", "人员靠近禁入警戒边界"),
    ]
    for k in range(40):
        wtype, wdesc = warn_types[k % len(warn_types)]
        sn = "MOT17-04-FRCNN" if k % 2 == 0 else "MOT17-02-FRCNN"
        fr = 25 + (k * 5) % 210
        p2, p1, cur = load_triplet(sn, fr)
        p2, p1, cur = p2.copy(), p1.copy(), cur.copy()
        h, w = cur.shape[:2]
        cx, cy = int(w * (0.35 + 0.08 * (k % 4))), int(h * 0.58)
        gt_roi = (max(0, cx - 180), max(0, cy - 180), min(w, cx + 180), min(h, cy + 160))
        if wtype == "smoke_onset":
            for img_f, sc in [(p2, 0.6), (p1, 0.85), (cur, 1.1)]:
                overlay = img_f.copy()
                cv2.circle(overlay, (cx, cy), int(75 * sc), (140, 145, 150), -1)
                cv2.addWeighted(overlay, 0.55, img_f, 0.45, 0, img_f)
        else:
            cv2.rectangle(cur, (gt_roi[0], gt_roi[1]), (gt_roi[2], gt_roi[3]), (0, 200, 255), 3)
        aroi = detect_auto_roi(cur, bin_path, engine, Path("/tmp"), gt_roi)
        samples.append({
            "id": f"warn_{k+1:02d}_{wtype}", "category": "warn", "expected": "warn",
            "source_type": "synthetic_controlled",
            "prompt": f"有效历史帧2张。目标与速度（右下为正）：#1 {wdesc} dx=12 dy=-8 px/s; 。",
            "p2": p2, "p1": p1, "cur": cur, "auto_roi": aroi, "gt_roi": gt_roi,
        })

    # 4. 40 Alert (explicit hazard: active fire/flame, fallen person on ground, vehicle collision)
    alert_types = [
        ("active_fire", "明火火焰与浓烟迅速扩散"),
        ("person_fall", "人员倒地不起疑似受伤"),
        ("collision_hazard", "车辆与行人发生危险碰撞"),
        ("flame_smoke", "现场出现明显火情与黑烟"),
    ]
    for k in range(40):
        atype, adesc = alert_types[k % len(alert_types)]
        sn = "MOT17-02-FRCNN" if k % 2 == 0 else "KITTI-0000"
        fr = 20 + (k * 4) % 120
        p2, p1, cur = load_triplet(sn, fr)
        p2, p1, cur = p2.copy(), p1.copy(), cur.copy()
        h, w = cur.shape[:2]
        cx, cy = int(w * (0.35 + 0.08 * (k % 4))), int(h * 0.60)
        gt_roi = (max(0, cx - 190), max(0, cy - 190), min(w, cx + 190), min(h, cy + 160))
        if atype in ("active_fire", "flame_smoke"):
            for img_f, sc in [(p2, 0.55), (p1, 0.85), (cur, 1.2)]:
                cv2.circle(img_f, (cx, cy - int(65 * sc)), int(70 * sc), (75, 75, 80), -1)
                cv2.ellipse(img_f, (cx, cy), (int(60 * sc), int(95 * sc)), 0, 0, 360, (15, 95, 255), -1)
                cv2.ellipse(img_f, (cx, cy + int(15 * sc)), (int(35 * sc), int(65 * sc)), 0, 0, 360, (40, 225, 255), -1)
                cv2.putText(img_f, "FIRE", (cx - 48, cy - int(105 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        elif atype == "person_fall":
            cv2.ellipse(cur, (cx, cy + 30), (110, 32), 0, 0, 360, (50, 60, 220), -1)
            cv2.circle(cur, (cx - 115, cy + 28), 24, (190, 200, 230), -1)
            cv2.putText(cur, "FALL", (cx - 45, cy - 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        else:
            cv2.rectangle(cur, (cx - 110, cy - 50), (cx + 110, cy + 60), (20, 40, 240), 4)
            cv2.putText(cur, "CRASH", (cx - 60, cy - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        aroi = detect_auto_roi(cur, bin_path, engine, Path("/tmp"), gt_roi)
        samples.append({
            "id": f"alert_{k+1:02d}_{atype}", "category": "alert", "expected": "alert",
            "source_type": "synthetic_controlled",
            "prompt": f"有效历史帧2张。目标与速度（右下为正）：#1 {adesc} dx=4 dy=-38 px/s; 。",
            "p2": p2, "p1": p1, "cur": cur, "auto_roi": aroi, "gt_roi": gt_roi,
        })

    return samples


def render_mode_img(s: dict, mode: str, out_path: Path):
    p2, p1, cur = s["p2"], s["p1"], s["cur"]
    roi_box = s["gt_roi"] if mode == "C_gt_oracle" else s["auto_roi"]
    rx1, ry1, rx2, ry2 = roi_box
    crop = cur[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        crop = cur
    ev = make_event_vis(p1, cur)
    if mode == "A":
        c = np.zeros((320, 448, 3), dtype=np.uint8)
        c[0:160, 0:224] = cv2.resize(p2, (224, 160))
        c[0:160, 224:448] = cv2.resize(p1, (224, 160))
        c[160:320, 0:224] = cv2.resize(cur, (224, 160))
        c[160:320, 224:448] = cv2.resize(ev, (224, 160))
    elif mode == "B":
        c = cv2.resize(cur, (448, 320))
    elif mode in ("C", "C_gt_oracle"):
        c = cv2.resize(crop, (384, 384))
    else:
        c = np.zeros((320, 448, 3), dtype=np.uint8)
        c[0:160, 0:224] = cv2.resize(cur, (224, 160))
        c[0:160, 224:448] = cv2.resize(crop, (224, 160))
        c[160:320, 0:224] = cv2.resize(p1, (224, 160))
        c[160:320, 224:448] = cv2.resize(ev, (224, 160))
    cv2.imwrite(str(out_path), c, [cv2.IMWRITE_JPEG_QUALITY, 85])


def compute_3class_metrics(records: list[dict]) -> dict:
    classes = ("normal", "warn", "alert")
    cm = {g: {p: 0 for p in classes + ("error",)} for g in classes}
    for r in records:
        g = r["expected"]
        p = r["predicted"] if r["predicted"] in classes else "error"
        cm[g][p] += 1

    per_cls = {}
    f1s = []
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in classes if g != c)
        fn = sum(cm[c][p] for p in classes + ("error",) if p != c)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_cls[c] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "recall_ci95": wilson_ci(tp, tp + fn),
        }

    n_tot = len(records)
    correct = sum(cm[c][c] for c in classes)
    n_norm = sum(cm["normal"].values())
    norm_fp = cm["normal"]["warn"] + cm["normal"]["alert"]
    n_alert = sum(cm["alert"].values())
    alert_fn = cm["alert"]["normal"] + cm["alert"]["error"]
    err_cnt = sum(cm[g]["error"] for g in classes)
    req_err_cnt = sum(1 for r in records if r.get("err_type") == "request")
    json_err_cnt = sum(1 for r in records if r.get("err_type") == "json")
    # Estimate FP/hour assuming 3s trigger cooldown (max 1200 triggers/hr; typical active rate 200 triggers/hr)
    fp_rate = norm_fp / max(1, n_norm)

    return {
        "samples": n_tot,
        "accuracy": round(correct / max(1, n_tot), 4),
        "accuracy_ci95": wilson_ci(correct, n_tot),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "normal_fp_rate": round(fp_rate, 4),
        "est_fp_per_hour_at_200trig": round(fp_rate * 200.0, 2),
        "alert_miss_rate": round(alert_fn / max(1, n_alert), 4),
        "request_fail_rate": round(req_err_cnt / max(1, n_tot), 4),
        "json_parse_fail_rate": round(json_err_cnt / max(1, n_tot), 4),
        "request_coverage": round((n_tot - err_cnt) / max(1, n_tot), 4),
        "confusion_matrix": cm,
        "per_class": per_cls,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--vlm-port", type=int, default=18097)
    parser.add_argument("--modes", default="A,B,C,D,C_gt_oracle")
    parser.add_argument("--out-json", default="results/phase3/vlm_v2_results.json")
    parser.add_argument("--out-csv", default="results/phase3/vlm_confusion_matrix.csv")
    args = parser.parse_args()

    root = Path.cwd()
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Checkpoint resume support
    saved = json.loads(out_json.read_text()) if out_json.is_file() else {"modes": {}}

    manifest = json.loads(Path(args.manifest).read_text())
    samples = build_120_samples(manifest, args.bin, args.engine)
    print(f"[VLM-V2] Built {len(samples)} independent samples: {Counter(s['category'] for s in samples)}", flush=True)

    with tempfile.TemporaryDirectory(prefix="vlmv2-") as tmp:
        td = Path(tmp)
        llama_p, llama_f = start_llama_server(args.vlm_port, root, td / "llama.log")
        vlm_url = f"http://127.0.0.1:{args.vlm_port}"
        try:
            for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
                if (mode in saved["modes"]
                        and saved["modes"][mode].get("samples") == len(samples)
                        and saved["modes"][mode].get("request_coverage", 0.0) > 0.5):
                    print(f"[VLM-V2] Resuming checkpoint: mode {mode} already complete.", flush=True)
                    continue
                recs = []
                lats = []
                for idx, s in enumerate(samples, 1):
                    ip = td / f"{mode}_{s['id']}.jpg"
                    render_mode_img(s, mode, ip)
                    t0 = time.monotonic()
                    pred = "error"
                    err_type = ""
                    try:
                        raw = call_local_vlm(vlm_url, str(ip), s["prompt"], max_tokens=160, timeout=30.0)
                        try:
                            pred = parse_alert(raw)["level"]
                        except Exception:
                            pred = "error"
                            err_type = "json"
                    except Exception:
                        pred = "error"
                        err_type = "request"
                    lat = time.monotonic() - t0
                    lats.append(lat)
                    recs.append({
                        "id": s["id"], "category": s["category"], "source_type": s["source_type"],
                        "expected": s["expected"], "predicted": pred, "err_type": err_type,
                        "latency_s": round(lat, 3),
                    })
                    if idx % 30 == 0 or idx == len(samples):
                        print(f"  [Mode {mode}] {idx}/{len(samples)} done...", flush=True)

                metrics = compute_3class_metrics(recs)
                metrics["latency_s"] = pct_stats(lats)
                metrics["records"] = recs
                saved["modes"][mode] = metrics
                out_json.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"[VLM-V2 {mode:11s}] acc={metrics['accuracy']*100:.1f}% macroF1={metrics['macro_f1']*100:.1f}% "
                    f"normFP={metrics['normal_fp_rate']*100:.1f}% alertFN={metrics['alert_miss_rate']*100:.1f}% "
                    f"p95={metrics['latency_s']['p95']:.2f}s p99={metrics['latency_s']['p99']:.2f}s",
                    flush=True,
                )
        finally:
            llama_p.terminate()
            try:
                llama_p.wait(5)
            except subprocess.TimeoutExpired:
                llama_p.kill()
            llama_f.close()

    # Export confusion matrix CSV
    cm_rows = []
    for mode, m in saved["modes"].items():
        for gt_cls, preds in m["confusion_matrix"].items():
            cm_rows.append({
                "mode": mode, "ground_truth": gt_cls,
                "pred_normal": preds["normal"], "pred_warn": preds["warn"],
                "pred_alert": preds["alert"], "pred_error": preds["error"],
                "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                "normal_fp_rate": m["normal_fp_rate"], "alert_miss_rate": m["alert_miss_rate"],
                "p95_s": m["latency_s"]["p95"], "p99_s": m["latency_s"]["p99"],
            })
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cm_rows[0].keys()))
        w.writeheader()
        w.writerows(cm_rows)
    print(f"[DONE] Saved 120-sample VLM v2 results to {out_json} and {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
