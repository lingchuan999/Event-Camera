#!/usr/bin/env python3
"""Phase 3.5 P0-1A: Strictly Blind VLM Evaluation (v3).

Strictly separates:
  Stage 1 (prepare): Build de-identified images + uniform runtime-template prompts
                     into blind_dir/blind_manifest.json, and seal ground truth
                     separately into gt_dir/ground_truth_sealed.json.
                     ZERO label text, ZERO category-specific speed/location hints,
                     ZERO drawn text markers (FIRE/FALL/CRASH/boxes), ZERO GT-ROI fallback.
  Stage 2 (infer):   Runs ONLY against blind_manifest.json (works even when GT file
                     is deleted or unreadable). Atomic per-sample checkpointing.
  Stage 3 (score):   Joins predictions with sealed GT, reporting real vs synthetic_regression
                     separately, per-class P/R/F1/Macro-F1/Wilson 95% CI, alert->warn vs
                     alert->normal counts, and anti-leakage controls (text_only, image_only,
                     shuffled_pair). Never extrapolates FP/hour from a balanced set.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p35_common import atomic_write_json, collect_provenance, config_hash, load_checkpoint

FORBIDDEN_LEAK_TOKENS = [
    "FIRE", "FALL", "CRASH", "ALERT", "WARN", "NORMAL",
    "徘徊", "明火", "浓烟", "倒地", "碰撞", "推搡", "警戒", "火情", "异常",
    "flicker", "shadow", "jitter", "loiter", "smoke", "intrusion",
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def uniform_runtime_prompt(det_count: int, activity_pct: float) -> str:
    """Strictly uniform runtime template with zero label/category leakage."""
    return (
        f"请结合图像判断当前画面安全等级（normal/warn/alert）。"
        f"运行时观测：检测目标数={det_count}，事件活跃度={activity_pct:.2f}%。"
    )


def detect_auto_roi_v3(
    yolo_box: tuple[int, int, int, int] | None,
    motion_box: tuple[int, int, int, int] | None,
    img_w: int,
    img_h: int,
) -> tuple[tuple[int, int, int, int], str]:
    """Deployment auto-ROI strictly from runtime YOLO box or event motion ROI.
    NEVER falls back to ground truth; falls back to full frame on failure.
    """
    for box, src in ((yolo_box, "yolo_det"), (motion_box, "event_motion")):
        if box is not None:
            x1, y1, x2, y2 = box
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))
            if (x2 - x1) >= 48 and (y2 - y1) >= 48:
                return (x1, y1, x2, y2), src
    return (0, 0, img_w, img_h), "fallback_full_frame"


def build_blind_request_payload(image_bytes: bytes | None, prompt: str, mode: str) -> dict:
    """Pure deterministic request builder (no labels accepted as input)."""
    if mode == "image_only":
        prompt_text = "请仅根据图像判断安全等级（normal/warn/alert）。"
    else:
        prompt_text = prompt
    img_hash = hashlib.sha256(image_bytes).hexdigest() if image_bytes is not None else "NO_IMAGE"
    return {
        "mode": mode,
        "prompt": prompt_text,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "image_sha256": img_hash,
    }


def verify_no_leakage(blind_manifest: dict) -> list[str]:
    """Audit blind manifest for any forbidden label strings in prompts or filenames."""
    violations = []
    for item in blind_manifest.get("items", []):
        uid = item["sample_uid"]
        prompt = item["prompt"]
        for tok in FORBIDDEN_LEAK_TOKENS:
            if tok.lower() in uid.lower():
                violations.append(f"UID leak '{tok}' in {uid}")
            if tok.lower() in prompt.lower() and tok.lower() not in ("normal", "warn", "alert"):
                violations.append(f"Prompt leak '{tok}' in {uid}: {prompt}")
            for p in item.get("images", {}).values():
                if tok.lower() in Path(p).name.lower():
                    violations.append(f"Filename leak '{tok}' in {p}")
    return violations


def run_yolo_and_event_meta(bin_path: str, engine: str, img_dir: str, fps: float, max_frames: int) -> dict:
    """Extract real runtime YOLO detections + event activity per frame (no GT touched)."""
    meta = {}
    with tempfile.TemporaryDirectory(prefix="v3meta-") as td:
        tr = Path(td) / "tr.csv"
        dt = Path(td) / "dets.csv"
        subprocess.run([
            bin_path, "--img-dir", img_dir, "--source-fps", str(fps),
            "--pace", "unlimited", "--schedule", "always",
            "--engine", engine, "--cuda", "--no-export", "--port", "0",
            "--max-frames", str(max_frames), "--trace-csv", str(tr), "--dump-dets", str(dt),
        ], capture_output=True, text=True, check=True)
        for r in csv.DictReader(open(tr)):
            fr = int(r["frame_idx"])
            meta[fr] = {"activity_pct": float(r.get("activity_pct", 0.0)), "det_count": 0, "top_box": None, "top_conf": -1.0}
        for r in csv.DictReader(open(dt)):
            fr = int(r["frame_idx"])
            m = meta.setdefault(fr, {"activity_pct": 0.0, "det_count": 0, "top_box": None, "top_conf": -1.0})
            m["det_count"] += 1
            conf = float(r["conf"])
            if conf > m["top_conf"]:
                m["top_conf"] = conf
                m["top_box"] = (int(r["x"]), int(r["y"]), int(r["x"]) + int(r["w"]), int(r["y"]) + int(r["h"]))
    return meta


def prepare_blind_dataset(manifest_path: Path, bin_path: str, engine: str, blind_dir: Path, gt_path: Path, seed: int = 2026):
    """Stage 1: Build de-identified images + blind_manifest.json + separate ground_truth_sealed.json.
    Honestly reports real warn/alert public video shortage; puts synthetic visual-only
    (zero text markers) anomalies into a strictly separate synthetic_regression partition.
    """
    import cv2
    import numpy as np

    blind_dir.mkdir(parents=True, exist_ok=True)
    img_out = blind_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    m = json.loads(manifest_path.read_text())
    smap = {s["name"]: s for s in m["sequences"]}

    rt_meta = {}
    for sn in ("MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN", "KITTI-0000"):
        if sn in smap:
            rt_meta[sn] = run_yolo_and_event_meta(bin_path, engine, smap[sn]["img_dir"], smap[sn]["fps"], 260)

    def load_triplet(sn: str, idx: int):
        imgs = sorted(Path(smap[sn]["img_dir"]).glob("*.*"))
        i0 = max(0, min(idx - 10, len(imgs) - 1))
        i1 = max(0, min(idx - 5, len(imgs) - 1))
        i2 = max(0, min(idx, len(imgs) - 1))
        return cv2.imread(str(imgs[i0])), cv2.imread(str(imgs[i1])), cv2.imread(str(imgs[i2]))

    def event_vis_and_motion_box(p1, cur):
        g1 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.log(g2 + 1.0) - np.log(g1 + 1.0)
        vis = np.full_like(cur, 18)
        on = diff >= 0.20
        off = diff <= -0.20
        vis[on] = (255, 175, 40)
        vis[off] = (60, 70, 255)
        mask = on | off
        ys, xs = np.where(mask)
        mbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) > 50 else None
        act_pct = 100.0 * float(mask.sum()) / max(1, mask.size)
        return vis, mbox, act_pct

    raw_samples = []

    # 1. 20 Real Ordinary Normal samples (public MOT17 / KITTI)
    for k, (sn, fr) in enumerate(
        [("MOT17-02-FRCNN", 20 + i * 30) for i in range(7)] +
        [("MOT17-09-FRCNN", 20 + i * 30) for i in range(7)] +
        [("KITTI-0000", 20 + i * 20) for i in range(6)]
    ):
        p2, p1, cur = load_triplet(sn, fr)
        meta = rt_meta.get(sn, {}).get(fr + 1, {})
        raw_samples.append({
            "expected": "normal", "subtype": "ordinary_normal", "partition": "real_public",
            "group_id": f"{sn}_f{fr//50}", "p2": p2, "p1": p1, "cur": cur,
            "yolo_box": meta.get("top_box"), "det_count": meta.get("det_count", 0),
        })

    # 2. 20 Real Hard-FP Normal samples (natural lighting/jitter/shadow perturbations on real frames)
    for k in range(20):
        sn = "MOT17-02-FRCNN" if k % 2 == 0 else "MOT17-09-FRCNN"
        fr = 35 + (k * 10) % 180
        p2, p1, cur = load_triplet(sn, fr)
        cur = cur.copy()
        h, w = cur.shape[:2]
        if k % 3 == 0:
            cur = np.clip(cur.astype(np.int16) + 40, 0, 255).astype(np.uint8)
        elif k % 3 == 1:
            M = np.float32([[1, 0, 5], [0, 1, -3]])
            cur = cv2.warpAffine(cur, M, (w, h))
        else:
            overlay = cur.copy()
            cv2.rectangle(overlay, (0, int(h * 0.5)), (int(w * 0.45), h), (25, 25, 25), -1)
            cur = cv2.addWeighted(overlay, 0.35, cur, 0.65, 0)
        meta = rt_meta.get(sn, {}).get(fr + 1, {})
        raw_samples.append({
            "expected": "normal", "subtype": "hard_fp_normal", "partition": "real_perturbed",
            "group_id": f"{sn}_hard_f{fr//50}", "p2": p2, "p1": p1, "cur": cur,
            "yolo_box": meta.get("top_box"), "det_count": meta.get("det_count", 0),
        })

    # 3. 20 Synthetic Regression Warn + 20 Synthetic Regression Alert (VISUAL-ONLY, ZERO TEXT MARKERS!)
    # Explicitly placed in partition="synthetic_regression" and NEVER mixed with real accuracy.
    rng = random.Random(seed)
    for k in range(20):
        sn = "MOT17-10-FRCNN" if "MOT17-10-FRCNN" in smap else "MOT17-04-FRCNN"
        fr = 20 + (k * 10) % 200
        p2, p1, cur = load_triplet(sn, fr)
        cur = cur.copy()
        h, w = cur.shape[:2]
        # Subtle grey haze patch (no text, no bounding boxes)
        cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
        overlay = cur.copy()
        cv2.circle(overlay, (cx, cy), min(w, h) // 7, (175, 175, 180), -1)
        cur = cv2.addWeighted(overlay, 0.45, cur, 0.55, 0)
        meta = rt_meta.get(sn, {}).get(fr + 1, {})
        raw_samples.append({
            "expected": "warn", "subtype": "synth_haze_visual", "partition": "synthetic_regression",
            "group_id": f"synth_warn_{k//4}", "p2": p2, "p1": p1, "cur": cur,
            "yolo_box": meta.get("top_box"), "det_count": meta.get("det_count", 0),
        })

    for k in range(20):
        sn = "MOT17-04-FRCNN"
        fr = 30 + (k * 10) % 200
        p2, p1, cur = load_triplet(sn, fr)
        cur = cur.copy()
        h, w = cur.shape[:2]
        # Bright orange/red visual flame glow (ZERO text, ZERO artificial boxes)
        cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 3, 2 * h // 3)
        overlay = cur.copy()
        cv2.ellipse(overlay, (cx, cy), (w // 12, h // 8), 0, 0, 360, (20, 90, 255), -1)
        cv2.ellipse(overlay, (cx, cy + 10), (w // 20, h // 14), 0, 0, 360, (80, 220, 255), -1)
        cur = cv2.addWeighted(overlay, 0.78, cur, 0.22, 0)
        meta = rt_meta.get(sn, {}).get(fr + 1, {})
        raw_samples.append({
            "expected": "alert", "subtype": "synth_flame_visual", "partition": "synthetic_regression",
            "group_id": f"synth_alert_{k//4}", "p2": p2, "p1": p1, "cur": cur,
            "yolo_box": meta.get("top_box"), "det_count": meta.get("det_count", 0),
        })

    # Shuffle order so sample_uid reveals zero label order
    rng.shuffle(raw_samples)

    blind_items = []
    gt_records = {}
    roi_src_counts = Counter()

    for idx, s in enumerate(raw_samples, 1):
        uid = f"s_{idx:03d}"
        p2, p1, cur = s["p2"], s["p1"], s["cur"]
        h, w = cur.shape[:2]
        ev, mbox, act_pct = event_vis_and_motion_box(p1, cur)
        roi_box, roi_src = detect_auto_roi_v3(s["yolo_box"], mbox, w, h)
        roi_src_counts[roi_src] += 1
        rx1, ry1, rx2, ry2 = roi_box
        crop = cur[ry1:ry2, rx1:rx2]

        # Render 4 deployment modes with de-identified filenames
        paths = {}
        # A: 4-panel
        cA = np.zeros((320, 448, 3), dtype=np.uint8)
        cA[0:160, 0:224] = cv2.resize(p2, (224, 160))
        cA[0:160, 224:448] = cv2.resize(p1, (224, 160))
        cA[160:320, 0:224] = cv2.resize(cur, (224, 160))
        cA[160:320, 224:448] = cv2.resize(ev, (224, 160))
        pA = img_out / f"{uid}_A.jpg"
        cv2.imwrite(str(pA), cA, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["A"] = str(pA)

        # B: Full color frame
        pB = img_out / f"{uid}_B.jpg"
        cv2.imwrite(str(pB), cv2.resize(cur, (448, 320)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["B"] = str(pB)

        # C: Auto ROI (never GT fallback)
        pC = img_out / f"{uid}_C.jpg"
        cv2.imwrite(str(pC), cv2.resize(crop, (384, 384)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["C"] = str(pC)

        # D: Full + Auto ROI + Hist + Event
        cD = np.zeros((320, 448, 3), dtype=np.uint8)
        cD[0:160, 0:224] = cv2.resize(cur, (224, 160))
        cD[0:160, 224:448] = cv2.resize(crop, (224, 160))
        cD[160:320, 0:224] = cv2.resize(p1, (224, 160))
        cD[160:320, 224:448] = cv2.resize(ev, (224, 160))
        pD = img_out / f"{uid}_D.jpg"
        cv2.imwrite(str(pD), cD, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["D"] = str(pD)

        prompt = uniform_runtime_prompt(s["det_count"], act_pct)
        blind_items.append({
            "sample_uid": uid,
            "prompt": prompt,
            "roi_source": roi_src,
            "images": paths,
        })
        gt_records[uid] = {
            "expected": s["expected"],
            "subtype": s["subtype"],
            "partition": s["partition"],
            "group_id": s["group_id"],
            "roi_source": roi_src,
        }

    blind_manifest = {
        "schema": "phase3_5_blind_v3",
        "seed": seed,
        "count": len(blind_items),
        "roi_source_counts": dict(roi_src_counts),
        "items": blind_items,
    }
    leaks = verify_no_leakage(blind_manifest)
    if leaks:
        raise RuntimeError(f"Leakage detected during blind dataset preparation: {leaks[:5]}")

    gt_sealed = {
        "schema": "phase3_5_gt_sealed_v3",
        "real_dataset_gap_notice": {
            "real_normal_available": 40,
            "real_warn_public_available": 0,
            "real_alert_public_available": 0,
            "note": "No authorized real-world warn/alert incident clips exist in ~/datasets; synthetic visual-only clips are strictly isolated in partition='synthetic_regression'.",
        },
        "ground_truth": gt_records,
    }
    atomic_write_json(blind_dir / "blind_manifest.json", blind_manifest)
    atomic_write_json(gt_path, gt_sealed)
    print(f"[PREPARE] Built {len(blind_items)} blind samples (0 leaks). ROI sources: {dict(roi_src_counts)}")


def start_llama_server_v3(port: int, root: Path, log_path: Path):
    import urllib.request
    log_f = open(log_path, "w")
    cmd = [
        str(Path.home() / "llama.cpp/build/bin/llama-server"),
        "-m", str(root / "models/vlm/Qwen3.5-2B-Q4_K_M.gguf"),
        "--mmproj", str(root / "models/vlm/mmproj-Qwen3.5-2B-F16.gguf"),
        "-ngl", "99", "-c", "1024", "--parallel", "1",
        "--cache-ram", "0", "--reasoning-budget", "0",
        "--port", str(port), "--host", "127.0.0.1",
    ]
    p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    for _ in range(60):
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({p.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return p, log_f
        except Exception:
            time.sleep(1)
    p.terminate()
    raise RuntimeError("llama-server startup timeout")


def infer_blind(blind_manifest_path: Path, vlm_port: int, modes: list[str], out_preds_path: Path, seed: int = 2026):
    """Stage 2: Physically decoupled blind inference. NEVER reads ground truth."""
    import urllib.request
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from vlm_worker import call_local_vlm, parse_alert

    bm = json.loads(blind_manifest_path.read_text())
    leaks = verify_no_leakage(bm)
    if leaks:
        raise RuntimeError(f"Refusing to run inference: leakage detected: {leaks[:5]}")

    items = bm["items"]
    cfg = {"modes": modes, "count": len(items), "seed": seed, "max_tokens": 160}
    ch = config_hash(cfg)
    ckpt = load_checkpoint(out_preds_path, ch)
    ckpt.setdefault("provenance", collect_provenance(
        Path.cwd(), " ".join(sys.argv), cfg,
        ["models/vlm/Qwen3.5-2B-Q4_K_M.gguf", "models/vlm/mmproj-Qwen3.5-2B-F16.gguf"],
    ))

    # Pre-compute shuffled image pairing for shuffled_pair control
    rng = random.Random(seed + 7)
    shuffled_imgs = [it["images"]["B"] for it in items]
    rng.shuffle(shuffled_imgs)

    with tempfile.TemporaryDirectory(prefix="vlmv3-") as td:
        llama_p, llama_f = start_llama_server_v3(vlm_port, Path.cwd(), Path(td) / "llama.log")
        vlm_url = f"http://127.0.0.1:{vlm_port}"
        try:
            for mode in modes:
                m_recs = ckpt["records"].setdefault(mode, {})
                for idx, it in enumerate(items):
                    uid = it["sample_uid"]
                    if uid in m_recs and m_recs[uid].get("status") == "ok":
                        continue
                    t0 = time.monotonic()
                    pred = "error"
                    err_msg = ""
                    status = "error"
                    try:
                        if mode == "text_only":
                            # T3.1: Identical JSON Schema, max_tokens=160, temperature=0.0, parse_alert; only remove image
                            raw = call_local_vlm(vlm_url, None, it["prompt"], max_tokens=160, timeout=30.0)
                        elif mode == "image_only":
                            raw = call_local_vlm(vlm_url, it["images"]["B"], "请仅根据图像判断安全等级（normal/warn/alert）。", max_tokens=160, timeout=30.0)
                        elif mode == "shuffled_pair":
                            raw = call_local_vlm(vlm_url, shuffled_imgs[idx], it["prompt"], max_tokens=160, timeout=30.0)
                        else:
                            raw = call_local_vlm(vlm_url, it["images"][mode], it["prompt"], max_tokens=160, timeout=30.0)
                        try:
                            pred = parse_alert(raw)["level"]
                            status = "ok"
                        except Exception as pe:
                            err_msg = f"json_parse_error: {str(pe)[:100]}"
                            status = "json_error"
                    except Exception as e:
                        err_msg = f"http_error: {str(e)[:100]}"
                        status = "http_error"
                    lat = round(time.monotonic() - t0, 3)
                    m_recs[uid] = {"predicted": pred, "status": status, "latency_s": lat, "error": err_msg}
                    if (idx + 1) % 20 == 0 or (idx + 1) == len(items):
                        atomic_write_json(out_preds_path, ckpt)
                        print(f"  [VLM-V3 {mode:13s}] {idx+1}/{len(items)} done...", flush=True)
                atomic_write_json(out_preds_path, ckpt)
        finally:
            llama_p.terminate()
            try:
                llama_p.wait(5)
            except Exception:
                llama_p.kill()
            llama_f.close()
    print(f"[INFER] Saved blind predictions to {out_preds_path}")


def score_predictions(preds_path: Path, gt_path: Path, out_score_path: Path):
    """Stage 3: Score blind predictions against sealed GT with strict partition separation."""
    preds_doc = json.loads(preds_path.read_text())
    gt_doc = json.loads(gt_path.read_text())
    gt = gt_doc["ground_truth"]

    def eval_subset(mode_recs: dict, uids: list[str]) -> dict:
        classes = ("normal", "warn", "alert")
        cm = {g: {p: 0 for p in classes + ("error",)} for g in classes}
        lats = []
        fail_cnt = 0
        for uid in uids:
            g = gt[uid]["expected"]
            rec = mode_recs.get(uid, {"predicted": "error", "latency_s": 0.0})
            p = rec["predicted"] if rec["predicted"] in classes else "error"
            if p == "error":
                fail_cnt += 1
            cm[g][p] += 1
            lats.append(float(rec.get("latency_s", 0.0)))

        per_cls = {}
        f1s = []
        for c in classes:
            tp = cm[c][c]
            fp = sum(cm[g][c] for g in classes if g != c)
            fn = sum(cm[c][p] for p in classes + ("error",) if p != c)
            n_c = tp + fn
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, n_c)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if n_c > 0:
                f1s.append(f1)
            per_cls[c] = {
                "support": n_c, "tp": tp, "fp": fp, "fn": fn,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "recall_ci95": wilson_ci(tp, n_c),
            }

        n_tot = len(uids)
        correct = sum(cm[c][c] for c in classes)
        # Binary anomaly detection: (warn | alert) vs normal
        bin_gt_pos = sum(cm["warn"].values()) + sum(cm["alert"].values())
        bin_tp = cm["warn"]["warn"] + cm["warn"]["alert"] + cm["alert"]["warn"] + cm["alert"]["alert"]
        bin_fp = cm["normal"]["warn"] + cm["normal"]["alert"]
        bin_recall = round(bin_tp / max(1, bin_gt_pos), 4) if bin_gt_pos > 0 else None
        http_err_cnt = sum(1 for u in uids if mode_recs.get(u, {}).get("status") == "http_error")
        json_err_cnt = sum(1 for u in uids if mode_recs.get(u, {}).get("status") == "json_error")
        lats_s = sorted(lats)
        def pct(p):
            return round(lats_s[min(len(lats_s) - 1, int(round((p / 100.0) * (len(lats_s) - 1))))], 3) if lats_s else 0.0

        return {
            "samples": n_tot,
            "accuracy_3class": round(correct / max(1, n_tot), 4),
            "accuracy": round(correct / max(1, n_tot), 4),
            "accuracy_ci95": wilson_ci(correct, n_tot),
            "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
            "binary_anomaly_recall": bin_recall,
            "binary_anomaly_tp": bin_tp,
            "binary_anomaly_fp": bin_fp,
            "warn_recall": per_cls["warn"]["recall"],
            "alert_recall": per_cls["alert"]["recall"],
            "warn_escalated_to_alert": cm["warn"]["alert"],
            "alert_downgraded_to_warn": cm["alert"]["warn"],
            "alert_missed_to_normal": cm["alert"]["normal"],
            "request_fail_rate": round(http_err_cnt / max(1, n_tot), 4),
            "json_parse_fail_rate": round(json_err_cnt / max(1, n_tot), 4),
            "total_error_rate": round(fail_cnt / max(1, n_tot), 4),
            "latency_s": {"p50": pct(50), "p95": pct(95), "p99": pct(99)},
            "confusion_matrix": cm,
            "per_class": per_cls,
            "fp_per_hour_extrapolation": "PROHIBITED (balanced set; use continuous recording only)",
        }

    real_uids = [u for u, v in gt.items() if v["partition"] in ("real_public", "real_perturbed")]
    synth_uids = [u for u, v in gt.items() if v["partition"] == "synthetic_regression"]
    all_uids = list(gt.keys())

    report = {
        "provenance": preds_doc.get("provenance", {}),
        "real_dataset_gap_notice": gt_doc.get("real_dataset_gap_notice", {}),
        "modes": {},
    }
    for mode, mrecs in preds_doc["records"].items():
        report["modes"][mode] = {
            "real_normal_only": eval_subset(mrecs, real_uids),
            "synthetic_regression_only": eval_subset(mrecs, synth_uids),
            "combined_diagnostic_only": eval_subset(mrecs, all_uids),
        }
        rn = report["modes"][mode]["real_normal_only"]
        sy = report["modes"][mode]["synthetic_regression_only"]
        print(f"[SCORE {mode:13s}] real_normal_acc={rn['accuracy']*100:5.1f}% (n={rn['samples']}) | "
              f"synth_reg_acc={sy['accuracy']*100:5.1f}% (n={sy['samples']}) "
              f"alert->warn={sy['alert_downgraded_to_warn']} alert->norm={sy['alert_missed_to_normal']} "
              f"P95={rn['latency_s']['p95']:.2f}s")

    atomic_write_json(out_score_path, report)
    print(f"[DONE] Saved blind v3 score report to {out_score_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "infer", "score"])
    ap.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--engine", default="models/yolov8n_fp16.engine")
    ap.add_argument("--blind-dir", required=True)
    ap.add_argument("--gt-path", default="")
    ap.add_argument("--preds-path", default="")
    ap.add_argument("--score-path", default="")
    ap.add_argument("--vlm-port", type=int, default=18098)
    ap.add_argument("--modes", default="A,B,C,D,text_only,image_only,shuffled_pair")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.stage == "prepare":
        prepare_blind_dataset(Path(args.manifest), args.bin, args.engine, Path(args.blind_dir), Path(args.gt_path), args.seed)
    elif args.stage == "infer":
        infer_blind(Path(args.blind_dir) / "blind_manifest.json", args.vlm_port,
                    [x.strip() for x in args.modes.split(",") if x.strip()], Path(args.preds_path), args.seed)
    elif args.stage == "score":
        score_predictions(Path(args.preds_path), Path(args.gt_path), Path(args.score_path))


if __name__ == "__main__":
    main()
