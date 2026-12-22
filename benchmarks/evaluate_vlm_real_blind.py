#!/usr/bin/env python3
"""Phase 3.5 T3 + T4: 100% Real-Video Strictly Blind VLM Evaluation (7 modes A-G).

Uses ONLY real public video clips (ZERO synthetic samples):
  - 15 independent real indoor fall incidents (UR Fall Detection fall-01..15) -> alert
  - 15 independent real indoor ADL bending/sitting/lying (UR Fall adl-01..15) -> normal (hard_negative)
  - 15 independent real public street/road scenes (MOT17-02/09, KITTI-0000)   -> normal (ordinary)
Honestly records real dataset shortage (warn: 0/40 real clips; alert: 15/40 real clips).

All 7 modes (A, B, C, D, text_only, image_only, shuffled_pair) share the EXACT same
vlm_worker.call_local_vlm JSON Schema, max_tokens=160, temperature=0.0, and parse_alert.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_vlm_v3 import (
    detect_auto_roi_v3,
    start_llama_server_v3,
    uniform_runtime_prompt,
    verify_no_leakage,
    wilson_ci,
)
from p35_common import atomic_write_json, collect_provenance, config_hash, load_checkpoint


def prepare_real_blind(real_manifest_path: Path, mot_manifest_path: Path, blind_dir: Path, gt_path: Path, seed: int = 2026):
    import cv2
    import numpy as np

    blind_dir.mkdir(parents=True, exist_ok=True)
    img_out = blind_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    rm = json.loads(real_manifest_path.read_text())
    mm = json.loads(mot_manifest_path.read_text())
    smap = {s["name"]: s for s in mm["sequences"]}

    def event_vis_and_mbox(p1, cur):
        if p1.shape != cur.shape:
            p1 = cv2.resize(p1, (cur.shape[1], cur.shape[0]))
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
        mbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) > 40 else None
        act_pct = 100.0 * float(mask.sum()) / max(1, mask.size)
        return vis, mbox, act_pct

    raw_samples = []
    # 1. All UR Fall real clips (15 alert + 15 hard_negative normal), 1 independent event per source video
    for s in rm["samples"]:
        f0, f1, f2 = [cv2.imread(p) for p in s["frames"]]
        if f0 is None or f1 is None or f2 is None:
            continue
        raw_samples.append({
            "expected": s["label"],
            "subtype": s["subtype"],
            "source": s["source"],
            "source_id": s["sample_id"],
            "p2": f0, "p1": f1, "cur": f2,
        })

    # 2. 15 independent ordinary normal samples from MOT17-02, MOT17-09, KITTI-0000
    for sn, fr in (
        [("MOT17-02-FRCNN", 30 + i * 40) for i in range(5)] +
        [("MOT17-09-FRCNN", 30 + i * 40) for i in range(5)] +
        [("KITTI-0000", 20 + i * 25) for i in range(5)]
    ):
        if sn not in smap:
            continue
        imgs = sorted(Path(smap[sn]["img_dir"]).glob("*.*"))
        if len(imgs) <= fr:
            continue
        p2 = cv2.imread(str(imgs[max(0, fr - 10)]))
        p1 = cv2.imread(str(imgs[max(0, fr - 5)]))
        cur = cv2.imread(str(imgs[fr]))
        if p2 is None or p1 is None or cur is None:
            continue
        raw_samples.append({
            "expected": "normal",
            "subtype": "real_public_ordinary_normal",
            "source": sn,
            "source_id": f"{sn}_f{fr}",
            "p2": p2, "p1": p1, "cur": cur,
        })

    rng = random.Random(seed)
    rng.shuffle(raw_samples)

    blind_items = []
    gt_records = {}
    roi_src_counts = Counter()

    for idx, s in enumerate(raw_samples, 1):
        uid = f"r_{idx:03d}"
        p2, p1, cur = s["p2"], s["p1"], s["cur"]
        h, w = cur.shape[:2]
        ev, mbox, act_pct = event_vis_and_mbox(p1, cur)
        # Auto ROI strictly from event motion box; fallback full frame (never GT)
        roi_box, roi_src = detect_auto_roi_v3(None, mbox, w, h)
        roi_src_counts[roi_src] += 1
        rx1, ry1, rx2, ry2 = roi_box
        crop = cur[ry1:ry2, rx1:rx2]

        paths = {}
        cA = np.zeros((320, 448, 3), dtype=np.uint8)
        cA[0:160, 0:224] = cv2.resize(p2, (224, 160))
        cA[0:160, 224:448] = cv2.resize(p1, (224, 160))
        cA[160:320, 0:224] = cv2.resize(cur, (224, 160))
        cA[160:320, 224:448] = cv2.resize(ev, (224, 160))
        pA = img_out / f"{uid}_A.jpg"
        cv2.imwrite(str(pA), cA, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["A"] = str(pA)

        pB = img_out / f"{uid}_B.jpg"
        cv2.imwrite(str(pB), cv2.resize(cur, (448, 320)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["B"] = str(pB)

        pC = img_out / f"{uid}_C.jpg"
        cv2.imwrite(str(pC), cv2.resize(crop, (384, 384)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["C"] = str(pC)

        cD = np.zeros((320, 448, 3), dtype=np.uint8)
        cD[0:160, 0:224] = cv2.resize(cur, (224, 160))
        cD[0:160, 224:448] = cv2.resize(crop, (224, 160))
        cD[160:320, 0:224] = cv2.resize(p1, (224, 160))
        cD[160:320, 224:448] = cv2.resize(ev, (224, 160))
        pD = img_out / f"{uid}_D.jpg"
        cv2.imwrite(str(pD), cD, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths["D"] = str(pD)

        # Uniform runtime template (zero label/subtype leakage)
        prompt = uniform_runtime_prompt(det_count=1, activity_pct=act_pct)
        blind_items.append({"sample_uid": uid, "prompt": prompt, "roi_source": roi_src, "images": paths})
        gt_records[uid] = {
            "expected": s["expected"],
            "subtype": s["subtype"],
            "source": s["source"],
            "source_id": s["source_id"],
            "roi_source": roi_src,
        }

    bm = {"schema": "phase3_5_real_blind_v3", "seed": seed, "count": len(blind_items),
          "roi_source_counts": dict(roi_src_counts), "items": blind_items}
    leaks = verify_no_leakage(bm)
    if leaks:
        raise RuntimeError(f"Leakage detected: {leaks[:5]}")

    cls_cnt = Counter(v["expected"] for v in gt_records.values())
    gt_doc = {
        "schema": "phase3_5_real_gt_sealed",
        "class_counts": dict(cls_cnt),
        "shortage_notice": {
            "target_per_class": 40,
            "real_normal_count": cls_cnt.get("normal", 0),
            "real_warn_count": cls_cnt.get("warn", 0),
            "real_alert_count": cls_cnt.get("alert", 0),
            "note": "100% real public surveillance clips (UR Fall Detection + MOT17/KITTI). Zero synthetic samples included.",
        },
        "ground_truth": gt_records,
    }
    atomic_write_json(blind_dir / "blind_manifest.json", bm)
    atomic_write_json(gt_path, gt_doc)
    print(f"[REAL PREPARE] Built {len(blind_items)} 100%-real blind samples (0 leaks): {dict(cls_cnt)} | ROI={dict(roi_src_counts)}")


def infer_and_score(blind_manifest_path: Path, vlm_port: int, modes: list[str], preds_path: Path, gt_path: Path, score_path: Path, seed: int = 2026):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from vlm_worker import call_local_vlm, parse_alert

    bm = json.loads(blind_manifest_path.read_text())
    items = bm["items"]
    cfg = {"modes": modes, "count": len(items), "seed": seed, "max_tokens": 160, "schema": "real_blind_v3"}
    ckpt = load_checkpoint(preds_path, config_hash(cfg))
    ckpt.setdefault("provenance", collect_provenance(
        Path.cwd(), " ".join(sys.argv), cfg,
        ["models/vlm/Qwen3.5-2B-Q4_K_M.gguf", "models/vlm/mmproj-Qwen3.5-2B-F16.gguf"],
    ))

    rng = random.Random(seed + 13)
    shuf_imgs = [it["images"]["B"] for it in items]
    rng.shuffle(shuf_imgs)

    with tempfile.TemporaryDirectory(prefix="realvlm-") as td:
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
                    pred, status, err_msg = "error", "error", ""
                    try:
                        if mode == "text_only":
                            raw = call_local_vlm(vlm_url, None, it["prompt"], max_tokens=160, timeout=30.0)
                        elif mode == "image_only":
                            raw = call_local_vlm(vlm_url, it["images"]["B"], "请仅根据图像判断安全等级（normal/warn/alert）。", max_tokens=160, timeout=30.0)
                        elif mode == "shuffled_pair":
                            raw = call_local_vlm(vlm_url, shuf_imgs[idx], it["prompt"], max_tokens=160, timeout=30.0)
                        else:
                            raw = call_local_vlm(vlm_url, it["images"][mode], it["prompt"], max_tokens=160, timeout=30.0)
                        try:
                            pred = parse_alert(raw)["level"]
                            status = "ok"
                        except Exception as pe:
                            status, err_msg = "json_error", str(pe)[:100]
                    except Exception as e:
                        status, err_msg = "http_error", str(e)[:100]
                    m_recs[uid] = {"predicted": pred, "status": status, "latency_s": round(time.monotonic() - t0, 3), "error": err_msg}
                    if (idx + 1) % 15 == 0 or (idx + 1) == len(items):
                        atomic_write_json(preds_path, ckpt)
                atomic_write_json(preds_path, ckpt)
        finally:
            llama_p.terminate()
            try: llama_p.wait(5)
            except Exception: llama_p.kill()
            llama_f.close()

    # Score against sealed GT
    gt_doc = json.loads(gt_path.read_text())
    gt = gt_doc["ground_truth"]
    report = {"provenance": ckpt["provenance"], "shortage_notice": gt_doc["shortage_notice"], "modes": {}}
    classes = ("normal", "warn", "alert")
    for mode, mrecs in ckpt["records"].items():
        cm = {g: {p: 0 for p in classes + ("error",)} for g in classes}
        lats = []
        http_err = json_err = 0
        for uid, ginfo in gt.items():
            g = ginfo["expected"]
            r = mrecs.get(uid, {"predicted": "error", "status": "http_error", "latency_s": 0.0})
            p = r["predicted"] if r["predicted"] in classes else "error"
            cm[g][p] += 1
            lats.append(float(r.get("latency_s", 0.0)))
            if r.get("status") == "http_error": http_err += 1
            elif r.get("status") == "json_error": json_err += 1
        n = len(gt)
        corr = sum(cm[c][c] for c in classes)
        n_norm = sum(cm["normal"].values())
        n_alert = sum(cm["alert"].values())
        bin_tp = cm["alert"]["alert"] + cm["alert"]["warn"]
        bin_fp = cm["normal"]["alert"] + cm["normal"]["warn"]
        lats_s = sorted(lats)
        pct = lambda q: round(lats_s[min(len(lats_s)-1, int(round((q/100.0)*(len(lats_s)-1))))], 3) if lats_s else 0.0
        report["modes"][mode] = {
            "samples": n,
            "accuracy_3class": round(corr / max(1, n), 4),
            "accuracy_ci95": wilson_ci(corr, n),
            "binary_anomaly_recall": round(bin_tp / max(1, n_alert), 4) if n_alert else None,
            "binary_anomaly_ci95": wilson_ci(bin_tp, n_alert),
            "normal_fp_rate": round(bin_fp / max(1, n_norm), 4),
            "alert_exact_recall": round(cm["alert"]["alert"] / max(1, n_alert), 4),
            "alert_downgraded_to_warn": cm["alert"]["warn"],
            "alert_missed_to_normal": cm["alert"]["normal"],
            "http_fail_rate": round(http_err / max(1, n), 4),
            "json_parse_fail_rate": round(json_err / max(1, n), 4),
            "latency_s": {"p50": pct(50), "p95": pct(95), "p99": pct(99)},
            "confusion_matrix": cm,
        }
        m = report["modes"][mode]
        print(f"[REAL VLM {mode:13s}] 3cls={m['accuracy_3class']*100:5.1f}% binRec={m['binary_anomaly_recall']*100:5.1f}% "
              f"(alert->alert={cm['alert']['alert']} ->warn={cm['alert']['warn']} ->norm={cm['alert']['normal']}) "
              f"normFP={m['normal_fp_rate']*100:4.1f}% jsonFail={m['json_parse_fail_rate']*100:4.1f}% P95={m['latency_s']['p95']:.2f}s", flush=True)
    atomic_write_json(score_path, report)
    print(f"[DONE] Saved 100%-real blind VLM report to {score_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-manifest", required=True)
    ap.add_argument("--mot-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vlm-port", type=int, default=18099)
    ap.add_argument("--modes", default="A,B,C,D,text_only,image_only,shuffled_pair")
    args = ap.parse_args()

    out = Path(args.out_dir)
    blind_dir = out / "real_blind_inputs"
    gt_tmp = Path("/tmp/p35_real_gt_hidden.json")
    prepare_real_blind(Path(args.real_manifest), Path(args.mot_manifest), blind_dir, gt_tmp)
    preds_path = out / "vlm_real_blind_preds.json"
    score_path = out / "vlm_blind_results.json"
    infer_and_score(blind_dir / "blind_manifest.json", args.vlm_port,
                    [x.strip() for x in args.modes.split(",") if x.strip()],
                    preds_path, gt_tmp, score_path)


if __name__ == "__main__":
    main()
