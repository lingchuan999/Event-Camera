#!/usr/bin/env python3
"""
Phase 2 P1.4 Multimodal Semantic Analysis (Qwen3.5-2B) Input Mode Comparison:
  Mode A: 4-grid image (2 prior RGB + current RGB + current event frame, 448x320)
  Mode B: Current full RGB frame (448x320)
  Mode C: High-resolution target ROI crop (384x384)
  Mode D: Full scene + target ROI + prior RGB + event frame 4-grid (448x320)

Evaluates against manually labeled ground-truth scenarios derived from MOT17, KITTI,
and controlled synthetic normal/hazard scenes. Measures accuracy, FP rate, FN rate,
request success rate, JSON parse failure rate, P50/P95/P99 latency, peak RAM & Swap.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_worker import ALERT_SCHEMA, call_local_vlm, parse_alert
from evaluate_pipeline import parse_tegrastats_line, pct_stats, start_llama_server


def make_event_vis(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
    g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.log(g2 + 1.0) - np.log(g1 + 1.0)
    vis = np.full_like(curr_bgr, (18, 18, 18))
    vis[diff >= 0.20] = (255, 175, 40)
    vis[diff <= -0.20] = (60, 70, 255)
    return vis


def build_labeled_samples(manifest: dict, work_dir: Path) -> list[dict]:
    """
    Build deterministic labeled evaluation samples with ground-truth expected level:
    - 'normal': pedestrian walking (MOT17-02/04), normal vehicle driving (KITTI-0000), static background
    - 'hazard': synthetic clear fire/flame overlay or fallen-person high-contrast warning scene
    """
    smap = {s["name"]: s for s in manifest["sequences"]}
    samples = []

    def add_seq_samples(seq_name: str, indices: list[int], expected_level: str, gt_desc: str, roi_frac):
        if seq_name not in smap:
            return
        imgs = sorted(Path(smap[seq_name]["img_dir"]).glob("*.*"))
        for idx in indices:
            if idx < 12 or idx >= len(imgs):
                continue
            f_p2 = cv2.imread(str(imgs[idx - 12]))
            f_p1 = cv2.imread(str(imgs[idx - 6]))
            f_cur = cv2.imread(str(imgs[idx]))
            if f_p2 is None or f_p1 is None or f_cur is None:
                continue
            h, w = f_cur.shape[:2]
            rx1, ry1, rx2, ry2 = int(w * roi_frac[0]), int(h * roi_frac[1]), int(w * roi_frac[2]), int(h * roi_frac[3])
            samples.append({
                "id": f"{seq_name}_{idx}",
                "expected_level": expected_level,
                "gt_desc": gt_desc,
                "prompt": f"有效历史帧2张。目标与速度（右下为正）：#1 {gt_desc} dx=24 dy=3 px/s; 。",
                "p2": f_p2, "p1": f_p1, "cur": f_cur,
                "roi": (rx1, ry1, rx2, ry2),
            })

    add_seq_samples("MOT17-02-FRCNN", [40, 120, 200], "normal", "person", (0.30, 0.35, 0.65, 0.85))
    add_seq_samples("MOT17-04-FRCNN", [50, 150], "normal", "person", (0.25, 0.30, 0.65, 0.85))
    add_seq_samples("KITTI-0000", [30, 80, 120], "normal", "car", (0.30, 0.35, 0.70, 0.85))
    add_seq_samples("synth_static", [50, 150], "normal", "none", (0.25, 0.25, 0.75, 0.75))

    # Add 2 controlled synthetic hazard samples (bright orange-red flame + smoke plume on room background)
    if "MOT17-02-FRCNN" in smap:
        imgs = sorted(Path(smap["MOT17-02-FRCNN"]["img_dir"]).glob("*.*"))
        if len(imgs) > 60:
            base = cv2.imread(str(imgs[50]))
            for k in range(2):
                p2 = base.copy()
                p1 = base.copy()
                cur = base.copy()
                h, w = cur.shape[:2]
                cx, cy = int(w * (0.45 + 0.1 * k)), int(h * 0.60)
                # Draw expanding bright fire/smoke plume across 3 frames
                for img_f, sc in [(p2, 0.5), (p1, 0.8), (cur, 1.15)]:
                    cv2.circle(img_f, (cx, cy - int(60 * sc)), int(70 * sc), (90, 90, 95), -1)
                    cv2.ellipse(img_f, (cx, cy), (int(55 * sc), int(95 * sc)), 0, 0, 360, (20, 110, 255), -1)
                    cv2.ellipse(img_f, (cx, cy + int(15 * sc)), (int(35 * sc), int(65 * sc)), 0, 0, 360, (40, 220, 255), -1)
                    cv2.putText(img_f, "FIRE", (cx - 45, cy - int(110 * sc)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                samples.append({
                    "id": f"synth_fire_{k+1}",
                    "expected_level": "hazard",  # alert or warn counts as hazard detection
                    "gt_desc": "fire",
                    "prompt": "有效历史帧2张。目标与速度（右下为正）：#1 火焰烟雾扩散 dx=5 dy=-45 px/s; 。",
                    "p2": p2, "p1": p1, "cur": cur,
                    "roi": (max(0, cx - 180), max(0, cy - 200), min(w, cx + 180), min(h, cy + 160)),
                })
    return samples


def render_input_image(sample: dict, mode: str, out_path: Path):
    p2, p1, cur = sample["p2"], sample["p1"], sample["cur"]
    rx1, ry1, rx2, ry2 = sample["roi"]
    roi_crop = cur[ry1:ry2, rx1:rx2]
    if roi_crop.size == 0:
        roi_crop = cur
    ev = make_event_vis(p1, cur)

    if mode == "A":
        # Current 4-grid: p2, p1, cur, event (448x320)
        canvas = np.zeros((320, 448, 3), dtype=np.uint8)
        canvas[0:160, 0:224] = cv2.resize(p2, (224, 160))
        canvas[0:160, 224:448] = cv2.resize(p1, (224, 160))
        canvas[160:320, 0:224] = cv2.resize(cur, (224, 160))
        canvas[160:320, 224:448] = cv2.resize(ev, (224, 160))
    elif mode == "B":
        # Full current RGB frame (448x320)
        canvas = cv2.resize(cur, (448, 320))
    elif mode == "C":
        # High-res target ROI crop (384x384)
        canvas = cv2.resize(roi_crop, (384, 384))
    else:
        # Mode D: Full scene + HD ROI + prior RGB + event frame (448x320)
        canvas = np.zeros((320, 448, 3), dtype=np.uint8)
        canvas[0:160, 0:224] = cv2.resize(cur, (224, 160))
        canvas[0:160, 224:448] = cv2.resize(roi_crop, (224, 160))
        canvas[160:320, 0:224] = cv2.resize(p1, (224, 160))
        canvas[160:320, 224:448] = cv2.resize(ev, (224, 160))

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM Input Modes A/B/C/D on Qwen3.5-2B")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--vlm-port", type=int, default=18096)
    parser.add_argument("--out", default="results/phase2/vlm_eval.json")
    args = parser.parse_args()

    root = Path.cwd()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="vlm-eval-") as tmp:
        td = Path(tmp)
        samples = build_labeled_samples(manifest, td)
        print(f"[VLM-EVAL] Prepared {len(samples)} labeled samples.", flush=True)

        ts_log = td / "tegrastats.log"
        tegra_f = open(ts_log, "w")
        tegra_p = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tegra_f, stderr=subprocess.STDOUT)

        llama_p, llama_f = start_llama_server(args.vlm_port, root, td / "llama.log")
        vlm_url = f"http://127.0.0.1:{args.vlm_port}"

        mode_results = {}
        try:
            for mode in ("A", "B", "C", "D"):
                records = []
                latencies = []
                ok_cnt = 0
                json_fail = 0
                correct = 0
                fp_normal = 0
                fn_hazard = 0
                n_normal = 0
                n_hazard = 0

                for s in samples:
                    img_p = td / f"{mode}_{s['id']}.jpg"
                    render_input_image(s, mode, img_p)
                    t0 = time.monotonic()
                    level = "error"
                    desc = ""
                    try:
                        raw = call_local_vlm(vlm_url, str(img_p), s["prompt"], max_tokens=64, timeout=30.0)
                        parsed = parse_alert(raw)
                        level = parsed["level"]
                        desc = parsed["description"]
                        ok_cnt += 1
                    except Exception as e:
                        json_fail += 1
                        desc = str(e)
                    lat = time.monotonic() - t0
                    latencies.append(lat)

                    exp = s["expected_level"]
                    if exp == "normal":
                        n_normal += 1
                        if level == "normal":
                            correct += 1
                        elif level in ("warn", "alert"):
                            fp_normal += 1
                    else:
                        n_hazard += 1
                        if level in ("warn", "alert"):
                            correct += 1
                        else:
                            fn_hazard += 1

                    records.append({
                        "sample_id": s["id"],
                        "expected": exp,
                        "predicted_level": level,
                        "description": desc,
                        "latency_s": round(lat, 3),
                    })

                n_tot = len(samples)
                mode_results[mode] = {
                    "samples": n_tot,
                    "accuracy": round(correct / max(1, n_tot), 4),
                    "false_positive_rate": round(fp_normal / max(1, n_normal), 4),
                    "false_negative_rate": round(fn_hazard / max(1, n_hazard), 4),
                    "request_success_rate": round(ok_cnt / max(1, n_tot), 4),
                    "json_parse_fail_rate": round(json_fail / max(1, n_tot), 4),
                    "latency_s": pct_stats(latencies),
                    "records": records,
                }
                mr = mode_results[mode]
                print(
                    f"[VLM-MODE {mode}] acc={mr['accuracy']*100:.1f}% FP={mr['false_positive_rate']*100:.1f}% "
                    f"FN={mr['false_negative_rate']*100:.1f}% ok={mr['request_success_rate']*100:.1f}% "
                    f"lat_p50={mr['latency_s']['p50']:.2f}s p95={mr['latency_s']['p95']:.2f}s p99={mr['latency_s']['p99']:.2f}s",
                    flush=True,
                )
        finally:
            llama_p.terminate()
            try:
                llama_p.wait(5)
            except subprocess.TimeoutExpired:
                llama_p.kill()
            llama_f.close()
            tegra_p.terminate()
            try:
                tegra_p.wait(3)
            except subprocess.TimeoutExpired:
                tegra_p.kill()
            tegra_f.close()

        hw = [p for line in ts_log.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(line))]
        ram_stats = pct_stats([x["ram_mib"] for x in hw if "ram_mib" in x])
        swap_stats = pct_stats([x["swap_mib"] for x in hw if "swap_mib" in x])

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "modes": mode_results,
        "ram_mib": ram_stats,
        "swap_mib": swap_stats,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved VLM A/B/C/D evaluation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
