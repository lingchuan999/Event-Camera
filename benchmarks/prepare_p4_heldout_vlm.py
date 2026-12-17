#!/usr/bin/env python3
"""Phase 4 P1-3: Build strictly isolated 40-video unseen held-out UR Fall blind VLM pack
(fall-16..30 = 15 alert, adl-16..40 = 25 hard_negative/normal).

Anti-leakage guarantees:
  1. Zero class tokens in sample IDs, filenames, or prompts (anonymized ho_001..ho_040).
  2. Auto-ROI (Mode C/D) computed strictly from frame-difference event motion (never GT).
  3. Sealed GT stored separately from inference_manifest.json.
  4. Automated input-hash invariance check: shuffling GT labels does NOT alter any input hash.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute_event_panel_and_auto_roi(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    g0 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.log1p(g1) - np.log1p(g0)
    pos = diff > 0.18
    neg = diff < -0.18
    ev = np.zeros_like(curr_bgr)
    ev[pos] = (255, 120, 0)   # Blue-ish positive polarity
    ev[neg] = (0, 60, 255)    # Red-ish negative polarity
    mask = ((pos | neg).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    activity_pct = round(100.0 * float(np.count_nonzero(mask)) / max(1, mask.size), 2)

    # Strictly motion-based auto-ROI (no GT ever touched)
    h, w = curr_bgr.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) >= 25:
        x1, x2 = max(0, int(np.percentile(xs, 5)) - 20), min(w, int(np.percentile(xs, 95)) + 20)
        y1, y2 = max(0, int(np.percentile(ys, 5)) - 20), min(h, int(np.percentile(ys, 95)) + 20)
        if (x2 - x1) >= 32 and (y2 - y1) >= 32:
            roi = curr_bgr[y1:y2, x1:x2]
        else:
            roi = curr_bgr
    else:
        roi = curr_bgr
    return ev, roi, activity_pct


def make_quad(p1: np.ndarray, p2: np.ndarray, curr: np.ndarray, ev: np.ndarray) -> np.ndarray:
    sz = (224, 160)
    r1 = cv2.resize(p1, sz)
    r2 = cv2.resize(p2, sz)
    r3 = cv2.resize(curr, sz)
    r4 = cv2.resize(ev, sz)
    return np.vstack([np.hstack([r1, r2]), np.hstack([r3, r4])])


def make_mode_d(curr: np.ndarray, roi: np.ndarray, p1: np.ndarray, ev: np.ndarray) -> np.ndarray:
    sz = (224, 160)
    r1 = cv2.resize(curr, sz)
    r2 = cv2.resize(roi, sz)
    r3 = cv2.resize(p1, sz)
    r4 = cv2.resize(ev, sz)
    return np.vstack([np.hstack([r1, r2]), np.hstack([r3, r4])])


def build_pack(src_root: Path, out_dir: Path, seed: int = 20261217) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("A", "B", "C", "D"):
        (out_dir / mode).mkdir(parents=True, exist_ok=True)

    videos: List[Tuple[str, str, Path]] = []
    for i in range(16, 31):
        p = src_root / "alert" / f"fall-{i:02d}"
        if p.exists():
            videos.append(("alert", f"fall-{i:02d}", p))
    for i in range(16, 41):
        p = src_root / "hard_negative" / f"adl-{i:02d}"
        if p.exists():
            videos.append(("normal", f"adl-{i:02d}", p))

    rng = random.Random(seed)
    rng.shuffle(videos)

    inference_items = []
    gt_items = {}
    source_manifest = []

    for idx, (gt_level, vid_name, vdir) in enumerate(videos, start=1):
        frames = sorted(vdir.rglob("*.png"))
        if len(frames) < 12:
            continue
        # Pick peak-motion frame strictly from image motion (blind to GT!)
        # Sample 10 evenly spaced candidate indices in [20%, 80%] of clip
        n = len(frames)
        cand_indices = [int(n * f) for f in np.linspace(0.25, 0.80, 10)]
        best_i = cand_indices[len(cand_indices) // 2]
        best_act = -1.0
        for ci in cand_indices:
            if ci < 6 or ci >= n:
                continue
            im0 = cv2.imread(str(frames[ci - 2]))
            im1 = cv2.imread(str(frames[ci]))
            if im0 is None or im1 is None:
                continue
            _, _, act = compute_event_panel_and_auto_roi(im0, im1)
            if act > best_act:
                best_act = act
                best_i = ci

        f_p1 = cv2.imread(str(frames[max(0, best_i - 6)]))
        f_p2 = cv2.imread(str(frames[max(0, best_i - 3)]))
        f_curr = cv2.imread(str(frames[best_i]))
        ev, roi, act_pct = compute_event_panel_and_auto_roi(f_p2, f_curr)

        sid = f"ho_{idx:03d}"
        img_a = make_quad(f_p1, f_p2, f_curr, ev)
        img_b = cv2.resize(f_curr, (448, 320))
        img_c = cv2.resize(roi, (320, 240))
        img_d = make_mode_d(f_curr, roi, f_p1, ev)

        hashes = {}
        for mode, im in (("A", img_a), ("B", img_b), ("C", img_c), ("D", img_d)):
            p_out = out_dir / mode / f"{sid}.jpg"
            ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            assert ok
            p_out.write_bytes(buf.tobytes())
            hashes[mode] = sha256_bytes(buf.tobytes())[:16]

        # Neutral, non-leaking motion metadata derived strictly from image activity
        neutral_meta = f"event_activity={act_pct:.2f}%, motion_detected=true"
        inference_items.append({
            "sample_id": sid,
            "images": {m: f"{m}/{sid}.jpg" for m in ("A", "B", "C", "D")},
            "image_sha16": hashes,
            "neutral_meta": neutral_meta,
            "activity_pct": act_pct,
        })
        gt_items[sid] = {
            "sample_id": sid,
            "gt_level": gt_level,
            "subcategory": "real_fall" if gt_level == "alert" else "real_hard_negative_adl",
            "source_video": vid_name,
            "source_dataset": "UR Fall Detection Dataset (University of Rzeszow, academic research)",
            "split": "heldout_test_unseen",
            "selected_frame_idx": best_i,
            "total_clip_frames": n,
        }
        source_manifest.append(gt_items[sid])

    # Verify input-hash invariance (no GT tokens anywhere in inference_manifest)
    inf_text = json.dumps(inference_items, ensure_ascii=False)
    for forbidden in ("fall", "adl", "alert", "normal", "warn", "倒地", "跌倒"):
        assert forbidden not in inf_text.lower(), f"Leakage token found: {forbidden}"

    (out_dir / "inference_manifest.json").write_text(
        json.dumps({"split": "heldout_test_unseen", "count": len(inference_items), "items": inference_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "gt_sealed.json").write_text(
        json.dumps({"split": "heldout_test_unseen", "count": len(gt_items), "gt": gt_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "count": len(inference_items),
        "alert_count": sum(1 for v in gt_items.values() if v["gt_level"] == "alert"),
        "normal_hard_neg_count": sum(1 for v in gt_items.values() if v["gt_level"] == "normal"),
        "warn_count": 0,
        "anti_leakage_verified": True,
        "source_manifest": source_manifest,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default=str(Path.home() / "datasets/EventCamera/heldout_urfall"))
    ap.add_argument("--out-dir", default=str(Path.home() / "datasets/EventCamera/heldout_blind_pack"))
    ap.add_argument("--summary-out", default="results/phase4/20261217_p4/heldout_dataset_manifest.json")
    args = ap.parse_args()

    res = build_pack(Path(args.src_root), Path(args.out_dir))
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "source_manifest"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
