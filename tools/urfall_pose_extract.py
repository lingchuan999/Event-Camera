#!/usr/bin/env python3
"""Extract real YOLO11n-pose COCO-17 keypoints for all 70 UR Fall sequences.

Runs ``yolo11n-pose.onnx`` via ONNX Runtime on the laptop CPU and caches
per-event JSONL records (bboxes + 17 keypoints + timestamps + accelerometer
impact ms) so pose-based action/fall classifiers can be evaluated rapidly
without repeating inference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import phase5_1_a2_fall_eval as ev  # noqa: E402

INPUT_SIZE = 640
SAMPLE_EVERY_FRAMES = 3  # 10 Hz at 30 FPS (matches Jetson person_tracks cadence)


def letterbox(img: Image.Image, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, float, float]:
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (size - nw) / 2.0
    pad_y = (size - nh) / 2.0
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (int(pad_x), int(pad_y)))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return arr, scale, pad_x, pad_y


def decode_top_pose(out: np.ndarray, scale: float, pad_x: float, pad_y: float,
                    orig_w: int, orig_h: int, conf_thresh: float = 0.25) -> dict | None:
    """Decode [1, 56, 8400] YOLO11n-pose output -> highest-confidence person."""
    pred = out[0]  # (56, 8400)
    if pred.shape[0] != 56 and pred.shape[1] == 56:
        pred = pred.T
    scores = pred[4]
    idx = int(np.argmax(scores))
    conf = float(scores[idx])
    if conf < conf_thresh:
        return None
    cx = (float(pred[0, idx]) - pad_x) / scale / orig_w
    cy = (float(pred[1, idx]) - pad_y) / scale / orig_h
    bw = float(pred[2, idx]) / scale / orig_w
    bh = float(pred[3, idx]) / scale / orig_h
    kps = []
    for k in range(17):
        kx = (float(pred[5 + k * 3, idx]) - pad_x) / scale / orig_w
        ky = (float(pred[5 + k * 3 + 1, idx]) - pad_y) / scale / orig_h
        kc = float(pred[5 + k * 3 + 2, idx])
        kps.append([round(kx, 4), round(ky, 4), round(kc, 3)])
    return {
        "conf": round(conf, 4),
        "box": {"cx": round(cx, 4), "cy": round(cy, 4), "w": round(bw, 4), "h": round(bh, 4)},
        "kps": kps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLO11n-pose keypoints on UR Fall")
    parser.add_argument("--model", required=True, help="Path to yolo11n-pose.onnx")
    parser.add_argument("--sequences", required=True, help="UR Fall sequences directory")
    parser.add_argument("--out", required=True, help="Output JSONL cache path")
    parser.add_argument("--limit", type=int, default=0, help="Optional max events for smoke test")
    args = parser.parse_args()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    seq_root = Path(args.sequences)
    events = sorted(p for p in seq_root.iterdir()
                    if p.is_dir() and (p.name.startswith("fall-") or p.name.startswith("adl-")))
    if args.limit > 0:
        events = events[:args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    total_frames = 0
    total_infer_ms = 0.0

    with out_path.open("w", encoding="utf-8") as fh:
        for ev_dir in events:
            frames = ev.frame_paths(ev_dir)
            csv_path = seq_root / f"{ev_dir.name}-data.csv"
            fi = ev.fall_instant(csv_path) if ev_dir.name.startswith("fall-") else {"status": "adl"}
            samples = []
            orig_w, orig_h = 640, 480
            for idx, fpath in enumerate(frames):
                if idx % SAMPLE_EVERY_FRAMES != 0:
                    continue
                img = Image.open(fpath).convert("RGB")
                orig_w, orig_h = img.size
                inp, scale, px, py = letterbox(img)
                ti0 = time.monotonic()
                out = sess.run(None, {in_name: inp})[0]
                total_infer_ms += (time.monotonic() - ti0) * 1000.0
                total_frames += 1
                det = decode_top_pose(out, scale, px, py, orig_w, orig_h)
                samples.append({
                    "frame_idx": idx,
                    "t_ms": round(idx * 1000.0 / ev.FPS, 2),
                    "pose": det,
                })
            rec = {
                "event": ev_dir.name,
                "is_fall": ev_dir.name.startswith("fall-"),
                "frame_w": orig_w,
                "frame_h": orig_h,
                "fall_ms": fi.get("time_ms"),
                "samples": samples,
            }
            fh.write(json.dumps(rec) + "\n")
            detected = sum(1 for s in samples if s["pose"] is not None)
            print(f"[pose-extract] {ev_dir.name}: {detected}/{len(samples)} frames detected", flush=True)

    elapsed = time.monotonic() - t0
    avg_ms = total_infer_ms / max(1, total_frames)
    print(f"[pose-extract] Done {len(events)} events, {total_frames} frames in {elapsed:.1f}s "
          f"(avg {avg_ms:.1f} ms/frame CPU)", flush=True)


if __name__ == "__main__":
    main()
