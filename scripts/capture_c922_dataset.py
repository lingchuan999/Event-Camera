#!/usr/bin/env python3
"""
Phase 3 P1.6 Logitech C922 Pro Real-Camera Data Capture & Annotation Helper.
Records structured segments with exact monotonic timestamps, actual FPS, drop counters,
V4L2 exposure/gain/focus metadata, and an un-triggered ground-truth event annotation template.
"""

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2


PLANNED_SCENES = [
    "day_normal_01", "day_normal_02",
    "night_lowlight_01", "night_lowlight_02",
    "backlight_glare_01", "backlight_glare_02",
    "empty_background_01", "empty_background_02",
    "multi_crossing_01", "multi_crossing_02",
    "far_small_target_01", "far_small_target_02",
]


def query_v4l2_controls(device: str) -> str:
    try:
        res = subprocess.run(["v4l2-ctl", "-d", device, "--list-ctrls"], capture_output=True, text=True, timeout=5)
        return res.stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def main():
    parser = argparse.ArgumentParser(description="Capture timestamped C922 segments with metadata")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--scene", default="day_normal_01", help=f"Planned scenes: {', '.join(PLANNED_SCENES)}")
    parser.add_argument("--duration", type=int, default=60, help="Recording duration in seconds")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--out-root", default=str(Path.home() / "datasets" / "c922_real"))
    args = parser.parse_args()

    if not Path(args.device).exists():
        print(f"[ERROR] Camera device {args.device} not found. Connect Logitech C922 Pro and retry.")
        raise SystemExit(2)

    seg_dir = Path(args.out_root) / f"{args.scene}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    img_dir = seg_dir / "img1"
    img_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Failed to open {args.device}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps_prop = cap.get(cv2.CAP_PROP_FPS)
    ctrls = query_v4l2_controls(args.device)

    ts_csv = seg_dir / "timestamps.csv"
    t0 = time.monotonic()
    frames = 0
    drops = 0
    expected_dt = 1.0 / max(1, args.fps)
    last_t = t0

    with open(ts_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "mono_ms", "wall_iso", "dt_ms"])
        while time.monotonic() - t0 < args.duration:
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok or frame is None:
                drops += 1
                continue
            frames += 1
            dt = now - last_t
            if frames > 1 and dt > expected_dt * 1.8:
                drops += max(1, int(round(dt / expected_dt)) - 1)
            last_t = now
            cv2.imwrite(str(img_dir / f"{frames:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            w.writerow([frames, round((now - t0) * 1000.0, 3), datetime.now().isoformat(), round(dt * 1000.0, 3)])

    elapsed = time.monotonic() - t0
    cap.release()

    meta = {
        "scene": args.scene,
        "device": args.device,
        "requested": {"width": args.width, "height": args.height, "fps": args.fps},
        "negotiated": {"width": actual_w, "height": actual_h, "fps_prop": actual_fps_prop},
        "captured_frames": frames,
        "estimated_drops": drops,
        "elapsed_s": round(elapsed, 3),
        "measured_fps": round(frames / max(1e-6, elapsed), 2),
        "v4l2_controls": ctrls,
    }
    (seg_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # Create un-triggered ground-truth event annotation template (to prevent false-negative blind spots)
    (seg_dir / "gt_events_template.json").write_text(json.dumps({
        "scene": args.scene,
        "instructions": "Record ALL human-confirmed events, including events NOT triggered by the system.",
        "events": [{"start_frame": 0, "end_frame": 0, "level": "normal|warn|alert", "description": "", "system_triggered": False}],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Captured {frames} frames ({meta['measured_fps']} FPS, drops={drops}) -> {seg_dir}")


if __name__ == "__main__":
    main()
