#!/usr/bin/env python3
"""Phase 5.1-A3: real YOLOv8n ONNX detector on the complete UR Fall set.

This is an **offline laptop CPU** result. It is NOT the product's TensorRT
engine and must never be reported as one. The boxes come from a public
YOLOv8n ONNX model (COCO class 0 = person), are NMS-filtered, and are fed to
the production src/fall_temporal.py at the same 100 ms cadence as the C++
person-track export.

Run (from the repository root):
  python tools/phase5_1_a3_yolo_eval.py --model models/yolov8n.onnx \
      --sequences /home/cuizhekai/datasets/EventCamera/urfall_sequences \
      --out results/phase5_1_a3/yolo_onnx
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from fall_temporal import FallTemporalTracker, Observation  # noqa: E402
from phase5_1_a2_fall_eval import FPS, SAMPLE_EVERY_FRAMES, fall_instant, frame_paths  # noqa: E402

INPUT = 640
CONF = 0.25
IOU = 0.45


class YoloOnnx:
    def __init__(self, path: Path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.infer_ms = []

    def detect(self, image: Image.Image, size=(640, 480)) -> list[dict]:
        w, h = size
        scale = min(INPUT / w, INPUT / h)
        nw, nh = int(w * scale), int(h * scale)
        pad_x, pad_y = (INPUT - nw) // 2, (INPUT - nh) // 2
        resized = image.convert("RGB").resize((nw, nh))
        canvas = Image.new("RGB", (INPUT, INPUT), (114, 114, 114))
        canvas.paste(resized, (pad_x, pad_y))
        arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        t0 = time.perf_counter()
        out = self.session.run(None, {self.input_name: arr})[0][0]
        self.infer_ms.append((time.perf_counter() - t0) * 1000.0)
        boxes = out[:4, :].T
        scores = out[4:, :].T
        cls = scores.argmax(axis=1)
        conf = scores.max(axis=1)
        keep = np.where((cls == 0) & (conf >= CONF))[0]
        if keep.size == 0:
            return []
        cand = []
        for i in keep:
            cx, cy, bw, bh = boxes[i]
            x0, y0 = (cx - bw / 2 - pad_x) / scale, (cy - bh / 2 - pad_y) / scale
            x1, y1 = (cx + bw / 2 - pad_x) / scale, (cy + bh / 2 - pad_y) / scale
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(w), x1), min(float(h), y1)
            if x1 <= x0 or y1 <= y0:
                continue
            cand.append({"box": [x0, y0, x1, y1], "conf": float(conf[i])})
        cand.sort(key=lambda d: -d["conf"])
        picked = []
        for c in cand:
            overlap = False
            for p in picked:
                ax0, ay0, ax1, ay1 = c["box"]
                bx0, by0, bx1, by1 = p["box"]
                ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                iy = max(0.0, min(ay1, by1) - max(ay0, by0))
                inter = ix * iy
                area = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
                if area > 0 and inter / area >= IOU:
                    overlap = True
                    break
            if not overlap:
                picked.append(c)
        return picked


def judge_event(model: YoloOnnx, event_dir: Path, csv_path: Path) -> dict:
    frames = frame_paths(event_dir)
    tracker = FallTemporalTracker()
    emitted = []
    detections = 0
    last_center = None
    last_t = None
    for index, path in enumerate(frames):
        if index % SAMPLE_EVERY_FRAMES:
            continue
        image = Image.open(path).convert("RGB")
        people = model.detect(image, image.size)
        detections += bool(people)
        t_ms = index * 1000.0 / FPS
        motion = 0.0
        if people:
            x0, y0, x1, y1 = people[0]["box"]
            w, h = image.size
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            if last_center is not None and t_ms > last_t:
                motion = float(np.hypot(cx - last_center[0], cy - last_center[1]) /
                               ((t_ms - last_t) / 1000.0))
            last_center, last_t = (cx, cy), t_ms
            obs = Observation(
                person_id="person1", t_ms=t_ms,
                cx=cx / w, cy=cy / h,
                w=(x1 - x0) / w, h=(y1 - y0) / h,
                vlm_level="normal", vlm_text="",
                motion_px_s=motion, visible=True, label="person",
                frame_w=w, frame_h=h,
            )
        else:
            obs = Observation(person_id="person1", t_ms=t_ms,
                              cx=None, cy=None, w=None, h=None,
                              vlm_level="normal", visible=False,
                              label="person", frame_w=640, frame_h=480)
        decision = tracker.observe(obs)
        if decision.emit:
            emitted.append(decision.first_alert_ms)
    fall_ms = fall_instant(csv_path).get("time_ms")
    return {
        "frames": len(frames), "observations": len(range(0, len(frames), SAMPLE_EVERY_FRAMES)),
        "frames_with_person": detections,
        "alerts": len(emitted), "alert_ms": emitted,
        "fall_ms": fall_ms,
        "strict_hit": bool(fall_ms is not None and
                           any(fall_ms <= a <= fall_ms + 3000.0 for a in emitted)),
        "early_warning": bool(fall_ms is not None and any(a < fall_ms for a in emitted)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--sequences", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = YoloOnnx(args.model)
    index = json.loads((args.sequences / "index.json").read_text(encoding="utf-8"))
    names = sorted(index["events"])
    if args.limit:
        names = names[:args.limit]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": str(args.model),
        "runtime": "onnxruntime CPU, laptop; NOT the Jetson TensorRT engine",
        "thresholds": {"conf": CONF, "iou": IOU, "input": INPUT},
        "events": {},
    }
    for name in names:
        entry = index["events"][name]
        if not entry.get("frames_ok"):
            continue
        report["events"][name] = judge_event(
            model, Path(entry["frame_dir"]),
            Path(entry.get("sync_csv") or (args.sequences / f"{name}-data.csv")))
        print(f"[yolo] {name}: alerts={report['events'][name]['alerts']}", flush=True)
    falls = {k: v for k, v in report["events"].items() if k.startswith("fall-")}
    negs = {k: v for k, v in report["events"].items() if k.startswith("adl-")}
    infer = np.asarray(model.infer_ms)
    report["summary"] = {
        "falls_total": len(falls),
        "strict_hits": sum(1 for e in falls.values() if e["strict_hit"]),
        "early_warnings": sum(1 for e in falls.values() if e["early_warning"]),
        "hard_negatives_total": len(negs),
        "hard_negative_alerts": sum(1 for e in negs.values() if e["alerts"] > 0),
        "false_positive_events": [k for k, v in negs.items() if v["alerts"] > 0],
        "inference_ms": {"n": int(infer.size),
                         "mean": round(float(infer.mean()), 2) if infer.size else None,
                         "p95": round(float(np.percentile(infer, 95)), 2) if infer.size else None},
        "sample_sufficient": len(falls) >= 50 and len(negs) >= 100,
    }
    (args.out / "yolo_onnx_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
