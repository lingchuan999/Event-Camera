#!/usr/bin/env python3
"""Phase 5.1-A2: fall recall on the **complete** UR Fall sequences.

Why this harness exists
-----------------------
The local copy of UR Fall only holds a three-frame summary per event. The
task explicitly says a three-frame summary cannot replace the continuous
video, so the full ``<event>-cam0-rgb.zip`` sequences are fetched (see
``tools/phase5_1_a2_urfall_fetch.py``) and judged frame by frame.

What is real and what is a proxy
--------------------------------
* The frames are the real 640x480 cam0 sequences from the official source.
* The ground-truth fall instant is derived from the official synchronisation
  file ``<event>-data.csv`` (frame number, milliseconds, accelerometer
  SV_total): the peak of SV_total is the impact.
* The person box is a **fixed-camera background-subtraction foreground box**,
  not the product's TensorRT detector. The box provider is deterministic and
  its parameters are recorded in the output. The numbers are therefore a
  proxy for the geometry the temporal judge would see, NOT the product's
  measured recall. A local TensorRT/CUDA runtime is unavailable.
* The temporal judge itself is the production ``src/fall_temporal.py``.

The report gives numerator/denominator for falls and hard negatives and
states clearly when the sample count is below the acceptance threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fall_temporal import FallTemporalTracker, Observation  # noqa: E402

FPS = 30.0
SAMPLE_EVERY_FRAMES = 3          # 100 ms - the C++ person-track export cadence
BG_FRAMES = 10
BG_SIZE = (160, 120)
DIFF_THRESHOLD = 24
MIN_FOREGROUND_PX = 12
LANDING_WINDOW_MS = 3000.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_paths(event_dir: Path) -> list[Path]:
    return sorted(event_dir.rglob("*.png"))


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize(BG_SIZE), dtype=np.int16)


def largest_component_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """The bbox of the largest connected foreground component (4-neighbour)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best = None
    best_area = 0
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        queue = deque([(sy, sx)])
        seen[sy, sx] = True
        x0 = x1 = sx
        y0 = y1 = sy
        area = 0
        while queue:
            y, x = queue.popleft()
            area += 1
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        if area > best_area:
            best_area = area
            best = (x0, y0, x1 + 1, y1 + 1)
    if best is None or best_area < MIN_FOREGROUND_PX:
        return None
    return best


def foreground_boxes(frames: list[Path]) -> list[dict]:
    """A deterministic foreground box per sampled frame."""
    bg_frames = [load_gray(p) for p in frames[:BG_FRAMES]]
    if not bg_frames:
        return []
    background = np.median(np.stack(bg_frames), axis=0)
    out = []
    last_center = None
    last_t = None
    for index, path in enumerate(frames):
        if index % SAMPLE_EVERY_FRAMES:
            continue
        gray = load_gray(path)
        diff = np.abs(gray - background) > DIFF_THRESHOLD
        bbox = largest_component_bbox(diff)
        if bbox is None:
            out.append({"index": index, "box": None, "motion_px_s": 0.0,
                        "visible": False})
            last_center = None
            continue
        x0, y0, x1, y1 = bbox
        # Up-scale the box from the background-model resolution to the real
        # frame size so the aspect ratio uses the true pixel dimensions.
        scale_x = 640.0 / BG_SIZE[0]
        scale_y = 480.0 / BG_SIZE[1]
        cx = (x0 + x1) / 2.0 * scale_x
        cy = (y0 + y1) / 2.0 * scale_y
        bw = (x1 - x0) * scale_x
        bh = (y1 - y0) * scale_y
        t_ms = index * 1000.0 / FPS
        motion = 0.0
        if last_center is not None and last_t is not None and t_ms > last_t:
            dt = (t_ms - last_t) / 1000.0
            motion = float(np.hypot(cx - last_center[0], cy - last_center[1]) / dt)
        last_center = (cx, cy)
        last_t = t_ms
        out.append({"index": index, "box": {
            "cx": cx / 640.0, "cy": cy / 480.0,
            "w": bw / 640.0, "h": bh / 480.0,
        }, "motion_px_s": motion, "visible": True})
    return out


def fall_instant(csv_path: Path) -> dict:
    """The impact time from the official accelerometer synchronisation file."""
    if not csv_path.exists():
        return {"status": "no_sync_csv"}
    rows = []
    with csv_path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.replace(";", ",").split(",")]
            if len(parts) < 3:
                continue
            try:
                rows.append((int(float(parts[0])), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    if not rows:
        return {"status": "empty_sync_csv"}
    peak = max(rows, key=lambda r: r[2])
    return {"status": "ok", "frame": peak[0], "time_ms": peak[1],
            "sv_total_peak": peak[2], "rows": len(rows)}


def judge_event(event_dir: Path, csv_path: Path) -> dict:
    frames = frame_paths(event_dir)
    if not frames:
        return {"status": "no_frames"}
    boxes = foreground_boxes(frames)
    tracker = FallTemporalTracker()
    alerts = []
    for item in boxes:
        box = item["box"]
        obs = Observation(
            person_id="fg1",
            t_ms=item["index"] * 1000.0 / FPS,
            cx=box["cx"] if box else None,
            cy=box["cy"] if box else None,
            w=box["w"] if box else None,
            h=box["h"] if box else None,
            vlm_level="normal", vlm_text="",
            motion_px_s=item["motion_px_s"],
            visible=item["visible"],
            label="person",
            frame_w=640, frame_h=480,
        )
        decision = tracker.observe(obs)
        if decision.emit:
            alerts.append({
                "frame": item["index"],
                "first_alert_ms": decision.first_alert_ms,
                "landed_ms": decision.landed_ms,
                "latency_ms": decision.latency_ms,
                "reason": decision.reason,
                "event_id": decision.event_id,
            })
    return {
        "status": "judged",
        "frames": len(frames),
        "observations": len(boxes),
        "visible_observations": sum(1 for b in boxes if b["visible"]),
        "alerts": alerts,
        "fall_instant": fall_instant(csv_path),
        "frame_sha256_first": sha256_file(frames[0]),
        "frame_sha256_last": sha256_file(frames[-1]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.sequences / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))

    events = index.get("events", {})
    names = sorted(events)
    if args.limit:
        names = names[:args.limit]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "UR Fall Detection Dataset (official cam0 RGB sequences)",
        "sequences_dir": str(args.sequences),
        "frame_sha256_index": str(index_path),
        "method": {
            "ground_truth": "peak of the official accelerometer SV_total in <event>-data.csv",
            "geometry": "fixed-camera background-subtraction foreground box (proxy for "
                        "the product TensorRT detector, which is unavailable offline)",
            "judge": "src/fall_temporal.py, the production state machine",
            "cadence_ms": 1000.0 * SAMPLE_EVERY_FRAMES / FPS,
            "frame_size": [640, 480],
            "landing_window_ms": LANDING_WINDOW_MS,
        },
        "events": {},
    }
    started = time.perf_counter()
    for name in names:
        entry = events[name]
        if not entry.get("frames_ok"):
            continue
        event_dir = Path(entry["frame_dir"])
        csv_path = Path(entry.get("sync_csv") or (args.sequences / f"{name}-data.csv"))
        result = judge_event(event_dir, csv_path)
        result["source_zip_sha256"] = entry.get("zip_sha256")
        report["events"][name] = result
        print(f"[judge] {name}: {result.get('observations', 0)} observations, "
              f"{len(result.get('alerts', []))} alerts", flush=True)
    report["elapsed_s"] = round(time.perf_counter() - started, 2)

    # Numerators / denominators.
    falls = {k: v for k, v in report["events"].items() if k.startswith("fall-")}
    negatives = {k: v for k, v in report["events"].items() if k.startswith("adl-")}
    tp = 0
    tp_detail = []
    for name, event in falls.items():
        fall_ms = event.get("fall_instant", {}).get("time_ms")
        if fall_ms is None:
            continue
        hit = [a for a in event.get("alerts", [])
               if fall_ms - 500.0 <= a["first_alert_ms"] <= fall_ms + LANDING_WINDOW_MS]
        if hit:
            tp += 1
            tp_detail.append({"event": name, "fall_ms": fall_ms,
                              "alert_ms": hit[0]["first_alert_ms"],
                              "latency_ms": round(hit[0]["first_alert_ms"] - fall_ms, 2)})
    fp = sum(1 for e in negatives.values() if e.get("alerts"))
    recall = tp / len(falls) if falls else 0.0
    fpr = fp / len(negatives) if negatives else 0.0
    report["summary"] = {
        "falls": {"detected": tp, "total": len(falls), "recall": round(recall, 4),
                  "target": ">= 0.90 within 3 s of landing",
                  "pass": recall >= 0.90 and len(falls) >= 50,
                  "sample_sufficient": len(falls) >= 50},
        "hard_negatives": {"false_alarms": fp, "total": len(negatives),
                           "false_positive_rate": round(fpr, 4),
                           "target": "<= 0.05", "pass": fpr <= 0.05 and len(negatives) >= 100,
                           "sample_sufficient": len(negatives) >= 100},
        "true_positive_detail": tp_detail,
        "per_person_isolation": {
            "status": "BLOCKED",
            "note": "UR Fall metadata does not encode the subject identity; the local "
                    "manifest groups events by number, which does not prove that "
                    "dev/heldout events come from different people. Frame hashes are "
                    "recorded per event so content reuse can be checked.",
            "frame_hash_reuse": _hash_reuse(report["events"]),
        },
    }
    (args.out / "fall_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2)[:3000])
    return 0


def _hash_reuse(events: dict) -> dict:
    seen: dict[str, list[str]] = {}
    for name, event in events.items():
        for key in ("frame_sha256_first", "frame_sha256_last"):
            digest = event.get(key)
            if digest:
                seen.setdefault(digest, []).append(f"{name}:{key}")
    return {k: v for k, v in seen.items() if len(v) > 1}


if __name__ == "__main__":
    raise SystemExit(main())
