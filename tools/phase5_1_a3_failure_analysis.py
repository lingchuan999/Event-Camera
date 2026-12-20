#!/usr/bin/env python3
"""Phase 5.1-A3: classify every UR Fall miss into a concrete cause.

Uses the complete 70 sequences and the production fall_temporal.py. A miss is
never reported as one undifferentiated "recall failure": it is attributed to
a foreground-box problem, a tracking break, insufficient posture evidence, or
a real publication failure. Also reports the strict [0, 3000] ms window and
early warnings separately from the A2 convention that allowed -500 ms.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from fall_temporal import FallTemporalTracker, Observation  # noqa: E402
from phase5_1_a2_fall_eval import FPS, frame_paths, foreground_boxes, fall_instant  # noqa: E402


def classify(event_dir: Path, csv_path: Path) -> dict:
    frames = frame_paths(event_dir)
    boxes = foreground_boxes(frames)
    tracker = FallTemporalTracker()
    reasons = Counter()
    states = Counter()
    emitted = []
    had_drop = False
    had_flat_low = False
    had_evidence = False
    grounded_start = None
    visible = []
    for item in boxes:
        t_ms = item["index"] * 1000.0 / FPS
        if item["visible"]:
            visible.append(t_ms)
        box = item["box"]
        obs = Observation(
            person_id="fg1", t_ms=t_ms,
            cx=box["cx"] if box else None,
            cy=box["cy"] if box else None,
            w=box["w"] if box else None,
            h=box["h"] if box else None,
            vlm_level="normal", vlm_text="",
            motion_px_s=item["motion_px_s"], visible=item["visible"],
            label="person", frame_w=640, frame_h=480,
        )
        person = tracker._people.get("fg1")
        decision = tracker.observe(obs)
        reasons[decision.reason.split(":")[0]] += 1
        states[decision.state] += 1
        if person is not None:
            if person.baseline_cy is not None and person.last_cy is not None and \
               person.last_cy - person.baseline_cy >= tracker.drop_cy:
                had_drop = True
            current_low = box is not None and box["cy"] >= tracker.low_cy
            current_flat = (box is not None and box["w"] and box["h"] and
                            (box["h"] * 480) / (box["w"] * 640) <= tracker.flat_aspect)
            if current_low and current_flat:
                had_flat_low = True
            if had_drop and had_flat_low and person.low_ms is not None:
                if grounded_start is None:
                    grounded_start = person.low_ms
                if t_ms - grounded_start >= tracker.landed_s * 1000.0:
                    had_evidence = True
        if decision.emit:
            emitted.append(decision.first_alert_ms)
    gaps = np.diff(visible) if len(visible) > 1 else np.array([])
    max_gap = float(gaps.max()) if gaps.size else 0.0
    ratios = []
    for item in boxes:
        b = item["box"]
        if b and b["w"] and b["h"]:
            ratios.append((b["h"] * 480) / (b["w"] * 640))
    median_aspect = float(np.median(ratios)) if ratios else 0.0
    gt = fall_instant(csv_path)
    fall_ms = gt.get("time_ms")
    strict_hit = any(fall_ms is not None and fall_ms <= a <= fall_ms + 3000.0 for a in emitted)
    early = any(fall_ms is not None and a < fall_ms for a in emitted)
    loose_hit = any(fall_ms is not None and fall_ms - 500.0 <= a <= fall_ms + 3000.0
                    for a in emitted)
    return {
        "frames": len(frames), "observations": len(boxes),
        "visible_ratio": round(len(visible) / len(boxes), 4) if boxes else 0.0,
        "max_visible_gap_ms": round(max_gap, 1),
        "median_aspect": round(median_aspect, 3),
        "reasons": dict(reasons.most_common(5)),
        "states": dict(states),
        "had_drop": had_drop, "had_flat_low": had_flat_low,
        "had_sustained_evidence": had_evidence,
        "alerts": len(emitted),
        "fall_ms": fall_ms,
        "strict_hit": strict_hit, "early_warning": early, "a2_loose_hit": loose_hit,
    }


def main() -> int:
    seq = Path("/home/cuizhekai/datasets/EventCamera/urfall_sequences")
    index = json.loads((seq / "index.json").read_text(encoding="utf-8"))
    out = ROOT / "results" / "phase5_1_a3" / "fall_failure_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "source": str(seq), "events": {}}
    for name, entry in sorted(index["events"].items()):
        if not entry.get("frames_ok"):
            continue
        event_dir = Path(entry["frame_dir"])
        csv_path = Path(entry.get("sync_csv") or (seq / f"{name}-data.csv"))
        report["events"][name] = classify(event_dir, csv_path)
        print(f"[analyse] {name}", flush=True)
    falls = {k: v for k, v in report["events"].items() if k.startswith("fall-")}
    negs = {k: v for k, v in report["events"].items() if k.startswith("adl-")}
    causes = Counter()
    for name, e in falls.items():
        if e["strict_hit"]:
            causes["detected"] += 1
        elif e["visible_ratio"] < 0.8 or not (0.2 <= e["median_aspect"] <= 5.0):
            causes["foreground_box_error"] += 1
        elif e["max_visible_gap_ms"] > 500:
            causes["tracking_break"] += 1
        elif not e["had_sustained_evidence"]:
            causes["posture_evidence_insufficient"] += 1
        else:
            causes["publication_failure"] += 1
    report["summary"] = {
        "falls_total": len(falls),
        "strict_0_3000_hits": sum(1 for e in falls.values() if e["strict_hit"]),
        "a2_loose_hits": sum(1 for e in falls.values() if e["a2_loose_hit"]),
        "early_warnings": sum(1 for e in falls.values() if e["early_warning"]),
        "fall_miss_causes": dict(causes),
        "hard_negatives_total": len(negs),
        "hard_negative_alerts": sum(1 for e in negs.values() if e["alerts"] > 0),
        "hard_negative_alert_events": [k for k, v in negs.items() if v["alerts"] > 0],
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
