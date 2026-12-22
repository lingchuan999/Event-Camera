#!/usr/bin/env python3
"""Before/after comparison for Phase 5.1-A1.

Baseline = the protected uncommitted vlm_worker.py captured before this round.
Candidate = current src/vlm_worker.py + fall_temporal.py + alert_policy.py.

The trigger stream below is SYNTHETIC. It verifies publication behaviour
(duplicates, escalation, temporal upgrade) under identical injected VLM
outputs. It is NOT a recall/precision estimate and cannot replace real
labelled videos or a real VLM.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(__import__("os").environ.get(
    "A1_BASELINE", str(ROOT.parent / "EventCamera-DeepSeek-R2/phase5.1-a1-preserve/20261220-baseline/vlm_worker.py")))
sys.path.insert(0, str(ROOT / "src"))

from fall_temporal import Observation  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase5_1_a1/before_after.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    baseline = load_module(BASE, "baseline_vlm_worker")
    candidate = load_module(ROOT / "src/vlm_worker.py", "candidate_vlm_worker")

    dets = "#9 cell phone dx=12 dy=-20 px/s; "
    prompts = {
        "A_original": candidate.original_prompt(2, dets),
        "B_current": baseline.visual_prompt(2, dets),
        "C_hand_crop": candidate.visual_prompt(2, dets, hand_crop=True),
    }
    prompt_report = {name: {"text": text, "sha256": sha(text)} for name, text in prompts.items()}

    # Synthetic stream: time_ms, VLM level, target, action, geometry.
    stream = [
        (0,    "normal", "人", "静止", 0.42, 0.60, 0.30),
        (1000, "normal", "人", "静止", 0.43, 0.60, 0.30),
        (2000, "warn",   "人", "倒地疑似", 0.68, 0.24, 0.50),
        (2600, "normal", "人", "静止", 0.68, 0.24, 0.50),
        (3200, "alert",  "人", "倒地", 0.68, 0.24, 0.50),
        (3800, "alert",  "人", "倒地", 0.68, 0.24, 0.50),
    ]
    # The worker inserts every judgement into the feed, not only alert level.
    baseline_feed = [{"t_ms": t_ms, "level": level, "target": target, "action": action}
                     for t_ms, level, target, action, _cy, _h, _w in stream]

    tracker = candidate.FallTemporalTracker()
    dedup = candidate.AlertDeduplicator(10.0)
    candidate_feed, audits = [], []
    for t_ms, level, target, action, cy, h, w in stream:
        alert = {"level": level, "target": target, "action": action, "description": action}
        observation = Observation(person_id="p1", t_ms=t_ms, cx=0.5, cy=cy,
                                            h=h, w=w, vlm_level=level, vlm_text=action,
                                            motion_px_s=5.0)
        merged, fall = candidate.apply_fall_decision(alert, [tracker.observe(observation)])
        record = candidate.apply_alert_policy({
            "level": merged["level"], "target": merged["target"],
            "action": merged["action"], "description": merged["description"],
            "t_ms": t_ms,
        }, now_ms=t_ms, dedup=dedup, fall=fall)
        audits.append({"t_ms": t_ms, "raw_level": level, "final_level": record["level"],
                       "announce": record["announce"], "reason": record["dedup_reason"],
                       "fall_state": (fall or {}).get("state")})
        if record["announce"]:
            candidate_feed.append({"t_ms": t_ms, "level": record["level"],
                                   "target": target, "action": action})

    # Small-object repeated alert stream.
    obj_stream = [
        (1000, "warn", "U盘", "手持"),
        (3000, "warn", "手机", "手持"),
        (5000, "warn", "U盘", "手持"),
        (12000, "warn", "U盘", "手持"),
    ]
    # A fresh deduplicator keeps the fall and object streams independent.
    obj_dedup = candidate.AlertDeduplicator(10.0)
    obj_feed = []
    for t_ms, level, target, action in obj_stream:
        item = candidate.apply_alert_policy(
            {"level": level, "target": target, "action": action, "description": "手持物"},
            now_ms=t_ms, dedup=obj_dedup)
        if item["announce"]:
            obj_feed.append({"t_ms": t_ms, "target": target})

    report = {
        "baseline_path": str(BASE),
        "baseline_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256((ROOT / "src/vlm_worker.py").read_bytes()).hexdigest(),
        "synthetic_notice": "The streams are injected test vectors. Counts verify "
                            "publication logic only; they are not real fall recall "
                            "or small-object accuracy.",
        "prompts": prompt_report,
        "fall_stream": {
            "injected_alert_frames": sum(1 for row in stream if row[1] == "alert"),
            "baseline_feed_entries": len(baseline_feed),
            "candidate_feed_entries": len(candidate_feed),
            "baseline": baseline_feed, "candidate": candidate_feed, "audits": audits,
        },
        "handheld_stream": {
            "injected_events": len(obj_stream),
            "baseline_feed_entries": len(obj_stream),
            "candidate_feed_entries": len(obj_feed),
            "candidate": obj_feed,
        },
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("prompts", "fall_stream", "handheld_stream")},
                     ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
