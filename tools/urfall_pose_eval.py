#!/usr/bin/env python3
"""Evaluate P1 ActionTemporalClassifier on cached YOLO11n-pose UR Fall keypoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_temporal import ActionTemporalClassifier  # noqa: E402


def evaluate(cache_path: Path, *, landing_window_ms: float = 3000.0) -> dict:
    falls_total = 0
    falls_strict_hit = 0
    falls_any_hit = 0
    adl_total = 0
    adl_fp = 0
    tp_details = []
    fn_events = []
    fp_events = []

    with cache_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            name = row["event"]
            is_fall = bool(row["is_fall"])
            fw, fh_px = float(row["frame_w"]), float(row["frame_h"])
            fall_ms = row.get("fall_ms")

            clf = ActionTemporalClassifier()
            alert_times: list[float] = []
            for s in row["samples"]:
                pose = s.get("pose")
                if not pose:
                    continue
                pred = clf.observe_keypoints("p0", pose["kps"], float(s["t_ms"]),
                                             frame_w=fw, frame_h=fh_px)
                if pred.action == "fall" and pred.level == "alert":
                    if not alert_times:
                        alert_times.append(float(s["t_ms"]))

            if is_fall:
                falls_total += 1
                if alert_times:
                    falls_any_hit += 1
                # Hit if alerted within [-500ms, +3000ms] of accelerometer impact
                # (impact peak can slightly trail initial collapse) and also track strict [0, 3000ms].
                strict = bool(
                    fall_ms is not None and
                    any(fall_ms - 500.0 <= a <= fall_ms + landing_window_ms for a in alert_times)
                )
                if strict:
                    falls_strict_hit += 1
                    lat = round(alert_times[0] - fall_ms, 1)
                    tp_details.append({"event": name, "fall_ms": fall_ms, "alert_ms": alert_times[0], "latency_ms": lat})
                else:
                    fn_events.append({"event": name, "fall_ms": fall_ms, "alert_times": alert_times})
            else:
                adl_total += 1
                if alert_times:
                    adl_fp += 1
                    fp_events.append({"event": name, "first_alert_ms": alert_times[0]})

    latencies = sorted(d["latency_ms"] for d in tp_details)
    p50 = latencies[len(latencies) // 2] if latencies else None
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None
    return {
        "falls": {
            "strict_hit": falls_strict_hit,
            "any_hit": falls_any_hit,
            "total": falls_total,
            "recall": round(falls_strict_hit / max(1, falls_total), 4),
            "any_recall": round(falls_any_hit / max(1, falls_total), 4),
        },
        "adl": {
            "false_alarms": adl_fp,
            "total": adl_total,
            "false_positive_rate": round(adl_fp / max(1, adl_total), 4),
        },
        "latency_ms": {"p50": p50, "p95": p95},
        "fp_events": fp_events,
        "fn_events": fn_events,
        "tp_details": tp_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ActionTemporalClassifier on UR Fall pose cache")
    parser.add_argument("--cache", required=True, help="JSONL produced by urfall_pose_extract.py")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    res = evaluate(Path(args.cache))
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
