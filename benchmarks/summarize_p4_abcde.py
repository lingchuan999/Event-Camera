#!/usr/bin/env python3
"""Phase 4 P1-4: Aggregate 210-combination A-E experiment (105 unlimited + 105 source)
with completeness check, mean +/- std, Recall/IDF1 delta vs Group A, and C vs D comparison.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

EXPECTED_SEQS = [
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-09-FRCNN",
    "KITTI-0000",
    "real_person_720p",
    "synth_static",
    "synth_720p60",
]
EXPECTED_GROUPS = ["A", "B", "C", "D", "E"]
EXPECTED_PACES = ["unlimited", "source"]
EXPECTED_REPS = [1, 2, 3]


def ms(vals: List[float]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean)), 4),
        "n": len(clean),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlim", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    all_trials = []
    configs = {}
    for label, p in (("unlimited", Path(args.unlim)), ("source", Path(args.source))):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            configs[label] = d.get("config", {})
            all_trials.extend(d.get("trials", []))

    seen = set()
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for t in all_trials:
        k = (t["pace"], t["sequence"], t["group"], int(t["repeat"]))
        seen.add(k)
        grouped[(t["pace"], t["sequence"], t["group"])].append(t)

    expected = {
        (p, s, g, r)
        for p in EXPECTED_PACES
        for s in EXPECTED_SEQS
        for g in EXPECTED_GROUPS
        for r in EXPECTED_REPS
    }
    missing = sorted(expected - seen)

    summary_table = {}
    for pace in EXPECTED_PACES:
        summary_table[pace] = {}
        for seq in EXPECTED_SEQS:
            summary_table[pace][seq] = {}
            for grp in EXPECTED_GROUPS:
                recs = grouped.get((pace, seq, grp), [])
                if not recs:
                    continue
                has_gt = bool(recs[0].get("tracking_accuracy"))
                entry = {
                    "n_reps": len(recs),
                    "has_gt": has_gt,
                    "yolo_infer_mean": ms([r["yolo_infer_count"] for r in recs]),
                    "roi_infer_mean": ms([r.get("roi_infer_count", 0) for r in recs]),
                    "saved_infer_pct": ms([r["saved_infer_ratio"] * 100.0 for r in recs]),
                    "loop_fps": ms([r["loop_fps_mean"] for r in recs]),
                    "web_unique_fps": ms([r["web_unique_fps"] for r in recs]),
                    "det_p95_ms": ms([r["detect_total_ms"]["p95"] for r in recs if r.get("detect_total_ms")]),
                    "power_w": ms([r["power_w"]["mean"] for r in recs if r.get("power_w")]),
                    "energy_mj_per_frame": ms([r.get("energy_mj_per_frame") for r in recs]),
                    "ram_max_mib": ms([r["ram_mib"]["max"] for r in recs if r.get("ram_mib")]),
                    "vlm_completed": ms([r["vlm_completed"] for r in recs]),
                    "vlm_e2e_p95_s": ms([r["vlm_e2e_s"]["p95"] for r in recs if r.get("vlm_e2e_s") and r["vlm_e2e_s"].get("p95")]),
                    "trigger_overwrites": ms([r.get("trigger_overwrites", 0) for r in recs]),
                }
                if has_gt:
                    entry["recall_pct"] = ms([r["detection_accuracy"]["recall"] * 100.0 for r in recs if r.get("detection_accuracy")])
                    entry["mAP50_pct"] = ms([r["detection_accuracy"]["mAP_50"] * 100.0 for r in recs if r.get("detection_accuracy")])
                    entry["mAP50_95_pct"] = ms([r["detection_accuracy"]["mAP_50_95"] * 100.0 for r in recs if r.get("detection_accuracy")])
                    entry["mota_pct"] = ms([r["tracking_accuracy"]["mota"] * 100.0 for r in recs if r.get("tracking_accuracy")])
                    entry["idf1_pct"] = ms([r["tracking_accuracy"]["idf1"] * 100.0 for r in recs if r.get("tracking_accuracy")])
                    entry["hota_pct"] = ms([r["tracking_accuracy"]["hota"] * 100.0 for r in recs if r.get("tracking_accuracy")])
                    entry["id_switch"] = ms([r["tracking_accuracy"]["id_switch"] for r in recs if r.get("tracking_accuracy")])
                summary_table[pace][seq][grp] = entry

            # Add deltas vs A and C vs D for GT sequences
            base_a = summary_table[pace][seq].get("A")
            grp_c = summary_table[pace][seq].get("C")
            grp_d = summary_table[pace][seq].get("D")
            if base_a and base_a.get("has_gt"):
                for grp in ("B", "C", "D", "E"):
                    g = summary_table[pace][seq].get(grp)
                    if not g:
                        continue
                    rec_drop = round(base_a["recall_pct"]["mean"] - g["recall_pct"]["mean"], 3)
                    idf1_drop = round(base_a["idf1_pct"]["mean"] - g["idf1_pct"]["mean"], 3)
                    g["delta_vs_A"] = {
                        "recall_drop_pp": rec_drop,
                        "recall_drop_le_2pp": rec_drop <= 2.0,
                        "idf1_drop_pp": idf1_drop,
                        "idf1_drop_le_5pp": idf1_drop <= 5.0,
                    }
            if grp_c and grp_d and grp_c.get("has_gt"):
                summary_table[pace][seq]["C_vs_D"] = {
                    "idsw_diff_D_minus_C": round(grp_d["id_switch"]["mean"] - grp_c["id_switch"]["mean"], 2),
                    "hota_diff_D_minus_C_pp": round(grp_d["hota_pct"]["mean"] - grp_c["hota_pct"]["mean"], 3),
                    "idf1_diff_D_minus_C_pp": round(grp_d["idf1_pct"]["mean"] - grp_c["idf1_pct"]["mean"], 3),
                }

    out = {
        "completeness": {
            "expected_total": len(expected),
            "completed_unique": len(seen & expected),
            "missing_count": len(missing),
            "complete": len(missing) == 0,
            "missing_keys": [list(m) for m in missing[:30]],
        },
        "configs": configs,
        "summary": summary_table,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["completeness"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
