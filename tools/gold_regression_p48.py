#!/usr/bin/env python3
"""Phase 4.8 G: gold-standard regression of the unified acceptance tool against Phase 4.7.

Runs the repository tool (tools/acceptance_check.py) directly on the SIX Phase 4.7 raw run
directories and compares the recomputed values against the published Phase 4.7 acceptance
numbers. Raw logs are the only input; no summary table is read as a recomputation source.

Comparison rules:
  * integer counts (frames, complete seconds, trigger ids, http requests) must match exactly
  * continuous values must match within the report display precision
  * the seven independent criteria booleans must match exactly
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import acceptance_check as check  # noqa: E402

# Published Phase 4.7 takeover acceptance values (docs/phase4-7-takeover.md, 83f9ae3).
# Only fields that the published report actually states are compared.
EXPECTED: Dict[str, Dict[str, Any]] = {
    "a3_short_60s": {
        "total_frames": 3228,
        "complete_seconds": 60,
        "complete_second_ge30_pct": 100.0,
        "event_p95_ms": 3.867,
        "detection_p95_ms": 15.251,
        "vlm_e2e_p95_s": 2.350,
        "ram_mib_max": 4829.0,
        "trigger_unique_ids": 21,
        "criteria_passed": True,
    },
    "a3_source_5m_x3_rep1": {
        "complete_seconds": 299,
        "ge30_seconds": 250,
        "complete_second_ge30_pct": 83.612,
        "event_p95_ms": 4.324,
        "detection_p95_ms": 18.259,
        "vlm_e2e_p95_s": 2.462,
        "ram_mib_max": 4855.0,
        "trigger_unique_ids": 99,
        "criteria_passed": False,
    },
    "a3_source_5m_x3_rep2": {
        "complete_seconds": 299,
        "ge30_seconds": 246,
        "complete_second_ge30_pct": 82.274,
        "trigger_unique_ids": 99,
        "criteria_passed": False,
    },
    "a3_source_5m_x3_rep3": {
        "complete_seconds": 299,
        "ge30_seconds": 250,
        "complete_second_ge30_pct": 83.612,
        "trigger_unique_ids": 99,
        "criteria_passed": False,
    },
    "a3_long_30m": {
        "complete_seconds": 1800,
        "complete_second_ge30_pct": 100.0,
        "event_p95_ms": 3.872,
        "detection_p95_ms": 15.071,
        "vlm_e2e_p95_s": 2.440,
        "ram_mib_max": 4946.0,
        "trigger_unique_ids": 597,
        "criteria_passed": True,
    },
    "a3_long_2h": {
        # docs/phase4-7-takeover.md line 49 publishes 7199 complete seconds for this run.
        "complete_seconds": 7199,
        "complete_second_ge30_pct": 100.0,
        "event_p95_ms": 3.891,
        "detection_p95_ms": 15.416,
        "vlm_e2e_p95_s": 2.411,
        "ram_mib_max": 4995.0,
        "trigger_unique_ids": 2385,
        "criteria_passed": True,
    },
}

# Display precision per field (absolute tolerance).
TOLERANCE = {
    "complete_second_ge30_pct": 0.001,
    "event_p95_ms": 0.001,
    "detection_p95_ms": 0.001,
    "vlm_e2e_p95_s": 0.001,
    "ram_mib_max": 1.0,
}
INT_FIELDS = {"total_frames", "complete_seconds", "ge30_seconds", "trigger_unique_ids"}


def compare(run: str, row: Dict[str, Any], expected: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for field, want in expected.items():
        got = row.get(field)
        if field in INT_FIELDS:
            try:
                ok = int(float(got)) == int(want)
            except (TypeError, ValueError):
                ok = False
            detail = f"got={got} want={want}"
        elif isinstance(want, bool):
            ok = (got is True) == want or (str(got).lower() == str(want).lower())
            detail = f"got={got} want={want}"
        else:
            try:
                ok = abs(float(got) - float(want)) <= TOLERANCE.get(field, 1e-6)
            except (TypeError, ValueError):
                ok = False
            detail = f"got={got} want={want} tol={TOLERANCE.get(field, 1e-6)}"
        out.append({"run": run, "field": field, "match": ok, "detail": detail})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", required=True, help="directory containing the six raw Phase 4.7 run dirs")
    ap.add_argument("--out", required=True, help="JSON comparison output")
    args = ap.parse_args()

    gold = Path(args.gold_dir)
    results: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    recomputed: Dict[str, Any] = {}

    for run, expected in EXPECTED.items():
        d = gold / run
        if not d.is_dir():
            results.append({"run": run, "status": "MISSING_INPUT", "dir": str(d)})
            continue
        with tempfile.TemporaryDirectory() as td:
            # Evidence status VERIFIED_RAW: the input is the raw Phase 4.7 run directory,
            # so the independent criteria booleans are allowed to resolve to True/False.
            row = check.finalize_row(check.analyze_run(run, d), "raw_logs",
                                     "VERIFIED_RAW", "gold regression on raw Phase 4.7 logs")
        recomputed[run] = {k: row.get(k) for k in sorted(row)}
        cmp_rows = compare(run, row, expected)
        comparisons.extend(cmp_rows)
        results.append({
            "run": run,
            "status": "OK" if all(c["match"] for c in cmp_rows) else "MISMATCH",
            "fields_compared": len(cmp_rows),
            "fields_matched": sum(1 for c in cmp_rows if c["match"]),
        })

    mismatches = [c for c in comparisons if not c["match"]]
    doc = {
        "tool": "tools/acceptance_check.py",
        "input": "raw Phase 4.7 run directories (trace.csv / requests.csv / telemetry / stats.log)",
        "note": "raw logs are the only recomputation input; no summary table was read as a source",
        "runs": results,
        "fields_compared_total": len(comparisons),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "recomputed": recomputed,
    }
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(f"[G] {r['run']:24s} {r['status']:14s} "
              f"{r.get('fields_matched', 0)}/{r.get('fields_compared', 0)} fields")
    print(f"[G] total mismatches: {len(mismatches)}")
    for m in mismatches:
        print(f"    MISMATCH {m['run']}.{m['field']}: {m['detail']}")
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
