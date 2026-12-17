#!/usr/bin/env python3
"""P0-1 Strict Per-ID Trigger Reconciliation Engine.

Denominator: exact set of (run_id, trigger_id) pairs that reached stage == 'written'.
Mutually exclusive terminal sets whose union MUST equal 'written':
  - succeeded          (stage == 'vlm_succeeded')
  - overwritten        (stage == 'overwritten', with real replaced_by ID)
  - failed             (stage == 'vlm_failed')
  - incomplete_at_exit (written or claimed, neither succeeded/overwritten/failed before shutdown)
Separately reported:
  - write_failed       (never entered 'written' denominator)
  - evidence_written   (evidence persistence count, strictly separated from vlm_succeeded)
"""
import json
from pathlib import Path
from typing import Any


def reconcile_trigger_log(jsonl_path: Path) -> dict[str, Any]:
    written: set[tuple[str, int]] = set()
    write_failed: set[tuple[str, int]] = set()
    succeeded: set[tuple[str, int]] = set()
    overwritten: set[tuple[str, int]] = set()
    failed: set[tuple[str, int]] = set()
    claimed: set[tuple[str, int]] = set()
    evidence_written: set[tuple[str, int]] = set()
    all_seen_non_wf: set[tuple[str, int]] = set()
    replaced_by_map: dict[tuple[str, int], int] = {}
    duplicate_terminals: list[tuple[str, int]] = []

    if jsonl_path.is_file():
        for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("run_id", "default"))
            tid = int(r.get("trigger_id", 0))
            st = r.get("stage", "")
            key = (rid, tid)
            if st == "write_failed":
                write_failed.add(key)
                continue
            all_seen_non_wf.add(key)
            if st == "written":
                written.add(key)
            elif st == "claimed":
                claimed.add(key)
            elif st == "overwritten":
                if key in overwritten:
                    duplicate_terminals.append(key)
                overwritten.add(key)
                if "replaced_by" in r:
                    replaced_by_map[key] = int(r["replaced_by"])
            elif st == "vlm_succeeded":
                if key in succeeded:
                    duplicate_terminals.append(key)
                succeeded.add(key)
            elif st == "vlm_failed":
                if key in failed:
                    duplicate_terminals.append(key)
                failed.add(key)
            elif st == "evidence_written":
                evidence_written.add(key)

    unknown_ids = sorted(all_seen_non_wf - written)
    # Check pairwise disjointness among terminal states
    overlap_s_o = succeeded & overwritten
    overlap_s_f = succeeded & failed
    overlap_o_f = overwritten & failed
    terminal_overlaps = sorted(overlap_s_o | overlap_s_f | overlap_o_f)

    resolved = succeeded | overwritten | failed
    incomplete_at_exit = sorted(written - resolved)
    union_matches_written = ((resolved | set(incomplete_at_exit)) == written) and (len(terminal_overlaps) == 0)
    unexplained_gaps = len(unknown_ids) + len(terminal_overlaps) + len(duplicate_terminals)

    return {
        "written_count": len(written),
        "write_failed_count": len(write_failed),
        "succeeded_count": len(succeeded),
        "overwritten_count": len(overwritten),
        "failed_count": len(failed),
        "incomplete_at_exit_count": len(incomplete_at_exit),
        "evidence_written_count": len(evidence_written),
        "claimed_count": len(claimed),
        "unknown_id_count": len(unknown_ids),
        "terminal_overlap_count": len(terminal_overlaps),
        "duplicate_terminal_count": len(duplicate_terminals),
        "unexplained_gap_count": unexplained_gaps,
        "partition_valid": union_matches_written and unexplained_gaps == 0,
        "sample_overwritten_pairs": [
            {"run_id": k[0], "old_id": k[1], "replaced_by": replaced_by_map.get(k)}
            for k in sorted(overwritten)[:10]
        ],
    }
