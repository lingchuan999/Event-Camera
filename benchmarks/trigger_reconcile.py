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
    attempt_ids: dict[tuple[str, int], set[int]] = {}
    http_sent_rows: list[tuple[str, int, int]] = []
    seen_stage_attempt: set[tuple[str, int, str, int]] = set()
    duplicate_stage_attempts: list[tuple[str, int, str, int]] = []

    if jsonl_path.is_file():
        for ln in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("run_id", "default"))
            tid = int(r.get("trigger_id", 0))
            st = r.get("stage", "")
            key = (rid, tid)
            try:
                aid = int(r.get("attempt_id", 1) or 1)
            except (TypeError, ValueError):
                aid = 1
            if st == "write_failed":
                write_failed.add(key)
                continue
            all_seen_non_wf.add(key)
            attempt_ids.setdefault(key, set()).add(aid)
            if st == "http_sent":
                http_sent_rows.append((rid, tid, aid))
            if st not in ("claim",) and (key, st, aid) in seen_stage_attempt:
                duplicate_stage_attempts.append((rid, tid, st, aid))
            seen_stage_attempt.add((key, st, aid))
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

    http_attempts_by_key: dict[tuple[str, int], set[int]] = {}
    for rid, tid, aid in http_sent_rows:
        http_attempts_by_key.setdefault((rid, tid), set()).add(aid)
    max_attempt_by_key = {k: max(v) if v else 0 for k, v in attempt_ids.items()}
    retry_trigger_count = sum(1 for k, v in max_attempt_by_key.items() if v >= 2)
    retry_recovered_count = sum(1 for k in succeeded if max_attempt_by_key.get(k, 1) >= 2)
    first_attempt_success_count = sum(1 for k in succeeded if max_attempt_by_key.get(k, 1) <= 1)
    http_request_count = len(http_sent_rows)
    multi_http_stage_keys = sum(1 for k, v in http_attempts_by_key.items() if len(v) >= 2)
    duplicate_stage_attempt_count = len(duplicate_stage_attempts)

    unknown_ids = sorted(all_seen_non_wf - written)
    # Check pairwise disjointness among terminal states
    overlap_s_o = succeeded & overwritten
    overlap_s_f = succeeded & failed
    overlap_o_f = overwritten & failed
    terminal_overlaps = sorted(overlap_s_o | overlap_s_f | overlap_o_f)

    resolved = succeeded | overwritten | failed
    incomplete_at_exit = sorted(written - resolved)
    union_matches_written = ((resolved | set(incomplete_at_exit)) == written) and (len(terminal_overlaps) == 0)
    unexplained_gaps = (len(unknown_ids) + len(terminal_overlaps) + len(duplicate_terminals)
                        + duplicate_stage_attempt_count)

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
        "http_request_count": http_request_count,
        "retry_trigger_count": retry_trigger_count,
        "retry_recovered_count": retry_recovered_count,
        "first_attempt_success_count": first_attempt_success_count,
        "multi_http_attempt_trigger_count": multi_http_stage_keys,
        "duplicate_stage_attempt_count": duplicate_stage_attempt_count,
        "sample_overwritten_pairs": [
            {"run_id": k[0], "old_id": k[1], "replaced_by": replaced_by_map.get(k)}
            for k in sorted(overwritten)[:10]
        ],
    }
