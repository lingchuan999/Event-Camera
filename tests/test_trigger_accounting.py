#!/usr/bin/env python3
"""P0-1 Rigorous Trigger Accounting Unit & Concurrency Stress Tests.

Covers:
  - Skipped trigger IDs (non-consecutive numbering)
  - Consecutive overwrites (12 -> 13 -> 14: real old_id logged, NEVER new_id - 1)
  - Write failure (NEVER marks old slot as overwritten)
  - HTTP timeout & JSON parse error (counted in failed, NEVER in vlm_succeeded even if evidence written)
  - In-flight inference at exit (incomplete_at_exit)
  - Run restart with distinct run_id (no cross-run ID collision)
  - 1,000 rapid writes vs slow concurrent consumer x 3 repeats under real flock(LOCK_EX)
"""
import fcntl
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trigger_reconcile import reconcile_trigger_log
from vlm_worker import claim_pending_locked, log_trigger_stage


def producer_write_locked(rt: Path, run_id: str, trig_id: int, simulate_rename_fail: bool = False):
    tmp_p = rt / "pending_trigger.tmp"
    fin_p = rt / "pending_trigger.json"
    lock_p = rt / "trigger.lock"
    acct_p = rt / "trigger_accounting.jsonl"
    payload = json.dumps({"run_id": run_id, "trigger_id": trig_id, "trigger_ms": int(time.monotonic() * 1000)})
    tmp_p.write_text(payload, encoding="utf-8")

    with open(lock_p, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            old_id, old_run = 0, run_id
            if fin_p.exists():
                old_obj = json.loads(fin_p.read_text(encoding="utf-8"))
                old_id = int(old_obj["trigger_id"])
                old_run = str(old_obj.get("run_id", run_id))
            if simulate_rename_fail:
                log_trigger_stage(rt, trig_id, "write_failed", "simulated_rename_fail", run_id=run_id)
                return False
            os.replace(tmp_p, fin_p)
            with open(acct_p, "a", encoding="utf-8") as af:
                if old_id > 0:
                    af.write(json.dumps({
                        "ts_mono_ms": round(time.monotonic() * 1000.0, 2),
                        "run_id": old_run, "trigger_id": old_id, "replaced_by": trig_id, "stage": "overwritten",
                    }) + "\n")
                af.write(json.dumps({
                    "ts_mono_ms": round(time.monotonic() * 1000.0, 2),
                    "run_id": run_id, "trigger_id": trig_id, "stage": "written",
                }) + "\n")
            return True
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


class TestTriggerAccounting(unittest.TestCase):
    def test_skipped_ids_and_consecutive_overwrites_real_old_id(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td)
            # Non-consecutive IDs: 10, 15, 23 (never new_id - 1!)
            producer_write_locked(rt, "r1", 10)
            producer_write_locked(rt, "r1", 15)  # overwrites 10 with replaced_by=15
            producer_write_locked(rt, "r1", 23)  # overwrites 15 with replaced_by=23
            # Failed write 30 must NOT mark 23 as overwritten
            producer_write_locked(rt, "r1", 30, simulate_rename_fail=True)
            # Consumer claims 23 and succeeds
            trig = claim_pending_locked(rt, rt / "pending_trigger.json", rt / "claiming.json")
            self.assertEqual(trig["trigger_id"], 23)
            log_trigger_stage(rt, 23, "vlm_succeeded", "normal", run_id="r1")
            log_trigger_stage(rt, 23, "evidence_written", "ok=True", run_id="r1")

            rec = reconcile_trigger_log(rt / "trigger_accounting.jsonl")
            self.assertTrue(rec["partition_valid"])
            self.assertEqual(rec["written_count"], 3)
            self.assertEqual(rec["write_failed_count"], 1)
            self.assertEqual(rec["overwritten_count"], 2)
            self.assertEqual(rec["succeeded_count"], 1)
            self.assertEqual(rec["unexplained_gap_count"], 0)
            pairs = {(p["old_id"], p["replaced_by"]) for p in rec["sample_overwritten_pairs"]}
            self.assertEqual(pairs, {(10, 15), (15, 23)})

    def test_http_timeout_json_error_inflight_and_restart_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td)
            # Run 1: ID 1 HTTP timeout (failed, evidence still written), ID 2 JSON error, ID 3 in-flight at exit
            for tid, err in [(1, "http_error: timeout"), (2, "json_parse_error: bad")]:
                producer_write_locked(rt, "run_A", tid)
                claim_pending_locked(rt, rt / "pending_trigger.json", rt / "claiming.json")
                log_trigger_stage(rt, tid, "vlm_failed", err, run_id="run_A")
                log_trigger_stage(rt, tid, "evidence_written", "ok=False", run_id="run_A")
            producer_write_locked(rt, "run_A", 3)
            claim_pending_locked(rt, rt / "pending_trigger.json", rt / "claiming.json")  # in-flight at exit

            # Run 2 restart reusing trigger_id=1 under new run_id='run_B'
            producer_write_locked(rt, "run_B", 1)
            claim_pending_locked(rt, rt / "pending_trigger.json", rt / "claiming.json")
            log_trigger_stage(rt, 1, "vlm_succeeded", "alert", run_id="run_B")
            log_trigger_stage(rt, 1, "evidence_written", "ok=True", run_id="run_B")

            rec = reconcile_trigger_log(rt / "trigger_accounting.jsonl")
            self.assertTrue(rec["partition_valid"])
            self.assertEqual(rec["written_count"], 4)
            self.assertEqual(rec["succeeded_count"], 1)   # ONLY run_B#1; failed evidence NOT counted as succeeded!
            self.assertEqual(rec["failed_count"], 2)
            self.assertEqual(rec["incomplete_at_exit_count"], 1)
            self.assertEqual(rec["evidence_written_count"], 3)
            self.assertEqual(rec["unexplained_gap_count"], 0)

    def test_1000_rapid_writes_vs_slow_consumer_3_repeats(self):
        for rep in range(1, 4):
            with tempfile.TemporaryDirectory() as td:
                rt = Path(td)
                stop_ev = threading.Event()
                rid = f"stress_r{rep}"

                def slow_consumer():
                    while not stop_ev.is_set() or (rt / "pending_trigger.json").exists():
                        t = claim_pending_locked(rt, rt / "pending_trigger.json", rt / "claiming.json")
                        if t is None:
                            time.sleep(0.0005)
                            continue
                        time.sleep(0.001)  # slower than producer -> forces heavy overwrites
                        tid = int(t["trigger_id"])
                        if tid % 17 == 0:
                            log_trigger_stage(rt, tid, "vlm_failed", "http_error", run_id=rid)
                        else:
                            log_trigger_stage(rt, tid, "vlm_succeeded", "normal", run_id=rid)
                        log_trigger_stage(rt, tid, "evidence_written", "ok", run_id=rid)

                th = threading.Thread(target=slow_consumer)
                th.start()
                for i in range(1, 1001):
                    producer_write_locked(rt, rid, i)
                stop_ev.set()
                th.join(timeout=15)

                rec = reconcile_trigger_log(rt / "trigger_accounting.jsonl")
                self.assertTrue(rec["partition_valid"], f"rep={rep} invalid partition: {rec}")
                self.assertEqual(rec["written_count"], 1000)
                self.assertGreater(rec["overwritten_count"], 0)
                self.assertEqual(rec["unknown_id_count"], 0)
                self.assertEqual(rec["terminal_overlap_count"], 0)
                self.assertEqual(rec["duplicate_terminal_count"], 0)
                self.assertEqual(rec["unexplained_gap_count"], 0)
                self.assertEqual(
                    rec["succeeded_count"] + rec["overwritten_count"] + rec["failed_count"] + rec["incomplete_at_exit_count"],
                    1000,
                )


if __name__ == "__main__":
    unittest.main()
