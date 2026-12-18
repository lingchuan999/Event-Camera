#!/usr/bin/env python3
"""Edge-case tests for Phase 4.7 rework W17 check.py (standard library only)."""
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import acceptance_check as check  # noqa: E402
old_check = check


def write_frames(path, rows, fieldnames=None, gz=False):
    if fieldnames is None:
        fieldnames = ["frame_idx", "wall_ts_ms", "event_ms", "det_action", "det_total_ms", "roi_infers"]
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="")) if gz else (lambda p: open(p, "w", newline="", encoding="utf-8"))
    with opener(path) as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_requests(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = ["run_id", "trigger_id", "stage", "ts_mono_ms", "replaced_by", "end_to_end_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_telemetry(path, rams=None, swaps=None, power=6.5, cpu_t=55.0, gpu_t=54.0):
    if rams is None:
        rams = [3000, 4000, 4100]
    if swaps is None:
        swaps = [700, 710, 720]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample_idx", "ram_mib", "swap_mib", "power_w", "cpu_temp_c", "gpu_temp_c"])
        w.writeheader()
        for i, r in enumerate(rams):
            sw = swaps[i] if i < len(swaps) else swaps[-1]
            w.writerow({"sample_idx": i, "ram_mib": r, "swap_mib": sw, "power_w": power, "cpu_temp_c": cpu_t, "gpu_temp_c": gpu_t})


def make_normal_rows(n_steady=91, start_ms=1000.0, step_ms=1000.0 / 30.0):
    rows = []
    idx = 1
    for i in range(30):
        rows.append({"frame_idx": idx, "wall_ts_ms": start_ms - (30 - i) * step_ms, "event_ms": 2.0,
                     "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0})
        idx += 1
    for i in range(n_steady):
        rows.append({"frame_idx": idx, "wall_ts_ms": start_ms + i * step_ms, "event_ms": 2.0,
                     "det_action": "MOTION" if i % 3 == 0 else "CACHE",
                     "det_total_ms": 10.0 if i % 3 == 0 else 0.0, "roi_infers": 0})
        idx += 1
    return rows


def sha256_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_strict_batch(root: Path, runs=("run1",), missing_run=None, candidate="a" * 40):
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for name in list(runs) + ([missing_run] if missing_run else []):
        d = root / name
        d.mkdir(exist_ok=True)
        if name != missing_run:
            write_frames(d / "frames.csv", make_normal_rows())
            write_requests(d / "requests.csv", [
                {"run_id": name, "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": name, "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.2"},
                {"run_id": name, "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.2"},
            ])
            (d / "summary.json").write_text(json.dumps({"status": "PASS", "criteria_passed": True, "steady_window_fps": {"complete_seconds": 999, "pct_seconds_below_30fps": 0.0}, "yolo_det_p95_ms": 1.0, "trigger_accounting": {"vlm_e2e_p95_s": 0.1}}), encoding="utf-8")
            write_telemetry(d / "telemetry.csv")
            (d / "runtime_manifest.json").write_text(json.dumps({"git_commit": candidate, "git_dirty": False}), encoding="utf-8")
            for fn in ("frames.csv", "requests.csv", "summary.json", "telemetry.csv", "runtime_manifest.json"):
                files.append(f"{name}/{fn}")
    runs_list = [{"subdir": n} for n in list(runs) + ([missing_run] if missing_run else [])]
    manifest = {"run_id": root.name, "base_sha": "b" * 40, "candidate_sha": candidate, "files": files, "runs": runs_list}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    all_files = files + ["manifest.json"]
    lines = [f"{sha256_file(root / fn)}  {fn}" for fn in all_files]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ready = {"run_id": root.name, "file_count": len(all_files)}
    (root / "READY").write_text(json.dumps(ready), encoding="utf-8")
    return root


class CheckTests(unittest.TestCase):
    def test_normal_and_empty_second(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            r = check.finalize_row(check.analyze_run("normal", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertEqual(r["complete_seconds"], 3)
            self.assertAlmostEqual(r["complete_second_ge30_pct"], 100.0, places=6)
            self.assertAlmostEqual(r["fps_fencepost"], 30.0, places=4)
            self.assertEqual(r["detection_frame_count"], 31)
            self.assertEqual(r["full_frame_infer_count"], 31)
            self.assertEqual(r["roi_infer_count"], 0)
            self.assertAlmostEqual(r["detection_p95_ms"], 10.0, places=6)

            rows = []
            idx = 1
            step = 1000.0 / 30.0
            for i in range(30):
                rows.append({"frame_idx": idx, "wall_ts_ms": 1000.0 - (30 - i) * step, "event_ms": 2.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0}); idx += 1
            for i in list(range(0, 30)) + list(range(60, 91)):
                rows.append({"frame_idx": idx, "wall_ts_ms": 1000.0 + i * step, "event_ms": 2.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0}); idx += 1
            write_frames(d / "frames.csv", rows)
            r = check.analyze_run("empty_sec", d)
            self.assertEqual(r["complete_seconds"], 3)
            self.assertEqual(r["missing_seconds"], 1)
            self.assertAlmostEqual(r["complete_second_ge30_pct"], 200.0 / 3.0, places=4)

    def test_identical_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = [{"frame_idx": i + 1, "wall_ts_ms": 1000.0, "event_ms": 1.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0} for i in range(60)]
            write_frames(d / "frames.csv", rows)
            r = check.analyze_run("same_ts", d)
            self.assertEqual(r["fps_fencepost"], "N/A")
            self.assertEqual(r["complete_seconds"], "N/A")
            self.assertEqual(r["parse_status"], "PARTIAL")

    def test_no_detection_and_no_event(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = make_normal_rows()
            for x in rows:
                x["det_action"] = "CACHE"; x["det_total_ms"] = 0.0
            write_frames(d / "frames.csv", rows)
            r = check.analyze_run("no_det", d)
            self.assertEqual(r["detection_frame_count"], 0)
            self.assertEqual(r["detection_p95_ms"], "N/A")
            write_frames(d / "frames.csv", [{"frame_idx": i + 1, "wall_ts_ms": 1000.0 + i * 33.3} for i in range(61)], fieldnames=["frame_idx", "wall_ts_ms"])
            r = check.analyze_run("missing_cols", d)
            self.assertEqual(r["event_p95_ms"], "N/A")
            self.assertEqual(r["detection_p95_ms"], "N/A")
            self.assertEqual(r["parse_status"], "PARTIAL")

    def test_roi_only_detection(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = make_normal_rows()
            for i, x in enumerate(rows):
                if i >= 30:
                    x["det_action"] = "ROI"; x["det_total_ms"] = 5.0; x["roi_infers"] = 2
            write_frames(d / "frames.csv", rows)
            r = check.analyze_run("roi_only", d)
            self.assertEqual(r["detection_frame_count"], 91)
            self.assertEqual(r["full_frame_infer_count"], 0)
            self.assertEqual(r["roi_infer_count"], 182)
            self.assertEqual(r["total_infer_count"], 182)
            self.assertAlmostEqual(r["detection_p95_ms"], 5.0, places=6)

    def test_duplicate_write_and_missing_write_counterexample(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            reqs = [
                {"run_id": "x", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "x", "trigger_id": 1, "stage": "written", "ts_mono_ms": 2, "end_to_end_s": ""},
                {"run_id": "x", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 3, "end_to_end_s": "1.5"},
                {"run_id": "x", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 4, "end_to_end_s": "1.5"},
                {"run_id": "x", "trigger_id": 2, "stage": "vlm_succeeded", "ts_mono_ms": 5, "end_to_end_s": "1.2"},
                {"run_id": "x", "trigger_id": 2, "stage": "evidence_written", "ts_mono_ms": 6, "end_to_end_s": "1.2"},
            ]
            write_requests(d / "requests.csv", reqs)
            r = check.analyze_run("dup_missing", d)
            self.assertEqual(r["partition_valid"], False)
            self.assertEqual(r["trigger_unique_ids"], 2)
            self.assertEqual(r["trigger_duplicate_write_count"], 1)
            self.assertEqual(r["trigger_missing_write_count"], 1)
            self.assertEqual(r["trigger_unique_terminal_per_id"], 2)

    def test_cross_run_same_trigger_id_is_separate(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            reqs = []
            for rid in ("r1", "r2"):
                reqs += [
                    {"run_id": rid, "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                    {"run_id": rid, "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.1"},
                    {"run_id": rid, "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.1"},
                ]
            write_requests(d / "requests.csv", reqs)
            r = check.analyze_run("cross_run", d)
            self.assertEqual(r["trigger_unique_ids"], 2)
            self.assertEqual(r["partition_valid"], True)
            self.assertEqual(r["trigger_success_count"], 2)

    def test_duplicate_evidence_and_model_failure(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            reqs = [
                {"run_id": "x", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "x", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.5"},
                {"run_id": "x", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.5"},
                {"run_id": "x", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 4, "end_to_end_s": "1.5"},
                {"run_id": "x", "trigger_id": 2, "stage": "written", "ts_mono_ms": 5, "end_to_end_s": ""},
                {"run_id": "x", "trigger_id": 2, "stage": "vlm_failed", "ts_mono_ms": 6, "end_to_end_s": ""},
            ]
            write_requests(d / "requests.csv", reqs)
            r = check.analyze_run("dup_evid_fail", d)
            self.assertEqual(r["partition_valid"], False)
            self.assertEqual(r["trigger_duplicate_evidence_count"], 1)
            self.assertEqual(r["trigger_failed_count"], 1)
            self.assertEqual(r["trigger_unique_terminal_per_id"], 2)

    def test_independent_criteria_not_copied_from_summary(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = []
            idx = 1
            step = 1000.0 / 30.0
            for i in range(30):
                rows.append({"frame_idx": idx, "wall_ts_ms": 1000.0 - (30 - i) * step, "event_ms": 2.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0}); idx += 1
            for i in list(range(0, 30)) + list(range(60, 91)):
                rows.append({"frame_idx": idx, "wall_ts_ms": 1000.0 + i * step, "event_ms": 2.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0}); idx += 1
            write_frames(d / "frames.csv", rows)
            (d / "summary.json").write_text(json.dumps({"criteria_passed": True, "steady_window_fps": {"complete_seconds": 3, "pct_seconds_below_30fps": 0.0}, "yolo_det_p95_ms": 1.0, "trigger_accounting": {"vlm_e2e_p95_s": 0.1}}), encoding="utf-8")
            r = check.finalize_row(check.analyze_run("summary_true", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertEqual(r["summary_criteria_passed"], True)
            self.assertEqual(r["criteria_sec_ge_30_ge_95pct"], False)
            self.assertEqual(r["criteria_passed"], False)

    def test_diagnostic_mode_unverified(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_requests(d / "requests.csv", [
                {"run_id": "r", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "r", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.2"},
                {"run_id": "r", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.2"},
            ])
            out = d / "out.csv"
            rows, mode, ev = check.run_check(d, out)
            self.assertEqual(mode, "diagnostic")
            self.assertEqual(ev, "UNVERIFIED_DIAGNOSTIC")
            self.assertEqual(rows[0]["criteria_passed"], "N/A")

    def test_strict_batch_verified_and_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "batch1")
            out = Path(td) / "out.csv"
            rows, mode, ev = check.run_check(root, out)
            self.assertEqual(mode, "strict")
            self.assertEqual(ev, "VERIFIED")
            self.assertEqual(rows[0]["criteria_passed"], True)
            # corrupt one file
            p = root / "run1" / "summary.json"
            p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            rows, mode, ev = check.run_check(root, out)
            self.assertTrue(ev.startswith("INVALID:"))
            self.assertNotEqual(rows[0]["criteria_passed"], True)

    def test_strict_missing_declared_run_listed(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "batch2", runs=("run_ok",), missing_run="run_missing")
            out = Path(td) / "out.csv"
            rows, mode, ev = check.run_check(root, out)
            self.assertEqual(len(rows), 2)
            names = {r["run_id"]: r for r in rows}
            self.assertEqual(names["run_missing"]["parse_status"], "MISSING_INPUT")
            self.assertEqual(names["run_ok"]["parse_status"], "OK")

    def test_gzip_equivalence_with_p46_run(self):
        old = Path.home() / "EventCamera-P46-fd72399" / "ag" / "export" / "20261218_p46_short"
        src = old / "source_rep1"
        if not (src / "frames.csv").is_file():
            self.skipTest("P46 source_rep1 not present")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with open(src / "frames.csv", "r", encoding="utf-8", newline="") as fin, gzip.open(d / "frames.csv.gz", "wt", encoding="utf-8", newline="") as fout:
                shutil.copyfileobj(fin, fout)
            for fn in ("requests.csv", "summary.json"):
                if (src / fn).is_file():
                    shutil.copy(src / fn, d / fn)
            r_orig = check.analyze_run("orig", src)
            r_gz = check.analyze_run("gz", d)
            keys = ["complete_seconds", "missing_seconds", "ge30_seconds", "complete_second_ge30_pct", "pct_below_30fps",
                    "fps_fencepost", "fps_window_mean", "event_p95_ms", "detection_frame_count", "full_frame_infer_count",
                    "roi_infer_count", "total_infer_count", "detection_p95_ms", "vlm_e2e_p95_s", "trigger_unique_ids",
                    "trigger_success_count", "trigger_unique_terminal_per_id", "partition_valid"]
            for k in keys:
                self.assertEqual(r_orig[k], r_gz[k], msg=f"gzip mismatch on {k}: {r_orig[k]} vs {r_gz[k]}")

    def test_gzip_manifest_runs_mode(self):
        with tempfile.TemporaryDirectory() as td:
            batch = Path(td) / "batch_gz"
            d = batch / "run_gz"
            d.mkdir(parents=True)
            write_frames(d / "frames.csv.gz", make_normal_rows(), gz=True)
            write_requests(d / "requests.csv", [
                {"run_id": "run_gz", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "run_gz", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.2"},
                {"run_id": "run_gz", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.2"},
            ])
            (batch / "manifest.json").write_text(json.dumps({"run_id": "batch_gz", "runs": [{"subdir": "run_gz"}]}), encoding="utf-8")
            out = Path(td) / "out.csv"
            rows, mode, ev = check.run_check(batch, out)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "run_gz")
            self.assertEqual(rows[0]["parse_status"], "OK")
            self.assertEqual(rows[0]["complete_seconds"], 3)
            self.assertAlmostEqual(rows[0]["fps_fencepost"], 30.0, places=4)
            # manifest exists but READY/SHA missing -> strict invalid, not silently diagnostic
            self.assertEqual(mode, "strict")
            self.assertTrue(ev.startswith("INVALID:"))

    def test_repeatable_cli(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_requests(d / "requests.csv", [
                {"run_id": "r", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "r", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 2, "end_to_end_s": "1.2"},
                {"run_id": "r", "trigger_id": 1, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "1.2"},
            ])
            out1 = d / "out1.csv"; out2 = d / "out2.csv"
            subprocess.run([sys.executable, str(ROOT / "tools" / "acceptance_check.py"), "--input-dir", str(d), "--out", str(out1)], check=True, capture_output=True, text=True)
            subprocess.run([sys.executable, str(ROOT / "tools" / "acceptance_check.py"), "--input-dir", str(d), "--out", str(out2)], check=True, capture_output=True, text=True)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    @unittest.skipUnless((Path.home() / "EventCamera-P46-fd72399" / "ag" / "export" / "20261218_p46_short" / "READY").is_file(), "old P46 batch not present")
    def test_old_p46_batch_three_reps_all_fail(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "p46.csv"
            rows, mode, ev = check.run_check(Path.home() / "EventCamera-P46-fd72399" / "ag" / "export" / "20261218_p46_short", out)
            self.assertEqual(len(rows), 4)
            m = {r["run_id"]: r for r in rows}
            self.assertAlmostEqual(float(m["source_rep1"]["complete_second_ge30_pct"]), 85.284281, places=4)
            self.assertAlmostEqual(float(m["source_rep2"]["complete_second_ge30_pct"]), 86.622074, places=4)
            self.assertAlmostEqual(float(m["source_rep3"]["complete_second_ge30_pct"]), 74.916388, places=4)
            for k in ("source_rep1", "source_rep2", "source_rep3"):
                self.assertEqual(m[k]["criteria_sec_ge_30_ge_95pct"], False)
                self.assertEqual(m[k]["criteria_passed"], False)
            self.assertEqual(m["short_60s"]["criteria_passed"], "N/A")


class CheckReworkTests(unittest.TestCase):
    def _boundary_rows(self):
        rows = []
        idx = 1
        t0 = 100000.0
        step = 0.98 / 31.0
        for i in range(30):
            rows.append({"frame_idx": idx, "wall_ts_ms": t0 - 1000.0 + i * 33.0, "event_ms": 5.0, "det_action": "CACHE", "det_total_ms": 0.0, "roi_infers": 0}); idx += 1
        for k in range(38):
            for i in range(31):
                rows.append({"frame_idx": idx, "wall_ts_ms": t0 + (k + i * step) * 1000.0, "event_ms": 5.0, "det_action": "MOTION", "det_total_ms": 20.0, "roi_infers": 0}); idx += 1
        for k in (38, 39):
            for i in range(29):
                rows.append({"frame_idx": idx, "wall_ts_ms": t0 + (k + i * 0.98 / 29.0) * 1000.0, "event_ms": 5.0, "det_action": "MOTION", "det_total_ms": 20.0, "roi_infers": 0}); idx += 1
        rows.append({"frame_idx": idx, "wall_ts_ms": t0 + 40000.0, "event_ms": 5.0, "det_action": "MOTION", "det_total_ms": 20.0, "roi_infers": 0})
        return rows

    def _batch_with(self, td, event_ms=None, ram=None, telemetry=True):
        root = make_strict_batch(Path(td) / "b")
        d = root / "run1"
        if event_ms is not None:
            rws = self._boundary_rows()
            for r in rws:
                r["event_ms"] = event_ms
            write_frames(d / "frames.csv", rws)
            # rebuild checksums
            all_files = []
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.name not in ("SHA256SUMS", "READY", "manifest.json"):
                    all_files.append(str(p.relative_to(root)))
            m = json.loads((root / "manifest.json").read_text())
            m["files"] = all_files
            (root / "manifest.json").write_text(json.dumps(m, indent=2))
            all_files.append("manifest.json")
            (root / "SHA256SUMS").write_text("\n".join(f"{sha256_file(root / f)}  {f}" for f in all_files) + "\n")
        if telemetry:
            if ram is not None:
                write_telemetry(d / "telemetry.csv", rams=[3000, ram])
                all_files = []
                for p in sorted(root.rglob("*")):
                    if p.is_file() and p.name not in ("SHA256SUMS", "READY", "manifest.json"):
                        all_files.append(str(p.relative_to(root)))
                m = json.loads((root / "manifest.json").read_text())
                m["files"] = all_files
                (root / "manifest.json").write_text(json.dumps(m, indent=2))
                all_files.append("manifest.json")
                (root / "SHA256SUMS").write_text("\n".join(f"{sha256_file(root / f)}  {f}" for f in all_files) + "\n")
        else:
            (d / "telemetry.csv").unlink()
            all_files = []
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.name not in ("SHA256SUMS", "READY", "manifest.json"):
                    all_files.append(str(p.relative_to(root)))
            m = json.loads((root / "manifest.json").read_text())
            m["files"] = all_files
            (root / "manifest.json").write_text(json.dumps(m, indent=2))
            all_files.append("manifest.json")
            (root / "SHA256SUMS").write_text("\n".join(f"{sha256_file(root / f)}  {f}" for f in all_files) + "\n")
        return root

    def test_exact_boundary_passes(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._batch_with(td, event_ms=5.0, ram=5632)
            out = Path(td) / "out.csv"
            rows, mode, ev = check.run_check(root, out)
            r = rows[0]
            self.assertEqual(ev, "VERIFIED", msg=ev)
            self.assertAlmostEqual(r["complete_second_ge30_pct"], 95.0, places=6)
            self.assertAlmostEqual(r["fps_fencepost"], 1236.0 / 40.0, places=6)
            self.assertEqual(r["event_p95_ms"], 5.0)
            self.assertEqual(r["detection_p95_ms"], 20.0)
            self.assertEqual(r["ram_mib_max"], 5632.0)
            self.assertEqual(r["criteria_sec_ge_30_ge_95pct"], True)
            self.assertEqual(r["criteria_event_p95_le_5ms"], True)
            self.assertEqual(r["criteria_det_p95_le_20ms"], True)
            self.assertEqual(r["criteria_ram_le_5632mib"], True)
            self.assertEqual(r["performance_criteria_passed"], True)
            self.assertEqual(r["criteria_passed"], True)

    def test_event_p95_12ms_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._batch_with(td, event_ms=12.0, ram=4000)
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(rows[0]["event_p95_ms"], 12.0)
            self.assertEqual(rows[0]["criteria_event_p95_le_5ms"], False)
            self.assertEqual(rows[0]["performance_criteria_passed"], False)
            self.assertEqual(rows[0]["criteria_passed"], False)

    def test_ram_5633_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._batch_with(td, event_ms=5.0, ram=5633)
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(rows[0]["ram_mib_max"], 5633.0)
            self.assertEqual(rows[0]["criteria_ram_le_5632mib"], False)
            self.assertEqual(rows[0]["performance_criteria_passed"], False)
            self.assertEqual(rows[0]["criteria_passed"], False)

    def test_ram_missing_na_not_pass(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._batch_with(td, event_ms=5.0, telemetry=False)
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(rows[0]["ram_mib_max"], "N/A")
            self.assertEqual(rows[0]["criteria_ram_le_5632mib"], "N/A")
            self.assertEqual(rows[0]["performance_criteria_passed"], "N/A")
            self.assertEqual(rows[0]["criteria_passed"], "N/A")

    def test_mixed_version_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "b")
            (root / "run1" / "runtime_manifest.json").write_text(json.dumps({"git_commit": "9" * 40, "git_dirty": False}), encoding="utf-8")
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(mode, "strict")
            self.assertIn("run_git_commit_mismatch:run1", ev)
            self.assertEqual(rows[0]["criteria_passed"], "N/A")

    def test_empty_ready_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "b")
            (root / "READY").write_text("", encoding="utf-8")
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertIn("READY_empty", ev)
            self.assertNotEqual(rows[0]["criteria_passed"], True)

    def test_rep3_truncation_overwrite_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_telemetry(d / "telemetry.csv")
            reqs = [
                {"run_id": "rep3", "trigger_id": 41, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "rep3", "trigger_id": 41, "stage": "vlm_failed", "ts_mono_ms": 2, "end_to_end_s": "7.054"},
                {"run_id": "rep3", "trigger_id": 41, "stage": "evidence_written", "ts_mono_ms": 3, "end_to_end_s": "7.054"},
                {"run_id": "rep3", "trigger_id": 42, "stage": "written", "ts_mono_ms": 4, "end_to_end_s": ""},
                {"run_id": "rep3", "trigger_id": 42, "stage": "overwritten", "ts_mono_ms": 5, "replaced_by": "43", "end_to_end_s": ""},
                {"run_id": "rep3", "trigger_id": 43, "stage": "written", "ts_mono_ms": 5, "end_to_end_s": ""},
                {"run_id": "rep3", "trigger_id": 43, "stage": "vlm_succeeded", "ts_mono_ms": 6, "end_to_end_s": "2.996"},
                {"run_id": "rep3", "trigger_id": 43, "stage": "evidence_written", "ts_mono_ms": 7, "end_to_end_s": "2.996"},
            ]
            write_requests(d / "requests.csv", reqs)
            r = check.finalize_row(check.analyze_run("rep3", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertEqual(r["partition_valid"], True)
            self.assertEqual(r["trigger_unique_ids"], 3)
            self.assertEqual(r["trigger_failed_count"], 1)
            self.assertEqual(r["trigger_overwritten_count"], 1)
            self.assertEqual(r["trigger_success_count"], 1)
            self.assertAlmostEqual(float(r["vlm_e2e_p95_s"]), 2.996, places=3)
            # only successful terminal has end_to_end; failed 7.054 not counted in vlm p95 (only vlm_succeeded)


    # ------------------------------------------------------------------
    # Phase 4.8 G additions: missing file, mixed version, duplicate terminal,
    # no successful request, retry double-accounting, 29/31 distribution.
    # ------------------------------------------------------------------
    def test_p48_missing_frames_file_is_listed_not_skipped(self):
        """A declared run whose frames file is absent must be reported, never silently dropped."""
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "b", runs=("run1",), missing_run="run2")
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(mode, "strict")
            ids = {r["run_id"] for r in rows}
            self.assertIn("run2", ids, "declared-but-missing run must appear in the output")
            missing = [r for r in rows if r["run_id"] == "run2"][0]
            self.assertNotEqual(missing["criteria_passed"], True)
            self.assertNotEqual(missing["parse_status"], "OK")

    def test_p48_mixed_version_across_runs_invalid(self):
        """Two runs in one batch with different git_commit must invalidate the batch."""
        with tempfile.TemporaryDirectory() as td:
            root = make_strict_batch(Path(td) / "b", runs=("run1", "run2"))
            (root / "run2" / "runtime_manifest.json").write_text(
                json.dumps({"git_commit": "c" * 40, "git_dirty": False}), encoding="utf-8")
            # refresh hashes so the failure is version-based, not hash-based
            files = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["files"] + ["manifest.json"]
            (root / "SHA256SUMS").write_text(
                "\n".join(f"{sha256_file(root / fn)}  {fn}" for fn in files) + "\n", encoding="utf-8")
            rows, mode, ev = check.run_check(root, Path(td) / "out.csv")
            self.assertEqual(mode, "strict")
            self.assertTrue(any("git_commit_mismatch" in e for e in ev.split(";")),
                            f"expected a version mismatch note, got: {ev}")
            for r in rows:
                self.assertEqual(r["criteria_passed"], "N/A")

    def test_p48_duplicate_terminal_is_not_cancelled_by_missing_write(self):
        """A duplicated terminal plus a missing write must NOT net out to a valid partition."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_telemetry(d / "telemetry.csv")
            reqs = [
                # trigger 1: written twice (duplicate write)
                {"run_id": "r", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "r", "trigger_id": 1, "stage": "written", "ts_mono_ms": 2, "end_to_end_s": ""},
                # trigger 1: two different terminals (duplicate terminal)
                {"run_id": "r", "trigger_id": 1, "stage": "vlm_succeeded", "ts_mono_ms": 3, "end_to_end_s": "1.0"},
                {"run_id": "r", "trigger_id": 1, "stage": "vlm_failed", "ts_mono_ms": 4, "end_to_end_s": "2.0"},
                # trigger 2: terminal without any written row (missing write)
                {"run_id": "r", "trigger_id": 2, "stage": "vlm_succeeded", "ts_mono_ms": 5, "end_to_end_s": "1.5"},
            ]
            write_requests(d / "requests.csv", reqs)
            r = check.finalize_row(check.analyze_run("r", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertEqual(r["partition_valid"], False,
                             "duplicate terminal + missing write must not cancel out")
            self.assertGreater(int(r["trigger_duplicate_write_count"]), 0)
            self.assertGreater(int(r["trigger_multi_terminal_count"]), 0)
            self.assertGreater(int(r["trigger_missing_write_count"]), 0)

    def test_p48_no_successful_request_is_not_pass(self):
        """A run where every trigger failed must not report a VLM P95 or a passing criterion."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_telemetry(d / "telemetry.csv")
            reqs = [
                {"run_id": "r", "trigger_id": 1, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": ""},
                {"run_id": "r", "trigger_id": 1, "stage": "vlm_failed", "ts_mono_ms": 2, "end_to_end_s": "5.0"},
                {"run_id": "r", "trigger_id": 2, "stage": "written", "ts_mono_ms": 3, "end_to_end_s": ""},
                {"run_id": "r", "trigger_id": 2, "stage": "vlm_failed", "ts_mono_ms": 4, "end_to_end_s": "6.0"},
            ]
            write_requests(d / "requests.csv", reqs)
            r = check.finalize_row(check.analyze_run("r", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertEqual(r["trigger_success_count"], 0)
            self.assertEqual(r["vlm_e2e_p95_s"], "N/A",
                             "no successful request means no successful-request P95")
            self.assertNotEqual(r["criteria_vlm_p95_le_3s"], True)

    def test_p48_retry_double_accounting_detected(self):
        """The same (run_id, trigger_id, stage, attempt_id) twice must be flagged, not netted out."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_frames(d / "frames.csv", make_normal_rows())
            write_telemetry(d / "telemetry.csv")
            reqs = [
                {"run_id": "r", "trigger_id": 7, "stage": "written", "ts_mono_ms": 1, "end_to_end_s": "", "attempt_id": ""},
                {"run_id": "r", "trigger_id": 7, "stage": "http_sent", "ts_mono_ms": 2, "end_to_end_s": "", "attempt_id": "1"},
                {"run_id": "r", "trigger_id": 7, "stage": "attempt_failed", "ts_mono_ms": 3, "end_to_end_s": "", "attempt_id": "1"},
                # duplicated stage for the SAME attempt id -> double accounting
                {"run_id": "r", "trigger_id": 7, "stage": "attempt_failed", "ts_mono_ms": 4, "end_to_end_s": "", "attempt_id": "1"},
                {"run_id": "r", "trigger_id": 7, "stage": "http_sent", "ts_mono_ms": 5, "end_to_end_s": "", "attempt_id": "2"},
                {"run_id": "r", "trigger_id": 7, "stage": "vlm_succeeded", "ts_mono_ms": 6, "end_to_end_s": "2.2", "attempt_id": "2"},
                {"run_id": "r", "trigger_id": 7, "stage": "evidence_written", "ts_mono_ms": 7, "end_to_end_s": "2.2", "attempt_id": "2"},
            ]
            write_requests(d / "requests.csv", reqs,
                           fieldnames=["run_id", "trigger_id", "stage", "ts_mono_ms", "replaced_by",
                                       "end_to_end_s", "attempt_id"])
            r = check.finalize_row(check.analyze_run("r", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            self.assertGreater(int(r["trigger_duplicate_stage_count"]), 0,
                               "duplicated (trigger, stage, attempt) must be counted")
            self.assertEqual(r["partition_valid"], False)
            self.assertEqual(int(r["retry_trigger_count"]), 1)
            self.assertEqual(int(r["retry_recovered_count"]), 1)

    def test_p48_29_31_distribution_reported(self):
        """29/30/31 per-second distribution must be exposed for the pacing diagnosis."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows = make_normal_rows(n_steady=91)
            # Force an alternating 29/31 pattern by nudging one frame per second across a boundary.
            step = 1000.0 / 30.0
            base = rows[30]["wall_ts_ms"]
            for i, r in enumerate(rows[30:]):
                r["wall_ts_ms"] = base + i * step
            # push every 30th frame 40 ms later so that its second loses one frame
            for k in range(1, 4):
                idx = 30 + 30 * k - 1
                if idx < len(rows):
                    rows[idx]["wall_ts_ms"] += 40.0
            write_frames(d / "frames.csv", rows)
            write_telemetry(d / "telemetry.csv")
            r = check.finalize_row(check.analyze_run("r", d), "diagnostic", "UNVERIFIED_DIAGNOSTIC", "")
            for key in ("sec_count_eq29", "sec_count_eq30", "sec_count_eq31"):
                self.assertIn(key, r, f"missing per-second distribution field: {key}")
            self.assertGreater(int(r["sec_count_eq29"]) + int(r["sec_count_eq31"]), 0,
                               "the injected boundary nudges must show up as 29/31 seconds")


if __name__ == "__main__":
    unittest.main(verbosity=2)
