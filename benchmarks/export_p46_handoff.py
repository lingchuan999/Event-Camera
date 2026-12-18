#!/usr/bin/env python3
"""Phase 4.6 A6: Build immutable atomic handoff package in ~/EventCamera-P46-fd72399/ag/export/<run_id>/
with manifest.json, per-run frames.csv/requests.csv/summary.json, tracking.csv, detection.csv, vlm.csv,
SHA256SUMS, and final atomic READY marker.
"""
import argparse
import csv
import datetime
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_run_subdir(src_dir: Path, dst_dir: Path) -> Dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    # 1. summary.json
    sum_p = src_dir / "soak_summary.json"
    if sum_p.is_file():
        shutil.copy2(sum_p, dst_dir / "summary.json")
    # 2. frames.csv (selected columns from trace.csv)
    tr_p = src_dir / "trace.csv"
    if tr_p.is_file():
        cols = ["frame_idx", "wall_ts_ms", "event_ms", "det_action", "det_total_ms", "raw_events", "filtered_events", "roi_infers"]
        with open(tr_p, encoding="utf-8") as fin, open(dst_dir / "frames.csv", "w", newline="", encoding="utf-8") as fout:
            r = csv.DictReader(fin)
            w = csv.DictWriter(fout, fieldnames=cols)
            w.writeheader()
            for row in r:
                w.writerow({c: row.get(c, "") for c in cols})
    # 3. requests.csv (desensitized per-request accounting from trigger_accounting.jsonl + alerts.jsonl)
    acct_p = src_dir / "run" / "trigger_accounting.jsonl"
    alerts_p = src_dir / "logs" / "alerts.jsonl"
    e2e_map = {}
    if alerts_p.is_file():
        for ln in alerts_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                a = json.loads(ln)
                e2e_map[(str(a.get("run_id", "")), int(a.get("id", 0)))] = a.get("end_to_end_s", "")
    if acct_p.is_file():
        with open(dst_dir / "requests.csv", "w", newline="", encoding="utf-8") as fout:
            w = csv.DictWriter(fout, fieldnames=["run_id", "trigger_id", "stage", "ts_mono_ms", "replaced_by", "end_to_end_s"])
            w.writeheader()
            for ln in acct_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                k = (str(r.get("run_id", "")), int(r.get("trigger_id", 0)))
                w.writerow({
                    "run_id": k[0],
                    "trigger_id": k[1],
                    "stage": r.get("stage", ""),
                    "ts_mono_ms": r.get("ts_mono_ms", ""),
                    "replaced_by": r.get("replaced_by", ""),
                    "end_to_end_s": e2e_map.get(k, "") if r.get("stage") in ("vlm_succeeded", "vlm_failed", "evidence_written") else "",
                })
    return {"subdir": dst_dir.name, "has_summary": (dst_dir / "summary.json").exists(), "has_frames": (dst_dir / "frames.csv").exists(), "has_requests": (dst_dir / "requests.csv").exists()}


def export_tables(p46_dir: Path, export_root: Path):
    # tracking.csv from A2 frozen tracking
    a2_p = p46_dir / "a2_frozen_tracking/a2_frozen_tracking_summary.json"
    if a2_p.is_file():
        recs = json.loads(a2_p.read_text(encoding="utf-8")).get("records", [])
        if recs:
            cols = ["sequence", "config", "tracker_mode", "high_conf", "low_conf", "max_pred_age", "frozen_dets_sha256", "recall_pct", "mota_pct", "idf1_pct", "hota_pct", "id_switch", "track_mean_ms", "track_p95_ms"]
            with open(export_root / "tracking.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in recs:
                    w.writerow({c: r.get(c, "") for c in cols})

    # detection.csv from A3 detection
    a3_p = p46_dir / "a3_detection/a3_detection_summary.json"
    if a3_p.is_file():
        recs = json.loads(a3_p.read_text(encoding="utf-8")).get("records", [])
        if recs:
            cols = ["label", "sequence", "engine", "conf", "roi_zoom", "total_frames", "full_infers", "roi_infers", "fps", "det_total_p95_ms", "det_per_frame_mean_ms", "power_w_mean", "ram_max_mib", "recall_pct", "precision_pct", "mAP50_pct", "mAP50_95_pct", "mota_pct", "idf1_pct", "hota_pct", "id_switch"]
            with open(export_root / "detection.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in recs:
                    w.writerow({c: r.get(c, "") for c in cols})

    # vlm.csv from A4 controlled 175/208/275
    a4_p = p46_dir / "a4_vlm/a4_vlm_ctrl_175_208_275.json"
    if a4_p.is_file():
        frames = json.loads(a4_p.read_text(encoding="utf-8")).get("frames", {})
        cols = ["src_frame", "condition", "prompt_provenance", "request_body_sha256", "rep", "level", "finish_reason", "completion_tokens", "latency_ms"]
        with open(export_root / "vlm.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for sf, fv in frames.items():
                for cname, cv in fv.get("conditions", {}).items():
                    for idx, rep in enumerate(cv.get("reps", []), start=1):
                        w.writerow({
                            "src_frame": sf,
                            "condition": cname,
                            "prompt_provenance": cv.get("prompt_provenance", ""),
                            "request_body_sha256": cv.get("request_body_sha256", ""),
                            "rep": idx,
                            "level": rep.get("level", ""),
                            "finish_reason": rep.get("finish_reason", ""),
                            "completion_tokens": rep.get("completion_tokens", ""),
                            "latency_ms": rep.get("latency_ms", ""),
                        })


def finalize_package(export_root: Path, run_id: str, base_sha: str, candidate_sha: str, subdirs: List[Dict[str, Any]]):
    files_rel = sorted(
        str(p.relative_to(export_root))
        for p in export_root.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "READY", "manifest.json")
    )
    manifest = {
        "run_id": run_id,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_sha": base_sha,
        "candidate_sha": candidate_sha,
        "units": {"time": "ms/s", "fps": "frames_per_second", "memory": "MiB", "power": "W"},
        "source_pace_primary_definition": {
            "warmup_excluded_frames": 30,
            "zero_point": "frame_31_completion_wall_ts_ms",
            "bucket_interval": "[k, k+1) left-closed right-open, missing seconds filled with 0, trailing incomplete second excluded",
            "fps_formula": "(N - 1) / (t_last - t_first)",
            "percentile_definition": "numpy.percentile linear interpolation",
        },
        "runs": subdirs,
        "files": files_rel,
    }
    (export_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute SHA256SUMS over every file except SHA256SUMS and READY
    all_files = sorted(
        p for p in export_root.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "READY")
    )
    lines = [f"{sha256_file(p)}  {p.relative_to(export_root)}" for p in all_files]
    (export_root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Atomic READY marker last
    tmp = export_root / ".READY.tmp"
    tmp.write_text(json.dumps({"run_id": run_id, "ready_utc": manifest["created_utc"], "file_count": len(all_files)}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(export_root / "READY")
    print(f"[A6-READY] Exported {len(all_files)} files to {export_root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p46-dir", required=True)
    ap.add_argument("--a5-dir", required=True)
    ap.add_argument("--export-root", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--base-sha", default="fd72399d87fe1892b54bbe39b02877d45bf0823a")
    ap.add_argument("--candidate-sha", required=True)
    args = ap.parse_args()

    exp = Path(args.export_root)
    exp.mkdir(parents=True, exist_ok=True)
    a5 = Path(args.a5_dir)
    subdirs = []
    for name, src in (
        ("short_60s", a5 / "short_60s"),
        ("source_rep1", a5 / "source_5m_x3/rep1"),
        ("source_rep2", a5 / "source_5m_x3/rep2"),
        ("source_rep3", a5 / "source_5m_x3/rep3"),
    ):
        if src.is_dir():
            subdirs.append(export_run_subdir(src, exp / name))
    export_tables(Path(args.p46_dir), exp)
    finalize_package(exp, args.run_id, args.base_sha, args.candidate_sha, subdirs)


if __name__ == "__main__":
    main()
