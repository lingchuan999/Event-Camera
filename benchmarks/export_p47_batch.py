#!/usr/bin/env python3
"""Phase 4.7 batch exporter (v2) for handoff batches.

Manifest fixes vs v1:
- uses full 40-hex `base_sha` and `candidate_sha` (candidate must equal every exported run's
  runtime_manifest.json git_commit; git_dirty must be false), never short SHA or base_ref_sha/code_sha;
- records exporter_version and exporter_sha256 separately from candidate code;
- records optional `supersedes` run_id;
- writes relative-path SHA256SUMS over every file except SHA256SUMS/READY and atomically renames READY.
Refuses to overwrite an existing batch directory.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

HEX40 = re.compile(r"^[0-9a-f]{40}$")
BASE_SHA_DEFAULT = "3e80f692934cafaa744d3e4f751cfdfe14bb6b82"
EXPORTER_VERSION = "p47-export-v2"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_tegrastats_csv(stats_log: Path, out_csv: Path):
    cols = ["sample_idx", "ram_mib", "swap_mib", "power_w", "cpu_temp_c", "gpu_temp_c"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=cols)
        w.writeheader()
        if not stats_log.is_file():
            return
        with open(stats_log, encoding="utf-8", errors="ignore") as fin:
            for idx, ln in enumerate(fin):
                m_ram = re.search(r"RAM (\d+)/", ln)
                m_swp = re.search(r"SWAP (\d+)/", ln)
                m_pwr = re.search(r"VDD_IN (\d+)mW", ln)
                m_cpu = re.search(r"cpu@([\d.]+)C", ln)
                m_gpu = re.search(r"gpu@([\d.]+)C", ln)
                if m_ram or m_pwr:
                    w.writerow({
                        "sample_idx": idx,
                        "ram_mib": m_ram.group(1) if m_ram else "N/A",
                        "swap_mib": m_swp.group(1) if m_swp else "N/A",
                        "power_w": round(float(m_pwr.group(1)) / 1000.0, 3) if m_pwr else "N/A",
                        "cpu_temp_c": m_cpu.group(1) if m_cpu else "N/A",
                        "gpu_temp_c": m_gpu.group(1) if m_gpu else "N/A",
                    })


def export_soak_subdir(src_dir: Path, dst_dir: Path, source_fps: float = 30.0, compress_frames: bool = False, candidate_sha: str = "") -> Dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if (src_dir / "soak_summary.json").is_file():
        shutil.copy2(src_dir / "soak_summary.json", dst_dir / "summary.json")
    rm_src = src_dir / "runtime_manifest.json"
    if rm_src.is_file():
        if candidate_sha:
            rjm = json.loads(rm_src.read_text(encoding="utf-8"))
            gc = str(rjm.get("git_commit", ""))
            if gc != candidate_sha:
                raise SystemExit(f"[EXPORT-REFUSED] {src_dir}: runtime_manifest git_commit={gc!r} != candidate_sha={candidate_sha!r} (mixed version)")
            if rjm.get("git_dirty") is True:
                raise SystemExit(f"[EXPORT-REFUSED] {src_dir}: runtime_manifest git_dirty=true")
        shutil.copy2(rm_src, dst_dir / "runtime_manifest.json")
    elif candidate_sha:
        raise SystemExit(f"[EXPORT-REFUSED] {src_dir}: runtime_manifest.json missing; cannot verify candidate_sha")

    tr_p = src_dir / "trace.csv"
    if tr_p.is_file():
        cols = [
            "frame_idx", "wall_ts_ms", "frame_total_ms", "event_ms",
            "candidate_events", "raw_events", "filtered_events",
            "det_action", "det_total_ms", "full_infers", "roi_infers", "cum_lag_ms",
        ]
        out_f = dst_dir / ("frames.csv.gz" if compress_frames else "frames.csv")
        opener = (lambda p: gzip.open(p, "wt", newline="", encoding="utf-8")) if compress_frames else (lambda p: open(p, "w", newline="", encoding="utf-8"))
        with open(tr_p, encoding="utf-8") as fin, opener(out_f) as fout:
            r = csv.DictReader(fin)
            w = csv.DictWriter(fout, fieldnames=cols)
            w.writeheader()
            w30 = None
            for idx, row in enumerate(r):
                wt = float(row.get("wall_ts_ms", 0.0))
                if idx == 30:
                    w30 = wt
                lag = round((wt - w30) - ((idx - 30) * (1000.0 / source_fps)), 3) if (w30 is not None and idx >= 30) else "N/A"
                act = row.get("det_action", "")
                full_i = 1 if act in ("MOTION", "CRUISE", "ALWAYS") else 0
                w.writerow({
                    "frame_idx": row.get("frame_idx", ""),
                    "wall_ts_ms": row.get("wall_ts_ms", ""),
                    "frame_total_ms": row.get("frame_total_ms", ""),
                    "event_ms": row.get("event_ms", ""),
                    "candidate_events": row.get("candidate_events", ""),
                    "raw_events": row.get("raw_events", ""),
                    "filtered_events": row.get("filtered_events", ""),
                    "det_action": act,
                    "det_total_ms": row.get("det_total_ms", ""),
                    "full_infers": full_i,
                    "roi_infers": row.get("roi_infers", "0"),
                    "cum_lag_ms": lag,
                })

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

    export_tegrastats_csv(src_dir / "stats.log", dst_dir / "telemetry.csv")
    return {"subdir": dst_dir.name, "compressed_frames": compress_frames}


def check_runtime_manifest(run_dir: Path, candidate_sha: str):
    rm = run_dir / "runtime_manifest.json"
    if not rm.is_file():
        raise SystemExit(f"[EXPORT-REFUSED] {run_dir}: runtime_manifest.json missing; cannot verify candidate_sha")
    rjm = json.loads(rm.read_text(encoding="utf-8"))
    gc = str(rjm.get("git_commit", ""))
    if gc != candidate_sha:
        raise SystemExit(f"[EXPORT-REFUSED] {run_dir}: runtime_manifest git_commit={gc!r} != candidate_sha={candidate_sha!r} (mixed version)")
    if rjm.get("git_dirty") is True:
        raise SystemExit(f"[EXPORT-REFUSED] {run_dir}: runtime_manifest git_dirty=true")


def finalize_batch(batch_dir: Path, batch_type: str, run_id: str, base_sha: str, candidate_sha: str, meta_extra: Dict[str, Any], supersedes: str = ""):
    files_rel = sorted(
        str(p.relative_to(batch_dir))
        for p in batch_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "READY", "manifest.json")
    )
    manifest = {
        "batch": batch_type,
        "run_id": run_id,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_sha": base_sha,
        "candidate_sha": candidate_sha,
        "exporter_version": EXPORTER_VERSION,
        "exporter_sha256": sha256_file(Path(__file__).resolve()),
        "files": files_rel,
        **meta_extra,
    }
    if supersedes:
        manifest["supersedes"] = supersedes
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    all_files = sorted(
        p for p in batch_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "READY")
    )
    lines = [f"{sha256_file(p)}  {p.relative_to(batch_dir)}" for p in all_files]
    (batch_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tmp = batch_dir / ".READY.tmp"
    tmp.write_text(json.dumps({"batch": batch_type, "run_id": run_id, "file_count": len(all_files), "ready_utc": manifest["created_utc"], "base_sha": base_sha, "candidate_sha": candidate_sha}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(batch_dir / "READY")
    print(f"[P47-READY] {batch_dir} ({len(all_files)} files)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, choices=["lab", "short", "long", "status"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--base-sha", default=BASE_SHA_DEFAULT)
    ap.add_argument("--candidate-sha", required=True, help="full 40-hex commit that produced the experiments")
    ap.add_argument("--supersedes", default="", help="run_id of the batch this corrected batch supersedes")
    ap.add_argument("--out-root", default=str(Path.home() / "EventCamera-P47-3e80f69" / "ag"))
    ap.add_argument("--src", default="", help="Source directory for lab/short/long")
    ap.add_argument("--status-json", default="", help="Status payload JSON for status batch")
    ap.add_argument("--compress", action="store_true")
    args = ap.parse_args()

    if not HEX40.fullmatch(args.base_sha or ""):
        raise SystemExit("[EXPORT-REFUSED] --base-sha must be full 40-hex")
    if not HEX40.fullmatch(args.candidate_sha or ""):
        raise SystemExit("[EXPORT-REFUSED] --candidate-sha must be full 40-hex (no short SHA)")
    if args.supersedes and args.supersedes == args.run_id:
        raise SystemExit("[EXPORT-REFUSED] --supersedes must differ from --run-id")

    # Pre-validate candidate version against raw run manifests before creating target dir
    if args.batch == "short":
        _src = Path(args.src)
        for _name, _sub in (("short_60s", "short_60s"), ("source_rep1", "source_5m_x3/rep1"), ("source_rep2", "source_5m_x3/rep2"), ("source_rep3", "source_5m_x3/rep3")):
            if (_src / _sub).is_dir():
                check_runtime_manifest(_src / _sub, args.candidate_sha)
    elif args.batch == "long":
        check_runtime_manifest(Path(args.src), args.candidate_sha)

    root = Path(args.out_root) / args.batch / args.run_id
    if root.exists():
        raise SystemExit(f"[EXPORT-REFUSED] target already exists, refusing to overwrite: {root}")
    root.mkdir(parents=True)
    extra: Dict[str, Any] = {}

    if args.batch == "lab":
        src = Path(args.src)
        for rel in ("a1/live_replay_diff.csv", "a1/tracking.csv", "a1/a1_summary.json", "a2/detection.csv", "a2/vlm.csv", "a2/a2_summary.json"):
            p = src / rel
            if p.is_file():
                shutil.copy2(p, root / p.name)
        extra["note"] = "A1 live vs replay equivalence (with color_bgr) + A2 ROI cap 0/1/2 + ONNX 800 check + JPEG-reencoded VLM regression."
    elif args.batch == "short":
        src = Path(args.src)
        runs = []
        for name, sub in (("short_60s", "short_60s"), ("source_rep1", "source_5m_x3/rep1"), ("source_rep2", "source_5m_x3/rep2"), ("source_rep3", "source_5m_x3/rep3")):
            if (src / sub).is_dir():
                runs.append(export_soak_subdir(src / sub, root / name, compress_frames=args.compress, candidate_sha=args.candidate_sha))
        if not runs:
            raise SystemExit(f"[EXPORT-REFUSED] no run subdirs found under {src}")
        extra["runs"] = runs
    elif args.batch == "long":
        src = Path(args.src)
        extra["runs"] = [export_soak_subdir(src, root / src.name, compress_frames=True, candidate_sha=args.candidate_sha)]
    elif args.batch == "status":
        data = json.loads(Path(args.status_json).read_text(encoding="utf-8"))
        (root / "status.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        extra["status_summary"] = data

    finalize_batch(root, args.batch, args.run_id, args.base_sha, args.candidate_sha, extra, supersedes=args.supersedes)


if __name__ == "__main__":
    main()
