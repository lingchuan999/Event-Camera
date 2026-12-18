#!/usr/bin/env python3
"""Phase 4.8 E: mixed-resolution visual detection experiment (640 baseline vs every-Nth 960).

Reuses the Phase 4.7 A2 lab data manifest, class set, thresholds and evaluators
(evaluate_yolo / evaluate_tracking / evaluate_p45_trk_det / evaluate_phase2_abcde).
The frozen small-object definition is the A2 one: GT box height in
  tiny_<32px | small_32_64px | med_64_128px | large_>128px, IoU >= 0.5.
"Small-object aggregate" for the promotion rule = tiny_<32px + small_32_64px pooled TP/GT.

Candidates (only the mixed-resolution period changes; everything else is held fixed):
  R1_baseline     : 640 only (Phase 4.7 default, roi_cap=0)
  H10_every10     : every 10th full detection uses the 960 engine
  H5_every5       : every 5th full detection uses the 960 engine

Sequences: MOT17-02 / MOT17-04 / MOT17-09 and KITTI-0000, paired per sequence.
Timing-only repeats reuse the same video and never add accuracy samples.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_p45_trk_det import size_stratified_recall  # noqa: E402
from evaluate_phase2_abcde import compute_hota  # noqa: E402
from evaluate_pipeline import parse_tegrastats_line  # noqa: E402
from evaluate_tracking import evaluate_clear_mot_and_idf1  # noqa: E402
from evaluate_yolo import (  # noqa: E402
    evaluate_detection_metrics,
    load_dets,
    load_kitti_gt,
    load_mot17_gt,
)

SMALL_BUCKETS = ("tiny_<32px", "small_32_64px")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pooled_small_recall(strat: Dict[str, Any]) -> Dict[str, Any]:
    tp = sum(int(strat[b]["tp"]) for b in SMALL_BUCKETS)
    gt = sum(int(strat[b]["gt"]) for b in SMALL_BUCKETS)
    return {"tp": tp, "gt": gt, "recall_pct": round(100.0 * tp / gt, 2) if gt else None}


def pct_linear(vals: List[float], q: float) -> Optional[float]:
    a = sorted(v for v in vals if v is not None)
    if not a:
        return None
    if len(a) == 1:
        return a[0]
    idx = (len(a) - 1) * q / 100.0
    lo, hi = int(idx // 1), min(len(a) - 1, int(idx // 1) + 1)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (idx - lo)


def run_trial(label: str, seq: dict, engine: str, engine_hi: str, hi_every: int,
              out_dir: Path, timing_repeat: bool = False) -> Dict[str, Any]:
    tag = f"{label}__{seq['name']}" + ("__timing_repeat" if timing_repeat else "")
    with tempfile.TemporaryDirectory(prefix="p48-e-") as td:
        tp = Path(td)
        tr = tp / "trace.csv"
        dt = tp / "dets.csv"
        ts = tp / "tegra.log"
        tf = open(ts, "w")
        tp_proc = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tf, stderr=subprocess.STDOUT)
        cmd = [
            "build/event_sim",
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", "unlimited",
            "--schedule", "adaptive",
            "--tracker-mode", "kalman",
            "--baf-mode", "adaptive",
            "--engine", engine,
            "--conf", "0.35",
            "--nms-thresh", "0.45",
            "--roi-max-per-frame", "0",
            "--roi-interval", "1",
            "--cuda", "--no-export", "--port", "18098",
            "--trace-csv", str(tr),
            "--dump-dets", str(dt),
        ]
        if hi_every > 0:
            cmd += ["--engine-hi", engine_hi, "--hi-every", str(hi_every)]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_s = time.monotonic() - t0
        tp_proc.terminate()
        try:
            tp_proc.wait(3)
        except Exception:
            tp_proc.kill()
        tf.close()
        if proc.returncode != 0:
            return {
                "label": label, "sequence": seq["name"], "hi_every": hi_every,
                "timing_repeat": timing_repeat, "status": "ERROR",
                "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-800:] if proc.stderr else "",
            }

        rows = list(csv.DictReader(open(tr, encoding="utf-8")))
        inf_rows = [r for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        det_ms_all = [float(r["det_total_ms"]) for r in inf_rows if float(r["det_total_ms"] or 0) > 0]
        hi_flags = [int(r.get("hi_infers", 0) or 0) for r in rows]
        hi_ms = [float(r.get("hi_det_ms", 0) or 0) for r in rows if int(r.get("hi_infers", 0) or 0) > 0]
        lo_ms = [float(r["det_total_ms"]) for r in inf_rows
                 if int(r.get("hi_infers", 0) or 0) == 0 and float(r["det_total_ms"] or 0) > 0]
        frame_ms = [float(r["frame_total_ms"]) for r in rows]
        hw = [p for ln in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(ln))]

        # Persist raw per-frame evidence for this trial (trace is small; dets can be large).
        keep = out_dir / "raw"
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f"{tag}__trace.csv").write_bytes(tr.read_bytes())

        res: Dict[str, Any] = {
            "label": label, "sequence": seq["name"], "hi_every": hi_every,
            "timing_repeat": timing_repeat, "status": "OK",
            "engine": engine, "engine_hi": engine_hi if hi_every > 0 else "",
            "total_frames": len(rows),
            "full_infers": len(inf_rows),
            "hi_infers": sum(hi_flags),
            "hi_call_ratio": round(sum(hi_flags) / len(inf_rows), 4) if inf_rows else None,
            "skipped_detection_frames": len(rows) - len(inf_rows),
            "skip_rate": round((len(rows) - len(inf_rows)) / len(rows), 4) if rows else None,
            "elapsed_s": round(elapsed_s, 3),
            "fps": round(len(rows) / max(1e-6, elapsed_s), 2),
            "det_p50_ms": round(pct_linear(det_ms_all, 50), 3) if det_ms_all else None,
            "det_p95_ms": round(pct_linear(det_ms_all, 95), 3) if det_ms_all else None,
            "det_max_ms": round(max(det_ms_all), 3) if det_ms_all else None,
            "mixed_det_p95_ms": round(pct_linear(det_ms_all, 95), 3) if det_ms_all else None,
            "hi_path_p95_ms": round(pct_linear(hi_ms, 95), 3) if hi_ms else None,
            "hi_path_n": len(hi_ms),
            "lo_path_p95_ms": round(pct_linear(lo_ms, 95), 3) if lo_ms else None,
            "lo_path_n": len(lo_ms),
            "frame_total_p95_ms": round(pct_linear(frame_ms, 95), 3) if frame_ms else None,
            "frame_interval_p95_ms": round(pct_linear([b - a for a, b in zip(frame_ms, frame_ms[1:])], 95), 3),
            "ram_max_mib": round(float(np.max([x["ram_mib"] for x in hw if "ram_mib" in x])), 1) if hw else None,
            "power_w_mean": round(float(np.mean([x["power_w"] for x in hw if "power_w" in x])), 2) if hw else None,
        }

        if not timing_repeat:
            det_acc = evaluate_detection_metrics(dt, seq, only_new_infer=False)
            is_kitti = seq.get("dataset") == "public_kitti"
            if is_kitti:
                gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
            else:
                gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
            dets_f = load_dets(dt, {"person"}, only_new_infer=False)
            cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, "person", 0.5)
            ht = compute_hota(dets_f, gt_f, ign_f, "person")
            strat = size_stratified_recall(dets_f, gt_f, "person", 0.5)
            res.update({
                "gt_loader": "load_kitti_gt" if is_kitti else "load_mot17_gt",
                "recall_pct": round(det_acc["recall"] * 100.0, 2) if det_acc else None,
                "precision_pct": round(det_acc["precision"] * 100.0, 2) if det_acc else None,
                "mAP50_pct": round(det_acc["mAP_50"] * 100.0, 2) if det_acc else None,
                "mAP50_95_pct": round(det_acc["mAP_50_95"] * 100.0, 2) if det_acc else None,
                "mota_pct": round(cm["mota"] * 100.0, 2) if cm else None,
                "idf1_pct": round(cm["idf1"] * 100.0, 2) if cm else None,
                "hota_pct": round(ht["hota"] * 100.0, 2) if ht else None,
                "id_switch": int(cm["id_switch"]) if cm else None,
                "tracking_status": "OK" if cm else "N/A: no person GT for this sequence",
                "size_stratified": strat,
                "small_aggregate": pooled_small_recall(strat),
            })
        return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--engine", default="models/yolo11n_fp16.engine")
    ap.add_argument("--engine-hi", default="models/yolo11n_960_fp16.engine")
    ap.add_argument("--sequences", default="MOT17-02-FRCNN,MOT17-04-FRCNN,MOT17-09-FRCNN,KITTI-0000")
    ap.add_argument("--timing-repeats", type=int, default=1,
                    help="Extra timing-only repeats per (candidate, sequence); never adds accuracy samples")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}
    wanted = [s.strip() for s in args.sequences.split(",") if s.strip()]
    missing = [n for n in wanted if n not in smap]
    if missing:
        raise SystemExit(f"sequences not in manifest: {missing}")
    seqs = [smap[n] for n in wanted]

    eng = Path(args.engine)
    eng_hi = Path(args.engine_hi)
    env = {
        "engine": str(eng), "engine_sha256": sha256_file(eng) if eng.is_file() else None,
        "engine_hi": str(eng_hi), "engine_hi_sha256": sha256_file(eng_hi) if eng_hi.is_file() else None,
        "engine_hi_exists": eng_hi.is_file(),
        "sequences": wanted,
        "frozen_small_object_definition": "GT box height buckets tiny_<32px / small_32_64px / med_64_128px / large_>128px, IoU>=0.5; aggregate = tiny+small pooled TP/GT",
        "roi_cap": 0, "conf": 0.35, "nms": 0.45, "schedule": "adaptive", "tracker": "kalman",
    }
    if not eng_hi.is_file():
        env["status"] = "BLOCKED: high-resolution engine missing"
        (out_dir / "e_summary.json").write_text(json.dumps({"env": env, "trials": []}, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[E] BLOCKED: 960 engine missing")
        return 3
    (out_dir / "e_env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

    candidates = [
        ("R1_baseline", 0),
        ("H10_every10", 10),
        ("H5_every5", 5),
    ]
    trials: List[Dict[str, Any]] = []
    for label, hi_every in candidates:
        for seq in seqs:
            r = run_trial(label, seq, args.engine, args.engine_hi, hi_every, out_dir)
            trials.append(r)
            print(f"[E] {label:14s} {seq['name']:16s} frames={r.get('total_frames')} "
                  f"full={r.get('full_infers')} hi={r.get('hi_infers')} "
                  f"detP95={r.get('det_p95_ms')} hiP95={r.get('hi_path_p95_ms')} "
                  f"rec={r.get('recall_pct')} idf1={r.get('idf1_pct')} "
                  f"small={r.get('small_aggregate', {}).get('recall_pct')} status={r['status']}", flush=True)
            for _ in range(max(0, args.timing_repeats)):
                rr = run_trial(label, seq, args.engine, args.engine_hi, hi_every, out_dir, timing_repeat=True)
                trials.append(rr)
                print(f"[E-REPEAT] {label:14s} {seq['name']:16s} detP95={rr.get('det_p95_ms')} "
                      f"hiP95={rr.get('hi_path_p95_ms')} hiN={rr.get('hi_path_n')}", flush=True)

    with open(out_dir / "e_trials.csv", "w", newline="", encoding="utf-8") as f:
        keys: List[str] = []
        for t in trials:
            for k in t:
                if k not in keys and k not in ("size_stratified", "small_aggregate", "stderr_tail"):
                    keys.append(k)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for t in trials:
            w.writerow({k: (json.dumps(t[k], ensure_ascii=False) if isinstance(t.get(k), (dict, list)) else t.get(k, ""))
                        for k in keys})
    (out_dir / "e_summary.json").write_text(
        json.dumps({"env": env, "trials": trials}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
