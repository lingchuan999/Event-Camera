#!/usr/bin/env python3
"""
Phase 2 P2.1 Model Upgrade Experiment on Jetson Orin Nano Super:
Compares YOLOv8n 640 FP16 (baseline), YOLOv8n 960 FP16, YOLOv8s 640 FP16,
and YOLO11n 640 FP16 (when ONNX weights are available) on MOT17-02-FRCNN
(300 frames) for accuracy, small-target recall, latency, RAM, and power.
"""

import argparse
import csv
import json
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from evaluate_yolo import evaluate_detection_metrics
from evaluate_pipeline import parse_tegrastats_line, pct_stats


CANDIDATE_MODELS = [
    {
        "name": "YOLOv8n-640-FP16",
        "onnx": "models/yolov8n.onnx",
        "engine": "models/yolov8n_fp16.engine",
        "urls": [],
        "trtexec_args": ["--fp16", "--memPoolSize=workspace:1024MiB"],
    },
    {
        "name": "YOLOv8s-640-FP16",
        "onnx": "models/yolov8s.onnx",
        "engine": "models/yolov8s_fp16.engine",
        "urls": [
            "https://hf-mirror.com/Kalray/yolov8/resolve/main/yolov8s.onnx",
            "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8s.onnx",
        ],
        "trtexec_args": ["--fp16", "--memPoolSize=workspace:1024MiB"],
    },
]


def ensure_engine(spec: dict, root: Path) -> bool:
    eng = root / spec["engine"]
    if eng.is_file() and eng.stat().st_size > 1024 * 1024:
        return True
    onnx = root / spec["onnx"]
    if not onnx.is_file():
        for url in spec["urls"]:
            try:
                print(f"[MODEL] Downloading {spec['name']} from {url}...", flush=True)
                subprocess.run(["curl", "-fSL", "--max-time", "90", url, "-o", str(onnx)], check=True)
                if onnx.is_file() and onnx.stat().st_size > 1024 * 1024:
                    break
            except Exception as e:
                print(f"[WARN] Download failed ({url}): {e}", flush=True)
    if not onnx.is_file() or onnx.stat().st_size < 1024 * 1024:
        return False
    print(f"[MODEL] Building TensorRT FP16 engine {eng}...", flush=True)
    cmd = [
        "/usr/src/tensorrt/bin/trtexec",
        f"--onnx={onnx}",
        f"--saveEngine={eng}",
        "--warmUp=100",
        "--iterations=20",
    ] + spec["trtexec_args"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and eng.is_file()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--out", default="results/phase2/model_upgrade.json")
    args = parser.parse_args()

    root = Path.cwd()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in manifest["sequences"]}
    seq = dict(smap["MOT17-02-FRCNN"])
    seq["frames"] = min(300, seq["frames"])

    results = []
    for spec in CANDIDATE_MODELS:
        ok = ensure_engine(spec, root)
        if not ok:
            results.append({"name": spec["name"], "status": "unavailable"})
            continue

        with tempfile.TemporaryDirectory(prefix="mdl-") as tmp:
            td = Path(tmp)
            tr = td / "tr.csv"
            dt = td / "dets.csv"
            ts = td / "ts.log"
            tf = open(ts, "w")
            tp = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tf, stderr=subprocess.STDOUT)
            cmd = [
                args.bin,
                "--img-dir", seq["img_dir"],
                "--source-fps", str(seq["fps"]),
                "--pace", "unlimited",
                "--schedule", "always",
                "--engine", str(root / spec["engine"]),
                "--cuda",
                "--warmup", "20",
                "--max-frames", str(seq["frames"]),
                "--no-export",
                "--port", "0",
                "--trace-csv", str(tr),
                "--dump-dets", str(dt),
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            tp.terminate()
            try:
                tp.wait(3)
            except subprocess.TimeoutExpired:
                tp.kill()
            tf.close()

            rows = list(csv.DictReader(open(tr)))
            det_ms = [float(r["det_total_ms"]) for r in rows]
            hw = [p for line in ts.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(line))]
            acc = evaluate_detection_metrics(dt, seq, only_new_infer=False)

            rec = {
                "name": spec["name"],
                "status": "measured",
                "engine_bytes": (root / spec["engine"]).stat().st_size,
                "frames": len(rows),
                "detect_total_ms": pct_stats(det_ms),
                "ram_mib": pct_stats([x["ram_mib"] for x in hw if "ram_mib" in x]),
                "power_w": pct_stats([x["power_w"] for x in hw if "power_w" in x]),
                "accuracy": acc,
            }
            results.append(rec)
            print(
                f"[MODEL] {spec['name']:18s} | detP95={rec['detect_total_ms']['p95']:.2f}ms "
                f"P={acc['precision']*100:.1f}% R={acc['recall']*100:.1f}% mAP50={acc['mAP_50']*100:.1f}% "
                f"ramMax={rec['ram_mib']['max']:.0f}MiB pwr={rec['power_w']['mean']:.2f}W",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"models": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved model upgrade evaluation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
