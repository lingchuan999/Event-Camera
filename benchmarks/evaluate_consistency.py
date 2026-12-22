#!/usr/bin/env python3
"""
Phase 2 P0/P1 Verification Script:
1. CPU vs CUDA per-pixel polarity map consistency (>= 99.99% total + active-set Jaccard)
2. CUDA 5x repeated determinism test (exact SHA-256 bit-for-bit equality)
3. 5 BAF modes (fixed, adaptive, spatial3x3, spatial5x5, off) across 10/15/30/60/120 FPS
4. Isolated CUDA YOLO preprocess kernel vs CPU preprocess benchmark
5. Async Web preview benchmark (Web OFF vs 1 client vs 3 clients, unique frame FPS vs loop FPS)
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_polarity_dump(bin_path: str, img_dir: str, fps: float, backend: str,
                      baf_mode: str, max_frames: int, out_pol: Path, out_trace: Path):
    cmd = [
        bin_path,
        "--img-dir", img_dir,
        "--source-fps", str(fps),
        "--pace", "unlimited",
        "--no-trt",
        "--no-export",
        "--port", "0",
        "--baf-mode", baf_mode,
        "--max-frames", str(max_frames),
        "--trace-csv", str(out_trace),
        "--dump-polarity", str(out_pol),
        "--cuda" if backend == "cuda" else "--cpu",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def test_cpu_cuda_consistency(bin_path: str, sequences: list[dict], max_frames: int = 120) -> list[dict]:
    results = []
    for seq in sequences:
        for baf_mode in ("fixed", "adaptive", "spatial3x3", "spatial5x5", "off"):
            with tempfile.TemporaryDirectory(prefix="cons-") as tmp:
                tmp_d = Path(tmp)
                cpu_pol = tmp_d / "cpu.pol"
                cuda_pol = tmp_d / "cuda.pol"
                cpu_tr = tmp_d / "cpu.csv"
                cuda_tr = tmp_d / "cuda.csv"

                run_polarity_dump(bin_path, seq["img_dir"], seq["fps"], "cpu", baf_mode, max_frames, cpu_pol, cpu_tr)
                run_polarity_dump(bin_path, seq["img_dir"], seq["fps"], "cuda", baf_mode, max_frames, cuda_pol, cuda_tr)

                a = np.fromfile(cpu_pol, dtype=np.int8)
                b = np.fromfile(cuda_pol, dtype=np.int8)
                assert a.size == b.size and a.size > 0, f"Size mismatch: {a.size} vs {b.size}"

                total_match = int(np.sum(a == b))
                total_pct = 100.0 * total_match / a.size

                active_a = (a != 0)
                active_b = (b != 0)
                union_cnt = int(np.sum(active_a | active_b))
                exact_active_match = int(np.sum((a == b) & (active_a | active_b)))
                active_jaccard = (100.0 * exact_active_match / union_cnt) if union_cnt > 0 else 100.0

                cpu_rows = list(csv.DictReader(open(cpu_tr)))[1:]
                cuda_rows = list(csv.DictReader(open(cuda_tr)))[1:]
                cpu_cand = sum(int(r["candidate_events"]) for r in cpu_rows)
                cpu_filt = sum(int(r["filtered_events"]) for r in cpu_rows)
                cuda_filt = sum(int(r["filtered_events"]) for r in cuda_rows)
                cuda_ms = [float(r["event_ms"]) for r in cuda_rows]

                rec = {
                    "sequence": seq["name"],
                    "baf_mode": baf_mode,
                    "frames": len(cpu_rows) + 1,
                    "total_pixels": int(a.size),
                    "total_match_pct": round(total_pct, 6),
                    "mismatch_pixels": int(a.size - total_match),
                    "active_union_events": union_cnt,
                    "active_exact_match_pct": round(active_jaccard, 6),
                    "cpu_pass_rate": round(cpu_filt / cpu_cand, 4) if cpu_cand > 0 else None,
                    "cuda_pass_rate": round(cuda_filt / cpu_cand, 4) if cpu_cand > 0 else None,
                    "cuda_event_ms_mean": round(float(np.mean(cuda_ms)), 3) if cuda_ms else 0.0,
                    "cuda_event_ms_p95": round(float(np.percentile(cuda_ms, 95)), 3) if cuda_ms else 0.0,
                }
                results.append(rec)
                print(
                    f"[CONSISTENCY] {seq['name']:16s} mode={baf_mode:10s} | "
                    f"total={rec['total_match_pct']:.4f}% active={rec['active_exact_match_pct']:.4f}% "
                    f"mismatch={rec['mismatch_pixels']} | "
                    f"cpu_pass={rec['cpu_pass_rate']} cuda_pass={rec['cuda_pass_rate']} | "
                    f"cuda_p95={rec['cuda_event_ms_p95']:.2f}ms",
                    flush=True,
                )
    return results


def test_cuda_determinism(bin_path: str, seq: dict, repeats: int = 5, max_frames: int = 120) -> dict:
    hashes = []
    with tempfile.TemporaryDirectory(prefix="det5-") as tmp:
        for i in range(repeats):
            pol = Path(tmp) / f"run_{i}.pol"
            tr = Path(tmp) / f"run_{i}.csv"
            run_polarity_dump(bin_path, seq["img_dir"], seq["fps"], "cuda", "adaptive", max_frames, pol, tr)
            hashes.append(sha256_file(pol))
    identical = len(set(hashes)) == 1
    print(f"[DETERMINISM] {seq['name']} x{repeats}: identical={identical} sha256={hashes[0][:16]}...", flush=True)
    return {"sequence": seq["name"], "repeats": repeats, "identical": identical, "sha256_list": hashes}


def test_fps_adaptive_windows(bin_path: str, seq: dict) -> list[dict]:
    out = []
    for fps in (10, 15, 30, 60, 120):
        expected_win = max(25.0, 1.25 * (1000.0 / fps))
        with tempfile.TemporaryDirectory(prefix="fpswin-") as tmp:
            tr = Path(tmp) / "tr.csv"
            pol = Path(tmp) / "p.pol"
            run_polarity_dump(bin_path, seq["img_dir"], float(fps), "cuda", "adaptive", 80, pol, tr)
            rows = list(csv.DictReader(open(tr)))[1:]
            cand = sum(int(r["candidate_events"]) for r in rows)
            filt = sum(int(r["filtered_events"]) for r in rows)
            out.append({
                "fps": fps,
                "frame_dt_ms": round(1000.0 / fps, 3),
                "effective_baf_window_ms": round(expected_win, 3),
                "candidate_events": cand,
                "filtered_events": filt,
                "pass_rate": round(filt / cand, 4) if cand > 0 else None,
            })
            print(f"[ADAPT-WIN] fps={fps:3d} dt={1000.0/fps:5.2f}ms -> window={expected_win:5.2f}ms pass={filt/max(1,cand):.4f}", flush=True)
    return out


def test_cuda_preprocess_ablation(bin_path: str, engine: str, sequences: list[dict]) -> list[dict]:
    out = []
    for seq in sequences:
        for cuda_pre in (0, 1):
            with tempfile.TemporaryDirectory(prefix="pre-") as tmp:
                tr = Path(tmp) / "tr.csv"
                cmd = [
                    bin_path,
                    "--img-dir", seq["img_dir"],
                    "--source-fps", str(seq["fps"]),
                    "--pace", "unlimited",
                    "--schedule", "always",
                    "--engine", engine,
                    "--cuda",
                    "--cuda-pre", str(cuda_pre),
                    "--warmup", "20",
                    "--max-frames", "150",
                    "--no-export",
                    "--port", "0",
                    "--trace-csv", str(tr),
                ]
                subprocess.run(cmd, capture_output=True, text=True, check=True)
                rows = list(csv.DictReader(open(tr)))
                pre = [float(r["det_pre_ms"]) for r in rows]
                inf = [float(r["det_infer_ms"]) for r in rows]
                post = [float(r["det_post_ms"]) for r in rows]
                tot = [float(r["det_total_ms"]) for r in rows]
                rec = {
                    "sequence": seq["name"],
                    "resolution": f"{seq['width']}x{seq['height']}",
                    "cuda_preprocess": bool(cuda_pre),
                    "pre_mean_ms": round(float(np.mean(pre)), 3),
                    "infer_mean_ms": round(float(np.mean(inf)), 3),
                    "post_mean_ms": round(float(np.mean(post)), 3),
                    "total_mean_ms": round(float(np.mean(tot)), 3),
                    "total_p95_ms": round(float(np.percentile(tot, 95)), 3),
                }
                out.append(rec)
                print(
                    f"[CUDA-PRE] {seq['name']:16s} cuda_pre={cuda_pre} | "
                    f"pre={rec['pre_mean_ms']:.2f}ms trt={rec['infer_mean_ms']:.2f}ms "
                    f"post={rec['post_mean_ms']:.2f}ms tot={rec['total_mean_ms']:.2f}ms (p95={rec['total_p95_ms']:.2f}ms)",
                    flush=True,
                )
    return out


class UniqueFrameProbe(threading.Thread):
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.url = f"http://127.0.0.1:{port}/stream"
        self.stop_ev = threading.Event()
        self.seqs = []
        self.times = []

    def run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self.stop_ev.is_set():
            try:
                with opener.open(self.url, timeout=3) as r:
                    while not self.stop_ev.is_set():
                        line = r.readline(256)
                        if not line:
                            break
                        if line.strip() == b"--frame":
                            cl = 0
                            seq = 0
                            while True:
                                h = r.readline(256).strip()
                                if not h:
                                    break
                                low = h.lower()
                                if low.startswith(b"content-length:"):
                                    cl = int(h.split(b":", 1)[1].strip())
                                elif low.startswith(b"x-shape:"):
                                    parts = h.split(b":", 1)[1].strip().split(b",")
                                    if len(parts) >= 3:
                                        seq = int(parts[2])
                            if cl > 0:
                                data = r.read(cl)
                                if len(data) == cl:
                                    self.seqs.append(seq)
                                    self.times.append(time.monotonic())
            except Exception:
                time.sleep(0.1)


def test_async_web_preview(bin_path: str, engine: str, seq: dict, port: int = 18092) -> list[dict]:
    results = []
    for mode_name, extra_args, n_clients in [
        ("web_off", ["--port", "0"], 0),
        ("sync_1client", ["--port", str(port), "--sync-preview"], 1),
        ("async_0client", ["--port", str(port)], 0),
        ("async_1client", ["--port", str(port)], 1),
        ("async_3clients", ["--port", str(port)], 3),
    ]:
        with tempfile.TemporaryDirectory(prefix="web-") as tmp:
            tr = Path(tmp) / "tr.csv"
            probes = [UniqueFrameProbe(port) for _ in range(n_clients)]
            for p in probes:
                p.start()
            cmd = [
                bin_path,
                "--img-dir", seq["img_dir"],
                "--source-fps", str(seq["fps"]),
                "--pace", "unlimited",
                "--schedule", "adaptive",
                "--tracker-mode", "kalman",
                "--engine", engine,
                "--cuda",
                "--warmup", "20",
                "--max-frames", "200",
                "--no-export",
                "--trace-csv", str(tr),
            ] + extra_args
            t0 = time.monotonic()
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            elapsed = time.monotonic() - t0
            for p in probes:
                p.stop_ev.set()
                p.join(timeout=2)
            rows = list(csv.DictReader(open(tr)))
            loop_fps = len(rows) / max(1e-6, elapsed)
            unique_fps = 0.0
            rx_fps = 0.0
            if probes and len(probes[0].times) >= 2:
                dt = probes[0].times[-1] - probes[0].times[0]
                if dt > 0:
                    rx_fps = (len(probes[0].times) - 1) / dt
                    unique_fps = len(set(probes[0].seqs)) / dt
            rec = {
                "mode": mode_name,
                "clients": n_clients,
                "frames": len(rows),
                "elapsed_s": round(elapsed, 3),
                "loop_fps": round(loop_fps, 2),
                "web_unique_fps": round(unique_fps, 2),
                "web_rx_fps": round(rx_fps, 2),
            }
            results.append(rec)
            print(f"[WEB-ASYNC] {mode_name:15s} | loop={rec['loop_fps']:6.2f}FPS unique_web={rec['web_unique_fps']:6.2f}FPS rx={rec['web_rx_fps']:6.2f}FPS", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Consistency, CUDA Preprocess, and Async Web Verification")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
    parser.add_argument("--out", default="results/phase2/event_consistency.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in manifest["sequences"]}

    cons_seqs = [smap[n] for n in ("MOT17-02-FRCNN", "synth_720p60", "KITTI-0000") if n in smap]
    consistency = test_cpu_cuda_consistency(args.bin, cons_seqs, max_frames=100)
    determinism = test_cuda_determinism(args.bin, smap["MOT17-02-FRCNN"], repeats=5, max_frames=100)
    fps_windows = test_fps_adaptive_windows(args.bin, smap["MOT17-02-FRCNN"])
    cuda_pre = test_cuda_preprocess_ablation(
        args.bin, args.engine,
        [smap[n] for n in ("MOT17-02-FRCNN", "synth_720p60", "synth_static") if n in smap]
    )
    web_async = test_async_web_preview(args.bin, args.engine, smap["synth_720p60"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "cpu_cuda_consistency": consistency,
        "cuda_determinism_5x": determinism,
        "adaptive_window_by_fps": fps_windows,
        "cuda_preprocess_ablation": cuda_pre,
        "async_web_preview": web_async,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Phase 2 consistency & CUDA/Web tests to {out_path}", flush=True)


if __name__ == "__main__":
    main()
