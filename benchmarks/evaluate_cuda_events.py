#!/usr/bin/env python3
"""Phase 3 P1: CUDA Event Module stage-by-stage profiling (CUDA Events + nsys)
and post-optimization CPU/CUDA bit-exact consistency + 5x determinism check.
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def summarize_profile(csv_path: Path):
    cols = ["h2d_ms", "cand_ms", "baf_render_ms", "d2h_ms", "sync_ms", "total_ms"]
    data = {c: [] for c in cols}
    raw_ev, filt_ev = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            for c in cols:
                data[c].append(float(row[c]))
            raw_ev.append(int(row["raw_events"]))
            filt_ev.append(int(row["filtered_events"]))
    out = {"frames": len(data["total_ms"]),
           "mean_raw_events": round(statistics.mean(raw_ev), 1) if raw_ev else 0.0,
           "mean_filtered_events": round(statistics.mean(filt_ev), 1) if filt_ev else 0.0}
    for c in cols:
        v = data[c]
        out[c] = {
            "mean": round(statistics.mean(v), 4) if v else 0.0,
            "p50": round(pct(v, 50), 4),
            "p95": round(pct(v, 95), 4),
            "p99": round(pct(v, 99), 4),
        }
    return out


def run_profile(bin_path, seq, opt_val, max_frames, tmpdir):
    prof_csv = tmpdir / f"{seq['name']}_opt{opt_val}.csv"
    pol_bin = tmpdir / f"{seq['name']}_opt{opt_val}.pol"
    env = dict(os.environ, EVENT_CUDA_OPT=str(opt_val))
    cmd = [
        bin_path,
        "--img-dir", seq["img_dir"],
        "--source-fps", str(seq.get("fps", 30.0)),
        "--pace", "unlimited",
        "--cuda", "--no-trt", "--no-export", "--port", "0",
        "--baf-mode", "adaptive",
        "--max-frames", str(max_frames),
        "--cuda-profile-csv", str(prof_csv),
        "--dump-polarity", str(pol_bin),
    ]
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stats = summarize_profile(prof_csv)
    pol_sha = hashlib.sha256(pol_bin.read_bytes()).hexdigest()
    stats["polarity_sha256"] = pol_sha
    return stats, pol_bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bin", default="build/event_sim")
    ap.add_argument("--out-json", default="results/phase3/cuda_event_profile.json")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    seqs = {s["name"]: s for s in manifest["sequences"]}
    targets = [
        ("real_person_720p", 200),
        ("MOT17-04-FRCNN", 200),
    ]

    report = {"scenes": {}, "determinism_5x": {}, "cpu_cuda_consistency": {}, "nsys_summary": ""}

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        for name, nframes in targets:
            if name not in seqs:
                continue
            seq = seqs[name]
            base_stats, base_pol = run_profile(args.bin, seq, 0, nframes, tmpdir)
            opt1_stats, _ = run_profile(args.bin, seq, 1, nframes, tmpdir)
            opt_stats, opt_pol = run_profile(args.bin, seq, 2, nframes, tmpdir)

            # Bit-exact check between OPT=0, OPT=1, and OPT=2
            opt_match = (base_stats["polarity_sha256"] == opt1_stats["polarity_sha256"] == opt_stats["polarity_sha256"])

            # CPU reference check
            cpu_pol = tmpdir / f"{name}_cpu.pol"
            subprocess.run([
                args.bin, "--img-dir", seq["img_dir"],
                "--source-fps", str(seq.get("fps", 30.0)),
                "--pace", "unlimited", "--cpu", "--no-trt", "--no-export", "--port", "0",
                "--baf-mode", "adaptive", "--max-frames", str(nframes),
                "--dump-polarity", str(cpu_pol),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cpu_sha = hashlib.sha256(cpu_pol.read_bytes()).hexdigest()
            cpu_match = (cpu_sha == opt_stats["polarity_sha256"])

            speedup = round(base_stats["total_ms"]["mean"] / max(1e-6, opt_stats["total_ms"]["mean"]), 3)
            report["scenes"][name] = {
                "resolution": f"{seq['width']}x{seq['height']}",
                "baseline_opt0": base_stats,
                "phase3_opt1_pinned_copy": opt1_stats,
                "phase3_5_opt2_zero_host_copy": opt_stats,
                "speedup_ratio": speedup,
                "opt0_opt1_opt2_bit_exact": opt_match,
                "cpu_vs_cuda_opt2_bit_exact": cpu_match,
            }
            print(f"[CUDA] {name} ({seq['width']}x{seq['height']}): "
                  f"OPT0 mean={base_stats['total_ms']['mean']:.3f}ms(P95={base_stats['total_ms']['p95']:.3f}) -> "
                  f"OPT1 mean={opt1_stats['total_ms']['mean']:.3f}ms(P95={opt1_stats['total_ms']['p95']:.3f}) -> "
                  f"OPT2 mean={opt_stats['total_ms']['mean']:.3f}ms(P95={opt_stats['total_ms']['p95']:.3f}) "
                  f"| speedup={speedup:.2f}x | CPU==CUDA_OPT2: {cpu_match}")

        # 5x CUDA determinism check on real_person_720p (OPT=1)
        if "real_person_720p" in seqs:
            seq = seqs["real_person_720p"]
            hashes = []
            for i in range(5):
                st, _ = run_profile(args.bin, seq, 2, 100, tmpdir)
                hashes.append(st["polarity_sha256"])
            report["determinism_5x"] = {
                "sequence": "real_person_720p",
                "opt_level": 2,
                "frames": 100,
                "hashes": hashes,
                "all_identical": len(set(hashes)) == 1,
            }
            print(f"[CUDA] 5x determinism (OPT=2): all_identical={len(set(hashes)) == 1}")

            # Nsight Systems (nsys) kernel summary on real_person_720p OPT=1
            nsys_out = tmpdir / "event_opt1"
            try:
                p = subprocess.run([
                    "nsys", "profile", "--stats=true", "--force-overwrite=true",
                    "-o", str(nsys_out),
                    args.bin, "--img-dir", seq["img_dir"],
                    "--source-fps", "30", "--pace", "unlimited",
                    "--cuda", "--no-trt", "--no-export", "--port", "0",
                    "--baf-mode", "adaptive", "--max-frames", "120",
                ], capture_output=True, text=True, timeout=90)
                lines = [ln for ln in (p.stdout + "\n" + p.stderr).splitlines()
                         if any(k in ln for k in ["dvs_stage", "CUDA Kernel", "CUDA Memory", "Memcpy", "Time (%)", "--------", "init_"])]
                report["nsys_summary"] = "\n".join(lines[:45])
            except Exception as e:
                report["nsys_summary"] = f"nsys unavailable or failed: {e}"

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[DONE] Saved CUDA event profile to {args.out_json}")


if __name__ == "__main__":
    main()
