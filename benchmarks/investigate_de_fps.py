#!/usr/bin/env python3
"""Phase 4.5 A2-4: Controlled alternating D vs E FPS investigation (D -> E -> E -> D)
with uniform warmup, power mode, Web client, GPU/EMC frequency, temp, and real VLM request count.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from evaluate_phase2_abcde import run_trial
from evaluate_pipeline import start_llama_server


def read_jetson_clocks() -> dict:
    def _rd(p):
        try:
            return Path(p).read_text().strip()
        except Exception:
            return None
    return {
        "nvpmodel": subprocess.getoutput("nvpmodel -q 2>/dev/null | head -n 1").strip(),
        "gpu_cur_freq": _rd("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq"),
        "emc_rate": _rd("/sys/kernel/debug/bpmp/debug/clk/emc/rate"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path.home() / "datasets/manifest.json"))
    ap.add_argument("--sequences", default="real_person_720p,MOT17-09-FRCNN")
    ap.add_argument("--engine", default="models/yolo11n_fp16.engine")
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--vlm-port", type=int, default=18095)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in m["sequences"]}
    seqs = [smap[n] for n in args.sequences.split(",") if n in smap]

    # Alternating order D -> E -> E -> D eliminates thermal/DVFS order bias
    order = [("D", 1), ("E", 1), ("E", 2), ("D", 2)]
    results = []
    llama_p, llama_f = start_llama_server(args.vlm_port, ROOT, Path("/tmp/p45_de_llama.log"))
    try:
        for seq in seqs:
            for grp, rep in order:
                clk_before = read_jetson_clocks()
                t = run_trial(
                    grp, rep, seq, "build/event_sim", args.engine, ROOT,
                    args.port, args.vlm_port, "unlimited", 0.35, 0.20, 0.5, 20,
                    dump_eval=False,
                )
                clk_after = read_jetson_clocks()
                t["clocks_before"] = clk_before
                t["clocks_after"] = clk_after
                results.append(t)
                print(
                    f"[A2-4] {seq['name']} grp={grp} rep={rep} | "
                    f"fps={t['loop_fps_mean']} webU={t['web_unique_fps']} "
                    f"evP95={t['event_ms']['p95']}ms detP95={t['detect_total_ms']['p95']}ms "
                    f"frmP50={t['frame_total_ms']['p50']}ms pwr={t['power_w']['mean']}W "
                    f"gpuT={t['gpu_temp_c']['max']}C vlm={t['vlm_completed']} "
                    f"gpuFreq={clk_after.get('gpu_cur_freq')}",
                    flush=True,
                )
    finally:
        llama_p.terminate()
        try:
            llama_p.wait(5)
        except subprocess.TimeoutExpired:
            llama_p.kill()
        llama_f.close()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"order": order, "trials": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved D vs E alternating study to {out_p}")


if __name__ == "__main__":
    main()
