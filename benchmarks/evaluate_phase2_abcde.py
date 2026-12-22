#!/usr/bin/env python3
"""
Phase 2 Full 5-Group Controlled Experiment (A/B/C/D/E) with HOTA, MOTA, IDF1, IDSW,
Precision, Recall, F1, mAP@0.5, YOLO saving ratio, unique Web FPS, and tegrastats:

  Group A: Always YOLO (always) + Legacy tracker (legacy) + VLM OFF
  Group B: Phase 1 event schedule (event) + Legacy tracker (legacy) + VLM OFF
  Group C: Phase 2 adaptive schedule (adaptive) + Legacy tracker (legacy) + VLM OFF
  Group D: Phase 2 adaptive schedule (adaptive) + Improved Kalman tracker (kalman) + VLM OFF
  Group E: Phase 2 adaptive schedule (adaptive) + Improved Kalman tracker (kalman) + VLM ON (Qwen3.5-2B)
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_yolo import evaluate_detection_metrics, iou_xywh, load_dets, load_kitti_gt, load_mot17_gt
from evaluate_tracking import evaluate_clear_mot_and_idf1, linear_sum_assignment_max
from evaluate_pipeline import parse_tegrastats_line, pct_stats, start_llama_server
from evaluate_consistency import UniqueFrameProbe
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from runtime_config import DEFAULT_CANDIDATE_ENGINE, git_head_sha, resolve_engine_path, sha256_file


def compute_hota(dets_by_frame, gt_by_frame, ignore_by_frame, cls_name: str) -> dict:
    """
    Compute standard HOTA = mean_alpha(sqrt(DetA(alpha) * AssA(alpha)))
    for alpha in {0.05, 0.10, ..., 0.95} (Luiten et al., IJCV 2021).
    """
    frames = sorted(set(gt_by_frame.keys()) | set(dets_by_frame.keys()))
    alphas = [round(0.05 * k, 2) for k in range(1, 20)]

    # Pre-filter per frame
    f_gts = {}
    f_preds = {}
    f_ign = {}
    for fr in frames:
        f_gts[fr] = [g for g in gt_by_frame.get(fr, []) if g["cls"] == cls_name]
        f_preds[fr] = [d for d in dets_by_frame.get(fr, []) if d["cls"] == cls_name]
        f_ign[fr] = ignore_by_frame.get(fr, [])

    hota_vals = []
    deta_vals = []
    assa_vals = []

    for alpha in alphas:
        tp = 0
        fp = 0
        fn = 0
        tpa = defaultdict(int)   # (gid, pid) -> matches across sequence
        gt_tot = defaultdict(int)
        pr_tot = defaultdict(int)
        matched_pairs = []

        for fr in frames:
            gts = f_gts[fr]
            preds = f_preds[fr]
            ignores = f_ign[fr]
            for g in gts:
                gt_tot[g["id"]] += 1

            m_gt = set()
            m_pr = set()
            if gts and preds:
                mat = np.zeros((len(gts), len(preds)), dtype=np.float64)
                for i, g in enumerate(gts):
                    for j, p in enumerate(preds):
                        v = iou_xywh(g["box"], p["box"])
                        if v >= alpha:
                            mat[i, j] = v
                for i, j in linear_sum_assignment_max(mat):
                    if mat[i, j] >= alpha:
                        m_gt.add(i)
                        m_pr.add(j)
                        tp += 1
                        gid, pid = gts[i]["id"], preds[j]["id"]
                        tpa[(gid, pid)] += 1
                        pr_tot[pid] += 1
                        matched_pairs.append((gid, pid))

            for j, p in enumerate(preds):
                if j in m_pr:
                    continue
                px, py, pw, ph = p["box"]
                pa = max(1.0, pw * ph)
                ignored = False
                for ib in ignores:
                    ix1, iy1 = max(px, ib[0]), max(py, ib[1])
                    ix2, iy2 = min(px + pw, ib[0] + ib[2]), min(py + ph, ib[1] + ib[3])
                    if max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / pa >= 0.5:
                        ignored = True
                        break
                if not ignored:
                    fp += 1
                    pr_tot[p["id"]] += 1

            fn += len(gts) - len(m_gt)

        denom_det = tp + fp + fn
        deta = (tp / denom_det) if denom_det > 0 else 0.0
        if tp > 0:
            ass_sum = 0.0
            for gid, pid in matched_pairs:
                c = tpa[(gid, pid)]
                ass_sum += c / max(1, gt_tot[gid] + pr_tot[pid] - c)
            assa = ass_sum / tp
        else:
            assa = 0.0

        deta_vals.append(deta)
        assa_vals.append(assa)
        hota_vals.append(float(np.sqrt(deta * assa)))

    return {
        "hota": round(float(np.mean(hota_vals)), 4),
        "deta": round(float(np.mean(deta_vals)), 4),
        "assa": round(float(np.mean(assa_vals)), 4),
    }


GROUP_CONFIG = {
    "A": ("always",   "legacy", False),
    "B": ("event",    "legacy", False),
    "C": ("adaptive", "legacy", False),
    "D": ("adaptive", "kalman", False),
    "E": ("adaptive", "kalman", True),
}


def run_trial(group: str, rep: int, seq: dict, bin_path: str, engine: str, root: Path,
              port: int, vlm_port: int, pace: str, conf: float, threshold: float,
              trigger_pct: float, warmup: int, dump_eval: bool) -> dict:
    schedule, trk_mode, enable_vlm = GROUP_CONFIG[group]
    with tempfile.TemporaryDirectory(prefix=f"p2-{group}-{rep}-") as tmp:
        td = Path(tmp)
        run_dir = td / "run"
        log_dir = td / "logs"
        trace_csv = td / "trace.csv"
        dets_csv = td / "dets.csv"
        ts_log = td / "tegrastats.log"

        env = os.environ.copy()
        env["EVENT_RUNTIME"] = str(run_dir)
        env["EVENT_LOGS"] = str(log_dir)

        tegra_f = open(ts_log, "w")
        tegra_p = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=tegra_f, stderr=subprocess.STDOUT)

        worker_p = None
        worker_f = None
        if enable_vlm:
            worker_f = open(td / "worker.log", "w")
            worker_p = subprocess.Popen(
                [
                    sys.executable, str(root / "src/vlm_worker.py"),
                    "--vlm-url", f"http://127.0.0.1:{vlm_port}",
                    "--runtime-dir", str(run_dir),
                    "--log-dir", str(log_dir),
                    "--stream-port", str(port),
                ],
                stdout=worker_f, stderr=subprocess.STDOUT, env=env,
            )

        probe = UniqueFrameProbe(port)
        probe.start()

        cmd = [
            bin_path,
            "--img-dir", seq["img_dir"],
            "--source-fps", str(seq["fps"]),
            "--pace", pace,
            "--schedule", schedule,
            "--tracker-mode", trk_mode,
            "--baf-mode", "adaptive",
            "--engine", engine,
            "--conf", str(conf),
            "--threshold", str(threshold),
            "--trigger-pct", str(trigger_pct),
            "--warmup", str(warmup),
            "--port", str(port),
            "--cuda",
            "--trace-csv", str(trace_csv),
        ]
        if dump_eval:
            cmd.extend(["--dump-dets", str(dets_csv)])
        if not enable_vlm:
            cmd.append("--no-export")

        t0 = time.monotonic()
        subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        elapsed_s = time.monotonic() - t0

        if enable_vlm:
            time.sleep(3.5)

        probe.stop_ev.set()
        probe.join(timeout=2)

        tegra_p.terminate()
        try:
            tegra_p.wait(3)
        except subprocess.TimeoutExpired:
            tegra_p.kill()
        tegra_f.close()

        if worker_p:
            worker_p.terminate()
            try:
                worker_p.wait(3)
            except subprocess.TimeoutExpired:
                worker_p.kill()
            worker_f.close()

        rows = list(csv.DictReader(open(trace_csv, "r", encoding="utf-8")))
        n_total = len(rows)
        n_infer = sum(1 for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS"))
        n_cache = sum(1 for r in rows if r["det_action"] == "CACHE")
        n_trig = sum(1 for r in rows if int(r["triggered"]) == 1)
        n_roi = sum(int(r.get("roi_infers", 0) or 0) for r in rows)
        n_trig_ow = max((int(r.get("trigger_overwrites", 0) or 0) for r in rows), default=0)

        frm_ms = [float(r["frame_total_ms"]) for r in rows]
        ev_ms = [float(r["event_ms"]) for r in rows]
        det_ms = [float(r["det_total_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        pre_ms = [float(r["det_pre_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        inf_ms = [float(r["det_infer_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        post_ms = [float(r["det_post_ms"]) for r in rows if r["det_action"] in ("MOTION", "CRUISE", "ALWAYS")]
        trk_ms = [float(r["track_ms"]) for r in rows]

        loop_fps = n_total / max(1e-6, elapsed_s)
        web_unique_fps = 0.0
        web_rx_fps = 0.0
        if len(probe.times) >= 2:
            dt_w = probe.times[-1] - probe.times[0]
            if dt_w > 0:
                web_rx_fps = (len(probe.times) - 1) / dt_w
                web_unique_fps = len(set(probe.seqs)) / dt_w

        hw = [p for line in ts_log.read_text(errors="ignore").splitlines() if (p := parse_tegrastats_line(line))]
        vlm_recs = []
        aj = log_dir / "alerts.jsonl"
        if aj.is_file():
            for line in aj.read_text(encoding="utf-8").splitlines():
                try:
                    vlm_recs.append(json.loads(line))
                except ValueError:
                    pass
        vlm_e2e = [float(r["end_to_end_s"]) for r in vlm_recs if r.get("end_to_end_s") is not None]

        det_acc = {}
        trk_acc = {}
        if dump_eval and dets_csv.is_file() and seq.get("gt_path") and Path(seq["gt_path"]).is_file():
            det_acc = evaluate_detection_metrics(dets_csv, seq, only_new_infer=False)
            if seq["dataset"] == "public_mot17":
                gt_f, ign_f = load_mot17_gt(Path(seq["gt_path"]), seq["frames"])
                cls = "person"
            else:
                gt_f, ign_f = load_kitti_gt(Path(seq["gt_path"]), seq["frames"])
                cls = "car"
            dets_f = load_dets(dets_csv, {cls}, only_new_infer=False)
            cm = evaluate_clear_mot_and_idf1(dets_f, gt_f, ign_f, cls, iou_thr=0.5)
            ht = compute_hota(dets_f, gt_f, ign_f, cls)
            if cm:
                trk_acc = {**cm, **ht, "class": cls}

        pwr_stats = pct_stats([x["power_w"] for x in hw if "power_w" in x])
        energy_mj_per_frame = (
            round((pwr_stats["mean"] * elapsed_s * 1000.0) / max(1, n_total), 2)
            if pwr_stats.get("mean") is not None else None
        )

        return {
            "group": group,
            "schedule": schedule,
            "tracker_mode": trk_mode,
            "vlm_enabled": enable_vlm,
            "repeat": rep,
            "sequence": seq["name"],
            "dataset": seq["dataset"],
            "resolution": f"{seq['width']}x{seq['height']}",
            "pace": pace,
            "elapsed_s": round(elapsed_s, 3),
            "total_frames": n_total,
            "yolo_infer_count": n_infer,
            "roi_infer_count": n_roi,
            "saved_infer_ratio": round(n_cache / max(1, n_total), 4),
            "trigger_count": n_trig,
            "trigger_overwrites": n_trig_ow,
            "loop_fps_mean": round(loop_fps, 2),
            "web_unique_fps": round(web_unique_fps, 2),
            "web_rx_fps": round(web_rx_fps, 2),
            "energy_mj_per_frame": energy_mj_per_frame,
            "event_ms": pct_stats(ev_ms),
            "detect_total_ms": pct_stats(det_ms),
            "detect_pre_ms": pct_stats(pre_ms),
            "detect_infer_ms": pct_stats(inf_ms),
            "detect_post_ms": pct_stats(post_ms),
            "track_ms": pct_stats(trk_ms),
            "frame_total_ms": pct_stats(frm_ms),
            "cpu_pct": pct_stats([x["cpu_pct"] for x in hw if "cpu_pct" in x]),
            "gpu_pct": pct_stats([x["gpu_pct"] for x in hw if "gpu_pct" in x]),
            "ram_mib": pct_stats([x["ram_mib"] for x in hw if "ram_mib" in x]),
            "swap_mib": pct_stats([x["swap_mib"] for x in hw if "swap_mib" in x]),
            "power_w": pwr_stats,
            "cpu_temp_c": pct_stats([x["cpu_temp_c"] for x in hw if "cpu_temp_c" in x]),
            "gpu_temp_c": pct_stats([x["gpu_temp_c"] for x in hw if "gpu_temp_c" in x]),
            "vlm_completed": len(vlm_recs),
            "vlm_errors": sum(1 for r in vlm_recs if r.get("level") == "error"),
            "vlm_e2e_s": pct_stats(vlm_e2e),
            "detection_accuracy": det_acc,
            "tracking_accuracy": trk_acc,
            "hw_timeseries": hw if rep == 1 else [],
        }


def compute_experiment_fingerprint(
    *,
    engine_sha256: str,
    bin_sha256: str,
    manifest_sha256: str,
    conf: float,
    threshold: float,
    trigger_pct: float,
    warmup: int,
    pace: str,
    group_config: dict,
) -> str:
    """Full experiment fingerprint excluding irrelevant fields (--out, --port, --vlm-port, --resume)."""
    import hashlib
    payload = {
        "engine_sha256": engine_sha256,
        "bin_sha256": bin_sha256,
        "manifest_sha256": manifest_sha256,
        "conf": float(conf),
        "threshold": float(threshold),
        "trigger_pct": float(trigger_pct),
        "warmup": int(warmup),
        "pace": str(pace),
        "group_config": group_config,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_resumable_trials(out_p: Path, expected_fingerprint: str) -> tuple[list, set]:
    """Load cached trials ONLY if experiment_fingerprint matches; refuse unsafe reuse and deduplicate."""
    if not out_p.is_file():
        return [], set()
    prev = json.loads(out_p.read_text(encoding="utf-8"))
    prev_fp = prev.get("config", {}).get("experiment_fingerprint")
    if prev_fp != expected_fingerprint:
        raise ValueError(
            f"Resume rejected for {out_p}: experiment_fingerprint mismatch "
            f"(cached={prev_fp}, current={expected_fingerprint}). "
            "Use a new --out path or remove --resume."
        )
    trials = []
    done_keys = set()
    for t in prev.get("trials", []):
        k = (t["group"], t["sequence"], t["pace"], int(t["repeat"]))
        if k in done_keys:
            continue
        done_keys.add(k)
        trials.append(t)
    return trials, done_keys


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Five-Group Controlled Experiment (A/B/C/D/E)")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"))
    parser.add_argument("--sequences", default="MOT17-02-FRCNN,MOT17-04-FRCNN,MOT17-09-FRCNN,KITTI-0000,real_person_720p,synth_static,synth_720p60")
    parser.add_argument("--groups", default="A,B,C,D,E")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pace", default="unlimited", choices=["unlimited", "source"])
    parser.add_argument("--bin", default="build/event_sim")
    parser.add_argument("--engine", default=DEFAULT_CANDIDATE_ENGINE)
    parser.add_argument("--port", type=int, default=18094)
    parser.add_argument("--vlm-port", type=int, default=18095)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--trigger-pct", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="Resume from existing --out only if full experiment_fingerprint matches")
    parser.add_argument("--out", default="results/phase4_5/abcde_trials.json")
    args = parser.parse_args()

    root = Path.cwd()
    engine_path = resolve_engine_path(args.engine, root)
    engine_sha = sha256_file(engine_path)
    bin_p = Path(args.bin) if Path(args.bin).is_absolute() else (root / args.bin)
    bin_sha = sha256_file(bin_p) if bin_p.is_file() else "missing"
    manifest_p = Path(args.manifest)
    manifest_sha = sha256_file(manifest_p) if manifest_p.is_file() else "missing"
    exp_fp = compute_experiment_fingerprint(
        engine_sha256=engine_sha,
        bin_sha256=bin_sha,
        manifest_sha256=manifest_sha,
        conf=args.conf,
        threshold=args.threshold,
        trigger_pct=args.trigger_pct,
        warmup=args.warmup,
        pace=args.pace,
        group_config={k: list(v) for k, v in GROUP_CONFIG.items()},
    )
    cfg_meta = {
        **vars(args),
        "engine_resolved": str(engine_path),
        "engine_sha256": engine_sha,
        "bin_sha256": bin_sha,
        "manifest_sha256": manifest_sha,
        "experiment_fingerprint": exp_fp,
        "git_commit": git_head_sha(root),
    }
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    smap = {s["name"]: s for s in manifest["sequences"]}
    seqs = [smap[n] for n in args.sequences.split(",") if n in smap]
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    trials = []
    done_keys = set()
    if args.resume and out_p.is_file():
        trials, done_keys = load_resumable_trials(out_p, exp_fp)
        print(f"[RESUME] Loaded {len(done_keys)} verified trials (fp={exp_fp[:12]}) from {out_p}", flush=True)

    def _save_atomic():
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(json.dumps({"config": cfg_meta, "trials": trials}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out_p)

    llama_p = None
    llama_f = None
    try:
        for grp in groups:
            if grp == "E" and llama_p is None:
                # Only start llama-server if at least one E trial remains
                if any((grp, s["name"], args.pace, r) not in done_keys for s in seqs for r in range(1, args.repeats + 1)):
                    print("[ABCDE] Starting llama-server (Qwen3.5-2B) for Group E...", flush=True)
                    llama_p, llama_f = start_llama_server(args.vlm_port, root, Path("/tmp/p4_llama.log"))
                    print("[ABCDE] llama-server ready.", flush=True)
            for seq in seqs:
                for rep in range(1, args.repeats + 1):
                    tkey = (grp, seq["name"], args.pace, rep)
                    if tkey in done_keys:
                        print(f"[SKIP-RESUME] Group={grp} Seq={seq['name']} Pace={args.pace} Rep={rep}", flush=True)
                        continue
                    print(f"[ABCDE] Group={grp} Seq={seq['name']} Pace={args.pace} Rep={rep}/{args.repeats}", flush=True)
                    t = run_trial(
                        grp, rep, seq, args.bin, str(engine_path), root,
                        args.port, args.vlm_port, args.pace, args.conf,
                        args.threshold, args.trigger_pct, args.warmup,
                        dump_eval=True,
                    )
                    trials.append(t)
                    done_keys.add(tkey)
                    _save_atomic()
                    tr = t["tracking_accuracy"]
                    tstr = f"MOTA={tr['mota']*100:.1f}% IDF1={tr['idf1']*100:.1f}% HOTA={tr['hota']*100:.1f}% IDSW={tr['id_switch']}" if tr else "no-gt"
                    print(
                        f"   inf={t['yolo_infer_count']}/{t['total_frames']} (save {t['saved_infer_ratio']*100:.1f}%) "
                        f"loop={t['loop_fps_mean']:.1f}FPS webU={t['web_unique_fps']:.1f}FPS "
                        f"detP95={t['detect_total_ms']['p95']:.2f}ms pwr={t['power_w']['mean']:.2f}W "
                        f"ramMax={t['ram_mib']['max']:.0f}MiB vlm={t['vlm_completed']} | {tstr}",
                        flush=True,
                    )
    finally:
        if llama_p is not None:
            llama_p.terminate()
            try:
                llama_p.wait(5)
            except subprocess.TimeoutExpired:
                llama_p.kill()
        if llama_f is not None:
            llama_f.close()

    _save_atomic()
    print(f"[DONE] Saved {len(trials)} A/B/C/D/E trials to {out_p}", flush=True)


if __name__ == "__main__":
    main()
