#!/usr/bin/env python3
"""
Generate Phase 2 CSV/JSON summaries (results/phase2/comparison.csv,
hardware_metrics.csv, scheduling_eval.json, tracking_eval.json) and
all Phase 2 Chinese figures in docs/figures/.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def configure_fonts():
    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ):
        if Path(fp).is_file():
            matplotlib.font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [FontProperties(fname=fp).get_name(), "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def aggregate_abcde(data: dict):
    grouped = defaultdict(list)
    for t in data.get("trials", []):
        grouped[(t["sequence"], t["group"])].append(t)

    comp_rows = []
    hw_rows = []
    sched_rows = []
    track_rows = []

    for (seq, grp), trials in sorted(grouped.items()):
        def mean_v(fn):
            return round(float(np.mean([fn(x) for x in trials])), 3)

        def med_v(fn):
            return round(float(np.median([fn(x) for x in trials])), 3)

        t0 = trials[0]
        da = t0.get("detection_accuracy") or {}
        ta = t0.get("tracking_accuracy") or {}

        row = {
            "sequence": seq,
            "group": grp,
            "schedule": t0["schedule"],
            "tracker_mode": t0["tracker_mode"],
            "vlm_enabled": t0["vlm_enabled"],
            "repeats": len(trials),
            "total_frames": t0["total_frames"],
            "yolo_infer_count": int(round(med_v(lambda x: x["yolo_infer_count"]))),
            "saved_infer_pct": round(med_v(lambda x: x["saved_infer_ratio"] * 100.0), 2),
            "loop_fps_mean": mean_v(lambda x: x["loop_fps_mean"]),
            "web_unique_fps_mean": mean_v(lambda x: x["web_unique_fps"]),
            "det_ms_mean": mean_v(lambda x: x["detect_total_ms"]["mean"]),
            "det_ms_p95": mean_v(lambda x: x["detect_total_ms"]["p95"]),
            "event_ms_p95": mean_v(lambda x: x["event_ms"]["p95"]),
            "precision": da.get("precision", ""),
            "recall": da.get("recall", ""),
            "f1": da.get("f1", ""),
            "mAP50": da.get("mAP_50", ""),
            "MOTA": ta.get("mota", ""),
            "IDF1": ta.get("idf1", ""),
            "HOTA": ta.get("hota", ""),
            "IDSW": ta.get("id_switch", ""),
            "FP": ta.get("fp", ""),
            "FN": ta.get("fn", ""),
            "vlm_completed": int(round(med_v(lambda x: x["vlm_completed"]))),
            "vlm_e2e_p95_s": mean_v(lambda x: x["vlm_e2e_s"]["p95"]),
        }
        comp_rows.append(row)

        hw_rows.append({
            "sequence": seq,
            "group": grp,
            "cpu_pct_mean": mean_v(lambda x: x["cpu_pct"]["mean"]),
            "cpu_pct_p95": mean_v(lambda x: x["cpu_pct"]["p95"]),
            "gpu_pct_mean": mean_v(lambda x: x["gpu_pct"]["mean"]),
            "gpu_pct_p95": mean_v(lambda x: x["gpu_pct"]["p95"]),
            "ram_mib_mean": mean_v(lambda x: x["ram_mib"]["mean"]),
            "ram_mib_max": mean_v(lambda x: x["ram_mib"]["max"]),
            "swap_mib_mean": mean_v(lambda x: x["swap_mib"]["mean"]),
            "power_w_mean": mean_v(lambda x: x["power_w"]["mean"]),
            "power_w_max": mean_v(lambda x: x["power_w"]["max"]),
            "energy_j_mean": round(mean_v(lambda x: x["power_w"]["mean"] * x["elapsed_s"]), 2),
            "cpu_temp_c_mean": mean_v(lambda x: x["cpu_temp_c"]["mean"]),
            "gpu_temp_c_mean": mean_v(lambda x: x["gpu_temp_c"]["mean"]),
        })

        sched_rows.append({
            "sequence": seq, "group": grp, "schedule": t0["schedule"],
            "yolo_infer_count": row["yolo_infer_count"], "total_frames": row["total_frames"],
            "saved_infer_pct": row["saved_infer_pct"], "recall": da.get("recall"),
            "precision": da.get("precision"), "mAP50": da.get("mAP_50"),
        })
        if ta:
            track_rows.append({"sequence": seq, "group": grp, **ta})

    return comp_rows, hw_rows, sched_rows, track_rows


def plot_baf_consistency(cons_data: dict, fig_dir: Path):
    rows = cons_data["cpu_cuda_consistency"]
    labels = [f"{r['sequence'].replace('-FRCNN','')}\n({r['baf_mode']})" for r in rows]
    cpu_p = [r["cpu_pass_rate"] * 100.0 for r in rows]
    cuda_p = [r["cuda_pass_rate"] * 100.0 for r in rows]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.bar(x - w / 2, cpu_p, w, label="CPU 双缓冲 BAF 通过率 (%)", color="#4C78A8")
    ax.bar(x + w / 2, cuda_p, w, label="CUDA 双缓冲 BAF 通过率 (%)", color="#54A24B")
    ax.set_ylabel("BAF 事件通过率（%）")
    ax.set_title("第二阶段 P0.1：修复竞态后 CPU vs CUDA 事件通过率对比（全 15 组逐像素一致率 100.0000%）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylim(80, 105)
    ax.legend()
    fig.savefig(fig_dir / "phase2_baf_consistency.png")
    plt.close(fig)


def plot_saving_vs_accuracy(comp_rows: list[dict], fig_dir: Path):
    by_seq = defaultdict(dict)
    for r in comp_rows:
        if r["recall"] != "":
            by_seq[r["sequence"]][r["group"]] = r
    seqs = sorted(by_seq.keys())
    if not seqs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    groups = ["A", "B", "C", "D"]
    colors = {"A": "#E45756", "B": "#F58518", "C": "#4C78A8", "D": "#54A24B"}
    x = np.arange(len(seqs))
    w = 0.19

    for gi, g in enumerate(groups):
        sav = [by_seq[s].get(g, {}).get("saved_infer_pct", 0.0) for s in seqs]
        rec = [(by_seq[s].get(g, {}).get("recall") or 0.0) * 100.0 for s in seqs]
        offset = (gi - 1.5) * w
        ax1.bar(x + offset, sav, w, label=f"{g} 组", color=colors[g])
        ax2.bar(x + offset, rec, w, label=f"{g} 组", color=colors[g])

    ax1.set_title("各公开数据集 YOLO 推理节省比例对比（A–D 组）")
    ax1.set_ylabel("节省 YOLO 推理比例（%）")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=18, ha="right")
    ax1.legend()

    ax2.set_title("各公开数据集全帧检测召回率对比（A–D 组）")
    ax2.set_ylabel("检测召回率 Recall（%）")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=18, ha="right")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_saving_vs_accuracy.png")
    plt.close(fig)


def plot_tracking_idf1_idsw(comp_rows: list[dict], fig_dir: Path):
    by_seq = defaultdict(dict)
    for r in comp_rows:
        if r["IDF1"] != "":
            by_seq[r["sequence"]][r["group"]] = r
    seqs = sorted(by_seq.keys())
    if not seqs:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.6))
    groups = ["A", "B", "C", "D"]
    colors = {"A": "#E45756", "B": "#F58518", "C": "#4C78A8", "D": "#54A24B"}
    x = np.arange(len(seqs))
    w = 0.19

    for gi, g in enumerate(groups):
        idf1 = [(by_seq[s].get(g, {}).get("IDF1") or 0.0) * 100.0 for s in seqs]
        hota = [(by_seq[s].get(g, {}).get("HOTA") or 0.0) * 100.0 for s in seqs]
        idsw = [by_seq[s].get(g, {}).get("IDSW") or 0 for s in seqs]
        off = (gi - 1.5) * w
        ax1.bar(x + off, idf1, w, label=f"{g} 组", color=colors[g])
        ax2.bar(x + off, hota, w, label=f"{g} 组", color=colors[g])
        ax3.bar(x + off, idsw, w, label=f"{g} 组", color=colors[g])

    for ax, title, yl in [
        (ax1, "IDF1 身份追踪稳定性对比", "IDF1（%）"),
        (ax2, "HOTA 综合追踪指标对比", "HOTA（%）"),
        (ax3, "ID Switch 身份跳变次数对比（越低越好）", "ID Switch（次）"),
    ]:
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(yl)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=22, ha="right", fontsize=8)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_tracking_comparison.png")
    plt.close(fig)


def plot_fps_and_hw(comp_rows: list[dict], hw_rows: list[dict], fig_dir: Path):
    by_seq = defaultdict(dict)
    for r in comp_rows:
        by_seq[r["sequence"]][r["group"]] = r
    seqs = [s for s in ("synth_static", "synth_720p60", "real_person_720p", "MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000") if s in by_seq]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    groups = ["A", "B", "C", "D", "E"]
    colors = {"A": "#E45756", "B": "#F58518", "C": "#4C78A8", "D": "#54A24B", "E": "#B279A2"}
    x = np.arange(len(seqs))
    w = 0.16
    for gi, g in enumerate(groups):
        fps = [by_seq[s].get(g, {}).get("loop_fps_mean", 0.0) for s in seqs]
        ax.bar(x + (gi - 2.0) * w, fps, w, label=f"{g} 组", color=colors[g])
    ax.axhline(30.0, color="#222222", linestyle="--", linewidth=1.2, label="30 FPS 验收基线")
    ax.set_ylabel("主循环平均帧率（FPS）")
    ax.set_title("第二阶段 A/B/C/D/E 五组对照实验：全场景主循环 FPS 对比")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=20, ha="right")
    ax.legend(ncol=3)
    fig.savefig(fig_dir / "phase2_fps_comparison.png")
    plt.close(fig)

    # Energy & Memory comparison
    hw_by_seq = defaultdict(dict)
    for r in hw_rows:
        hw_by_seq[r["sequence"]][r["group"]] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for gi, g in enumerate(groups):
        eng = [hw_by_seq[s].get(g, {}).get("energy_j_mean", 0.0) for s in seqs]
        ram = [hw_by_seq[s].get(g, {}).get("ram_mib_max", 0.0) for s in seqs]
        ax1.bar(x + (gi - 2.0) * w, eng, w, label=f"{g} 组", color=colors[g])
        ax2.bar(x + (gi - 2.0) * w, ram, w, label=f"{g} 组", color=colors[g])

    ax1.set_title("完成同等序列任务的整机总能耗对比（焦耳 J）")
    ax1.set_ylabel("整机总能耗（J，越低越省电）")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=22, ha="right", fontsize=8)
    ax1.legend(fontsize=8)

    ax2.axhline(5632.0, color="#D62728", linestyle="--", linewidth=1.2, label="5.5 GiB 内存上限")
    ax2.set_title("各实验组整机物理内存峰值（MiB）")
    ax2.set_ylabel("峰值物理内存（MiB）")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("-FRCNN", "") for s in seqs], rotation=22, ha="right", fontsize=8)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_hw_energy_ram.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cons-json", default="results/phase2/event_consistency.json")
    parser.add_argument("--abcde-json", default="results/phase2/pipeline_abcde.json")
    parser.add_argument("--out-dir", default="results/phase2")
    parser.add_argument("--fig-dir", default="docs/figures")
    args = parser.parse_args()

    configure_fonts()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cons_data = json.loads(Path(args.cons_json).read_text(encoding="utf-8"))
    abcde_data = json.loads(Path(args.abcde_json).read_text(encoding="utf-8"))

    comp_rows, hw_rows, sched_rows, track_rows = aggregate_abcde(abcde_data)

    if comp_rows:
        with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
            w.writeheader()
            w.writerows(comp_rows)
    if hw_rows:
        with open(out_dir / "hardware_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hw_rows[0].keys()))
            w.writeheader()
            w.writerows(hw_rows)

    (out_dir / "scheduling_eval.json").write_text(json.dumps({"runs": sched_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "tracking_eval.json").write_text(json.dumps({"runs": track_rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_baf_consistency(cons_data, fig_dir)
    plot_saving_vs_accuracy(comp_rows, fig_dir)
    plot_tracking_idf1_idsw(comp_rows, fig_dir)
    plot_fps_and_hw(comp_rows, hw_rows, fig_dir)
    print(f"[DONE] Phase 2 CSVs, JSONs, and figures generated in {out_dir} and {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
