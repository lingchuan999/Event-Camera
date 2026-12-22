#!/usr/bin/env python3
"""
Aggregate benchmark results into results/summary.json, results/metrics.csv,
results/comparison.csv, and generate publication-grade Chinese figures in docs/figures/.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
import numpy as np


def configure_fonts():
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for fp in font_candidates:
        if Path(fp).is_file():
            matplotlib.font_manager.fontManager.addfont(fp)
            prop = FontProperties(fname=fp)
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def aggregate_abc(pipeline_data: dict) -> list[dict]:
    grouped = defaultdict(list)
    for t in pipeline_data.get("trials", []):
        grouped[(t["sequence"], t["group"])].append(t)

    summary_rows = []
    for (seq, grp), trials in sorted(grouped.items()):
        def med(fn):
            vals = [fn(x) for x in trials]
            return round(float(np.median(vals)), 3)

        def mean_v(fn):
            vals = [fn(x) for x in trials]
            return round(float(np.mean(vals)), 3)

        summary_rows.append({
            "sequence": seq,
            "group": grp,
            "repeats": len(trials),
            "total_frames": trials[0]["total_frames"],
            "yolo_infer_count": int(round(med(lambda x: x["yolo_infer_count"]))),
            "saved_infer_pct": round(med(lambda x: x["saved_infer_ratio"] * 100.0), 2),
            "loop_fps_mean": mean_v(lambda x: x["loop_fps_mean"]),
            "loop_fps_median": med(lambda x: x["loop_fps_mean"]),
            "web_mjpeg_fps_mean": mean_v(lambda x: x["web_mjpeg_fps"]),
            "actual_infer_fps_mean": mean_v(lambda x: x["actual_infer_fps"]),
            "event_ms_mean": mean_v(lambda x: x["event_ms"]["mean"]),
            "event_ms_p95": mean_v(lambda x: x["event_ms"]["p95"]),
            "det_ms_mean": mean_v(lambda x: x["detect_total_ms"]["mean"]),
            "det_ms_p95": mean_v(lambda x: x["detect_total_ms"]["p95"]),
            "det_ms_p99": mean_v(lambda x: x["detect_total_ms"]["p99"]),
            "frame_ms_mean": mean_v(lambda x: x["frame_total_ms"]["mean"]),
            "frame_ms_p95": mean_v(lambda x: x["frame_total_ms"]["p95"]),
            "cpu_pct_mean": mean_v(lambda x: x["cpu_pct"]["mean"]),
            "cpu_pct_p95": mean_v(lambda x: x["cpu_pct"]["p95"]),
            "gpu_pct_mean": mean_v(lambda x: x["gpu_pct"]["mean"]),
            "gpu_pct_p95": mean_v(lambda x: x["gpu_pct"]["p95"]),
            "ram_mib_mean": mean_v(lambda x: x["ram_mib"]["mean"]),
            "ram_mib_max": mean_v(lambda x: x["ram_mib"]["max"]),
            "swap_mib_mean": mean_v(lambda x: x["swap_mib"]["mean"]),
            "power_w_mean": mean_v(lambda x: x["power_w"]["mean"]),
            "power_w_max": mean_v(lambda x: x["power_w"]["max"]),
            "cpu_temp_c_mean": mean_v(lambda x: x["cpu_temp_c"]["mean"]),
            "gpu_temp_c_mean": mean_v(lambda x: x["gpu_temp_c"]["mean"]),
            "trigger_count": int(round(med(lambda x: x["trigger_count"]))),
            "vlm_completed": int(round(med(lambda x: x["vlm_completed"]))),
            "vlm_e2e_s_mean": mean_v(lambda x: x["vlm_e2e_s"]["mean"]),
            "vlm_e2e_s_p95": mean_v(lambda x: x["vlm_e2e_s"]["p95"]),
        })
    return summary_rows


def plot_event_funnel(event_data: dict, fig_dir: Path):
    cuda_runs = [r for r in event_data["runs"] if r["backend"] == "cuda"]
    labels = [r["sequence"] for r in cuda_runs]
    cand = [r["candidate_events"] / 1e6 for r in cuda_runs]
    raw = [r["raw_events_after_refractory"] / 1e6 for r in cuda_runs]
    filt = [r["filtered_events_after_baf"] / 1e6 for r in cuda_runs]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w, cand, w, label="原始候选事件（阈值触发）", color="#4C78A8")
    b2 = ax.bar(x, raw, w, label="不应期过滤后事件", color="#F58518")
    b3 = ax.bar(x + w, filt, w, label="BAF 去噪后最终事件", color="#54A24B")

    for i, r in enumerate(cuda_runs):
        rate = r["total_pass_rate"]
        if rate is not None:
            top = max(cand[i], raw[i], filt[i])
            ax.text(x[i], top + max(cand) * 0.02, f"总通过率\n{rate*100:.1f}%",
                    ha="center", va="bottom", fontsize=8, color="#333333")

    ax.set_ylabel("累计事件数量（百万事件 / MEv）")
    ax.set_title("事件生成与过滤模块：多场景三级事件过滤漏斗对比（CUDA 12.6）")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.legend(frameon=True)
    ax.set_ylim(0, max(cand + [0.1]) * 1.18)
    fig.savefig(fig_dir / "event_funnel.png")
    plt.close(fig)


def plot_yolo_inference_comparison(yolo_data: dict, fig_dir: Path):
    by_seq = defaultdict(dict)
    for r in yolo_data["runs"]:
        by_seq[r["sequence"]][r["schedule"]] = r

    seqs = [s for s in by_seq if "always" in by_seq[s] and "event" in by_seq[s]]
    a_cnt = [by_seq[s]["always"]["yolo_infer_count"] for s in seqs]
    b_cnt = [by_seq[s]["event"]["yolo_infer_count"] for s in seqs]
    saved = [by_seq[s]["event"]["saved_infer_ratio"] * 100.0 for s in seqs]

    x = np.arange(len(seqs))
    w = 0.34
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.bar(x - w / 2, a_cnt, w, label="A 组：关闭事件调度（每帧 YOLO 推理）", color="#E45756")
    ax.bar(x + w / 2, b_cnt, w, label="B 组：开启事件调度（按需 + 1/10 巡检）", color="#4C78A8")

    for i in range(len(seqs)):
        top = max(a_cnt[i], b_cnt[i])
        ax.text(x[i] + w / 2, b_cnt[i] + top * 0.02, f"节省 {saved[i]:.1f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1F4E79")

    ax.set_ylabel("YOLO TensorRT 实际推理次数（次）")
    ax.set_title("视觉检测模块：事件驱动调度对 YOLO 推理次数的削减效果")
    ax.set_xticks(x)
    ax.set_xticklabels(seqs, rotation=22, ha="right")
    ax.legend(frameon=True)
    ax.set_ylim(0, max(a_cnt + [10]) * 1.16)
    fig.savefig(fig_dir / "yolo_inference_comparison.png")
    plt.close(fig)


def plot_module_latency(event_data: dict, yolo_data: dict, fig_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Event module CPU vs CUDA latency
    sp = event_data.get("cuda_vs_cpu", [])
    seqs = [x["sequence"] for x in sp]
    cuda_ms = [x["cuda_mean_ms"] for x in sp]
    cpu_ms = [x["cpu_mean_ms"] for x in sp]
    x = np.arange(len(seqs))
    w = 0.35
    ax1.bar(x - w / 2, cpu_ms, w, label="CPU 后端均值耗时", color="#F58518")
    ax1.bar(x + w / 2, cuda_ms, w, label="CUDA 12.6 后端均值耗时", color="#54A24B")
    ax1.set_ylabel("单帧耗时（ms）")
    ax1.set_title("事件生成与过滤模块：CPU vs CUDA 耗时对比")
    ax1.set_xticks(x)
    ax1.set_xticklabels(seqs, rotation=28, ha="right", fontsize=8)
    ax1.legend()

    # Right: YOLO stage breakdown on representative sequences
    ev_runs = [r for r in yolo_data["runs"] if r["schedule"] == "always"]
    y_seqs = [r["sequence"] for r in ev_runs]
    pre = np.array([r["preprocess_ms"]["mean"] for r in ev_runs])
    inf = np.array([r["trt_infer_ms"]["mean"] for r in ev_runs])
    post = np.array([r["nms_postprocess_ms"]["mean"] for r in ev_runs])
    trk = np.array([r["track_ms"]["mean"] for r in ev_runs])
    x2 = np.arange(len(y_seqs))

    ax2.bar(x2, pre, label="图像预处理（Letterbox+NCHW）", color="#4C78A8")
    ax2.bar(x2, inf, bottom=pre, label="TensorRT FP16 推理", color="#E45756")
    ax2.bar(x2, post, bottom=pre + inf, label="解码与 NMS 后处理", color="#F58518")
    ax2.bar(x2, trk, bottom=pre + inf + post, label="目标追踪（卡尔曼+匈牙利）", color="#72B7B2")
    ax2.axhline(20.0, color="#D62728", linestyle="--", linewidth=1.2, label="验收目标上限 (20 ms)")
    ax2.set_ylabel("单次完整检测与追踪耗时（ms）")
    ax2.set_title("视觉检测模块与目标追踪模块：各阶段耗时分布")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(y_seqs, rotation=28, ha="right", fontsize=8)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "module_latency_breakdown.png")
    plt.close(fig)


def plot_abc_timeseries(pipeline_data: dict, fig_dir: Path):
    trials = pipeline_data.get("trials", [])
    if not trials:
        return
    # Pick first sequence that has A, B, C trials (prefer MOT17-02-FRCNN or synth_720p60)
    by_seq_grp = defaultdict(list)
    for t in trials:
        by_seq_grp[(t["sequence"], t["group"])].append(t)

    preferred = ["MOT17-02-FRCNN", "KITTI-0000", "synth_720p60", "synth_static"]
    chosen_seq = None
    for s in preferred:
        if all((s, g) in by_seq_grp for g in ("A", "B", "C")):
            chosen_seq = s
            break
    if not chosen_seq:
        chosen_seq = trials[0]["sequence"]

    colors = {"A": "#E45756", "B": "#4C78A8", "C": "#54A24B"}
    names = {
        "A": "A 组（事件关闭 + 每帧 YOLO + 无 VLM）",
        "B": "B 组（事件开启 + 按需 YOLO + 无 VLM）",
        "C": "C 组（事件开启 + 按需 YOLO + 开启 VLM）",
    }

    # 1. FPS time series
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for g in ("A", "B", "C"):
        if (chosen_seq, g) not in by_seq_grp:
            continue
        series = by_seq_grp[(chosen_seq, g)][0].get("fps_timeseries", [])
        if series:
            ax.plot(np.linspace(0, 100, len(series)), series, label=names[g], color=colors[g], linewidth=1.8)
    ax.axhline(30.0, color="#222222", linestyle="--", linewidth=1.2, label="30 FPS 验收基线")
    ax.set_xlabel("序列回放进度（%）")
    ax.set_ylabel("瞬时主循环帧率（FPS）")
    ax.set_title(f"三组对照实验：主循环 FPS 随时间变化曲线（{chosen_seq}）")
    ax.legend()
    fig.savefig(fig_dir / "fps_timeseries.png")
    plt.close(fig)

    # 2. CPU, GPU, RAM utilization curves
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True)
    for g in ("A", "B", "C"):
        if (chosen_seq, g) not in by_seq_grp:
            continue
        hw = by_seq_grp[(chosen_seq, g)][0].get("hw_timeseries", [])
        if not hw:
            continue
        ts = np.arange(len(hw)) * 0.5
        axes[0].plot(ts, [x.get("gpu_pct", 0) for x in hw], label=names[g], color=colors[g], linewidth=1.6)
        axes[1].plot(ts, [x.get("cpu_pct", 0) for x in hw], label=names[g], color=colors[g], linewidth=1.6)
        axes[2].plot(ts, [x.get("ram_mib", 0) for x in hw], label=names[g], color=colors[g], linewidth=1.6)

    axes[0].set_ylabel("GPU 使用率（%）")
    axes[0].set_title(f"Jetson Orin Nano Super 硬件资源占用曲线（{chosen_seq}）")
    axes[0].legend(fontsize=8.5)
    axes[1].set_ylabel("CPU 平均使用率（%）")
    axes[2].axhline(5632.0, color="#D62728", linestyle="--", linewidth=1.2, label="5.5 GiB 内存验收上限")
    axes[2].set_ylabel("物理内存占用（MiB）")
    axes[2].set_xlabel("运行时间（秒）")
    axes[2].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "hw_utilization.png")
    plt.close(fig)

    # 3. Power & Temperature curves
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=True)
    for g in ("A", "B", "C"):
        if (chosen_seq, g) not in by_seq_grp:
            continue
        hw = by_seq_grp[(chosen_seq, g)][0].get("hw_timeseries", [])
        if not hw:
            continue
        ts = np.arange(len(hw)) * 0.5
        ax1.plot(ts, [x.get("power_w", 0) for x in hw], label=names[g], color=colors[g], linewidth=1.8)
        ax2.plot(ts, [x.get("gpu_temp_c", x.get("cpu_temp_c", 0)) for x in hw],
                 label=f"{g} 组 GPU 温度", color=colors[g], linewidth=1.6)
        ax2.plot(ts, [x.get("cpu_temp_c", 0) for x in hw],
                 label=f"{g} 组 CPU 温度", color=colors[g], linestyle=":", linewidth=1.3)
    ax1.set_ylabel("整机功耗 VDD_IN（W）")
    ax1.set_title(f"Jetson Orin Nano Super 整机功耗与温度变化曲线（{chosen_seq}）")
    ax1.legend(fontsize=8.5)
    ax2.set_ylabel("芯片温度（℃）")
    ax2.set_xlabel("运行时间（秒）")
    ax2.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "power_temperature.png")
    plt.close(fig)


def plot_detection_accuracy(yolo_data: dict, track_data: dict, fig_dir: Path):
    by_seq = defaultdict(dict)
    for r in yolo_data["runs"]:
        if r["accuracy_all_frames"] and r["accuracy_all_frames"].get("mAP_50") is not None:
            by_seq[r["sequence"]][r["schedule"]] = r["accuracy_all_frames"]

    t_by_seq = defaultdict(dict)
    for r in track_data.get("runs", []):
        if r["per_class"]:
            # Pick primary class (person for MOT17, car for KITTI)
            cls = "person" if "person" in r["per_class"] and r["dataset"] == "public_mot17" else next(iter(r["per_class"]))
            t_by_seq[r["sequence"]][r["schedule"]] = r["per_class"][cls]

    seqs = sorted(by_seq.keys())
    if not seqs:
        return

    fig, axes = plt.subplots(1, len(seqs), figsize=(4.2 * len(seqs), 4.6), sharey=True)
    if len(seqs) == 1:
        axes = [axes]

    metrics = ["Precision", "Recall", "F1", "mAP@0.5", "MOTA", "IDF1"]
    for ax, seq in zip(axes, seqs):
        a_det = by_seq[seq].get("always", {})
        b_det = by_seq[seq].get("event", {})
        a_trk = t_by_seq[seq].get("always", {})
        b_trk = t_by_seq[seq].get("event", {})

        a_vals = [
            a_det.get("precision", 0) * 100,
            a_det.get("recall", 0) * 100,
            a_det.get("f1", 0) * 100,
            (a_det.get("mAP_50") or 0) * 100,
            max(0, a_trk.get("mota", 0) * 100),
            a_trk.get("idf1", 0) * 100,
        ]
        b_vals = [
            b_det.get("precision", 0) * 100,
            b_det.get("recall", 0) * 100,
            b_det.get("f1", 0) * 100,
            (b_det.get("mAP_50") or 0) * 100,
            max(0, b_trk.get("mota", 0) * 100),
            b_trk.get("idf1", 0) * 100,
        ]
        x = np.arange(len(metrics))
        w = 0.36
        ax.bar(x - w / 2, a_vals, w, label="A 组（每帧推理）", color="#4C78A8")
        ax.bar(x + w / 2, b_vals, w, label="B 组（事件调度）", color="#54A24B")
        ax.set_title(seq, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=32, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("指标百分比（%）")
    axes[0].legend(fontsize=8)
    fig.suptitle("公开数据集检测与追踪准确率对比（A 组 vs B 组）", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "detection_accuracy.png")
    plt.close(fig)


def plot_architecture(fig_dir: Path):
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5, edgecolor=color, facecolor=color + "1A"
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=8, color="#333333")

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.6, color="#444444"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, label,
                    ha="center", va="center", fontsize=7.5, color="#333333")

    ax.text(6.5, 5.85, "EventCamera 七大核心模块系统架构与数据流图（Jetson Orin Nano Super）",
            ha="center", va="center", fontsize=13, fontweight="bold")

    box(0.3, 3.8, 2.3, 1.3, "1. 图像采集模块", "V4L2 C922 / TCP MJPG\n图像序列回放 / 合成源", "#2B6CB0")
    box(3.3, 3.8, 2.6, 1.3, "2. 事件生成与过滤模块", "CUDA 12.6 / CPU 对数帧差\n不应期 + 8邻域 BAF 去噪", "#2F855A")
    box(6.7, 3.8, 2.6, 1.3, "3. 视觉检测模块", "TensorRT 10 FP16 YOLOv8n\n事件活跃度按需调度 + 1/10巡检", "#C53030")
    box(10.1, 3.8, 2.5, 1.3, "4. 目标追踪模块", "卡尔曼滤波预测 + 两阶段\n匈牙利匹配 + 颜色直方图", "#B7791F")

    box(10.1, 1.5, 2.5, 1.3, "5. 触发决策模块", "活跃度 + 轨迹确认 + 框内变化\n全局抑制(70%) + 3s冷却", "#805AD5")
    box(5.6, 1.5, 3.5, 1.3, "6. 多模态语义研判模块", "容量=1 Drop-Oldest 队列\nQwen3.5-2B (llama-server :8081)", "#D69E2E")
    box(0.3, 1.5, 4.1, 1.3, "7. 数据存证模块 & Web 监控台", "HTTP :8080 (/stream, /evidence, /api/*)\nalerts.jsonl + snapshots + ±5s .mjpg/.csv/.events", "#319795")

    arrow(2.6, 4.45, 3.3, 4.45, "BGR+Gray")
    arrow(5.9, 4.45, 6.7, 4.45, "活跃度+极性图")
    arrow(9.3, 4.45, 10.1, 4.45, "检测框")
    arrow(11.35, 3.8, 11.35, 2.8, "确认轨迹")
    arrow(10.1, 2.15, 9.1, 2.15, "四格图+JSON")
    arrow(5.6, 2.15, 4.4, 2.15, "研判结果/录像请求")
    arrow(4.6, 3.8, 2.4, 2.8, "MJPEG+/evidence")

    fig.savefig(fig_dir / "system_architecture.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate summary JSON, CSVs, and figures")
    parser.add_argument("--event-json", default="results/event_eval.json")
    parser.add_argument("--yolo-json", default="results/yolo_eval.json")
    parser.add_argument("--track-json", default="results/tracking_eval.json")
    parser.add_argument("--pipeline-json", default="results/pipeline_abc.json")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--fig-dir", default="docs/figures")
    args = parser.parse_args()

    configure_fonts()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    event_data = json.loads(Path(args.event_json).read_text(encoding="utf-8"))
    yolo_data = json.loads(Path(args.yolo_json).read_text(encoding="utf-8"))
    track_data = json.loads(Path(args.track_json).read_text(encoding="utf-8"))
    pipeline_data = json.loads(Path(args.pipeline_json).read_text(encoding="utf-8"))

    abc_summary = aggregate_abc(pipeline_data)

    # Write results/comparison.csv
    if abc_summary:
        with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(abc_summary[0].keys()))
            writer.writeheader()
            writer.writerows(abc_summary)

    # Write results/metrics.csv (event + yolo + tracking per sequence)
    metrics_rows = []
    ev_map = {(r["sequence"], r["backend"]): r for r in event_data["runs"]}
    yl_map = {(r["sequence"], r["schedule"]): r for r in yolo_data["runs"]}
    tr_map = {(r["sequence"], r["schedule"]): r for r in track_data["runs"]}

    seqs = sorted({r["sequence"] for r in event_data["runs"]})
    for s in seqs:
        ec = ev_map.get((s, "cuda"), {})
        eu = ev_map.get((s, "cpu"), {})
        ya = yl_map.get((s, "always"), {})
        ye = yl_map.get((s, "event"), {})
        ta = tr_map.get((s, "always"), {})
        te = tr_map.get((s, "event"), {})

        def get_acc(yobj, k):
            a = yobj.get("accuracy_all_frames", {})
            return a.get(k, "")

        def get_trk(tobj, k):
            pc = tobj.get("per_class", {})
            if not pc:
                return ""
            cls = "person" if "person" in pc and tobj.get("dataset") == "public_mot17" else next(iter(pc))
            return pc[cls].get(k, "")

        metrics_rows.append({
            "sequence": s,
            "dataset": ec.get("dataset", ""),
            "resolution": ec.get("resolution", ""),
            "valid_frames": ec.get("valid_frames", ""),
            "candidate_events": ec.get("candidate_events", ""),
            "raw_events": ec.get("raw_events_after_refractory", ""),
            "filtered_events": ec.get("filtered_events_after_baf", ""),
            "total_pass_rate": ec.get("total_pass_rate", ""),
            "activity_mean_pct": ec.get("activity_pct", {}).get("mean", ""),
            "cuda_event_ms": ec.get("event_ms", {}).get("mean", ""),
            "cpu_event_ms": eu.get("event_ms", {}).get("mean", ""),
            "yolo_infer_always": ya.get("yolo_infer_count", ""),
            "yolo_infer_event": ye.get("yolo_infer_count", ""),
            "saved_infer_ratio": ye.get("saved_infer_ratio", ""),
            "det_total_ms_mean": ya.get("detect_total_ms", {}).get("mean", ""),
            "det_total_ms_p95": ya.get("detect_total_ms", {}).get("p95", ""),
            "precision_A": get_acc(ya, "precision"),
            "recall_A": get_acc(ya, "recall"),
            "f1_A": get_acc(ya, "f1"),
            "mAP50_A": get_acc(ya, "mAP_50"),
            "precision_B": get_acc(ye, "precision"),
            "recall_B": get_acc(ye, "recall"),
            "f1_B": get_acc(ye, "f1"),
            "mAP50_B": get_acc(ye, "mAP_50"),
            "MOTA_A": get_trk(ta, "mota"),
            "IDF1_A": get_trk(ta, "idf1"),
            "IDSW_A": get_trk(ta, "id_switch"),
            "MOTA_B": get_trk(te, "mota"),
            "IDF1_B": get_trk(te, "idf1"),
            "IDSW_B": get_trk(te, "id_switch"),
        })

    if metrics_rows:
        with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metrics_rows)

    # Write results/summary.json
    summary = {
        "event_evaluation": event_data,
        "yolo_evaluation": yolo_data,
        "tracking_evaluation": track_data,
        "abc_comparison_summary": abc_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate all 8 figures
    plot_event_funnel(event_data, fig_dir)
    plot_yolo_inference_comparison(yolo_data, fig_dir)
    plot_module_latency(event_data, yolo_data, fig_dir)
    plot_abc_timeseries(pipeline_data, fig_dir)
    plot_detection_accuracy(yolo_data, track_data, fig_dir)
    plot_architecture(fig_dir)
    print(f"[DONE] Wrote summary.json, metrics.csv, comparison.csv and 8 figures to {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
