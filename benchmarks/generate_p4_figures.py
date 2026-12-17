#!/usr/bin/env python3
"""Generate Phase 4 Chinese figures (Blind VLM 7-Mode, Source-Pace Diagnosis, 210-Run A-E)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_DIR = Path("results/phase4/20261217_p4")
FIG_DIR = Path("docs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_blind_vlm():
    p = RUN_DIR / "vlm_blind_p4/heldout_blind_summary.json"
    if not p.exists():
        return
    modes_data = json.load(open(p))["modes"]
    order = ["A", "B", "C", "D", "E", "F", "G"]
    labels = [
        "A\n四格图",
        "B\n单帧RGB",
        "C\n自动ROI",
        "D\n全图+ROI\n+历史+事件",
        "E\n纯文字\n(无图对照)",
        "F\n纯图像\n(无文对照)",
        "G\n打乱配对\n(反泄露)",
    ]
    strict_r = [modes_data[m]["strict_alert_recall"] * 100 for m in order]
    bin_r = [modes_data[m]["binary_anomaly_recall_incl_warn"] * 100 for m in order]
    fpr = [modes_data[m]["hard_neg_fpr_any_non_normal"] * 100 for m in order]

    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    b1 = ax.bar(x - w, strict_r, width=w, label="严格 alert 召回率 (%)", color="#e74c3c")
    b2 = ax.bar(x, bin_r, width=w, label="二分类异常召回率 (含 warn, %)", color="#3498db")
    b3 = ax.bar(x + w, fpr, width=w, label="困难负样本误报率 (%)", color="#95a5a6")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 82)
    ax.set_title("Phase 4 独立留出集（40 条全新未见真实视频）七组语义研判严格盲测")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out = FIG_DIR / "p4_heldout_vlm_blind_7modes.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_source_pace():
    p = RUN_DIR / "source_pace_5m_x3/source_pace_analysis.json"
    if not p.exists():
        return
    reps = json.load(open(p))["reps"]
    names = [f"Rep {i+1}" for i in range(len(reps))]
    raw_pct = [r["window_1s_raw"]["pct_ge_30"] for r in reps]
    sh_pct = [r["window_1s_half_frame_shifted"]["pct_ge_30"] for r in reps]
    eq29 = [r["window_1s_raw"]["count_eq_29"] for r in reps]
    eq31 = [r["window_1s_raw"]["count_eq_31"] for r in reps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    x = np.arange(len(names))
    w = 0.34
    b1 = ax1.bar(x - w / 2, raw_pct, width=w, label="原始整秒窗口 ≥30 FPS (%)", color="#e67e22")
    b2 = ax1.bar(x + w / 2, sh_pct, width=w, label="半帧相位平移 (+16.7ms) ≥30 FPS (%)", color="#2ecc71")
    ax1.axhline(95.0, color="#e74c3c", linestyle="--", linewidth=1.2, label="95% 验收线")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("完整秒占比 (%)")
    ax1.set_title("30 FPS 原速回放：相位平移前后达标率")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.5)

    b3 = ax2.bar(x - w / 2, eq29, width=w, label="恰好 29 帧秒数", color="#9b59b6")
    b4 = ax2.bar(x + w / 2, eq31, width=w, label="恰好 31 帧秒数", color="#3498db")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("完整秒数 (总 299 秒)")
    ax2.set_title("29 帧 vs 31 帧对称量化边界交替")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = FIG_DIR / "p4_source_pace_30fps_diagnosis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_abcde_210():
    p = RUN_DIR / "abcde_210/abcde_210_summary.json"
    if not p.exists():
        return
    d = json.load(open(p))["summary"]["unlimited"]
    seqs = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "KITTI-0000", "real_person_720p", "synth_static", "synth_720p60"]
    short = ["MOT17-02", "MOT17-04", "MOT17-09", "KITTI-00", "real_720p", "static", "720p60"]
    groups = ["A", "B", "C", "D", "E"]
    colors = ["#7f8c8d", "#e67e22", "#3498db", "#2ecc71", "#9b59b6"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 7.2), dpi=160)
    x = np.arange(len(seqs))
    w = 0.16
    for i, g in enumerate(groups):
        vals = [d.get(s, {}).get(g, {}).get("saved_infer_pct", {}).get("mean") or 0.0 for s in seqs]
        ax1.bar(x + (i - 2) * w, vals, width=w, label=f"Group {g}", color=colors[i])
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=9)
    ax1.set_ylabel("YOLO 推理节省率 (%)")
    ax1.set_title("Phase 4 完整 A–E 对照实验（YOLO11n-640，unlimited 105 次均值）：推理节省与主循环帧率")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", ncol=5, fontsize=8.5)

    for i, g in enumerate(groups):
        vals = [d.get(s, {}).get(g, {}).get("loop_fps", {}).get("mean") or 0.0 for s in seqs]
        ax2.bar(x + (i - 2) * w, vals, width=w, label=f"Group {g}", color=colors[i])
    ax2.axhline(30.0, color="#e74c3c", linestyle="--", linewidth=1.2, label="30 FPS 达标线")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=9)
    ax2.set_ylabel("主循环均值帧率 (FPS)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", ncol=6, fontsize=8)

    fig.tight_layout()
    out = FIG_DIR / "p4_abcde_210_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


if __name__ == "__main__":
    plot_blind_vlm()
    plot_source_pace()
    plot_abcde_210()
