#!/usr/bin/env python3
"""Generate Phase 4.5 Chinese figures (A2-1 VLM Single-Factor & A2-4 D vs E Alternating DVFS)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_DIR = Path("results/phase4_5/20261218_p45")
FIG_DIR = Path("docs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_vlm_single_factor():
    p = RUN_DIR / "a2_vlm/a2_vlm_ablation_summary.json"
    if not p.exists():
        return
    f = json.load(open(p))["regression_single_factor"]["factors"]
    order = [
        ("S0_baseline_quad", "S0 四格图基线\n(含彩色事件图)"),
        ("S1_no_color_event", "S1 单因素\n去除彩色事件图"),
        ("S2_simple_prompt", "S2 单因素\n简化提示词"),
        ("S3_rgb_temporal_roi", "S3 组合\nRGB时序+自动ROI"),
    ]
    labels = [lbl for _, lbl in order]
    s_rec = [f[k]["strict_alert_recall"] * 100 for k, _ in order]
    b_rec = [f[k]["binary_anomaly_recall_incl_warn"] * 100 for k, _ in order]
    fpr = [f[k]["hard_neg_fpr_any_non_normal"] * 100 for k, _ in order]
    p95 = [f[k]["latency_ms"]["p95"] / 1000.0 for k, _ in order]

    x = np.arange(len(order))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160, gridspec_kw={"width_ratios": [2.2, 1.0]})
    b1 = ax1.bar(x - w, s_rec, width=w, label="严格 alert 召回 (%)", color="#e74c3c")
    b2 = ax1.bar(x, b_rec, width=w, label="二分类异常召回含 warn (%)", color="#3498db")
    b3 = ax1.bar(x + w, fpr, width=w, label="困难负样本误报 (%)", color="#95a5a6")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("百分比 (%)")
    ax1.set_title("A2-1 语义研判单因素对照（40 条回归集）")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8)

    b4 = ax2.bar(x, p95, width=0.5, color="#2ecc71")
    ax2.axhline(3.0, color="#e74c3c", linestyle="--", linewidth=1.2, label="3.0s 目标")
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["S0", "S1", "S2", "S3"], fontsize=9)
    ax2.set_ylim(0, 3.3)
    ax2.set_ylabel("P95 延迟 (秒)")
    ax2.set_title("各单因素 P95 延迟")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out = FIG_DIR / "p45_vlm_single_factor.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_de_alternating():
    p = RUN_DIR / "a2_perf_de/de_alternating.json"
    if not p.exists():
        return
    trials = json.load(open(p))["trials"]
    seqs = ["real_person_720p", "MOT17-09-FRCNN"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=160)
    for ax, seq in zip(axes, seqs):
        sub = [t for t in trials if t["sequence"] == seq]
        lbls = [f"{t['group']}-r{t['repeat']}\n({t['power_w']['mean']:.1f}W)" for t in sub]
        fps = [t["loop_fps_mean"] for t in sub]
        ev = [t["event_ms"]["p95"] for t in sub]
        colors = ["#3498db" if t["group"] == "D" else "#9b59b6" for t in sub]
        x = np.arange(len(sub))
        bars = ax.bar(x, fps, width=0.52, color=colors, label="主循环 FPS")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylabel("主循环 FPS")
        ax.set_ylim(0, max(fps) + 7)
        ax.set_title(f"A2-4 交替顺序 D→E→E→D：{seq}")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

        ax2 = ax.twinx()
        ax2.plot(x, ev, color="#e67e22", marker="o", linewidth=2.0, label="事件模块 P95 (ms)")
        ax2.set_ylabel("事件 P95 (ms)", color="#e67e22")
        ax2.set_ylim(0, max(ev) + 3.0)
        if seq == "real_person_720p":
            ax2.axhline(5.0, color="#e74c3c", linestyle="--", linewidth=1.1, label="720P 5ms 线")
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out = FIG_DIR / "p45_de_dvfs_alternating.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


if __name__ == "__main__":
    plot_vlm_single_factor()
    plot_de_alternating()
