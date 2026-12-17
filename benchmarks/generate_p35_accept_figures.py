#!/usr/bin/env python3
"""Generate Phase 3.5 Final Acceptance figures (Chinese labels, clean typography)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_DIR = Path("results/phase3_5/20261217_p35_accept")
FIG_DIR = Path("docs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_vlm_latency_breakdown():
    p = RUN_DIR / "latency_ablation.json"
    if not p.exists():
        return
    data = json.load(open(p))["ablation_runs"]
    order = [
        ("p02_diag_120s", "基线诊断\nv8n (tok=160)"),
        ("p02_v8n_tok96_5m", "缩减Token\nv8n (tok=96)"),
        ("p02_v11n_tok96_5m", "缩减Token\n11n (tok=96)"),
        ("p02_v8n_rtcd_2m", "实时冷却修复\nv8n (tok=96)"),
        ("p02_v11n_rtcd_2m", "实时冷却修复\n11n (tok=96)"),
    ]
    labels, wait_s, http_s, e2e_s = [], [], [], []
    for k, lbl in order:
        if k not in data:
            continue
        r = data[k]
        labels.append(lbl)
        wait_s.append(r["wait_claim_p95_ms"] / 1000.0)
        http_s.append(r["http_roundtrip_p95_ms"] / 1000.0)
        e2e_s.append(r["vlm_e2e_p95_s"])

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    b1 = ax.bar(x - w, wait_s, width=w, label="等待领取 P95 (wait_claim)", color="#e67e22")
    b2 = ax.bar(x, http_s, width=w, label="模型推理往返 P95 (http_roundtrip)", color="#3498db")
    b3 = ax.bar(x + w, e2e_s, width=w, label="端到端总延迟 P95 (e2e_total)", color="#2ecc71")
    ax.axhline(3.0, color="#e74c3c", linestyle="--", linewidth=1.6, label="验收目标上限 (3.0 s)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}s", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("延迟 (秒)")
    ax.set_ylim(0, max(e2e_s) + 0.7)
    ax.set_title("阶段 3.5 语义研判模块端到端延迟拆解与实时冷却优化对比")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out = FIG_DIR / "p35_accept_vlm_latency_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_trackeval_crossval():
    p = RUN_DIR / "full_seq_cross_val.json"
    if not p.exists():
        return
    seqs = json.load(open(p))["sequences"]
    names = list(seqs.keys())
    hota = [seqs[s]["trackeval_same_rule"]["hota"] * 100 for s in names]
    mota_te = [seqs[s]["trackeval_same_rule"]["mota"] * 100 for s in names]
    idf1_te = [seqs[s]["trackeval_same_rule"]["idf1"] * 100 for s in names]
    idf1_mm = [seqs[s]["motmetrics_same_rule"]["idf1"] * 100 for s in names]
    ap50_95_coco = [seqs[s]["pycocotools"]["ap50_95"] * 100 for s in names]

    short_names = [f"{s.replace('-FRCNN', '')}\n({seqs[s]['frames']}帧)" for s in names]
    x = np.arange(len(names))
    w = 0.18
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    b1 = ax.bar(x - 1.5 * w, hota, width=w, label="TrackEval HOTA", color="#9b59b6")
    b2 = ax.bar(x - 0.5 * w, mota_te, width=w, label="TrackEval MOTA", color="#3498db")
    b3 = ax.bar(x + 0.5 * w, idf1_te, width=w, label="TrackEval / motmetrics IDF1", color="#2ecc71")
    b4 = ax.bar(x + 1.5 * w, ap50_95_coco, width=w, label="pycocotools AP50:95", color="#f39c12")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("得分 (%)")
    ax.set_ylim(0, 92)
    ax.set_title("完整测试序列标准评测工具交叉验证（YOLO11n-640 自适应调度 + 改进追踪）")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    out = FIG_DIR / "p35_accept_trackeval_crossval.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_soak_trends(soak_name: str, out_name: str, title: str):
    import re
    p = RUN_DIR / soak_name / "samples.jsonl"
    sp = RUN_DIR / soak_name / "stats.log"
    if not p.exists():
        return
    t_min, fps = [], []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            el = r.get("elapsed")
            fv = r.get("fps")
            if el is None or fv is None or el < 1.0:
                continue
            t_min.append(el / 60.0)
            fps.append(fv)

    hw_min, ram_mib, power_w, gpu_c = [], [], [], []
    if sp.exists():
        with open(sp) as f:
            for idx, line in enumerate(f):
                m_ram = re.search(r"RAM (\d+)/", line)
                m_pwr = re.search(r"VDD_IN (\d+)mW", line)
                m_gpu = re.search(r"gpu@([\d.]+)C", line)
                if m_ram and m_pwr and m_gpu:
                    hw_min.append(idx / 60.0)
                    ram_mib.append(float(m_ram.group(1)))
                    power_w.append(float(m_pwr.group(1)) / 1000.0)
                    gpu_c.append(float(m_gpu.group(1)))

    if len(t_min) < 5:
        return
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), dpi=160, sharex=True)
    axes[0].plot(t_min, fps, color="#2980b9", linewidth=1.0, label="主循环帧率 (FPS)")
    axes[0].axhline(30.0, color="#e74c3c", linestyle="--", linewidth=1.2, label="30 FPS 达标线")
    axes[0].set_ylabel("FPS")
    axes[0].set_title(title)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8.5)

    if hw_min:
        axes[1].plot(hw_min, ram_mib, color="#27ae60", linewidth=1.2, label="统一内存占用 (MiB)")
        axes[1].axhline(5632.0, color="#e74c3c", linestyle="--", linewidth=1.2, label="5632 MiB 上限")
        axes[1].set_ylabel("内存 (MiB)")
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend(loc="lower right", fontsize=8.5)

        ax2 = axes[2]
        ax2.plot(hw_min, power_w, color="#e67e22", linewidth=1.0, label="整机功耗 (W)")
        ax2.set_ylabel("功耗 (W)", color="#e67e22")
        ax2.set_xlabel("运行时间 (分钟)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2b = ax2.twinx()
        ax2b.plot(hw_min, gpu_c, color="#8e44ad", linewidth=1.0, alpha=0.85, label="GPU 温度 (°C)")
        ax2b.set_ylabel("温度 (°C)", color="#8e44ad")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out = FIG_DIR / out_name
    fig.savefig(out)
    plt.close(fig)
    print(f"[FIG] Saved {out}")


if __name__ == "__main__":
    plot_vlm_latency_breakdown()
    plot_trackeval_crossval()
    plot_soak_trends("soak_1800", "p35_accept_soak_30m_trends.png", "阶段 3.5 30 分钟长期稳定性压测（YOLO11n-640 + Qwen3.5-2B + Web）")
    plot_soak_trends("soak_7200", "p35_accept_soak_2h_trends.png", "阶段 3.5 2 小时长期稳定性验收压测（YOLO11n-640 + Qwen3.5-2B + Web）")
