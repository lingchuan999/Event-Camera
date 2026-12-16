#!/usr/bin/env python3
"""Generate Phase 3.5 Chinese high-DPI benchmark figures on Jetson."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for fpath in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]:
    if Path(fpath).is_file():
        font_manager.fontManager.addfont(fpath)
        fp = font_manager.FontProperties(fname=fpath)
        plt.rcParams["font.sans-serif"] = [fp.get_name(), "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def main():
    run_dir = Path("results/phase3_5/20261216_p35")
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. CUDA single-factor OPT=0 / OPT=1 / OPT=2 latency comparison
    cuda_p = run_dir / "cuda_event_profile_v35.json"
    if cuda_p.is_file():
        cd = json.loads(cuda_p.read_text())
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)
        for ax, (sname, title) in zip(axes, [("real_person_720p", "720P 真实人物 (1280×720)"), ("MOT17-04-FRCNN", "1080P 密集广场 (1920×1080)")]):
            sc = cd["scenes"][sname]
            keys = [("baseline_opt0", "OPT=0 基线"), ("phase3_opt1_pinned_copy", "OPT=1 块归约+中转"), ("phase3_5_opt2_zero_host_copy", "OPT=2 块归约+零中转")]
            labels = [k[1] for k in keys]
            means = [sc[k[0]]["total_ms"]["mean"] for k in keys]
            p95s = [sc[k[0]]["total_ms"]["p95"] for k in keys]
            x = np.arange(len(labels))
            w = 0.35
            ax.bar(x - w/2, means, w, label="均值 (ms)", color="#2b6cb0")
            ax.bar(x + w/2, p95s, w, label="P95 (ms)", color="#dd6b20")
            ax.axhline(5.0, color="#c53030", linestyle="--", linewidth=1.2, label="建议验收线 (5.0 ms)")
            for i, (m, p) in enumerate(zip(means, p95s)):
                ax.text(i - w/2, m + 0.12, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
                ax.text(i + w/2, p + 0.12, f"{p:.2f}", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_ylabel("CUDA 事件模块耗时 (ms)")
            ax.set_title(title)
            ax.set_ylim(0, max(p95s) * 1.25)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Phase 3.5 CUDA 事件模块单因素优化对比（CPU==CUDA 100.0000% 逐像素一致）", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "p35_cuda_single_factor.png")
        plt.close(fig)

    # 2. VLM v3 strictly blind audit (Real Normal vs Synthetic Visual-Only vs Old Leaked v2)
    vlm_p = run_dir / "vlm_v3_score.json"
    if vlm_p.is_file():
        vd = json.loads(vlm_p.read_text())
        modes = ["A", "B", "C", "D", "image_only", "shuffled_pair"]
        labels = ["A 四格图", "B 完整帧", "C 自动ROI", "D 组合图", "纯图像对照", "打乱图文对照"]
        real_acc = [vd["modes"][m]["real_normal_only"]["accuracy"] * 100 for m in modes]
        synth_acc = [vd["modes"][m]["synthetic_regression_only"]["accuracy"] * 100 for m in modes]
        p95s = [vd["modes"][m]["real_normal_only"]["latency_s"]["p95"] for m in modes]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
        x = np.arange(len(modes))
        w = 0.35
        ax1.bar(x - w/2, real_acc, w, label="真实正常样本 (n=40)", color="#2f855a")
        ax1.bar(x + w/2, synth_acc, w, label="纯视觉合成异常 (n=40, 零文字泄露)", color="#c53030")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax1.set_ylabel("准确率 (%)")
        ax1.set_ylim(0, 115)
        ax1.set_title("严格盲测 VLM v3 准确率（彻底清除答案泄露后）")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

        ax2.bar(x, p95s, width=0.5, color="#3182ce")
        ax2.axhline(3.0, color="#c53030", linestyle="--", linewidth=1.2, label="延迟验收线 (3.0 s)")
        for i, v in enumerate(p95s):
            ax2.text(i, v + 0.06, f"{v:.2f}s", ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax2.set_ylabel("推理延迟 P95 (s)")
        ax2.set_ylim(0, 3.5)
        ax2.set_title("Qwen3.5-2B-Q4_K_M 盲测推理延迟 P95")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

        fig.suptitle("Phase 3.5 语义研判严格盲测审计：证实旧版高分源于标签泄露，纯视觉异常召回证据不足", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "p35_vlm_blind_audit.png")
        plt.close(fig)

    # 3. 720P 6-condition x 3-repeat 1s-window FPS stability
    stab_p = run_dir / "stability_720p_v3.json"
    if stab_p.is_file():
        sd = json.loads(stab_p.read_text())
        by_sc = defaultdict(list)
        for rec in sd["records"].values():
            by_sc[(rec["sequence"], rec["case"])].append(rec)
        cases = ["web0_vlm0", "web1_vlm0", "web3_vlm0", "web0_vlm1", "web1_vlm1", "web3_vlm1"]
        clabels = ["0 Web\nVLM关", "1 Web\nVLM关", "3 Web\nVLM关", "0 Web\nVLM开", "1 Web\nVLM开", "3 Web\nVLM开"]

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
        for ax, (seq, title) in zip(axes, [("synth_720p60", "synth_720p60 (720P 合成运动)"), ("real_person_720p", "real_person_720p (720P 真实人物)")]):
            means, p5s, errs = [], [], []
            for c in cases:
                items = by_sc.get((seq, c), [])
                w_m = [x["accounting"]["steady_window_fps"]["fps_window_mean"] for x in items]
                w_p5 = [x["accounting"]["steady_window_fps"]["fps_window_p5"] for x in items]
                means.append(statistics.mean(w_m) if w_m else 0.0)
                errs.append(statistics.stdev(w_m) if len(w_m) > 1 else 0.0)
                p5s.append(statistics.mean(w_p5) if w_p5 else 0.0)
            x = np.arange(len(cases))
            w = 0.36
            ax.bar(x - w/2, means, w, yerr=errs, capsize=3, label="1s 窗口均值 FPS (±std)", color="#2b6cb0")
            ax.bar(x + w/2, p5s, w, label="1s 窗口 P5 FPS", color="#38a169")
            ax.axhline(30.0, color="#c53030", linestyle="--", linewidth=1.2, label="30 FPS 目标线")
            ax.set_xticks(x)
            ax.set_xticklabels(clabels, fontsize=8.5)
            ax.set_ylabel("完整 1 秒窗口唯一帧率 (FPS)")
            ax.set_title(title)
            ax.set_ylim(0, max(means + [35]) * 1.2)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Phase 3.5 720P 6 工况 × 3 次重复 1 秒窗口稳态帧率实测", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / "p35_720p_window_fps.png")
        plt.close(fig)

    print("[DONE] Generated Phase 3.5 figures in docs/figures/")


if __name__ == "__main__":
    main()
