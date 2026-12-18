# EventCamera Phase 4.6 进度追踪（核心算法、Jetson 实验与协同交付）

> **开发分支**：`feat/phase4-6-validation`（基于 `feat/phase4-5-software-validation` @ `fd72399d87fe1892b54bbe39b02877d45bf0823a`）  
> **隔离运行目录**：`results/phase4_6/20261218_p46/`  
> **协同交接目录**：`~/EventCamera-P46-fd72399/ag/export/<run_id>/`（只写 `ag/`，只读 `wb/`）  
> **Jetson 状态（2026-12-18 10:17）**：负载 `0.00`，`MAXN_SUPER`，可用内存 `5101 MiB / 7619 MiB`，可用磁盘 `416 GiB`，GPU 空闲；C922 Pro 未到货，暂缓实机线。

---

## 任务进度总表

| 阶段 | 任务 | 状态 | 证据 / 输出路径 | 备注 |
|---|---|---|---|---|
| **A0** | 固定基线、建分支、核对模型/源码哈希与共享目录 | ✅ 已完成 | `results/phase4_6/20261218_p46/baseline_manifest.json` | 保留历史结果与未跟踪 `samples.jsonl` |
| **A1** | 实时性定位：`DEED` + `EDDE` 200ms 连续遥测 + 尾延迟拆解 | ✅ 已完成 | `results/phase4_6/20261218_p46/a1_realtime/a1_deed_edde_telemetry.json` | 200ms 连续遥测在 DEED/EDDE 对称证实 D 组 GPU 锁在 `306.0 MHz`、E 组动态升频至 `726.5–751.6 MHz`（720P 事件 P95 降为 `3.91–4.09 ms ≤ 5 ms`）；原速尾延迟拆解定位 `decode_other_ms = 20.25 ms`（占 38.2 ms 慢帧 53%），已在 `src/event_sim.cpp` 实施单因素 1 帧异步预取修复（`402fce6`） |
| **A2** | 固定检测输入隔离追踪（冻结 `conf>=0.05` 框，4 序列） | ✅ 已完成 | `results/phase4_6/20261218_p46/a2_frozen_tracking/a2_frozen_tracking_summary.json` | 零调度反馈下：`low_conf=0.05` 提升 `MOT17-02/04` IDF1（`+2.1/+1.5 pp`）但在 `MOT17-09`/`KITTI` 降 `1.0–1.2 pp`，无全场景无损收益，保留默认 `kalman(0.10)`；纯追踪 P95 仅 `0.18–0.39 ms` |
| **A3** | 视觉检测精度与成本（640/0.35, 640/0.25, 800, 640+ROI, 960） | ✅ 已完成 | `results/phase4_6/20261218_p46/a3_detection/a3_detection_summary.json` | 1 帧异步预取使 `D0(640/0.35)` 在 1080P 达到 `35.1–41.3 FPS`、`detP95 16.29–18.45 ms ≤ 20 ms`；`D2(640+ROI)` 将 MOT17-04 Recall 升至 `55.27%` 但 `detP95=53.05 ms`；`D3(960)` `detP95=34.73 ms`；800 引擎缺 `ultralytics/yolo11n.pt` 如实标阻塞 |
| **A4** | 语义研判受控实验（175/208/275 重建 Prompt + 请求体 SHA-256） | ✅ 已完成 | `results/phase4_6/20261218_p46/a4_vlm/a4_vlm_ctrl_175_208_275.json` | 全 15 组条件 3/3 100% 确定性（`temp=0.0`）；含彩色事件图 24/27 判 `warn`，**遮蔽右下角彩色事件图后（即使保留完整重建速度 Prompt）18/18 全部稳定判 `normal`** |
| **A5** | 候选冻结、提交代码 SHA、全套测试、60s + 原速 5m×3 | ✅ 已完成 | `results/phase4_6/20261218_p46/a5_acceptance/` | 固定提交 `402fce6`（`git_dirty=False`）；全套单测/集成/回归全 0 退出；`short_60s` 跃升至 **`53.98 FPS`（100% ≥30 FPS）**、`YOLO P95 15.53ms`、`VLM P95 2.581s`；原速 5m×3 滞后 P95 降至 `3.2–14.9 ms`、半帧平移均值 `97.10%`，原始整秒口径 `85.3/86.6/74.9%` 如实列未达 95% |
| **A6** | 原子导出 `ag/export/<run_id>/` + 读取 `wb/` 交叉核对 | ✅ 已发布 | `~/EventCamera-P46-fd72399/ag/export/20261218_p46_short` | 16 文件 `SHA256SUMS` 全通过并原子写 `READY`；已核验 `wb/baseline` 与 `wb/data`（15/15 通过）；`wb/recheck/20261218_p46_short` 待 WorkBuddy 复算 |
| **A7** | 正式报告、勘误、README/ROADMAP、增量草稿 PR 与 CI | ✅ 已完成 | `docs/phase4-6-report.md` | 已更新正式报告、勘误、README/ROADMAP，推送 `feat/phase4-6-validation` 并核查 CI |
