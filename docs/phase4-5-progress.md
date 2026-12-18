# EventCamera Phase 4.5 软件整改与验收进度追踪

> **开发分支**：`feat/phase4-5-software-validation`（基于 `feat/phase4-camera-validation` @ `c472427`）  
> **隔离运行目录**：`results/phase4_5/20261218_p45/`（完整保留 Phase 1–4 历史数据及未跟踪 `samples.jsonl`）  
> **Jetson 状态（2026-12-18 08:26）**：空闲（负载 `0.09`），可用内存 `5842 MiB / 7619 MiB`，可用磁盘 `416 GiB`，无活跃 GPU 进程；C922 Pro 尚未到货，暂缓实机任务。  
> **部署基线哈希**：`build/event_sim = 9e65fb7f...`，`models/yolo11n_fp16.engine = 4504df09...`。

---

## 任务进度表

| 阶段 | 任务 | 状态 | 证据 / 输出路径 | 备注 / 未解决项 |
|---|---|---|---|---|
| **A0** | 固定基线、建分支、核对两端哈希与资源 | ✅ 已完成 | `results/phase4_5/20261218_p45/baseline_manifest.json` | 保留历史结果与未跟踪 `samples.jsonl` |
| **A1** | 修复 5 项实验可信度问题 + 全套单测/集成/回归 | ✅ 已完成 | `results/phase4_5/20261218_p45/a1_source_pace_recompute.json`, `a1_label_shuffle_invariance.json`, `a1_alert_audit/trigger_reconciliation.json` | 5 项全修；36/36 单测 + `make test` + `integration.py` + `regression_test.sh` 全 0 退出；40 视频双包打乱逐字节 SHA-256 100% 一致且反例检出 20/20；14/14 录像真实 `cv2.imdecode` 全通过 |
| **A2-1** | 语义研判单因素实验 + 源帧 175/208/275 受控复查 | ✅ 已完成 | `results/phase4_5/20261218_p45/a2_vlm/a2_vlm_ablation_summary.json` | 160/160 零失败；S0 严格 46.7%/FPR 4.0%；S1 去事件图 FPR 降至 **0.0%** 但严格召回降至 33.3%；S2 简化提示词二分类召回升至 **60.0%**、P95 降至 **1940.5ms**；受控固定提示词下 175/208/275 全部 18/18 次稳定判 `normal` |
| **A2-2** | 目标追踪 C/D 单因素对比（核查 MOT17-04 2 pp 退化） | ✅ 已完成 | `results/phase4_5/20261218_p45/a2_trk_det/a2_tracking_ablation.json` | `low_conf=0.05` 将 `MOT17-04` IDF1 升至 **44.41%**（反超 C 组 43.19%），但 `MOT17-09` MOTA 降 3.1 pp；因无全场景无损收益，保留默认 `kalman (low_conf=0.10)` 作候选 |
| **A2-3** | 视觉检测分层漏检统计与单因素参数对比 | ✅ 已完成 | `results/phase4_5/20261218_p45/a2_trk_det/a2_detection_ablation.json` | `YOLO11n-960` 将 `MOT17-04` Recall 升至 **57.16%**（+19.5 pp），但 `detP95=33.11ms > 20ms`；确认 **`YOLO11n-640` FP16** 为唯一兼顾 `≤20ms` 与 `≥30 FPS` 的候选引擎 |
| **A2-4** | 事件与性能（查明 D/E 帧率差异 + 720P/1080P 事件耗时） | ✅ 已完成 | `results/phase4_5/20261218_p45/a2_perf_de/de_alternating.json` | D→E→E→D 交替实测证实 D/E 帧率差（720P：`26.7/28.1` vs `33.5/33.7 FPS`）由 **Jetson DVFS 动态升频**引起：VLM 并发负载拉高功耗与频率，使 720P 事件 P95 由 `5.24ms` 降至 **`4.06ms`（≤5ms）**、1080P 由 `9.61ms` 降至 `7.37–8.30ms` |
| **A3** | 最终候选验收（短测 + 原速 5m×3；必要时 30m/2h） | ✅ 已完成 | `results/phase4_5/20261218_p45/a3_acceptance/` | 生产路径未变更；新跑 60s 不限速短测 6/6 全达标（`38.18 FPS`、`YOLO P95=16.14ms`、`VLM P95=2.483s`、`git_commit=c472427e...`）；新跑 3×5m 原速跟随均值 `30.001 FPS`、`VLM P95=2.428s`，原始整秒 `≥30 FPS` 占比 `72.6–92.3%` 如实列为未达 95% 线 |
| **A4** | 交叉核对 WorkBuddy 交付、最终报告与增量草稿 PR | ✅ 已完成 | `docs/phase4-5-report.md`, `results/phase4_5/20261218_p45/a4_cohort_overlap_check.json` | 核验 WorkBuddy `base_sha.txt == c472427`，6/6 抽查吻合并闭环全部 9 项勘误；已推送 `feat/phase4-5-software-validation`（本机无 `gh` CLI，草稿 PR 明确标为未创建并提供以 Phase 4 为基准的增量建单链接） |
