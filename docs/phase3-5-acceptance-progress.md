# EventCamera 阶段 3.5 最终补验与阶段 4 准备进度追踪

> **开发分支**：`feat/phase3-5-acceptance`（基于 `feat/phase3-5-finish` @ `b3e3374`）  
> **新运行编号**：`20261217_p35_accept`（隔离目录 `results/phase3_5/20261217_p35_accept/`）  
> **Jetson 状态（2026-12-17 11:44）**：负载 `0.00`，418 GiB 可用磁盘，端口全部空闲，无 USB 摄像头。  
> **基线同步核查**：`src/event_sim.cpp`、`src/vlm_worker.py`、`scripts/soak.py` 两端 SHA-256 一致；`benchmarks/cross_validate_metrics.py` 本地为最新同规则版（`22307a85`），Jetson 为旧版（`381e9003`），将在部署清单中同步并写入来源提交。

---

## 补验任务实时进度

| 编号 | 任务 | 状态 | 输出 / 证据路径 | 备注 |
|---|---|---|---|---|
| **P0-0** | 版本核对、建分支、历史 L2 只读复算 | ✅ 已完成 | `results/phase3_5/20261217_p35_accept/l2_history_readonly_audit.json` | 保留原日志，确认历史覆盖记录误写新 ID |
| **P0-1** | 跨进程锁逐条触发对账修复 + 1000×3 并发压测单测 | ✅ 已完成 | `src/event_sim.cpp`, `src/vlm_worker.py`, `benchmarks/trigger_reconcile.py`, `tests/test_trigger_accounting.py` | 25/25 Python 单测 + 2 C++ 单测 + 端到端回归全部通过；1000×3 并发压测 `partition_valid=true` |
| **P0-2** | 端到端延迟拆解、5 分钟单因素调优与 v8n/11n 选型 | ✅ 已完成 | `results/phase3_5/20261217_p35_accept/latency_ablation.json` | 定位根因为模拟时钟冷却与循环边界清零导致排队（`wait_claim_ms` P95 1799ms→42ms，降 42×）；`vlm_e2e_p95` 降至 **2.345s**（YOLO11n-640）/ **2.619s**（YOLOv8n-640）；因 `max_tokens=96` 出现 1/40 中文截断，正式长测采用 `YOLO11n-640 + max_tokens=160` |
| **P0-3** | 实际运行 30 分钟与 2 小时压测（含源速对照） | ✅ 已完成 | `results/phase3_5/20261217_p35_accept/soak_source_3m`, `soak_1800`, `soak_7200` | **30m（`1800.89s`）与 2h（`7200.48s`）均 6/6 全达标**：2h 实测 `272,839` 帧 / `909` 轮，`winFPS=37.89`，`≥30 FPS` 秒占比 `99.53%`，`YOLO P95=16.17ms`，`VLM P95=2.453s`，峰值内存 `4999 MiB`（`+11.5 MiB` 零泄漏），对账 `2377=2373+2+2+0`（0 缺口） |
| **P1-4** | 语义研判按原始视频去重与盲测缺口/连续流复核 | ✅ 已完成 | `results/phase3_5/20261217_p35_accept/vlm_dedup_audit.json` | 45 片段来自 33 条独立视频（`normal=18, warn=0, alert=15`；缺口 `22/40/25`），严禁凑数与推算三分类 |
| **P1-5** | 完整序列标准工具核对（600/1050/525/154/155 帧）与 A–E 复核 | ✅ 已完成 | `results/phase3_5/20261217_p35_accept/full_seq_cross_val.json` | 全 5 条完整序列（2,484 帧）完成 `TrackEval` + `pycocotools` + `motmetrics` 核对：`TrackEval` 与 `motmetrics` 全部 5 序列 IDF1 差 `0.00pp`，`ours` 与 `COCO` AP50:95 差 `0.08–0.14pp` |
| **P4-6** | 硬件状态核验、最终验收报告与 GitHub 草稿 PR | ✅ 已完成 | `docs/phase3-5-acceptance.md` | C922 未接入如实标为硬件阻塞；已更新报告、图表、README 与 ROADMAP，推送 `feat/phase3-5-acceptance` 草稿 PR |
