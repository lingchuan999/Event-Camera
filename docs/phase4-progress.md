# EventCamera Phase 4 进度追踪（告警复核、软件补验与 C922 Pro 实机验证）

> **开发分支**：`feat/phase4-camera-validation`（基于 `feat/phase3-5-acceptance` @ `17191b9`）  
> **隔离运行编号**：`20261217_p4`（目录 `results/phase4/20261217_p4/`，历史阶段数据完整保留）  
> **Jetson 状态（2026-12-17 22:32）**：负载 `0.00`，416 GiB 可用磁盘，无活跃 GPU 任务；Logitech C922 Pro **未接入**（`lsusb` 仅见键盘，无 `/dev/video*`）。  
> **引擎哈希基线**：
> - `models/yolo11n_fp16.engine`：`4504df09d426929da1c8395df8b89f35507b4be0727a1335f68c53195641773b`
> - `models/yolov8n_fp16.engine`：`74d6c93889d14a3c82f262346512300e222296d8e952e4de2aadeaea79d09f79a`

---

## 任务进度总表

| 编号 | 任务 | 状态 | 运行编号 / 证据路径 | 备注 / 未解决项 |
|---|---|---|---|---|
| **P4-0** | 固定版本基线、建分支、核对两端哈希与设备状态 | ✅ 已完成 | `results/phase4/20261217_p4/baseline_manifest.json` | 保留未跟踪 `samples.jsonl` 及全部历史证据 |
| **P4-1 (P0)** | 复核 2h 压测 14 次 alert、22 次 warn、2 次 JSON 错误与源帧 175/208/275 | ✅ 已完成 | `benchmarks/audit_alerts.py`, `results/phase4/20261217_p4/alert_audit.csv`, `trigger_reconciliation.json`, `docs/phase4-alert-review.md` | 2377=2373+2+2（0缺口）；14/14 录像三件套与 22/22 抓拍全通过；定位 2 次失败为 `max_tokens=160` 截断并直接引发 2 次覆盖（23→24、337→338）；定位 175/208/275 漂移根因为右下角红色事件图被误读为"火焰/特效"及同图下 `dets` Prompt 变动 |
| **P4-2 (P0)** | 统一 `run_jetson.py` 与 `soak.py` 模型配置 + 原速 30 FPS 5m×3 分析 | ✅ 已完成 | `scripts/runtime_config.py`, `scripts/run_jetson.py`, `results/phase4/20261217_p4/source_pace_5m_x3/source_pace_analysis.json` | 消除两处 YOLOv8n 硬编码，缺引擎严禁静默回退；3×5m 原速跟随均 **30.004 FPS**、累计滞后 P95 `≤25.8ms`、VLM P95 `2.422s`；直方图证实 `29/31` 对称交替（半帧平移后 `≥30 FPS` 占比由 72–76% 跃升至 94.0–94.7%） |
| **P4-3 (P1)** | 真实异常数据集扩充、来源隔离与独立留出集盲测 | ✅ 已完成 | `results/phase4/20261217_p4/vlm_blind_p4/heldout_blind_summary.json`, `heldout_dataset_manifest.json` | 40 条全新未见独立视频（15 `alert` + 25 `hard_negative`）280/280 零解析失败；Mode E 纯文字召回 **0.0%** 证明零泄露；Mode A 严格告警召回 **46.7%** / 困难负样本误报仅 **4.0%**；Mode D 二分类异常召回 **66.7%** / 误报 **20.0%**；如实标注 `warn` 真实来源仍为 0（不宣称三分类） |
| **P4-4 (P1)** | 210 组合 A–E 完整对照实验（7 序列 × 5 组 × 3 次 × 2 节奏） | ✅ 已完成 | `results/phase4/20261217_p4/abcde_210/abcde_210_summary.json` | **210/210（0 缺失）全部完成**；MOT17 省推理 `40.4–52.0%`、静止省 `91.3%`、能耗降 `15.1–68.8%`；全部 GT 序列 Recall 降幅 `≤0.57 pp`、IDF1 降幅 `≤1.00 pp` |
| **P4-5 (P1)** | C922 Pro 实机采集、真实数据集构建与 2h 实机压测 | ⛔ 硬件阻塞 | `lsusb` / `v4l2-ctl --list-devices` | 复核无 `/dev/video*` 设备，硬件接入后优先执行实机线 |
| **P4-6** | 全量测试、修复 `file://` 链接、报告/README/ROADMAP 与草稿 PR | ✅ 已完成 | `docs/phase4-report.md` | 31/31 单测 + C++ + `integration.py` + `regression_test.sh` 全通过；全仓 `file:///home/` 链接清零；已推送 `feat/phase4-camera-validation` |
