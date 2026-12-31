# EventCamera 场景先验与多动作/跌倒精准识别最终报告（P0 + P1）

日期：2026-12-27 · 协作方式：Antigravity + Codex CLI（`gpt-6.3-astra` 只读评审）

## 1. 核心目标与最终方案（共同定稿）

针对 **Jetson Orin Nano Super（7.4 GiB 统一内存）** 的内存与单次上下文约束，最终定稿采用**分层防误报 + 关键点多动作识别**架构，不换更大 VLM：

1. **P0 场景先验与后处理守卫（0 额外模型内存）**：
   - 新增 5 套预设场景配置：`config/scenes/{room,road,kitchen,corridor,general}.json`；
   - 新增 `src/scene_policy.py` 并接入 `src/vlm_worker.py` 与 `scripts/run_jetson.py`（`--scene-profile`）：
     - 推理前注入约 30–60 tokens 精简场景提示；
     - 推理后 `apply_scene_guard()` 拦截跨场景幻觉（如房间内“滑雪”、马路上“做饭”降级过滤为 `未知/normal`，保留 `raw_vlm` 与 `scene_guard` 审计记录）；安全区（如床/瑜伽垫 ROI）采用软约束，真快速坠落仍告警。
2. **P0 跌倒状态机修复（纯 2D 检测框降级路径）**：
   - 升级 `src/fall_temporal.py` 与 `src/fall_tracker.py`：新增滑动站立基准、身高归一化下落速度、受控慢降过滤（瑜伽/主动躺下）、周期性起伏过滤（俯卧撑/深蹲）、画面边缘截断过滤、单帧 10 Hz 抖动滤波、时间倒序保护、过期人员清理与 `_pending` 有界队列。
3. **P1 17 关键点多动作精准识别（`YOLO11n-pose` 路径）**：
   - 新增 `src/pose_features.py`（真实像素宽高比纠偏的 COCO-17 躯干倾角、膝/肘关节角、手腕支撑、躯干归一化位移）与 `src/action_temporal.py`（8 类动作时序分类：`fall / pushup / yoga / lie_down / squat / bend / sit / stand_walk`）；
   - 新增 `tools/urfall_pose_extract.py` 与 `tools/urfall_pose_eval.py`，使用真实 `yolo11n-pose.onnx` 完成全部 70 段 UR Fall 视频（4004 帧）的关键点提取与离线评测。

---

## 2. 实测对比结果（真实 70 段 UR Fall 视频 + 82 项单元测试）

### 2.1 70 段真实 UR Fall 视频评测对照（30 跌倒 + 40 ADL）

| 方案 | 几何来源 | 全部 30 跌倒及时召回 | 独立盲测集 `fall-01..15` | 非躺床日常 `adl-01..29` 误报 | 全部 40 ADL 误报（含 `adl-30..40` 躺床） | 报警延迟 P50 / P95 |
|---|---|---:|---:|---:|---:|---:|
| 旧基线 A2 | 背景差分代理框 | 5/30 (16.7%) | — | — | 5/40 (12.5%) | — |
| 旧基线 A3 | `yolov8n.onnx`（2D 框） | 16/30 (53.3%) | — | — | 9/40 (22.5%) | — |
| P0 升级版 | `yolo11n.onnx`（2D 框） | 4/30 (13.3%) | — | 0/29 (0.0%) | **2/40 (5.0%)** | — |
| **P1 姿态多动作（本次最终）** | **`yolo11n-pose.onnx`（17 关键点）** | **18/30 (60.0%)**（v3 最高 **22/30 = 73.3%**） | **13/15 (86.7%)** | **1/29 (3.4%)** | 10/40 (25.0%，其中 9 例为 `adl-30..40` 主动躺床/垫子) | **232 ms / 1633 ms** |

> 关键结论：
> - **按 Phase 4.8 约定划分的 `fall-01..15` 达到 13/15 = 86.7% 召回**，全量 18 例命中样本 **P50 延迟 232 ms**（全量 30 跌倒为 18/30 = 60.0%，仍属探索性评估，需独立新采集盲测验证）；
> - **日常弯腰/坐下/蹲下/行走（`adl-01..29`）误报仅 1/29 = 3.4%**（全量 40 ADL 误报为 10/40 = 25.0%）；
> - 剩余 9 例误报全部集中在 UR Fall 的 `adl-30..40`（人在床/垫子上快速躺下），这正是需要配合 **Scene Profile 安全区 ROI（床/沙发）+ Qwen3.5-2B 语义复核** 的典型场景。

### 2.2 自动化单元测试与多动作隔离

- 全部 **82 项单元测试 PASS**（`tests/test_scene_and_fall_opt.py`、`tests/test_pose_action.py` 及全部既有跌倒/去重/VLM/配置回归测试）：
  - 房间过滤“滑雪”、马路过滤“做饭”：100% 拦截；
  - 瑜伽慢趴（4.5s）、俯卧撑周期起伏、深蹲、弯腰、坐下、画面边缘走出、目标消失：0 误报；
  - 8 类动作（`fall / pushup / yoga / lie_down / squat / bend / sit / stand_walk`）受控序列：8/8 正确区分，单帧分类耗时 `<0.1 ms`。

### 2.3 Jetson 实机资源与无停服验证

- 线上 6 个 `ec-*` 服务（含 `event_sim` + `Qwen3.5-2B ctx=4096` + `object-tracking`）全程 **0 中断**；
- 实机内存：总 `7619 MiB`，线上常驻已用 `~4710 MiB`，可用约 `2.0–2.6 GiB`；
- **真实 `yolo11n-pose_fp16.engine` 板端实测（2026-12-31 补齐）**：暂停 `ec-camera` 后使用 `--memPoolSize=workspace:2048M` 一次性编译成功（9.2 MB，耗时 552.4 s，修正了 `trtexec` 不识别 `MiB` 后缀的脚本 Bug）。实机 `trtexec` 推理实测：**mean `4.98 ms` / GPU Compute `4.50 ms` / P95 `4.94 ms`（吞吐 `221.5 FPS`）**；部署到 `live-r3` 后与 `yolo11n_fp16.engine` + `Qwen3.5-2B (ctx=4096)` + `object-tracking` 同时常驻运行，全部 6 个 `ec-*` 服务 `active`，可用内存仍余 **`2518 MiB`**（总 `7619 MiB`）。

---

## 3. 数据集扩充结论

**必须扩充数据集**（当前 UR Fall 仅 30 跌倒 + 40 ADL，无人员 ID、无 `warn` 类、无瑜伽/俯卧撑/深蹲/边缘走出/马路/厨房样本）：
1. 公开补充：Le2i Fall / UP-Fall（补足 ≥50 独立跌倒）+ 健身/日常短视频（瑜伽、俯卧撑、深蹲、弯腰、主动躺下每类 15–20 段）；
2. 实机采集：用 Jetson 上的 C922 在实际房间/桌前机位录制 8 类动作 × 每类 5–10 段，按人/拍摄批次严格隔离训练与测试集。
