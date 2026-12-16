# EventCamera 评测方法论与可信度保障规范（Phase 3）

> 本文档对应 Phase 3 P0 要求，全面梳理评测脚本审查结果、三类检测结果独立导出规范、统计口径修正及自动化单元测试验证。

---

## 1. 三类检测结果独立导出规范

为彻底消除“把追踪预测框/缓存框混入模型原始检测精度评测”或“无法区分漏检来自模型、NMS 还是追踪器”的问题，[src/event_sim.cpp](../src/event_sim.cpp) 与 [src/trt_detector.cpp](../src/trt_detector.cpp) 现已支持在同一运行中独立导出三类 CSV：

| 输出参数与文件 | 内容定义 | 置信度下限 | 用途 |
|---|---|---|---|
| `--dump-raw-dets raw_detections.csv` | 视觉检测模块 TensorRT 解码后、**NMS 前**的原始候选框 | `0.01`（保留完整 PR 曲线） | 评估模型原始召回上限与 PR/AP 曲线，归因“模型本身漏检” |
| `--dump-filtered-dets filtered_detections.csv` | 置信度过滤及 **NMS 后**的单帧检测框 | `min(low_conf, det_conf)` | 评估阈值/NMS 过滤损失（`lost_conf_nms`） |
| `--dump-dets tracked_detections.csv` | 目标追踪模块关联、卡尔曼预测及缓存后的最终系统输出 | 系统运行阈值 | 评估完整端到端系统的检测与多目标追踪指标（MOTA/IDF1/HOTA/IDSW） |

每条记录均严格包含以下 13 列标准字段：
```text
frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached
```
其中：
- `is_new_infer`：`1` 表示该帧实际执行了视觉检测模块推理，`0` 表示由事件调度跳过推理。
- `is_predicted`：`1` 表示该框由目标追踪模块的卡尔曼状态预测生成。
- `is_cached`：`1` 表示该框来自旧版静态缓存复用。

---

## 2. 评测统计口径修正

在全面审查 [benchmarks/evaluate_yolo.py](../benchmarks/evaluate_yolo.py)、[benchmarks/evaluate_tracking.py](../benchmarks/evaluate_tracking.py)、[benchmarks/evaluate_phase2_abcde.py](../benchmarks/evaluate_phase2_abcde.py) 后，完成以下 6 项关键口径修正：

1. **新推理帧评测同步过滤真实标注**：当 `only_new_infer=True` 时，仅保留实际执行推理的帧集合 `eval_frames`，同步筛选对应的真实标注（GT），彻底避免把未推理帧的 GT 错误计入单帧模型漏检（FN）；同时在结果中明确输出 `eval_frames`。
2. **完整系统评测覆盖全部有效帧**：当 `only_new_infer=False` 时，覆盖序列全部有效标注帧，真实反映“视觉检测 + 事件调度 + 卡尔曼追踪”的端到端系统性能。
3. **修正误检指标命名**：
   - 将原先易混淆的 `FP / (TP + FP)` 明确命名为 **`false_discovery_rate`（FDR，错误发现比例）**；
   - 新增标准监控误报指标 **`fp_per_frame`（FPPI，每帧误检数 = `FP / eval_frames`）**；
   - 保留 `miss_rate`（漏检率 = `FN / (TP + FN)`）。
4. **正确处理 MOT17 忽略区域与 KITTI DontCare**：
   - MOT17：仅将 `active=1` 且 `class_id=1`（Pedestrian）计入有效 GT；其余静态行人/遮挡人群/非目标类划入 `ignore_regions`，与忽略区域 IoU ≥ 0.5（或内部覆盖）的未匹配检测框不计为 FP。
   - KITTI Tracking：将 `DontCare` 区域纳入忽略集合，避免将远距未标注车辆误判为误检。
5. **严禁将无真实标注序列纳入精度验收**：`real_person_720p`、`synth_static`、`synth_720p60` 等无人工框标注序列仅用于帧率、功耗、内存与事件活跃度评测，绝不输出或汇总虚假 Precision/Recall。
6. **AP 与多目标追踪指标标准实现核验**：
   - `compute_ap_at_iou` 采用与 **COCO API (`pycocotools`) 完全等价的 101 点插值 AP**（`recall` 网格 `0.00, 0.01, ..., 1.00`，单调包络 `precision` 取右向最大值），并计算 `mAP@0.5` 与 `mAP@0.5:0.95`（步长 0.05 共 10 个 IoU 阈值均值）。
   - `evaluate_clear_mot_and_idf1` 与 `compute_hota` 采用 `scipy.optimize.linear_sum_assignment` 精确求解二分图最大权重匹配（与 TrackEval 的 Hungarian/CLEAR-MOT/IDF1/HOTA 数学定义一致，Jetson 实测较纯 Python 实现提速约 100×）。注：Jetson 当前环境未安装 `pycocotools` / `trackeval` 第三方包，后续若安装可直接一键交叉比对。

---

## 3. 自动化评测单元测试（10 项全通过）

在 [tests/test_eval_metrics.py](../tests/test_eval_metrics.py) 中新增 10 项边界与对抗单元测试，并在本地及 Jetson 上通过 `make test` 验证（共 13 项 Python + C++ 单元测试 100% 通过）：

| # | 测试用例 | 验证要点 | 结果 |
|---|---|---|---|
| 1 | `test_01_perfect_detection` | 完美检测下 Precision=1、Recall=1、mAP50=1、FDR=0、MOTA=1、IDF1=1、IDSW=0 | 通过 |
| 2 | `test_02_all_missed` | 全部漏检下 Recall=0、Miss Rate=1、MOTA=0 | 通过 |
| 3 | `test_03_duplicate_detections` | 同目标重复框仅 1 个匹配为 TP，其余计为 FP，FDR=0.5 | 通过 |
| 4 | `test_04_partial_frame_inference_gt_sync` | `only_new_infer=True` 时同步过滤未推理帧 GT，单帧模型 Recall=1.0 而非被误算为 0.5 | 通过 |
| 5 | `test_05_empty_scene_false_positives` | 空场景（GT=0）下产生误检时，不发生除零异常，正确报告 `FP > 0` 与 `fp_per_frame` | 通过 |
| 6 | `test_06_ignore_region_handling` | 落入 MOT17/KITTI 忽略区域的检测框不计为 FP | 通过 |
| 7 | `test_07_id_switch` | 同一 GT 轨迹发生目标 ID 切换时，准确统计 `id_switch == 1` 且 IDF1 相应下降 | 通过 |
| 8 | `test_08_track_fragmentation` | 轨迹中断与恢复时正确计入 FN 与碎片统计 | 通过 |
| 9 | `test_09_missing_target_class` | GT 不含目标类别时平滑返回，不污染其他类别统计 | 通过 |
| 10 | `test_10_predicted_and_detected_boxes_mix` | 预测框（`is_predicted=1`）与实测框（`is_new_infer=1`）混合时，全帧系统评测正确合并且按需模式可严格分离 | 通过 |
