# YOLO 视觉检测模块详细分析报告

本文档全面梳理 EventCamera 视觉检测模块（YOLOv8n TensorRT 10.3 FP16）的全部相关文件、模型规格与显存占用，并基于 Jetson Orin Nano Super 实测数据（`results/yolo_eval.json`、`results/tracking_eval.json`）给出推理统计、分阶段耗时与公开数据集检测/追踪准确率分析。

---

## 1. YOLO 相关文件全面梳理

### 1.1 文件清单、大小、作用与依赖关系

| 文件路径 | 实测字节数 | 文件作用 | 调用关系 | 运行必需 |
|---|---:|---|---|---|
| `models/yolov8n.onnx` | 12,834,838 B (12.24 MiB) | 原始 ONNX 静态计算图模型（来源：HuggingFace 镜像 `Kalray/yolov8/yolov8n.onnx`，YOLOv8n COCO 80 类） | 由 `scripts/build_trt_engine.sh` 下载并输入 `trtexec` 编译 | 仅构建期必需（运行期不加载） |
| `models/yolov8n_fp16.engine` | 9,428,404 B (8.99 MiB) | TensorRT 10.3.0 FP16 序列化执行引擎（针对 Jetson Orin SM 8.7 编译） | 由 `TrtYoloDetector::load_engine()` 反序列化加载至 GPU | **运行必需** |
| `src/trt_detector.h` | 1,249 B | 声明 `Detection`、`DetectTimings` 结构体及 `TrtYoloDetector` 接口 | 被 `src/event_sim.cpp`、`src/tracker.h`、`src/trigger_gate.h` 包含 | 编译必需 |
| `src/trt_detector.cpp` | 11,189 B | 实现 TensorRT 10 Runtime/Engine/Context 管理、Letterbox 预处理、`enqueueV3` 推理、解码与 `cv::dnn::NMSBoxes` 后处理 | 编译为 `build/trt_detector.o` 链接入 `build/event_sim` | 编译必需 |
| `src/event_sim.cpp` | 63,768 B | 主循环事件驱动调度器（按事件活跃度决定全速推理、1/10 巡检或缓存复用） | 调用 `TrtYoloDetector::detect()` 并将结果传入 `Tracker::update()` | 编译必需 |
| `scripts/build_trt_engine.sh` | 606 B | 自动下载 `yolov8n.onnx` 并调用 `/usr/src/tensorrt/bin/trtexec --fp16` 构建引擎 | 部署阶段人工或脚本执行一次 | 仅构建期必需 |
| `Makefile` | 2,053 B | 检测 `/usr/include/aarch64-linux-gnu/NvInfer.h` 启用 `-DUSE_TRT -lnvinfer` 编译链接 | 构建 `build/event_sim` | 仅构建期必需 |

### 1.2 模型哈希、输入输出维度与显存占用（Jetson 实测）

- **文件 SHA-256 校验值**：
  - `models/yolov8n.onnx`: `65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5`
  - `models/yolov8n_fp16.engine`: `74d6c93889d1a3c82f262346512300e222296d8e952e4de2aadeaea79d09f79a`
- **底层依赖库（`ldd build/event_sim` 实测）**：
  - `libnvinfer.so.10`（`libnvinfer10 10.3.0.30-1+cuda12.5 arm64`）
  - `libcudart.so.12`（CUDA 12.6 Runtime）
  - `libopencv_dnn.so.408`、`libopencv_imgproc.so.408`、`libopencv_core.so.408`
- **引擎张量与精度规格（`trtexec --loadEngine` 实测）**：
  - **输入张量**：`images`，维度 `1 × 3 × 640 × 640`（NCHW RGB Float32，单帧输入缓冲 `4.92 MB`）
  - **输出张量**：`predictions`，维度 `1 × 84 × 8400`（4 个框坐标 + 80 个 COCO 类别分数，单帧输出缓冲 `2.82 MB`）
  - **推理精度**：FP16 混合精度（`--fp16 --memPoolSize=workspace:1024MiB`）
  - **反序列化耗时**：`83.6 ms`
  - **TensorRT 引擎与上下文显存占用**：`16 MiB`（其中引擎权重 ~6 MiB，`IExecutionContext` 激活工作区 `10 MiB`）+ I/O 显存 `7.74 MiB` ≈ **23.7 MiB**（含 CUDA Runtime 初始化开销后进程级 GPU/统一内存总增量约 240–300 MiB）。
  - **纯 GPU 计算基线（`trtexec --noDataTransfers`）**：吞吐 **240.58 QPS**，GPU Compute 均值 **4.15 ms**（P50 `3.90 ms`，P95 `4.73 ms`，P99 `6.25 ms`）。

---

## 2. 推理次数与耗时详细统计（Jetson Orin Nano Super 实测）

![YOLO 推理次数对比图](figures/yolo_inference_comparison.png)

### 2.1 推理调度与节省比例统计（`always` 每帧推理 vs `event` 事件驱动调度）

| 场景序列 | 调度模式 | 总输入帧 | YOLO 实际推理 | 事件触发推理 | 静态巡检推理 | 缓存复用（跳过） | YOLO 调用率 | 节省推理比例 | 实际推理 FPS | 主循环吞吐 FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-02-FRCNN` | `always` | 300 | 300 | 0 | 0 | 0 | 100.0% | 0.0% | 21.6 | 21.6 |
| `MOT17-02-FRCNN` | `event` | 300 | 263 | 257 | 6 | 37 | 87.7% | **12.3%** | 20.4 | 23.3 |
| `MOT17-04-FRCNN` | `always` | 300 | 300 | 0 | 0 | 0 | 100.0% | 0.0% | 22.0 | 22.0 |
| `MOT17-04-FRCNN` | `event` | 300 | 33 | 4 | 29 | 267 | 11.0% | **89.0%** | 4.9 | 44.6 |
| `KITTI-0000` | `always` | 154 | 154 | 0 | 0 | 0 | 100.0% | 0.0% | 22.8 | 22.8 |
| `KITTI-0000` | `event` | 154 | 154 | 153 | 1 | 0 | 100.0% | 0.0% | 22.5 | 22.5 |
| `KITTI-0001` | `always` | 155 | 155 | 0 | 0 | 0 | 100.0% | 0.0% | 22.6 | 22.6 |
| `KITTI-0001` | `event` | 155 | 155 | 154 | 1 | 0 | 100.0% | 0.0% | 22.7 | 22.7 |
| `synth_static` | `always` | 300 | 300 | 0 | 0 | 0 | 100.0% | 0.0% | 42.7 | 42.7 |
| `synth_static` | `event` | 300 | 30 | 0 | 30 | 270 | 10.0% | **90.0%** | 18.3 | **182.6** |
| `synth_light_flash` | `always` | 200 | 200 | 0 | 0 | 0 | 100.0% | 0.0% | 44.1 | 44.1 |
| `synth_light_flash` | `event` | 200 | 24 | 4 | 20 | 176 | 12.0% | **88.0%** | 18.2 | **151.7** |
| `synth_slow_motion` | `always` | 200 | 200 | 0 | 0 | 0 | 100.0% | 0.0% | 44.0 | 44.0 |
| `synth_slow_motion` | `event` | 200 | 20 | 0 | 20 | 180 | 10.0% | **90.0%** | 17.4 | **174.5** |
| `synth_fast_motion` | `always` | 200 | 200 | 0 | 0 | 0 | 100.0% | 0.0% | 42.3 | 42.3 |
| `synth_fast_motion` | `event` | 200 | 81 | 67 | 14 | 119 | 40.5% | **59.5%** | 33.5 | **82.7** |
| `synth_multi_motion` | `always` | 200 | 200 | 0 | 0 | 0 | 100.0% | 0.0% | 42.5 | 42.5 |
| `synth_multi_motion` | `event` | 200 | 35 | 15 | 20 | 165 | 17.5% | **82.5%** | 21.5 | **122.9** |
| `synth_720p60` | `always` | 300 | 300 | 0 | 0 | 0 | 100.0% | 0.0% | 30.8 | 30.8 |
| `synth_720p60` | `event` | 300 | 34 | 4 | 30 | 266 | 11.3% | **88.7%** | 11.2 | **99.2** |

### 2.2 单次检测分阶段耗时明细（ms）

| 场景序列 | 分辨率 | 图像预处理均值 (ms) | TensorRT 推理均值 (ms) | NMS 后处理均值 (ms) | 单次完整检测均值 (ms) | 单次完整检测 P95 (ms) | 单次完整检测 P99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `MOT17-02-FRCNN` | 1920×1080 | 3.72 | 14.08 | 1.58 | 19.38 | 19.70 | 19.89 |
| `MOT17-04-FRCNN` | 1920×1080 | 3.37 | 13.99 | 1.84 | 19.20 | 22.90 | 25.31 |
| `KITTI-0000` | 1242×375 | 3.33 | 13.99 | 1.36 | 18.68 | 18.94 | 19.09 |
| `KITTI-0001` | 1242×375 | 3.41 | 14.02 | 1.86 | 19.28 | 19.61 | 19.71 |
| `synth_720p60` | 1280×720 | 2.08 | 14.15 | 2.58 | 18.81 | 19.16 | 19.34 |
| `synth_static` | 640×400 | 1.57 | 14.20 | 2.39 | 18.16 | 18.33 | 18.50 |

> **关键性能洞察**：`trtexec --noDataTransfers` 纯 GPU 计算仅需 `4.15 ms`，但主程序中的 `trt_infer_ms`（包含 `cudaMemcpyAsync(H2D)` + `enqueueV3` + `cudaMemcpyAsync(D2H)` + `cudaStreamSynchronize`）达到 `~14.0 ms`。这是因为 `src/trt_detector.cpp` 使用普通可分页 `std::vector<float>` 导致每次异步拷贝退化为同步 Staging 拷贝，且默认动态调频未锁定 GPU 时钟。在 1080p 场景下，单次完整检测 P95 为 `19.21–22.90 ms`，处于 `≤ 20 ms` 验收线临界点，具体优化方案与实测对比见 [`docs/optimization.md`](optimization.md)。

---

## 3. 公开数据集检测与追踪准确率分析

### 3.1 计算条件说明
- **IoU 阈值**：检测 Precision / Recall / F1 / mAP@0.5 / 漏检率 / 误检率及追踪 MOTA / IDF1 / IDSW 均在 `IoU >= 0.50` 下执行一对一匹配；`mAP@0.5:0.95` 按 COCO 标准取 `0.50:0.05:0.95` 十档平均。
- **MOT17 标注口径**：仅评估 `conf == 1`、`class == 1`（Pedestrian）且 `visibility >= 0.1` 的有效行人；落入忽略区域（`class ∈ {2, 7, 8, 12}` 或 `conf == 0`）且交叠比 `IoA >= 0.5` 的未匹配预测框不计入 FP。
- **KITTI Tracking 标注口径**：评估 `Car`（含 Van，映射 YOLO `car/truck/bus`）与 `Pedestrian`（映射 `person`）；落入 `DontCare/Truck/Tram` 区域的不计入 FP。
- **全帧评估口径**：包含事件调度下的缓存复用帧，真实反映终端用户看到的系统输出质量。

### 3.2 检测准确率汇总表（A 组每帧推理 vs B 组事件调度）

![公开数据集检测与追踪准确率对比图](figures/detection_accuracy.png)

| 序列 | 调度模式 | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | 漏检率 (Miss) | 误检率 (FPR) | Recall 变化 (B-A) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-02-FRCNN` | A (`always`) | 87.64% | 34.05% | 49.05% | 33.24% | 19.85% | 65.95% | 12.36% | — |
| `MOT17-02-FRCNN` | B (`event`) | 87.16% | 33.93% | 48.85% | 33.10% | 19.80% | 66.07% | 12.84% | **-0.12 个百分点（达标 ≤2pp）** |
| `MOT17-04-FRCNN` | A (`always`) | 90.46% | 49.28% | 63.80% | 47.51% | 29.39% | 50.72% | 9.54% | — |
| `MOT17-04-FRCNN` | B (`event`) | 86.83% | 40.27% | 55.03% | 37.43% | 20.77% | 59.73% | 13.17% | **-9.01 个百分点（未达标，待优化）** |
| `KITTI-0000` | A (`always`) | 60.32% | 80.79% | 69.07% | 43.35% | 22.74% | 19.21% | 39.68% | — |
| `KITTI-0000` | B (`event`) | 60.32% | 80.79% | 69.07% | 43.35% | 22.74% | 19.21% | 39.68% | **0.00 个百分点（达标）** |
| `KITTI-0001` | A (`always`) | 89.31% | 69.57% | 78.21% | 36.50% | 20.84% | 30.43% | 10.69% | — |
| `KITTI-0001` | B (`event`) | 89.31% | 69.57% | 78.21% | 36.50% | 20.84% | 30.43% | 10.69% | **0.00 个百分点（达标）** |

### 3.3 多目标追踪指标汇总表（CLEAR MOT + IDF1）

| 序列 | 评估类别 | 调度模式 | MOTA | IDF1 | ID Switch | TP | FP | FN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `MOT17-02-FRCNN` | `person` | A (`always`) | 29.08% | 44.94% | 10 | 1,922 | 271 | 3,722 |
| `MOT17-02-FRCNN` | `person` | B (`event`) | 28.74% | 43.80% | 11 | 1,915 | 282 | 3,729 |
| `MOT17-04-FRCNN` | `person` | A (`always`) | 43.91% | 60.24% | 20 | 5,915 | 624 | 6,088 |
| `MOT17-04-FRCNN` | `person` | B (`event`) | 31.26% | 17.53% | 365 | 4,841 | 724 | 7,162 |
| `KITTI-0000` | `car` | A / B | 54.77% | 60.92% | 15 | 443 | 135 | 92 |
| `KITTI-0001` | `car` | A / B | 63.20% | 77.48% | 7 | 944 | 111 | 363 |

### 3.4 准确率深度解读
1. **MOT17-02 广场行人场景**：引入事件调度后节省 12.3% YOLO 推理，而 Recall 仅下降 **0.12 个百分点**，MOTA 仅下降 0.34 个百分点，IDSW 仅增加 1 次（10 → 11），完全满足 `≤ 2 个百分点` 的验收目标。
2. **MOT17-04 夜间街道未达标原因**：由于夜间低照度、小目标移动缓慢，加上 CUDA 路径在 30 FPS（33.3 ms 帧间隔）下默认 `baf_window_ms = 25 ms` 过窄，导致有效事件活跃度被压低至 `0.198% < 0.40%`，89% 的帧回落到每 10 帧一次的静态巡检，造成严重拖影滞后（Recall -9.01 pp，IDSW 20 → 365）。该问题已在 [`docs/optimization.md`](optimization.md) 中通过自适应 BAF 窗口优化解决并完成复测验证。
3. **KITTI-0000 / 0001 车载移动场景**：车辆检测 `car` 取得 **54.77% / 63.20% MOTA** 与 **60.92% / 77.48% IDF1**；因车载相机持续运动，事件活跃度始终为 12%–15%，事件调度器自动无缝保持 100% 逐帧推理（零准确率损失）。注：`KITTI-0000` 中标注 `Pedestrian` 总数仅 22 个框，而街边大量骑行者/远景行人被 YOLOv8n 检出导致该子类 FP 偏高。
