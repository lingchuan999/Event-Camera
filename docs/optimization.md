# 性能瓶颈分析与优化前后对照报告

本文档针对基线实测中暴露的未达标指标与核心性能瓶颈，给出根因定位、已落地的工程优化方案、优化前后 Jetson Orin Nano Super 实测对照数据（`results/optimization_eval.json` vs `results/yolo_eval.json`），以及下一阶段进阶优化建议。

---

## 1. 基线未达标项与核心瓶颈根因分析

### 1.1 瓶颈一：30 FPS 夜间低照度场景下固定 BAF 窗口过窄（`MOT17-04` 召回率未达标）
- **现象**：基线测试中，`MOT17-04-FRCNN`（1920×1080 @ 30 FPS）在事件调度模式（B 组）下，Recall 从 `49.28%` 降至 `40.27%`（**-9.01 个百分点**，未满足 `≤ 2 个百分点` 目标），IDSW 由 `20` 飙升至 `365`。
- **根因定位**：
  - 30 FPS 视频的帧间隔为 `33.33 ms`，而默认 `baf_window_ms = 25.0 ms`。
  - CUDA 路径（`src/event_cuda.cu`）全图并行读取 `d_last_ts` 时，上一帧相邻像素的时间戳与当前帧相差 `33.33 ms > 25.0 ms`，导致大量真实运动边缘事件被 BAF 误滤，活跃度被压低至 `0.198%`（低于 `0.40%` 调度阈值），89% 的帧被迫退化为 1/10 巡检。

### 1.2 瓶颈二：TensorRT I/O 使用可分页内存导致推理耗时临界（`detect P95 > 20 ms`）
- **现象**：`trtexec --noDataTransfers` 纯 GPU 计算仅 `4.15 ms`，但 `TrtYoloDetector::detect()` 实测 `trt_infer_ms` 达 `~14.0 ms`，在 `MOT17-04 always` 下 `detect_total_ms` P95 达到 `22.90 ms`（超过 `≤ 20 ms` 验收线）。
- **根因定位**：`src/trt_detector.cpp` 原先使用 `std::vector<float>`（可分页主机内存）作为 `h_input`（4.92 MB）和 `h_output`（2.82 MB）缓冲，`cudaMemcpyAsync` 无法走零拷贝 DMA，退化为同步 Staging 内存拷贝。

### 1.3 瓶颈三：主循环同步 JPEG 编解码（1080p 主循环帧率受限）
- **现象**：1080p 离线回放开启 Web 推流时主循环仅 `17–18 FPS`，无 Web 推流时 `22 FPS`。
- **根因定位**：`WebConsoleServer::update_frame()` 在主循环线程内同步执行 `cv::hconcat` + `cv::resize` + `cv::imencode(".jpg")`（1080p 约 12–15 ms），且 `cv::imread` 同步解码磁盘 JPEG 占用 ~15 ms CPU。

---

## 2. 已落地优化方案与优化前后实测对照

本次已在 `feat/comprehensive-benchmark` 分支中落地两项零破坏性核心优化，并在 Jetson Orin Nano Super 上完成编译、单元测试（全部通过）及同条件复测：

1. **优化 A（CUDA Pinned Memory 锁页内存）**：在 `src/trt_detector.cpp` 中将 `h_input`、`h_output` 替换为 `cudaHostAlloc(..., cudaHostAllocDefault)` 并在析构时 `cudaFreeHost` 释放，消除 `cudaMemcpyAsync` 的分页拷贝阻塞。
2. **优化 B（帧率自适应 BAF 时间窗口）**：在 `src/event_sim.cpp` 中针对已知源帧率的序列自动扩展有效 BAF 窗口 `eff_baf_window = max(baf_window_ms, 1.25 * (1000.0 / source_fps))`（30 FPS 下由 `25.0 ms` 自适应为 `41.67 ms`，60 FPS 仍保持 `25.0 ms`）。

### 优化前后 Jetson Orin Nano Super 实测对照表

| 测试序列与模式 | 指标 | 优化前基线 | 优化后实测 | 变化幅度 | 验收状态 |
|---|---|---:|---:|---:|---|
| 640×400 合成基准 (`--benchmark 100`) | 平均帧率 (FPS) | 49.58 FPS | **54.23 FPS** | **+9.4%** | 达标 |
| `MOT17-04-FRCNN` (`always`) | 检测耗时均值 / P95 (ms) | 19.20 / **22.90** | **18.04 / 18.41** | **-1.16 / -4.49 ms (-19.6%)** | 未达标 → **达标 (≤20 ms)** |
| `MOT17-04-FRCNN` (`event`) | 检测耗时均值 / P95 (ms) | 19.03 / 19.21 | **17.93 / 18.17** | **-1.10 / -1.04 ms** | **达标** |
| `MOT17-04-FRCNN` (`event`) | Recall / 相对 A 组下降 | 40.27% (**-9.01 pp**) | **49.28% (0.00 pp)** | **+9.01 pp** | 未达标 → **达标 (≤2 pp)** |
| `MOT17-04-FRCNN` (`event`) | mAP@0.5 / F1-Score | 37.43% / 55.03% | **47.51% / 63.80%** | **+10.08 pp / +8.77 pp** | 显著提升 |
| `MOT17-02-FRCNN` (`always`) | 检测耗时均值 / P95 (ms) | 19.38 / 19.70 | **17.98 / 18.38** | **-1.40 / -1.32 ms** | **达标** |
| `MOT17-02-FRCNN` (`event`) | 检测耗时均值 / P95 (ms) | 18.96 / 19.32 | **18.24 / 18.57** | **-0.72 / -0.75 ms** | **达标** |
| `synth_720p60` (`always`) | 检测耗时均值 / P95 (ms) | 18.81 / 19.16 | **17.41 / 17.63** | **-1.40 / -1.53 ms** | **达标** |
| `synth_720p60` (`event`) | 检测耗时均值 / P95 (ms) | 16.99 / 17.70 | **15.68 / 16.62** | **-1.31 / -1.08 ms** | **达标** |
| `synth_720p60` (`event`) | 节省推理比例 / 主循环吞吐 | 88.7% / 99.2 FPS | **88.7% / 101.9 FPS** | **+2.7 FPS**（保持 88.7% 节省） | **达标** |

---

## 3. 下一阶段进阶优化路线建议

针对尚未达到 60 FPS 满帧上限的场景，建议按投入产出比依次推进：

1. **Web 预览 JPEG 编码异步化（高收益，低风险）**：
   - 将 `WebConsoleServer::update_frame()` 中的 `cv::hconcat` + `cv::imencode(".jpg")` 移出主循环至独立后台编码线程（容量=1 覆盖最新帧），预计可将 720p/1080p 主循环单帧耗时再降低 **6–12 ms**。
2. **YOLO 预处理 CUDA Kernel 化（中收益）**：
   - 将 `TrtYoloDetector::detect()` 中的 CPU `cv::resize` + Letterbox + BGR→RGB NCHW 循环（1080p 耗时 `~3.1 ms`）迁移至 CUDA Kernel 直接写入 `d_input`，同时使用 Jetson Unified Memory (`cudaMallocManaged`) 或硬件 NVJPG 减少内存拷贝。
3. **CUDA BAF 双缓冲确定性化（稳定性提升）**：
   - 为 `d_last_ts_` 引入只读/只写双缓冲（`d_last_ts_prev_` / `d_last_ts_curr_`），消除 `dvs_event_kernel` 内同帧 warp 执行顺序带来的非确定性微弱差异，使 CUDA 与 CPU 后端在任何帧率下实现像素级一致的事件输出。
4. **C922 Pro 实机部署后固定 GPU/EMC 频率**：
   - 在实机验收阶段结合 `jetson_clocks` 锁定频率，消除动态调频带来的 `trt_infer_ms` 冷启动波动（实测显示满频下 `det_ms` 可进一步收敛至 `13–15 ms`）。
