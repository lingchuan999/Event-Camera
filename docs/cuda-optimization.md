# CUDA 预处理优化、异步 Web 预览与在线参数工程化报告

本文档记录第二阶段 **P1.1（Web 预览异步化）**、**P1.2（事件参数在线调整与权限控制）** 及 **P1.3（CUDA YOLO 预处理 Kernel 优化）** 的独立实测对照结果（原始数据见 [`results/phase2/event_consistency.json`](../results/phase2/event_consistency.json)）。

---

## 1. CUDA YOLO 预处理 Kernel 独立消融实测（P1.3）

在保留第一阶段 TensorRT Pinned Memory 优化的基础上，新增 `src/yolo_preprocess.cu`（`yolo_letterbox_preprocess_kernel`），在 GPU 端一次完成双线性 Letterbox 缩放、灰边填充（`114`）、BGR→RGB 通道重排、HWC→NCHW 布局转换与 `/255.0f` 归一化并直接写入 `d_input`，彻底省去 CPU 循环与 `4.92 MB` Float32 主机到设备拷贝（仅拷贝原始 `uint8` BGR 图）。

通过 `--cuda-pre 0` vs `--cuda-pre 1` 独立开关在 Jetson Orin Nano Super 上实测对比（每序列预热 20 帧 + 实测 150 帧）：

| 场景序列 | 分辨率 | 预处理方式 | 预处理均值 (ms) | TensorRT 推理均值 (ms) | NMS 后处理均值 (ms) | 单次完整检测均值 (ms) | 单次完整检测 P95 (ms) | 净提速 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `MOT17-02-FRCNN` | 1920×1080 | CPU (`--cuda-pre 0`) | 3.15 | 12.94 | 2.32 | 18.42 | 18.90 | 基线 |
| `MOT17-02-FRCNN` | 1920×1080 | **CUDA Kernel (`--cuda-pre 1`)** | **2.16 (-31.4%)** | **12.37** | 2.51 | **17.04** | **17.72** | **-1.38 ms (-7.5%)** |
| `synth_720p60` | 1280×720 | CPU (`--cuda-pre 0`) | 2.06 | 12.96 | 2.76 | 17.79 | 18.03 | 基线 |
| `synth_720p60` | 1280×720 | **CUDA Kernel (`--cuda-pre 1`)** | **1.52 (-26.2%)** | **12.38** | 2.86 | **16.76** | **17.34** | **-1.03 ms (-5.8%)** |
| `synth_static` | 640×400 | CPU (`--cuda-pre 0`) | 1.53 | 12.91 | 2.78 | 17.23 | 17.51 | 基线 |
| `synth_static` | 640×400 | **CUDA Kernel (`--cuda-pre 1`)** | **0.88 (-42.5%)** | **12.22** | 2.70 | **15.81** | **16.47** | **-1.42 ms (-8.2%)** |

- **结论**：叠加第一阶段 Pinned Memory 与第二阶段 CUDA 预处理 Kernel 后，全分辨率单次完整检测 P95 稳定压低至 **`16.47–17.72 ms`**，距 `≤ 20 ms` 验收线留出超过 `2.2 ms` 安全余量。

---

## 2. Web 预览异步化与多客户端实测（P1.1）

### 2.1 架构升级
在 `src/event_sim.cpp` 的 `WebConsoleServer` 中将 JPEG 编码移出视觉主循环：
- 新增独立后台编码线程 `encode_thread_`，主循环仅在 `stream_clients_ > 0` 时深拷贝最新双画面与极性图至容量 = 1 的 Drop-Oldest 槽位后立即返回。
- 零浏览器且零录像客户端连接时**完全跳过画面合成与 JPEG 编码**。
- 多客户端共享同一份 `latest_jpeg_`，绝不重复编码。

### 2.2 独立对比实测（`synth_720p60`，200 帧）

| 运行模式 | 连接客户端数 | 主循环平均 FPS | Web 唯一画面 FPS (`unique_web`) | Web 网络接收 FPS (`rx`) | 结论 |
|---|---:|---:|---:|---:|---|
| `web_off`（关闭 HTTP 服务） | 0 | 27.09 | 0.00 | 0.00 | 无推流基准 |
| `async_0client`（异步开启，无连接） | 0 | **26.80** | 0.00 | 0.00 | 零客户端跳过编码，开销仅 ~1% |
| `sync_1client`（第一阶段同步编码） | 1 | 22.60 | 25.21 | 25.08 | 同步编码拖累主循环 -16.6% |
| `async_1client`（第二阶段异步编码） | 1 | **24.85 (+10.0%)** | **28.06** | 27.92 | 主循环提速 +10.0%，吞吐显著恢复 |
| `async_3clients`（3 并发客户端） | 3 | **24.57** | **27.76** | 27.62 | 3 客户端共享单次编码，帧率仅差 0.28 FPS |

### 2.3 第一阶段“Web 接收帧率高于主循环帧率”统计偏差说明
经代码核查与实测确认，出现 `web_unique_fps (28.06) > loop_fps (24.85)` 的原因为：**`loop_fps` 分母使用整个 `event_sim` 子进程墙钟耗时（包含 TensorRT 引擎加载 + 20 帧 warmup 预热约 1.1 s），而 MJPEG 探针仅从收到第 1 帧开始计时至最后一帧结束**。第二阶段评测中已分别独立统计 `unique_web_fps`（按 `X-Shape` 中 `frame_seq` 去重后的唯一画面帧率）、`web_rx_fps` 与主循环稳态处理帧率，避免口径混淆。

---

## 3. 在线参数调整与权限控制（P1.2）

在 `WebConsoleServer` 中已实现全部 11 项参数的线程安全在线调整、范围限幅校验、事件历史安全重置与变更审计（写入 `<runtime>/config_audit.log`）：
- **事件参数**：`threshold [0.05, 0.80]`、`refractory_ms [0, 100]`、`baf_window_ms [1, 200]`、`baf_kernel_size (3|5)`、`adaptive_baf (0|1)`、`tau_ms [20, 500]`（修改 `threshold` / `refractory_ms` 时自动置位 `need_event_reset` 安全重置历史状态）。
- **检测与触发参数**：`trigger_pct [0.2, 30.0]`、`cooldown_sec [0.5, 60.0]`、`conf [0.10, 0.90]`、`nms_threshold [0.10, 0.90]`、`max_detection_interval [1, 30]`。
- **预览参数**：`preview_quality [40, 95]`、`preview_width [320, 1920]`。
- **管理与安全接口**：
  - `GET /health`：返回服务健康状态与活跃流客户端数。
  - `GET /api/config/reset`：一键恢复全部默认参数并重置事件历史。
  - **Token 权限控制**：当设置环境变量 `EVENT_API_TOKEN` 时，所有 `/api/config*` 请求均须携带 `Authorization: Bearer <token>` 或 `?token=<token>`，未授权返回 `401 Unauthorized`；默认未设置时保持本地开发零配置兼容。
