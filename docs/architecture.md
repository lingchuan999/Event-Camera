# EventCamera 系统架构与数据流设计

本文档基于 **NVIDIA Jetson Orin Nano Developer Kit Super（JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0 / 7.4 GiB 统一内存）** 的实际代码实现，系统梳理 EventCamera 的七大核心模块、模块间数据流与异步调用时序。

---

## 1. 七大核心模块职责总览

系统严格划分为以下七个标准模块，主链路（1–5）运行于 C++17 / CUDA 12.6 / TensorRT 10 进程 `build/event_sim`，异步研判与存证链路（6–7）运行于独立进程 `src/vlm_worker.py` 与本地推理服务 `llama-server`，进程间通过容量为 1 的 Drop-Oldest 共享槽位与本机 HTTP/MJPEG 环回通道解耦。

| 序号 | 标准模块名称 | 核心源码文件 | 运行位置与后端 | 核心职责 |
|---|---|---|---|---|
| 1 | **图像采集模块** | `src/live_capture.h`、`src/laptop_cam_sender.cpp`、`src/event_sim.cpp` | C++ 独立采集线程 / TCP 接收 / 离线序列回放 | 支持 Logitech C922 Pro（V4L2 MJPG 720p@60fps）、笔记本 TCP 推流、离线图像序列（MOT17/KITTI/合成）与合成场景生成；采用最新帧覆盖缓冲避免驱动阻塞 |
| 2 | **事件生成与过滤模块** | `src/event_cuda.h`、`src/event_cuda.cu`、`src/event_sim.cpp` | CUDA 12.6 GPU Kernel（默认）/ CPU 回退 | 计算相邻帧对数亮度变化 `ΔL = ln(I+1) - ref`，执行极性判定（ON/OFF）、不应期过滤（默认 2 ms）、8 邻域时空相关性背景活动过滤（BAF，默认窗口 25 ms），输出极性平面、事件活跃度与运动 ROI |
| 3 | **视觉检测模块** | `src/trt_detector.h`、`src/trt_detector.cpp`、`scripts/build_trt_engine.sh` | TensorRT 10.3 FP16 进程内推理（`enqueueV3`） | 基于事件活跃度按需调度 YOLOv8n FP16（`active >= min(0.4%, trigger_pct)` 时逐帧推理，静止场景每 10 帧巡检一次，其余帧复用缓存）；完成 Letterbox 预处理、GPU 推理与 NMS 后处理 |
| 4 | **目标追踪模块** | `src/tracker.h` | C++ 进程内实时计算 | ByteTrack 两阶段匈牙利匹配 + 8 维恒速卡尔曼滤波（位置、尺寸、速度）+ 64 维色彩直方图短时重关联，输出稳定 `track_id`、轨迹点列与像素速度 `(dx, dy) px/s` |
| 5 | **触发决策模块** | `src/trigger_gate.h`、`src/event_sim.cpp` | C++ 进程内三重门控 | 综合事件活跃度门控、轨迹确认门控（`hits >= 3` 且框内变化像素占比 `>= 1%`）、全局光照突变抑制（全图变化 `>= 70%` 抑制）、同 ID 去重与 3 秒全局冷却；支持操作员 60 秒局部降敏（阈值提至 5%） |
| 6 | **多模态语义研判模块** | `src/vlm_worker.py`、`llama-server`（Qwen3.5-2B Q4_K_M + mmproj F16） | Python 后台进程 + CUDA 12.6 `llama.cpp` HTTP 服务（`127.0.0.1:8081`） | 原子认领容量=1 Drop-Oldest 触发包，发送 448×320 四格拼接图（2 帧历史 RGB + 当前 RGB + 当前事件轮廓）与目标速度 Prompt，约束输出严格 JSON `{target, action, description, level}` |
| 7 | **数据存证模块** | `src/recorder.py`、`src/vlm_worker.py`、`src/event_sim.cpp`（HTTP 服务） | Python 环形缓冲录像线程 + NVMe 持久化 | 持久化 `alerts.jsonl` 与四格抓拍图 `snapshots/*.jpg`；当研判等级为 `alert` 时，从 `127.0.0.1:8080/evidence` 环形缓冲落盘触发前后 ±5 秒双画面 `.mjpg`、时间戳索引 `.csv` 与 zlib 压缩逐像素极性 `.events` |

---

## 2. 系统总体架构图

![EventCamera 七大核心模块系统架构与数据流图](figures/system_architecture.png)

```mermaid
flowchart LR
    subgraph CAP["1. 图像采集模块"]
        CAM["V4L2 C922 / OV9782\nLiveCapture 独立线程"]
        TCP["笔记本推流\nTCP :9000"]
        SEQ["离线序列回放 / 合成源\nMOT17 / KITTI / Synth"]
    end

    subgraph EVT["2. 事件生成与过滤模块 (CUDA 12.6 / CPU)"]
        LOG["对数亮度帧差\n|Δln(I+1)| >= C"]
        REF["不应期过滤\ndt >= 2 ms"]
        BAF["8邻域 BAF 去噪\n窗口 <= 25 ms"]
    end

    subgraph VIS["3. 视觉检测模块 & 4. 目标追踪模块"]
        SCHED{"活跃度 >= 0.4%\n或 1/10 巡检?"}
        YOLO["YOLOv8n TensorRT FP16\nLetterbox -> enqueueV3 -> NMS"]
        CACHE["复用上帧缓存结果\n跳过推理"]
        TRK["Tracker\n卡尔曼预测 + 两阶段匈牙利 + 颜色签名"]
    end

    subgraph GATE["5. 触发决策模块"]
        TG["TriggerGate 三重门控\n活跃度 + 轨迹确认 + 70%光照抑制 + 3s冷却"]
        SLOT["Drop-Oldest 共享槽位\npending_trigger.json + 四格图"]
    end

    subgraph VLM["6. 多模态语义研判模块"]
        WRK["vlm_worker.py\n原子 os.replace 认领"]
        LLAMA["llama-server (:8081)\nQwen3.5-2B Q4_K_M + mmproj F16"]
    end

    subgraph REC["7. 数据存证模块 & Web 监控台"]
        WEB["WebConsoleServer (:8080)\n/stream /evidence /api/*"]
        RCD["Recorder 环形缓冲\n12s / 96MiB 上限"]
        NVME["NVMe 落盘\nalerts.jsonl / snapshots / clips"]
    end

    CAM & TCP & SEQ -->|"BGR + Gray"| LOG --> REF --> BAF
    BAF -->|"极性图 + 活跃度 + ROI"| SCHED
    SCHED -->|"是"| YOLO --> TRK
    SCHED -->|"否"| CACHE --> TG
    TRK -->|"确认轨迹 hits>=3"| TG
    TG -->|"触发"| SLOT -->|"异步零阻塞"| WRK
    WRK -->|"HTTP POST /v1/chat/completions"| LLAMA
    LLAMA -->|"严格 JSON"| WRK
    WRK -->|"抓拍 + alerts.jsonl"| NVME
    WRK -->|"level==alert"| RCD -->|"±5s .mjpg/.csv/.events"| NVME
    BAF --> WEB
    TRK --> WEB
    WEB -->|"/evidence (127.0.0.1)"| RCD
```

---

## 3. 核心数据流与请求时序图

### 3.1 端到端数据流向

1. **像素流（高频主循环，目标 30–60 FPS）**：
   - `BGR (W×H×3)` → 灰度转换 `Gray (W×H×1)` → `cudaMemcpy(H2D)` → `dvs_event_kernel` 输出 `out_bgr (W×H×3)` + `polarity (W×H×1 int8)` + 原子统计计数器（候选数、不应期后、BAF 后、ON/OFF、ROI）。
   - 事件调度器判定需要检测时，将原始彩色 `BGR` 送入 `TrtYoloDetector::detect()`（进程内直接调用，无跨进程序列化与 HTTP 开销），得到检测框后送入 `Tracker::update()`。
   - 合成双画面并按最大宽 1280 px 编码单次 JPEG（质量 80），同时供给浏览器 `/stream` 与本机录像线程 `/evidence`，避免二次 JPEG 编码。
2. **异步研判流（低频事件驱动，冷却期 ≥ 3 s）**：
   - 触发决策模块拼装 `448×320` 四格 JPEG（前两格历史 RGB 间隔 ≥ 200 ms，左下当前 RGB，右下当前事件图）写入 `runtime_dir/triggers/trig_*.jpg`，并原子写入 `pending_trigger.tmp -> pending_trigger.json`。
   - `vlm_worker.py` 轮询发现文件后立即 `os.replace` 原子认领为 `claiming_trigger.json`；若研判期间有新触发到来，主循环直接覆盖 `pending_trigger.json`，实现 **容量 = 1 的 Drop-Oldest 零积压队列**。
3. **存证与反哺流**：
   - 研判结果写入 `alerts.jsonl`（持久化）和 `alerts.json`（Web 实时接口），抓拍图复制至 `logs/snapshots/`。
   - 若 `level == "alert"`，通知 `Recorder` 在触发时刻后延 5 秒时从 12 s / 96 MiB 环形缓冲中原子落盘 `.mjpg`、`.csv`、`.events` 三件套。
   - 若操作员在 Web 监控台点击“误报降敏 60 秒”，浏览器发起 `GET /api/config?zone_x=...&zone_y=...`，主循环在目标中心 20%×20% 区域内将框内变化阈值由 1% 提升至 5%。

### 3.2 跨进程请求时序图

```mermaid
sequenceDiagram
    participant Cam as 图像采集模块
    participant Evt as 事件生成与过滤模块
    participant Det as 视觉检测与追踪模块
    participant Gate as 触发决策模块
    participant Slot as pending_trigger.json
    participant Vlm as vlm_worker.py
    participant LLM as llama-server (:8081)
    participant Rec as Recorder (:8080/evidence)
    participant Web as 浏览器监控台

    loop 主循环 (30~60 FPS，无阻塞)
        Cam->>Evt: BGR + Gray 帧
        Evt->>Det: 活跃度 + 极性图 + ROI
        alt 活跃度 >= 0.4% 或 1/10 巡检
            Det->>Det: TensorRT FP16 enqueueV3 + Tracker
        else 静态复用
            Det->>Det: 复用上帧检测缓存
        end
        Det->>Gate: 确认轨迹 (hits >= 3)
        Gate->>Web: 更新双画面 JPEG + Telemetry
        Web-->>Rec: 持续推送 /evidence (JPEG + 极性平面)
        opt 满足三重门控且冷却期已过
            Gate->>Slot: 写入四格图 + 原子替换 pending_trigger.json
        end
    end

    loop 异步后台研判循环
        Vlm->>Slot: 轮询 (150ms) 并 os.replace 原子认领
        Vlm->>LLM: POST /v1/chat/completions (Base64 四格图 + Prompt)
        LLM-->>Vlm: 200 OK (严格 JSON: target/action/description/level)
        Vlm->>Vlm: 落盘 alerts.jsonl + snapshots/*.jpg + 更新 alerts.json
        opt level == "alert"
            Vlm->>Rec: request(clip_key, trigger_ms)
            Note over Rec: 等待至 trigger_ms + 5000ms
            Rec->>Rec: 原子写出 .mjpg + .csv + .events
        end
    end

    Web->>Web: 轮询 GET /api/stats (500ms) & /api/alerts (1500ms)
    opt 操作员确认误报降敏
        Web->>Gate: GET /api/config?zone_x=X&zone_y=Y
        Gate-->>Web: 200 OK (60秒局部降敏生效)
    end
```

---

## 4. 关键工程边界与设计约束

1. **模拟事件与原生事件传感器边界**：当前系统基于 RGB 彩色帧的对数亮度帧差模拟事件，时间分辨率受输入帧率（如 30/60 FPS）限制，不等同于原生 DVS 传感器的微秒级异步事件时序。
2. **统一内存安全边界**：Jetson Orin Nano Super 仅有 7.4 GiB 物理统一内存（CPU 与 GPU 共享），因此 `llama-server` 强制配置 `--parallel 1 --cache-ram 0 -c 1024`，`Recorder` 强制设置 12 秒 / 96 MiB 内存上限与 1 GiB 磁盘保护阈值，防止 OOM。
3. **网络安全边界**：Web 监控台（`:8080`）无身份认证，仅限受信任局域网访问；`/evidence` 强制校验 `INADDR_LOOPBACK`（仅允许 `127.0.0.1`）；`llama-server`（`:8081`）仅绑定 `127.0.0.1`。
