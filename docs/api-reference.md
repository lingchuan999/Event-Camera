# EventCamera 接口规范、请求与数据流参考

本文档完整梳理 EventCamera 全部进程内调用、TCP 推流、HTTP Web 监控台接口、本地 VLM API 请求、IPC 触发队列、JSON 数据结构与持久化存证文件格式。

---

## 1. 接口总览清单

| 通道/接口 | 地址 / 函数 | 协议与方式 | 调用方 → 接收方 | 调用频率 | 单次数据大小 | 典型响应时间 | 失败处理机制 |
|---|---|---|---|---|---|---|---|
| **YOLO 本地 TensorRT 推理** | `TrtYoloDetector::detect()` (`enqueueV3`) | 进程内 C++/CUDA API | `event_sim` → TensorRT Runtime | 按需（活跃每帧 / 静止 1/10） | 输入 `1×3×640×640 FP32` (4.92 MB)；输出 `1×84×8400 FP32` (2.82 MB) | ~8–14 ms（Jetson FP16） | 引擎未加载返回空集；`det_mode="OFF"` 降级 |
| **TCP 视频推流** | `192.168.55.1:9000` | Raw TCP（4B 大端长度前缀 + JPEG） | `laptop_cam_sender` → `event_sim` | 30 FPS（受发送端摄像头限制） | 约 25–60 KB/帧（640×480 MJPG） | < 1 ms（USB 网卡直连） | 3 秒 `SO_RCVTIMEO` 超时断连；自动关闭客户端并重新 `accept` 等待重连；非法帧长（`0` 或 `>10MB`）丢弃重连 |
| **Web 监控台首页** | `GET /` | HTTP/1.1 GET | 浏览器 → `event_sim:8080` | 页面打开时 1 次 | ~15.3 KB（嵌入 `dashboard.inc` HTML/JS） | < 2 ms | 5 秒收发超时关闭连接；最多并发 32 客户端 |
| **实时双画面流** | `GET /stream` | HTTP/1.1 GET (`multipart/x-mixed-replace`) | 浏览器 → `event_sim:8080` | 跟随主循环帧率（最高 30–60 FPS） | ~45–110 KB/帧（JPEG Q=80，宽上限 1280px） | 逐帧推送 | 对端断开或写超时（5 s）立即退出线程并释放 fd |
| **本机存证流** | `GET /evidence` | HTTP/1.1 GET (`multipart/x-mixed-replace`) | `Recorder` → `event_sim:8080` | 跟随主循环帧率 | JPEG (~60 KB) + 原始极性平面 `W×H` B（640×400 约 256 KB，720p 约 921 KB） | 逐帧推送 | 强制校验 `INADDR_LOOPBACK`（非本机直接拒绝）；断流后 `Recorder` 休眠 1 s 自动重连 |
| **实时遥测状态** | `GET /api/stats` | HTTP/1.1 GET | 浏览器 / 监控脚本 → `event_sim:8080` | 2 Hz（前端每 500 ms 轮询） | ~420 B JSON | < 1 ms | 前端 4 s `AbortSignal.timeout`，失败标记“连接中断”；2 s 无新帧时 `fps/mevs/activity_pct` 归零 |
| **在线参数与降敏配置** | `GET /api/config?<params>` | HTTP/1.1 GET（Query 传参） | 浏览器 → `event_sim:8080` | 用户交互触发（低频） | 请求 ~60 B；响应 ~420 B JSON | < 1 ms | 参数全部 `std::clamp` 限幅；非法数值异常捕获忽略，返回当前有效配置 |
| **研判历史列表** | `GET /api/alerts` | HTTP/1.1 GET | 浏览器 → `event_sim:8080` | 0.67 Hz（前端每 1500 ms 轮询） | 0–80 KB JSON（最多保留最近 200 条） | < 2 ms | 文件不存在返回 `[]`；前端异常显示“记录暂不可用” |
| **四格抓拍图访问** | `GET /snapshots/<name>.jpg` | HTTP/1.1 GET | 浏览器 → `event_sim:8080` | 按需懒加载 | ~25–45 KB（448×320 JPEG Q=85） | < 2 ms | 校验禁止 `..` 与 `/` 防路径穿越；缺失返回 `404 Not Found` |
| **录像索引与视频访问** | `GET /clips/<key>.csv` / `.mjpg` | HTTP/1.1 GET | 浏览器 → `event_sim:8080` | 用户点击回放时 | `.csv` ~8–20 KB；`.mjpg` ~10–30 MB（±5 s） | 分块 32 KB 流式传输 | 严格白名单校验 `trig_[0-9_]+\.(mjpg\|csv)`；未就绪返回 `404`，前端提示等待 5 s |
| **本地 VLM 健康检查** | `GET http://127.0.0.1:8081/health` | HTTP/1.1 GET | `run_jetson.py` → `llama-server` | 启动期每秒 1 次（最多 60 次） | ~20 B (`{"status":"ok"}`) | < 5 ms | 60 s 超时或进程退出则中止启动并清理全部子进程 |
| **本地 VLM 语义研判** | `POST http://127.0.0.1:8081/v1/chat/completions` | HTTP/1.1 POST（OpenAI 兼容格式） | `vlm_worker.py` → `llama-server` | 受 3 s 冷却门控，≤ 20 次/分钟 | 请求 ~35–60 KB（含 Base64 四格 JPEG）；响应 ~350 B | 均值 ~2.0–2.3 s（P95 ≤ 3 s） | 30 s HTTP 超时；JSON Schema 校验失败或网络异常写入 `level="error"` 记录，不阻塞主循环 |

---

## 2. 进程内视觉检测调用（TensorRT 10 FP16）

- **头文件与实现**：`src/trt_detector.h`、`src/trt_detector.cpp`
- **调用方式**：主循环直接在 C++ 进程内调用 `TrtYoloDetector::detect(color_bgr, min(0.12f, det_conf), 0.45f, &last_det_ms, &dtim)`，**零 HTTP/IPC 序列化开销**。
- **张量绑定**：
  - 输入张量：`images`，形状 `[1, 3, 640, 640]`，NCHW RGB Float32，像素归一化至 `[0, 1]`（Letterbox 灰边填充值 `114`）。
  - 输出张量：`predictions`，形状 `[1, 84, 8400]`（兼容转置 `[1, 8400, 84]`），前 4 通道为 `(cx, cy, w, h)`，后 80 通道为 COCO 类别置信度。
- **异步流执行**：`cudaMemcpyAsync(H2D)` → `IExecutionContext::enqueueV3(stream)` → `cudaMemcpyAsync(D2H)` → `cudaStreamSynchronize(stream)`。

---

## 3. TCP 视频推流协议（`:9000`）

用于笔记本摄像头过渡推流（`src/laptop_cam_sender.cpp` → `src/event_sim.cpp` 的 `TcpJpegReceiver`）：

```text
+---------------------------+----------------------------------------+
|  uint32_t frame_len (BE)  |  JPEG Payload (frame_len bytes, MJPG)  |
+---------------------------+----------------------------------------+
          4 bytes                         1 .. 10,485,760 bytes
```

- **帧长校验**：`frame_len == 0` 或 `frame_len > 10 MiB` 立即断开当前连接并等待重连。
- **超时保护**：接收端设置 `SO_RCVTIMEO = 3s`，发送端断线或阻塞不会导致主程序死等。

---

## 4. Web 监控台 HTTP 接口详细说明（`:8080`）

### 4.1 `GET /api/stats` 响应 JSON 结构

```json
{
  "fps": 48.86,
  "quiet_seconds": 0,
  "capture_fps": 60.00,
  "skipped": 0,
  "mevs": 0.18,
  "activity_pct": 1.42,
  "raw_events": 4120,
  "filtered_events": 3635,
  "on_events": 1840,
  "off_events": 1795,
  "triggered": false,
  "trigger_count": 12,
  "backend": "CUDA 12.6",
  "width": 1280,
  "height": 720,
  "trt_loaded": true,
  "det_ms": 10.33,
  "det_count": 2,
  "det_mode": "ACTIVE (Full)",
  "det_summary": "#1 person(0.84), #3 car(0.76)",
  "threshold": 0.20,
  "baf": 1,
  "view": 0,
  "trigger_pct": 2.00,
  "cuda": 1,
  "trt": 1,
  "det_conf": 0.35
}
```

### 4.2 `GET /api/config` 支持的 Query 参数

| 参数名 | 类型与合法范围 | 默认值 | 作用说明 |
|---|---|---|---|
| `threshold` | float `[0.05, 0.80]` | `0.20` | 事件生成对数亮度对比度阈值 `C` |
| `baf` | int `0 \| 1` | `1` | 开关 8 邻域背景活动过滤（BAF） |
| `view` | int `0 \| 1 \| 2` | `0` | 切换右屏视图：`0` 事件帧、`1` 时间表面、`2` 彩色叠加 |
| `trigger_pct` | float `[0.2, 30.0]` | `2.0` | 触发决策模块事件活跃度阈值（%） |
| `cuda` | int `0 \| 1` | `1` | 切换事件生成后端（CUDA 12.6 / CPU） |
| `trt` | int `0 \| 1` | `1` | 开关 TensorRT YOLOv8n 视觉检测模块 |
| `conf` | float `[0.10, 0.90]` | `0.35` | 高置信度检测与追踪新建阈值 |
| `zone_x`, `zone_y` | float `[0.0, 1.0]` | 无 | 以归一化坐标为中心设置 20%×20% 局部降敏区，持续 60 秒 |
| `reset_zone` | int `1` | 无 | 立即解除当前局部降敏区域 |

### 4.3 `GET /stream` 与 `GET /evidence` 帧头格式

```http
--frame\r\n
Content-Type: image/jpeg\r\n
X-Event: <epoch_ms>,<on_events>,<off_events>\r\n
X-Shape: <width>,<height>,<frame_seq>\r\n
Content-Length: <jpeg_bytes [+ polarity_bytes for /evidence]>\r\n\r\n
<JPEG binary>[<W*H signed int8 polarity plane for /evidence>]\r\n
```

---

## 5. 触发队列 IPC 与多模态语义研判 API（`:8081`）

### 5.1 容量 = 1 Drop-Oldest 异步触发队列

- **路径**：`<EVENT_RUNTIME>/pending_trigger.json`（默认 `/tmp/event_camera/pending_trigger.json`）。
- **写入端（`event_sim`）**：先生成 `448×320` 四格 JPEG（质量 85，约 30–45 KB）至 `triggers/trig_<session>_<id>.jpg`，再写 `pending_trigger.tmp` 后调用 `std::rename` 原子覆盖 `pending_trigger.json`。
- **消费端（`vlm_worker.py`）**：每 150 ms 检查 `pending_trigger.json`，调用 `os.replace(pending_path, claiming_path)` 原子认领。若研判耗时期间发生新触发，旧未消费触发直接被覆盖，确保零队列积压。

**触发包 JSON 结构**：
```json
{
  "trigger_id": 12,
  "activity_pct": 3.45,
  "dets": "#1 person dx=42 dy=-5 px/s; ",
  "center": [0.48, 0.52],
  "past_frames": 2,
  "trigger_ms": 1765880012345,
  "roi": "[180,95,210x240]",
  "image_path": "/tmp/event_camera/triggers/trig_1765880000_12.jpg"
}
```

### 5.2 `POST http://127.0.0.1:8081/v1/chat/completions`

- **请求体**：OpenAI Chat Completions 兼容 JSON，包含：
  - `model: "local-vlm"`, `max_tokens: 64`, `temperature: 0.0`
  - `response_format.type = "json_schema"`（严格 Schema 约束 `target`、`action`、`description`、`level ∈ {normal, warn, alert}`，`additionalProperties: false`）
  - `messages[0]`：系统提示词（声明四格图顺序与定级标准）
  - `messages[1]`：用户多模态内容（`data:image/jpeg;base64,<四格图>` + `有效历史帧{past}张。目标与速度（右下为正）：{dets[:160]}。`）
- **响应格式与解析校验**：`parse_alert()` 严格校验返回文本为合法 JSON 对象、字段集合完全匹配且非空、`level` 在枚举范围内；任一失败即记录 `level="error"` 并写入 `alerts.jsonl`。

---

## 6. 数据存证模块持久化文件格式

所有持久化数据写入 `<EVENT_LOGS>`（默认 `~/EventCamera/logs/`）：

| 文件路径 | 格式与编码 | 内容说明 |
|---|---|---|
| `alerts.jsonl` | UTF-8 JSON Lines（逐行追加） | 每条研判的完整结构化记录：`id`、`clip`、`center`、`past_frames`、`end_to_end_s`、`time`、`activity_pct`、`dets`、`latency_s`、`target`、`action`、`description`、`level`、`text`、`image` |
| `snapshots/trig_*.jpg` | 448×320 JPEG (Q=85) | 发送给多模态语义研判模块的四格拼接证据图（每次研判均落盘） |
| `clips/trig_*.mjpg` | 连续拼接 JPEG 字节流 | 仅 `level=="alert"` 时保存，覆盖触发前后 ±5 秒双画面预览帧 |
| `clips/trig_*.csv` | CSV 文本索引 | 表头：`relative_ms,on,off,offset,size,width,height,seq,event_offset,event_size`，记录每帧相对触发时刻的毫秒偏移、事件数与字节位置 |
| `clips/trig_*.events` | 逐帧独立 `zlib(level=1)` 压缩块 | 有符号 `int8` 极性平面（行优先，`+1` ON 增亮、`-1` OFF 变暗、`0` 无事件），按 `.csv` 中的 `event_offset`/`event_size` 索引 |

**安全与原子性保护**：
- 环形缓冲严格限制最大时长 **12 秒**、最大内存 **96 MiB**，超出即从队首淘汰。
- 磁盘可用空间低于 **1 GiB** 时拒绝写入新录像，防止写满 NVMe。
- 录像三件套均先写入 `.part` 临时文件，全部完成后再按 `.mjpg` → `.events` → `.csv` 顺序 `os.replace` 原子发布。
