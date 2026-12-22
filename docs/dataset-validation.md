# 公开数据集与可控场景验证报告

本文档记录 EventCamera 在公开数据集（MOT17、KITTI Tracking）、自建可控测试数据以及实机摄像头状态下的自动化回放、标注读取、结果匹配与验证结论。

---

## 1. 测试数据集与许可边界

所有公开数据集均通过 `benchmarks/prepare_dataset.py`（基于 HTTP Range 分块提取）存放于仓库外部目录 `~/datasets/`，**绝不上传至 GitHub**。

| 数据集 / 序列 | 数据类别 | 分辨率 / 帧率 | 实测帧数 | 验证目标 | 数据来源与许可说明 |
|---|---|---|---:|---|---|
| `MOT17-02-FRCNN` | 公开数据集（模拟事件） | 1920×1080 / 30 FPS | 300 | 日间广场多行人检测、遮挡与 ID 追踪 | MOTChallenge 官方 `MOT17.zip`（仅用于本地评测，不上传图像） |
| `MOT17-04-FRCNN` | 公开数据集（模拟事件） | 1920×1080 / 30 FPS | 300 | 夜间街道高密度行人、低照度事件灵敏度 | MOTChallenge 官方 `MOT17.zip` |
| `KITTI-0000` | 公开数据集（模拟事件） | 1242×375 / 10 FPS | 154 | 车载移动视角车辆/行人检测与全局运动响应 | KITTI Tracking 官方（Geiger et al., CVPR 2012，CC BY-NC-SA 3.0 仅限非商业研究） |
| `KITTI-0001` | 公开数据集（模拟事件） | 1242×375 / 10 FPS | 155 | 高速公路多车辆持续运动与追踪稳定性 | KITTI Tracking 官方 |
| `synth_static` | 自建可控（模拟事件） | 640×400 / 30 FPS | 300 | 静止场景零误触发与 1/10 静态巡检省算力 | `benchmarks/prepare_dataset.py` 确定性生成 |
| `synth_light_flash` | 自建可控（模拟事件） | 640×400 / 30 FPS | 200 | 全屏亮度突变（+85 阶跃）抑制能力 | 确定性生成 |
| `synth_slow_motion` | 自建可控（模拟事件） | 640×400 / 30 FPS | 200 | 单目标低速（2.2 px/帧）局部运动事件灵敏度 | 确定性生成 |
| `synth_fast_motion` | 自建可控（模拟事件） | 640×400 / 30 FPS | 200 | 高速运动（18 px/帧）事件率与调度响应 | 确定性生成 |
| `synth_multi_motion` | 自建可控（模拟事件） | 640×400 / 30 FPS | 200 | 6 目标不同方向与速度交叉运动 | 确定性生成 |
| `synth_720p60` | 自建可控（模拟事件） | 1280×720 / 60 FPS | 300 | 模拟 C922 720p 60FPS 高分辨率吞吐压力 | 确定性生成 |
| **Logitech C922 Pro 实机视频** | **实机硬件采集** | 1280×720 / 60 FPS | **待验证** | 实机 USB MJPG 60 FPS 无丢帧采集与真实环境稳定性 | 本次测试期间 Jetson 未连接 C922 物理摄像头（`lsusb` 与 `/dev/video*` 无视频采集节点），明确标记为**待验证** |

---

## 2. 自动化回放与评测流水线

在 `src/event_sim.cpp` 中新增了无循环离线图像序列回放与逐帧遥测导出能力：
- `--img-dir <dir> --source-fps <fps>`：按帧号字典序精确读取序列，事件时间戳严格按 `frame_idx × (1000 / source_fps)` 生成。
- `--schedule <always|event>`：同输入下切换每帧全量 YOLO 推理与事件驱动按需调度。
- `--trace-csv <path>` 与 `--dump-dets <path>`：逐帧记录三级事件计数、活跃度、分阶段推理耗时与追踪框，由 `benchmarks/evaluate_events.py`、`benchmarks/evaluate_yolo.py`、`benchmarks/evaluate_tracking.py` 自动完成标注对齐与指标计算。

---

## 3. 分数据集核心验证结论

1. **MOT17（行人检测、多目标追踪与遮挡）**：
   - 在 `MOT17-02-FRCNN` 上，YOLOv8n FP16 达到 `Precision = 87.64%`、`Recall = 34.05%`（因 MOT17 包含大量远景小目标与重度遮挡行人，轻量化 640 输入模型以高精确率为特点）、`MOTA = 29.08%`、`IDF1 = 44.94%`、`IDSW = 10`。启用事件调度后节省 **12.3%** 推理，Recall 仅下降 **0.12 个百分点**。
   - 在夜间 `MOT17-04-FRCNN` 上，默认 25 ms BAF 窗口导致 30 FPS 下事件活跃度偏低、召回率下降 9.01 个百分点；经 [`docs/optimization.md`](optimization.md) 参数自适应优化后，问题得到彻底消除。
2. **KITTI Tracking（车载车辆检测与复杂全局运动）**：
   - 移动相机导致全图背景持续产生事件（活跃度均值 `12.34%–14.77%`），系统自动 100% 保持全速检测，车辆类（`Car`）取得 `MOTA = 54.77% / 63.20%`、`IDF1 = 60.92% / 77.48%`、`IDSW = 15 / 7`，证明事件调度器在剧烈全局运动场景下不会错误降频漏检。
3. **自建可控场景（静止、光照突变、局部运动、720p60）**：
   - 静止场景 **0 误事件、0 误触发**，直接节省 **90.0%** YOLO 推理，主循环吞吐达 **182.6 FPS**。
   - 光照突变场景仅 2.0% 跳变帧激活检测，节省 **88.0%** 推理，且 `TriggerGate` 70% 全图变化门限有效拦截误告警。
   - 720p 60FPS 合成压测下，事件调度节省 **88.7%** 推理，主循环吞吐由 `30.8 FPS` 跃升至 **99.2 FPS**。
4. **Logitech C922 Pro 实机视频（待验证项）**：
   - 实机 USB 摄像头驱动帧率、驱动序号缺口（`check_camera.sh`）及真实室内外光学噪声下的长期运行稳定性，需在 C922 接入 Jetson USB 端口后执行 `bash scripts/check_camera.sh /dev/video0 60 1280 720` 与 `python3 scripts/run_jetson.py c922` 补测。
