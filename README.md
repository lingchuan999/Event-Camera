# EventCamera

> [!WARNING]
> **Phase 3.5 历史数据更正说明**：为保证科研与工程可信度，特此标注以下旧阶段（Phase 2 / Phase 3）已知评测局限（原始历史文件均保留只读存档，新修复实测见 `results/phase3_5/` 与 [docs/phase3-5-conclusion.md](docs/phase3-5-conclusion.md)）：
> 1. 旧版 VLM v2 评测数值（`docs/vlm-evaluation-v2.md`）受 Prompt 类别描述泄露、合成图文字标记及自动 ROI 真值回退影响，不可作为严格盲测准确率结论；
> 2. 旧版 720P 稳定性报告（`results/phase3/stability_720p.json`）中的 `drop_rate_pct` 为硬编码常量 `0.0`；
> 3. 旧版 Phase 2 A–E 实验（`results/phase2/pipeline_abcde.json`）仅对 `rep == 1` 记录检测与追踪精度。 · Jetson 双模态监控台

在 Jetson Orin Nano Super 本地运行 CUDA 事件生成与过滤模块、TensorRT YOLOv8n 视觉检测模块、目标追踪模块、触发决策模块与 Qwen3.5-2B 多模态语义研判模块，并配备数据存证模块。输入是彩色视频。系统通过相邻画面的对数亮度变化模拟事件，每帧输出正负极性图。时间分辨率受输入帧率限制。

[10 秒合成演示](docs/jetson-demo.webm) · [系统架构](docs/architecture.md) · [第一阶段性能报告](docs/performance-report.md) · [第二阶段总结](docs/phase2-conclusion.md) · [第三阶段总结](docs/phase3-conclusion.md) · [阶段 3.5 最终验收报告](docs/phase3-5-acceptance.md) · [总体技术路线](ROADMAP.md)

> [!TIP]
> **阶段 3.5 最终补验实测亮点（2026-12-17，Jetson Orin Nano Super，`YOLO11n-640` FP16 + `Qwen3.5-2B` + Web 1 客户端，详见 [docs/phase3-5-acceptance.md](docs/phase3-5-acceptance.md)）**：
> - **2 小时（7200.48 s）连续稳定性压测 6/6 全达标**：272,839 帧 / 909 轮，窗口均值 **37.89 FPS**（`≥30 FPS` 完整秒占比 **99.53%**），YOLO P95 **16.17 ms**，VLM 端到端 P95 **2.453 s**（`wait_claim` P95 经实时冷却修复由 1799 ms 降至 **45.5 ms**），峰值统一内存 **4999 MiB**（前后 10% 仅 `+11.5 MiB` 零泄漏），跨进程 `flock` 逐条触发对账 `2377 = 2373 + 2 + 2 + 0`（**0 无法解释缺口**）；
> - **完整 5 序列标准工具交叉验证**：`TrackEval` 与 `motmetrics` 在 `MOT17-02/04/09`、`KITTI-0000/0001`（2,484 帧）IDF1 差 `0.00 pp`，`pycocotools` AP50:95 差 `0.08–0.14 pp`；
> - **实机状态声明**：Logitech C922 Pro 当前未接入（硬件阻塞待验证），真实异常独立视频样本数 `normal=18 / warn=0 / alert=15`（缺口 `22 / 40 / 25`）。

![Jetson 合成输入下的监控台](docs/dashboard.png)

## 在现有设备上运行

笔记本与 Jetson 通过 USB 网络连接，笔记本已配置 `ssh jetson`。在笔记本仓库根目录运行以下命令，即可在没有摄像头时使用合成画面。

```bash
bash scripts/start_vlm_event_camera.sh synth
```

等模型加载完成，打开 [Jetson 监控台](http://192.168.55.1:8080/)。左侧显示目标、轨迹和像素速度，右侧显示事件帧、时间表面或彩色叠加。按 Ctrl+C 结束本次运行。启动程序只管理自己的子进程，端口已占用时会报告冲突。

| 笔记本终端命令 | 输入 | 本地视觉语言模型 |
|---|---|---|
| `bash scripts/start_vlm_event_camera.sh synth` | Jetson 生成 640×400 合成画面 | 开启 |
| `bash scripts/start_vlm_event_camera.sh laptop` | 笔记本 /dev/video0，MJPG 经 TCP 推流 | 开启 |
| `bash scripts/start_laptop_cam_demo.sh /dev/video0` | 笔记本指定摄像头 | 关闭 |
| `bash scripts/start_vlm_event_camera.sh c922` | Jetson `/dev/video0`（罗技 C922 Pro，请求 1280×720 MJPG 60 FPS） | 开启 |
| `bash scripts/start_vlm_event_camera.sh ov9782` | Jetson `/dev/video0`（备用 OV9782，请求 640×400 MJPG 120 FPS） | 开启 |

使用其他 Jetson 设备节点或自定义分辨率时，在 Jetson 的 `~/EventCamera` 目录执行 `python3 scripts/run_jetson.py c922 --device /dev/video2 --width 1280 --height 720 --fps 60`。支持 `--targets "person,car"`、`--no-vlm`（兼容 `--fast-only`）和端口参数。监控台没有账号验证，画面、存证、调参接口仅适合受信任的本地网络。模型接口只绑定 127.0.0.1。

## 触发和研判

1. CUDA 或 CPU 计算正负事件，经不应期与背景活动过滤后得到活跃像素占比。静止时每 10 帧巡检。达到触发阈值时使用当前帧检测结果。
2. 追踪采用 ByteTrack 的两阶段匹配思路。卡尔曼滤波预测位置，匈牙利算法先关联高置信框，再用低置信框续接。低置信框不新建 ID。对彩色目标，还用框内颜色分布辅助短时重关联。长时间遮挡、同色目标交叉、类别抖动和漏检可能造成 ID 改变或混淆。速度单位是像素/秒，向右和向下为正。
3. 真实输入默认活跃度阈值 2%，合成演示用 0.4%。默认关注所有类别。目标至少匹配三次，且框内至少 1% 像素的灰度差大于 10。若全图变化像素占比达到 70%，该帧不触发，以减少突然开关灯引起的误报。大面积运动也可能被过滤。
4. 同一 ID 持续运动只通知一次，1 秒无匹配后可重新触发。全局冷却 3 秒。同帧多个目标合并研判。冷却期间短暂出现后消失的目标可能没有通知。关闭检测时不调用模型。
5. 前两张历史 RGB、当前 RGB 和事件画面组成四格图。历史采样间隔约 200 ms，启动初期不足的格子用当前画面补齐。模型另收到目标 ID 和像素速度。队列只保留最新的待处理请求。
6. 模型返回目标、动作、描述和等级。normal 是正常，warn 是注意，alert 是告警，error 是调用或解析失败。等级直接取 JSON 字段。模型仍可能误判，需结合原画复核。

## 历史记录和录像

监控台可按日期、目标、ID、等级筛选最近 200 条研判。点缩略图查看四格图。对误报选择“误报降敏”并确认后，以首个目标为中心的 20% 宽 × 20% 高区域内，目标框变化阈值从 1% 提高至 5%。橙框表示生效范围。60 秒后自动恢复，也可立即恢复。降敏期间细微运动可能漏报。

Jetson 默认写入 `~/EventCamera/logs/`，合成演示单独写入 `logs/synth/`。重启后从 `alerts.jsonl` 读取历史。所有研判保存四格抓拍。只有 alert 请求录像，触发后约 5 秒可回放。录像保留处理后的双画面，原始摄像头采集帧率与回放帧率分开统计。

| 文件 | 内容 |
|---|---|
| `snapshots/*.jpg` | 发送给模型的四格图 |
| `clips/*.mjpg` | 按时间排列的 JPEG 帧 |
| `clips/*.csv` | 触发时刻为 0 的毫秒时间戳、正负事件数、帧序号、尺寸、字节偏移和长度 |
| `clips/*.events` | 按索引独立 zlib 压缩的有符号 int8 极性平面，行优先，+1 增亮、−1 变暗、0 无事件 |

录像目标窗口为触发前后各 5 秒。内存环形缓冲上限 12 秒和 96 MiB。刚启动、断流、缓冲不足、推理返回过晚或提前退出时可能缺帧。可通过 CSV 序号和起止时间检查。可用磁盘不足 1 GiB 时停止新增录像，历史不会自动清除。需要自行规划存储期限。

在装有 Python GObject、GStreamer、JPEG 解码器和 VP8 编码器的 Ubuntu 上，把成对的 CSV 和 MJPG 放在同一目录，执行 `python3 scripts/export_clip.py 录像名.csv 输出.webm` 可导出保留原始时间间隔的视频。

## 首次部署

笔记本运行 `bash scripts/deploy_to_jetson.sh` 同步源码并编译。初次部署时需先在 Jetson 安装编译、CUDA、TensorRT 和 OpenCV 依赖。可先复制并检查 `scripts/setup_jetson.sh`，该脚本使用 sudo 安装系统包并调整 PATH。当前设备已具备这些依赖。

在 Jetson 仓库根目录执行以下命令准备推理文件。已有可用引擎和模型时无需重复构建。

```bash
bash scripts/build_trt_engine.sh
bash scripts/setup_vlm.sh
make -j2
make test
```

模型权重不进 Git。安装脚本会核验 Qwen3.5-2B Q4_K_M 和 F16 视觉投影文件的 SHA-256。推理使用单个并行槽位，关闭额外提示缓存池。服务模板 `scripts/event-camera.service` 供摄像头验收后按需配置为 systemd 用户服务，默认不安装、不启用。

## 自检与压测

以下命令在 Jetson 项目根目录运行。压测前先结束其他占用 GPU 的模型服务。

```bash
make test
python3 tests/integration.py
python3 scripts/soak.py --seconds 1800
```

集成测试用本地模拟模型返回 alert，验证实际 TCP 输入、抓拍、录像及回放接口。压测使用真实 CUDA、TensorRT 和 Qwen3.5-2B，监听 18080 和 18081，启动时打印独立输出目录。结束后用 `python3 scripts/report_soak.py 输出目录` 查看指标。

罗技 C922 Pro 到货后，先停止占用设备的采集进程，在 Jetson 运行 `bash scripts/check_camera.sh /dev/video0 60 1280 720`。该命令列出硬件格式与控制项，采集 600 帧 MJPG，检查协商分辨率、实测帧率、驱动序号缺口和错误标志，不发送或保存图像。接着运行 `bash scripts/tune_c922.sh /dev/video0` 关闭自动对焦与低光动态降帧，并按现场光线通过 `--exposure <值>` 固定曝光以减少假事件。正式运行时采集线程保留最新帧，网页显示应用跳过的帧数。驱动无丢帧和每帧都完成处理是两项独立指标。

## 公开数据集验证与性能基准复现

在 Jetson Orin Nano Super 仓库根目录执行以下命令，可完整复现 MOT17、KITTI Tracking 与可控合成场景的事件过滤、视觉检测、目标追踪、A/B/C 三组对照实验及图表生成（公开数据集存放在仓库外部 `~/datasets`，绝不提交至 GitHub）：

```bash
python3 benchmarks/prepare_dataset.py --out-root ~/datasets --manifest ~/datasets/manifest.json
python3 benchmarks/evaluate_events.py --manifest ~/datasets/manifest.json --out results/event_eval.json
python3 benchmarks/evaluate_yolo.py --manifest ~/datasets/manifest.json --out results/yolo_eval.json
python3 benchmarks/evaluate_tracking.py --manifest ~/datasets/manifest.json --out results/tracking_eval.json
python3 benchmarks/evaluate_pipeline.py --manifest ~/datasets/manifest.json --groups A,B,C --repeats 3 --out results/pipeline_abc.json
python3 benchmarks/generate_report.py --out-dir results --fig-dir docs/figures
```

## Phase 3 评测可信度、视觉精度与泛化验证报告

完整 Phase 3 实测数据位于 `results/phase3/`，核心技术报告如下：
- [Phase 3 路线图与 Phase 2 105 次实验复盘](docs/phase3-roadmap.md)
- [评测方法论与 10 项单元测试规范](docs/evaluation-methodology.md)
- [小目标与密集行人分层误差分析](docs/detection-error-analysis.md)
- [视觉检测模型与分辨率对照（M1–M6）](docs/model-comparison.md)
- [低帧率自适应调度与目标追踪参数优化](docs/tracking-analysis.md)
- [公开数据集扩充与划分规范](docs/dataset-expansion.md)
- [多模态语义研判 v2 评测（120 独立样本）](docs/vlm-evaluation-v2.md)
- [Logitech C922 Pro 实机采集与标注方案](docs/real-camera-validation.md)
- [Phase 3 综合验证结论与验收总表](docs/phase3-conclusion.md)

## Phase 3.5 评测可信度修复与盲测验收报告

针对旧阶段评测缺陷（VLM 标签泄露、硬编码丢帧率、仅首次重复记录精度），Phase 3.5 完成了物理隔离盲测、标准库（`pycocotools`/`motmetrics`）交叉核对、真实 1 秒窗口丢帧口径、CUDA 单因素优化及 `POST /api/config` Bearer 鉴权加固（原始数据隔离于 `results/phase3_5/20261216_p35/`）：
- [Phase 3.5 执行路线图与复现规范](docs/phase3-5-roadmap.md)
- [Phase 3.5 评测可信度修复与四类验收结论](docs/phase3-5-conclusion.md)
- [Phase 3.5 收官总结（T1–T12 四类验收）](docs/phase3-5-final.md)
- [100% 真实视频 7 组盲测报告（T3 + T4）](docs/vlm-real-blind-test.md)
- [循环回放、帧率完整性与触发对账报告（T1 + T2）](docs/frame-integrity.md)
- [640 与 960 分辨率模型对照（T7）](docs/model-960-comparison.md)
- [标准评测工具全 5 序列核对（T5）](docs/metric-cross-validation.md)
- [连通域多 ROI 小目标实测（T8）](docs/roi-small-object.md)
- [L0/L1/L2 长时间稳定性压测报告（T6）](docs/stability-2h.md)
