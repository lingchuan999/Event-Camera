# EventCamera 阶段验收记录（Milestone 3.5）

本文档记录 **NVIDIA Jetson Orin Nano Developer Kit Super（JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3 / 7.4 GiB 统一内存）** 上在罗技 C922 Pro 摄像头到货前完成的软件功能验证与 30 分钟满载压测结果。

> **说明**：本次压测与演示采用 640×400 彩色合成场景与本地模拟告警测试，用于验证系统链路、内存稳定性、推理耗时与存证机制；合成图形不代表真实场景目标识别准确率。罗技 C922 Pro 720p @ 60fps 实物接入与真实场景验收保留在 Milestone 4。

---

## 1. 自动化自检结果

在 Jetson 仓库根目录执行 `bash scripts/deploy_to_jetson.sh`（同步源码、编译、运行单元测试与基准测试）及 `python3 tests/integration.py`，结果全部通过：

| 检查项 | 执行方式 | 结果 |
|---|---|---|
| C++ 门控单元测试 | `./build/test_gate`（`tests/trigger_gate.cpp`） | 通过 |
| C++ 追踪器单元测试 | `./build/test_tracker`（`tests/tracker.cpp`） | 通过（`Tracker OK`） |
| Python 告警解析与录像单元测试 | `python3 -B -m unittest discover -s tests` | 3/3 通过（0.009 s） |
| CUDA + TensorRT 基准测试 | `./build/event_sim --source synth --cuda --benchmark 100 --port 0` | 100 帧，1.97 s，均值 **50.71 FPS**，事件率 0.17 MEv/s（原始 0.30 MEv/s） |
| 端到端集成测试 | `python3 tests/integration.py`（真实 TCP 推流 + 真实 `vlm_worker.py` + 模拟 `alert` 响应） | 通过，验证告警落盘、四格抓拍图、245 帧双画面录像与逐像素极性存证 |

---

## 2. 30 分钟满载压测（真实 CUDA + TensorRT YOLOv8n + Qwen3.5-2B）

- **运行命令**：`python3 scripts/soak.py --seconds 1800`
- **原始汇总数据**：[soak-30m.json](soak-30m.json)
- **被测配置**：640×400 合成场景（目标 60 FPS，活跃度阈值 0.4%），CUDA 12.6 事件生成与过滤模块 + TensorRT 10 FP16 `yolov8n_fp16.engine` 视觉检测模块 + `llama-server` 本地运行 `Qwen3.5-2B-Q4_K_M.gguf` 多模态语义研判模块（配合 `mmproj-Qwen3.5-2B-F16.gguf`，`-ngl 99 -c 1024 --parallel 1 --cache-ram 0`）。

| 指标 | 实测结果 | 阶段目标 | 结论 |
|---|---|---|---|
| 总运行时长 / 帧数 | 1802.71 s / 88,072 帧 | ≥ 1800 s | 达标 |
| 主循环帧率（FPS） | 均值 **48.86**（中位数 47.83，最低 42.90，最高 58.37；**0 次 < 30 FPS**） | ≥ 30 FPS | 达标 |
| 视觉检测模块耗时（激活态） | 均值 **10.33 ms**（中位数 9.84 ms，P95 13.78 ms，最大 21.82 ms） | < 20 ms（常态） | 达标 |
| 触发与 VLM 研判完成率 | 触发 **593** 次，完成 **593** 次（0 失败；592 次含完整 2 帧历史参考） | 稳定无阻塞 | 达标 |
| VLM 纯推理耗时 | 均值 **2.05 s**（中位数 2.02 s，P95 2.24 s，最大 2.56 s） | 1~3 s | 达标 |
| 触发到告警端到端耗时 | 均值 **2.14 s**（中位数 2.12 s，P95 2.35 s，最大 2.70 s；**593/593 ≤ 3 s**） | ≤ 3 s | 达标 |
| 物理内存占用（RAM） | 中位数 **4755 MiB**，均值 4769 MiB，P95 4874 MiB，峰值 **5158 MiB** | < 5.5 GB（5632 MiB） | 达标 |
| 内存漂移（防泄漏检查） | 第 2 分钟中位数 **4762.0 MiB** → 末分钟中位数 **4754.5 MiB** | 无持续增长 | 达标 |
| Swap 占用 | 中位数 **1032 MiB**（波动 1032~1034 MiB） | 稳定 | 达标 |
| 结温 / 整机功耗 | 中位数 **62.0 °C**（最高 63.56 °C）/ 均值 **14.62 W**（峰值 19.46 W） | 散热稳定 | 达标 |

---

## 3. 监控台与演示材料

- **10 秒合成场景演示视频**：[jetson-demo.webm](jetson-demo.webm)
- **监控台实时界面截图**：

![Jetson 双模态监控台截图](dashboard.png)

---

## 4. 待完成项（Milestone 4）

- [ ] 罗技 C922 Pro 接入 Jetson USB 接口，运行 `bash scripts/check_camera.sh /dev/video0 60 1280 720` 验收 720p @ 60fps 无驱动丢帧
- [ ] 运行 `bash scripts/tune_c922.sh /dev/video0` 关闭自动对焦与低光动态降帧，并按现场光照固定曝光
- [ ] 真实运动场景端到端验收与实机演示录制
- [ ] 按需配置并启用 `scripts/event-camera.service` 用户服务
