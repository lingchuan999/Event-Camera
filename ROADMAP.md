# EventCamera：本地部署 VLM 的事件相机总体技术路线与完整规划

> **最终目标**：在 **NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存）** 上，完整打造一台**本地端侧部署了多模态视觉语言模型（VLM）的事件相机**——实现“图像采集模块 → 事件生成与过滤模块 → 视觉检测模块与目标追踪模块 → 触发决策模块 → 多模态语义研判模块 → 数据存证模块”的全链路端侧闭环，无需依赖云端 API。

---

## 一、硬件平台与核心选型定案

| 模块 | 最终选型 | 关键参数与选型依据 |
|---|---|---|
| **边缘计算平台** | **NVIDIA Jetson Orin Nano Developer Kit Super** | `MAXN_SUPER` 模式（最高 67 TOPS INT8）、6 核 ARMv8.2 CPU、**7.4 GiB 统一内存**（空闲 ~5.1 GiB）、467 GiB NVMe SSD（可用 415 GiB） |
| **底层软件栈** | **JetPack 6.2.1 (L4T R36.4.4)** | Ubuntu 22.04.5 LTS、CUDA 12.6.68、cuDNN 9.3、TensorRT 10.3.0、OpenCV 4.8.0 (C++) / 4.5.4 (Python) |
| **摄像头硬件** | **罗技 C922 Pro Stream USB 免驱摄像头（720p @ 60fps）** | 已接入实机（`USB 046d:085c`，`/dev/video0` + ALSA `card 0`），即插即用 UVC 免驱；需通过 `v4l2-ctl` 关闭自动对焦与低光动态降帧并固定曝光，减少假事件（脚本同时保留对 OV9782 120fps 的兼容） |
| **过渡调试源** | **笔记本 `/dev/video0`（MJPG 推流）+ 合成场景** | 通过 USB 虚拟网卡（0.33 ms 延迟）直连 Jetson，用于无实物或离线回归联调 |

---

## 二、总体技术路线：事件触发式多模态架构

为在 **7.4 GiB 统一内存** 上同时实现 **毫秒级实时监测（30~60 FPS）** 与 **自然语言级多模态语义研判**，系统划分为七大核心模块并采用异步解耦架构：

```text
[图像采集模块]
  笔记本 /dev/video0 (过渡联调) ─┐
  罗技 C922 Pro 720p @ 60fps ───┼─► 同步双模态帧 (RGB 彩色帧 + Gray 亮度图)
  真 DVS / OV9782 (可选兼容) ───┘
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    ▼                                             ▼
    [事件生成与过滤模块 (C++ / CUDA 12.6)]          [RGB 视觉帧缓冲 (零拷贝)]
    对数亮度帧差 -> 不应期 -> 8邻域 BAF 去噪                  │
    -> Event Frame / Time Surface / 事件活跃度                │
                    │                                             │
                    └──────────────────────┬──────────────────────┘
                                           ▼
    [视觉检测模块 + 目标追踪模块：常驻实时 30~60 FPS · TensorRT 10 FP16 · ~1.0 GB]
    事件活跃度调度 + YOLOv8n 实时目标检测 + ByteTrack 风格追踪与速度估计
                                           │
                    [触发决策模块：三重门控 + 局部降敏]
                    投入「容量=1 的 Drop-Oldest 异步队列」后立即继续下一帧
                                           ▼
    [多模态语义研判模块：按需唤醒 1~3s/次 · 轻量 INT4 VLM · ~2.2 GB]
    Qwen3.5-2B Q4_K_M (独立后台线程/进程)
    输入: 三帧历史/当前 RGB + 事件运动轮廓四格图 + 目标追踪先验 Prompt
    输出: 结构化自然语言告警 + 异常等级 -> [数据存证模块] 抓拍与前后 5 秒录像落盘
                                           │
                                           ▼
    [浏览器实时监控台 http://jetson-usb:8080/]
    彩色原画+检测框与轨迹 | 事件流/Time Surface | 在线调参 | 研判记录与录像回放
```

### 模块间核心配合机制
1. **触发决策模块（三重门控防 GPU 空转与滥触发）**：
   - **事件活跃度门控**：事件生成与过滤模块输出的活跃像素占比超过设定阈值（如 `> 2%`）才进入触发判断；
   - **目标运动与语义门控**：结合视觉检测模块与目标追踪模块的已确认轨迹（`hits >= 3` 且框内变化像素占比 `>= 1%`）；
   - **全局抑制与冷却期（Cooldown）**：全图变化像素占比 `>= 70%` 时抑制光照突变误报；同目标持续运动去重且全局冷却 3 秒。
2. **零阻塞异步移交（容量=1 覆盖队列）**：
   - 视觉检测模块与多模态语义研判模块分属独立进程，通过容量为 1 的 **Drop-Oldest 队列**（`pending_trigger.json`）传递触发包；
   - 多模态语义研判模块推理期间，主循环完全不等待，实时画面稳守 30~60 FPS，队列永远只保留最新触发帧、绝不积压延迟。
3. **彩色 + 事件联合喂给 VLM**：
   - 同时提供两帧历史 RGB、当前 RGB（颜色/材质/环境语义）与事件轮廓图（瞬时运动区域），配合追踪 ID 与像素速度先验 Prompt，让 2B 轻量 VLM 也能准确判断动态行为。
4. **双向闭环与数据存证**：
   - 多模态语义研判模块判定 `alert` 高危异常 → 触发数据存证模块落盘保存前后 5 秒高帧率双画面录像与逐像素极性事件流；
   - 操作员确认误报 → 通知触发决策模块开启 60 秒局部降敏区域（阈值由 1% 提升至 5%）。

### 7.4 GiB 统一内存预算

| 模块 | 内存预算 | 资源使用策略 |
|---|---|---|
| Ubuntu 22.04 + 系统与 HTTP 推流 | ~1.5 GB | 关闭桌面冗余负载 |
| 事件生成与过滤模块 + 视觉检测模块 + 目标追踪模块（C++/CUDA + TensorRT 10 FP16） | ~1.0 GB | 单帧推理 5~14 ms；静止无事件时自动降频巡检 |
| 多模态语义研判模块（INT4 量化 2B VLM，`llama.cpp`） | ~2.0–2.5 GB | 输入四格图 448×320，`max_tokens <= 64`，1~3 秒完成研判 |
| **整机峰值合计** | **~4.5–5.0 GB** | 稳稳低于 7.4 GiB 物理内存上限（另配 3.7 GB Swap 兜底） |

---

## 三、完整分阶段实施规划

### Phase 0：硬件连通、算力栈与工程仓库 ✅（已完成）
- **已完成交付**：
  - Jetson Orin Nano Super USB 网卡直连（`jetson-usb`，延迟 0.33 ms）与免密 SSH (`ssh jetson`)；
  - JetPack 6.2.1（CUDA 12.6 / cuDNN 9.3 / TensorRT 10.3）与 OpenCV 4.5.4 验收通过；
  - 初版 C++17 对数帧差模拟器 + BAF 去噪（CPU 640×400 实测 **1778+ FPS**）与笔记本 `/dev/video0` V4L2 推流端到端打通；
  - GitHub 仓库 [Event-Camera](https://github.com/lingchuan999/Event-Camera) 建立并同步。

---

### Milestone 1：彩色+事件双模态底座与实时监控台 ✅（已完成）
- **目标**：升级为 **RGB 彩色 + 事件流双模态** 统一输出，上线交互式网页监控台与运动触发器。
- **具体任务**：
  1. 升级 `src/event_sim.cpp`：保留原始彩色 BGR 帧，同步从亮度通道计算对数帧差、不应期、8 邻域 BAF 去噪、**Event Frame** 与 **Time Surface**；
  2. 新增事件活跃度统计与**运动 ROI 聚类框 + 三重门控触发指示器**（为 Milestone 2/3 预留标准触发接口）；
  3. 升级 `http://jetson-usb:8080/` 前端界面：在线调节对比度阈值 `C`、开关 BAF 去噪、切换视图（Event Frame / Time Surface / 彩色叠加）、实时显示 FPS / 事件率（MEv/s）与触发状态；
  4. 新增 CUDA 12.6 GPU 加速版事件生成与去噪 Kernel（`src/event_cuda.cu`），完成 CPU vs GPU 耗时基准对比。
- **验收标准**：笔记本摄像头联调流畅，网页在线调参实时生效，挥手/移动物体可准确高亮运动框并触发事件状态灯。

---

### Milestone 2：视觉检测模块上线 — TensorRT 10 实时目标检测与事件引导 ✅（已完成）
- **目标**：在 Jetson 上跑通 **30~60 FPS** 的 TensorRT 10 实时检测，并与事件生成与过滤模块联动。
- **具体任务**：
  1. 选型并导出轻量检测模型（首选 `YOLOv8n` / `YOLOv11n`，按需支持开放词汇 `YOLO-World-S`）为 ONNX，使用 `/usr/src/tensorrt/bin/trtexec` 在 Jetson 上编译 **TensorRT 10 FP16 `.engine`**；
  2. 实现 C++ / Python TensorRT 10 推理封装，与事件生成与过滤模块打通；
  3. 实现**事件驱动调度逻辑**：静止无事件时降频巡检省电，检测到事件活跃度飙升时满速推理，在彩色与事件画面上同步叠加检测框、类别与运动轨迹；
  4. 用 `tegrastats` 实测推理 FPS、GPU 利用率与内存占用。
- **验收标准**：实测推理 ≥ 30 FPS，单帧延迟 < 25 ms，整机内存占用 < 3.0 GB。

---

### Milestone 3：多模态语义研判模块上线 — 本地 VLM 部署与事件触发语义告警闭环 （Qwen3.5-2B，实物验收待完成）
- **目标**：在 Jetson Orin Nano Super 上完成**本地端侧多模态 VLM 部署**，打通“事件生成与过滤模块 → 视觉检测模块与目标追踪模块 → 触发决策模块 → 多模态语义研判模块 → 数据存证模块”完整闭环，真正实现**部署了 VLM 的事件相机**。
- **具体任务**：
  1. **本地 VLM 推理引擎与模型选型**（全部存放于 Jetson 437 GB NVMe）：
     - 编译部署支持 CUDA 12.6 的轻量级本地推理引擎（首选 `llama.cpp` CUDA 后端，按需评估 `MLC-LLM` / `TensorRT-LLM`）；
     - 固定使用 Qwen3.5-2B Q4_K_M 和配套的 F16 视觉投影文件，实测整机内存、告警延迟及中文描述准确度。
  2. **事件驱动异步调用与联合输入构造**：
     - 实现**容量=1 的 Drop-Oldest 异步队列** + 触发决策模块三重门控（事件率 + 目标条件 + 3~5 秒冷却期）；
     - 构造多模态联合输入：**两帧历史 RGB 和当前 RGB + 当前事件画面（合成 448×320 四格图）+ 追踪 ID 和速度**；
     - 约束输出为紧凑结构化结果（`max_tokens <= 64`）：`{target, action, description, level}`。
  3. **监控台告警与数据存证闭环**：
     - 网页监控台新增**实时研判记录侧边栏**：展示时间戳、异常等级、自然语言研判结论与证据抓拍图，并自动落盘到 NVMe；
     - 实现基础反哺：多模态语义研判模块判定高危异常时，自动通知数据存证模块保存前后 5 秒高帧率录像与事件流。
- **验收标准**：本地离线运行 VLM（零云端依赖），异常触发后 **1~3 秒**内输出准确中文研判，主循环实时画面零卡顿，整机峰值内存 **< 5.5 GB**。

---

### Milestone 3.5：追踪、时序研判与存证

- 已实现按 ID 管理运动状态、两阶段目标匹配、三帧彩色画面与事件轮廓联合输入。速度为像素速度。
- 已实现结构化研判、按等级触发的录像与逐像素事件存证、监控台历史筛选和时间轴回放。局部降敏由操作员确认，60 秒自动解除。
- 已完成第一阶段基准验证（归档至 `results/phase1/`）及第二阶段核心算法优化（分支 `feat/phase2-optimization`，结果位于 `results/phase2/`）：实现 CPU/CUDA 100.0000% 逐像素一致的双缓冲 BAF、9 维自适应视觉调度（MOT17-02/04/09 节省 40.8%–52.1% YOLO 推理且 Recall 降幅 ≤0.7 pp）、每帧卡尔曼预测追踪与 HOTA 评测、CUDA YOLO 预处理 Kernel、异步 Web 预览、VLM A/B/C/D 输入对比与 YOLOv8s 模型升级对照。详见 [第二阶段总结](docs/phase2-conclusion.md) 与 [第二阶段性能报告](docs/phase2-performance-report.md)。
- 已完成第三阶段评测可信度、视觉精度与真实场景泛化优化（分支 `feat/phase3-validation-accuracy`，结果位于 `results/phase3/`）：实现三类检测独立导出（`raw`/`filtered`/`tracked`）与 10 项评测单元测试；完成小目标与遮挡分层误差归因；新增 100 ms 物理时间间隔约束彻底修复 KITTI 10 FPS 场景精度损失（ΔRecall/ΔIDF1 归零）；完成 CUDA 事件模块 Block 归约 + Pinned Stream 优化与 `nsys` 分阶段剖析（H2D 提速 3.64×、D2H 提速 2.38×，CPU/CUDA 保持 100.0000% 逐像素一致与 5× 确定性）；实测 720P 0/1/3 Web 客户端与 VLM 关/开全工况稳定 30.3–40.1 FPS 并通过 sysfs GPU 频率（306 MHz → 918–1020 MHz）实证 E 组 DVFS 升频机制；完成 `YOLOv8n`/`YOLO11n`/`YOLOv8s` 模型对照、`MOT17-09`/`MOT17-10` 冻结独立测试集泛化验证、120 独立样本（600 次真实推理）语义研判 v2 评测（方案 B 准确率 89.2%、0% 误报、0% 漏报、P95 2.09 s）、审计日志 Token 脱敏与 CI 修复。详见 [Phase 3 总结与验收总表](docs/phase3-conclusion.md)。
- 已完成 Phase 3.5 评测可信度修复与严格盲测审计（分支 `feat/phase3-5-validation`，隔离数据位于 `results/phase3_5/20261216_p35/`）：完成三阶段物理隔离盲测 VLM v3（证实旧版 v2 高分源于标签泄露，当前真实异常召回诚实归类为证据不足）、真实单调时钟 1 秒窗口帧率与丢帧率口径修复、全重复导出与 `pycocotools`/`motmetrics` 标准库交叉核对、CUDA `OPT=2` 单因素对照与 100% 一致性复验、720P 6 工况 × 3 重复实测、`POST /api/config` Bearer 鉴权加固及 22 项单测回归。详见 [Phase 3.5 总结与四类验收结论](docs/phase3-5-conclusion.md)。
- 未完成罗技 C922 Pro 实物验收（测试期间物理摄像头未接入 Jetson）。以下 M4 清单仍按实机标准验收。

### Milestone 4：罗技 C922 Pro 60fps 实物接入、整机封装与最终验收（摄像头到货后）
- **目标**：接入罗技 C922 Pro 硬件，完成“部署了 VLM 的事件相机”整机联调、压测与作品化交付。
- **具体任务**：
  1. 将罗技 C922 Pro 接入 Jetson USB 接口，运行 `bash scripts/check_camera.sh /dev/video0 60 1280 720` 验证 `v4l2-ctl` 格式，打通 **720p @ 60fps** 多线程无驱动丢帧采集；
  2. 运行 `bash scripts/tune_c922.sh /dev/video0` 关闭自动对焦与低光动态降帧，针对实际光照固定曝光参数，消除对焦抽风与亮度漂移产生的假事件；
  3. 实测对比真实运动场景下的检测追踪、事件触发与本地 Qwen3.5-2B 语义告警/录像存证效果；
  4. 封装一键开机/启动服务（`scripts/event-camera.service`）并补录实机演示视频与验收文档。
### Phase 3.5：评测可信度、跨进程对账与 2 小时稳定性验收 ✅（软件侧全达标；实机硬件待接入）
- **已完成交付**（详见 [docs/phase3-5-acceptance.md](docs/phase3-5-acceptance.md)）：
  - 跨进程 `flock(LOCK_EX)` 逐条触发对账与 1000×3 并发压测单测（25/25 通过，0 无法解释缺口）；
  - 统一单调时钟端到端延迟拆解与实时冷却修复（`wait_claim_ms` P95 由 1799 ms 降至 45.5 ms，VLM E2E P95 稳定在 **2.42–2.45 s**）；
  - 视觉候选引擎选定 **`YOLO11n-640` FP16**，完成 30 分钟（`1800.89 s`）与 **2 小时（`7200.48 s`）** 完整系统稳定性压测（`37.89 FPS`、`99.53% ≥30 FPS`、`YOLO P95 = 16.17 ms`、`VLM P95 = 2.453 s`、`RAM 峰值 4999 MiB` 零泄漏）；
  - 全 5 条完整序列（2,484 帧）完成官方 `TrackEval` + `pycocotools` + `motmetrics` 交叉验证；
  - 如实披露真实异常独立来源缺口（`normal 22 / warn 40 / alert 25`）与 C922 硬件阻塞状态。

### Phase 4：告警复核、软件补验与 C922 Pro 实机验证 🔄（软件侧与 210 组合全完成；C922 Pro 硬件阻塞待接入）
- **已完成交付**（详见 [docs/phase4-report.md](docs/phase4-report.md) 与 [docs/phase4-alert-review.md](docs/phase4-alert-review.md)）：
  - 完成 2 小时压测 36 条非正常输出与 2 次 JSON 失败全量复核（14/14 录像三件套校验通过，因果链 100% 闭合）；
  - 统一 `scripts/run_jetson.py` 与 `scripts/soak.py` 为 `YOLO11n-640` FP16，缺引擎严禁静默回退并落盘 `runtime_manifest.json`；
  - 完成 30 FPS 原速回放 5 分钟 × 3 次跟随与 29/31 帧窗口边界定量分析（跟随均值 `30.004 FPS`，滞后 P95 `≤25.8 ms`）；
  - 扩充 40 条全新未见独立留出集视频（15 `alert` + 25 `hard_negative`）并完成 A–G 七组严格盲测（280/280 零失败，Mode E 0.0% 证实零泄露）；
  - 完成 **210/210** 组合完整 A–E 对照实验（`YOLO11n-640`，105 `unlimited` + 105 `source`），全部 GT 序列 Recall 降幅 `≤0.57 pp`、IDF1 降幅 `≤1.00 pp`。
- **待硬件到位执行**：Logitech C922 Pro 实机采集、12 段场景数据集构建、断流重连与 2 小时实机验收。

### Phase 4.5：软件可信度整改、单因素实验与 WorkBuddy 交叉核对 ✅（软件整改完成；C922 Pro 硬件待到货）
- **已完成交付**（详见 [docs/phase4-5-report.md](docs/phase4-5-report.md)）：
  - 完成 A1 全部 5 项实验可信度修复（`(N-1)/span` 帧率公式、`run_jetson.py` 调度对齐、`deploy_manifest.json` 真实 Git SHA 传递、完整实验指纹断点续跑、40 视频双包逐字节反泄露校验 + 20/20 反例、14/14 告警录像真实 `cv2.imdecode` 解码）；
  - 完成 A2-1/2/3/4 串行单因素实验：证实源帧 175/208/275 受控固定提示词下 18/18 稳定判 `normal`；证实 D/E 帧率差异由 Jetson DVFS 升频驱动（并发 720P 事件 P95 `4.06 ms ≤ 5 ms`）；确认 `YOLO11n-640` 为唯一满足 `≤20 ms` 红线的候选引擎；
  - 完成 A3 新版本 60s 短测（6/6 全达标）与 3×5m 原速验收，以及 A4 WorkBuddy 独立复算交叉核对（`base_sha = c472427` 6/6 抽查吻合并闭环 9 项勘误）。

### Phase 4.6：实时性定位、冻结检测追踪、受控语义研判与协同交接 ✅（软件侧完成；C922 Pro 待到货）
- **已完成交付**（详见 [docs/phase4-6-report.md](docs/phase4-6-report.md)）：
  - **A1**：`DEED`/`EDDE` 200ms 连续运行中遥测显示 GPU 频率 `306 → 726–752 MHz` 与性能强相关（720P 事件 P95 `3.91–4.09 ms ≤ 5 ms`）；定位 `--img-dir` 同步 `cv::imread` 为慢帧瓶颈，实施 1 帧异步预取（`402fce6`），720P 并发短测跃升至 **`53.98 FPS`**（`100% ≥30 FPS`），1080P `MOT17` 跃升至 `35.1–37.5 FPS`；
  - **A2 / A3 / A4**：完成冻结 `conf>=0.05` 检测输入的独立 C++ 追踪器隔离对照、4 序列检测精度/成本对比、以及源帧 175/208/275 序列化请求体 SHA-256 受控实验；
  - **A5 / A6**：固定干净提交 `402fce6` 完成全套测试 + 60s + 3×5m 原速验收，并原子导出交接包至 `~/EventCamera-P46-fd72399/ag/export/20261218_p46_short`（WorkBuddy 独立复算已完成并归档勘误）。

### Phase 4.7：回放一致性修复、区分度实验与新版 30m/2h 正式长测 ✅（软件侧完成；C922 Pro 待到货）
- **已完成交付**（详见 [docs/phase4-7-report.md](docs/phase4-7-report.md) 与 [docs/phase4-7-progress.md](docs/phase4-7-progress.md)）：
  - **A1 / A2**：修复 `replay_tracker` `color_bgr` 与 9 位检测导出（`KITTI` 154/154 完全一致）；完成 ROI 上限（`cap=0/1/2`）、800 ONNX 核查、等质量 `q=88` VLM 回归与原速锯齿定位，定案保留 `YOLO11n-640 (conf=0.35, roi_cap=0)` + `kalman (low_conf=0.10)`；
  - **A3**：在冻结提交 `5d5b8b4` 完成全套测试、60s、3×5m 原速，以及**全新 30 分钟（`53.82 FPS`, `0.0% <30s`, `597/597`, `4994 MiB`）与 2 小时（`52.66 FPS`, `0.0% <30s`, `2381+2+2/2385`, `4943 MiB`）Jetson 正式长测（均 6/6 PASS）**，并发布全部 5 个 `ag/*` 原子 `READY` 交接批次；
  - **A4**：采纳 WorkBuddy 历史勘误（E1–E9）并实查 GitHub API（核实历史分支 CI 均通过，当前未建草稿 PR）。

  - **接管收尾（commit `83f9ae3` + 文档收尾提交）**：修复 `serve_client` 分段 HTTP 请求读取（`config_audit` 拆包）与 trace `ts_ms` 17 位有效数字（A1 四序列 2329/2329 帧 0 差异）；导出器 v2 以完整 40 位 SHA + 逐轮版本校验重导出 5 批次；独立复算器 7 项判定（新增事件 P95≤5ms、telemetry RAM≤5632MiB）22 项测试通过；在 `83f9ae3` 上按冻结配置重跑 60s → 原速 5m×3 → 30m → 2h 并单独归属（30m/60s/2h 通过，原速整秒未达标）；语义提示词同条件对照完成、历史 4% 误报撤回、`vlm_prompt_ctrl_norb` 作废（N/A）；详见 `docs/phase4-7-takeover.md`。

- **Phase 4.8 历史数值归属勘误**（详见 [docs/phase4-8-report.md](docs/phase4-8-report.md)）：
  - 上文 A3 的 `52.66 FPS` / `15.40 ms` / `2.431 s` / `4943 MiB` / `2381+2+2` 与原速均值 `83.05%` **全部归属冻结版本 `5d5b8b4`**，历史报告原样保留，不改写。
  - 接管版本 `83f9ae3` 的两小时实测值是 **`52.51 FPS`、事件 `3.891 ms`、检测 `15.417 ms`、研判 `2.411 s`、`4995 MiB`、`2385` 次触发（`2383+1+1`）**，原速逐秒均值 **`83.17%`**（`83.612% / 82.274% / 83.612%`）。
  - 下方 Done Criteria 中标注为「Phase 4.7 新版 2h」的 `52.66 FPS` / `15.40 ms` / `2.431 s` / `4943 MiB` 同属 `5d5b8b4`，不代表 `83f9ae3`。

- **最终整机验收清单（Done Criteria）**：
  - [ ] 罗技 C922 Pro 720p @ 60fps 彩色+事件双模态稳定采集无驱动丢帧（设备 `USB 046d:085c` 已接入 Jetson `/dev/video0` 并用于 `ec-camera.service`；带用户同意的正式隔离验收流程见 [docs/phase5-1-a4-r3-operator-guide.md](docs/phase5-1-a4-r3-operator-guide.md)）
  - [x] 视觉检测模块 TensorRT 10 实时监测 ≥ 30 FPS，单次检测 P95 < 20 ms（Phase 4.7 冻结版 `5d5b8b4` 2h 实测 `52.66 FPS` / `15.40 ms`，`<30s = 0.0%`；接管版 `83f9ae3` 2h 实测 `52.51 FPS` / `15.417 ms`）

  - [x] 多模态语义研判模块本地 VLM（INT4）由触发决策模块精准触发，1~3 秒输出自然语言研判，不卡顿主画面（Phase 4.7 冻结版 `5d5b8b4` 2h 实测 P95 `2.431 s`；接管版 `83f9ae3` 2h 实测 P95 `2.411 s`）
  - [x] 浏览器实时监控台可完整查看彩色画面、事件流、检测框与 VLM 告警日志（Phase 4.7 冻结版 `5d5b8b4` 2h 1 客户端接收 `379,180 / 379,182` 帧）
  - [x] 整机峰值内存 < 5.5 GB / 7.4 GiB，长时运行无 OOM 与内存泄漏（Phase 4.7 冻结版 `5d5b8b4` 2h 实测峰值 `4943 MiB`，首尾 10% 均值 `4867.1 → 4929.7 MiB`；接管版 `83f9ae3` 2h 实测峰值 `4995 MiB`）

---

### Phase 5.0：网络摄像头网关与多端浏览器观看 ✅（软件侧完成；实机蜂窝 A2 待验）
- 新增 `netcam/` 鉴权网关、会话撤销、HD/SD/live 分档共享流输出、浏览器解码播放器与 1961s 三端联合长测；详见 [docs/phase5-0-r3-report.md](docs/phase5-0-r3-report.md) 与 [docs/phase5-0-r4-report.md](docs/phase5-0-r4-report.md)。

### Phase 5.1：精度整改、手持目标追踪与边缘转发 ✅（A1–A4-R3 完成）
- 完成时序跌倒检测、小目标提示词与告警去重、持续手持目标追踪、异步 VLM 复核、关注目标过滤（`config/focused_objects.json`）、单次邀请码注册页（`netcam/registration.py`）与笔记本双上行边缘转发部署（`deploy/laptop-edge/`）；详见 [docs/phase5-1-a4-r3-report.md](docs/phase5-1-a4-r3-report.md) 与 [docs/README.md](docs/README.md)。

---

## 四、仓库目录结构

```text
EventCamera/
├── README.md                     # 项目说明、快速启动与阶段摘要
├── ROADMAP.md                    # 本文档：总体技术路线与里程碑规划
├── Makefile                      # Jetson / 笔记本编译与测试入口
├── src/                          # 核心引擎：CUDA 事件模拟、TensorRT 检测、追踪、触发门控与 VLM 研判
├── netcam/                       # 网络监控网关、用户鉴权/注册、录像与 Web 监控台前端
├── config/                       # 相机配置模板与关注目标过滤配置 (focused_objects.json)
├── deploy/
│   ├── jetson-live/              # Jetson 6 个用户级 systemd 常驻服务与看门狗脱敏模板
│   └── laptop-edge/              # 笔记本双上行隧道、局域网与 Tailscale Funnel 部署脚本及 systemd 单元
├── scripts/                      # Jetson 安装、部署、启动、压测、C922 调优与回滚脚本
├── benchmarks/                   # MOT17 / KITTI 公开数据集评测与对照实验脚本
├── tools/                        # 统一验收复算器、浏览器实测与 Phase 5.0/5.1 离线评测工具
├── tests/                        # C++ 与 Python 单元测试、浏览器冒烟与端到端集成测试
├── docs/                         # 架构、API 参考与各阶段技术报告（总索引见 docs/README.md）
├── results/                      # 阶段性汇总结果与脱敏证据（原始大日志与图像已忽略）
└── models/                       # 模型权重说明（.onnx / .engine / .gguf 不进 Git）
```
