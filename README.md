# EventCamera · Jetson Orin Nano 端侧多模态事件监控系统

[![EventCamera CI](https://github.com/lingchuan999/Event-Camera/actions/workflows/ci.yml/badge.svg)](https://github.com/lingchuan999/Event-Camera/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/Platform-Jetson%20Orin%20Nano%20Super%20(7.4%20GiB)-76B900)
![Stack](https://img.shields.io/badge/Stack-C%2B%2B17%20%7C%20CUDA%2012.6%20%7C%20TensorRT%2010%20%7C%20Qwen3.5--2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**EventCamera** 是一套在 **NVIDIA Jetson Orin Nano Super（7.4 GiB 统一内存）** 上运行的端侧智能监控与多模态语义研判系统（**AI 推理全本地运行，无云端模型 API 依赖**；远程访问按需使用 Tailscale）。系统通过相邻彩色帧的对数亮度变化在 GPU 上模拟事件流（正负极性图 + 不应期 + 背景活动过滤 BAF），以事件活跃度驱动 TensorRT 视觉检测与多目标追踪，并在三重门控命中后异步触发本地 2B 多模态大模型（`Qwen3.5-2B`）进行行为研判与双画面存证，同时提供带账号鉴权、分档共享流与远程边缘转发的网络监控网关（`netcam`）。

> 注：输入为常规彩色视频，事件由相邻帧亮度变化软件/CUDA 模拟，时间分辨率受输入帧率限制。

**快速导航**：[核心实测指标](#核心实测指标) · [系统架构与可视化](#系统架构与可视化成果) · [工程亮点与排障](#核心工程亮点与设计权衡) · [仓库结构](#仓库结构) · [文档总索引](docs/README.md) · [API 参考](docs/api-reference.md) · [总体技术路线](ROADMAP.md) · [模型清单](models/README.md) · [Jetson 线上服务模板](deploy/jetson-live/README.md) · [笔记本边缘部署](deploy/laptop-edge/README.md) · [10 秒合成演示](docs/jetson-demo.webm)

---

## 核心实测指标

以下指标均来自 Jetson Orin Nano Super 实机压测与可复现脚本，严格区分实测口径与当前边界。仓库公开实验配置、汇总指标、部分逐项结果及复算脚本；大体积原始日志、视频、模型权重与隐私敏感数据保存在仓库外，具体可复算范围见各阶段报告。

| 维度 | 实测结果 | 口径、边界与证据来源 |
|---|---|---|
| **2 小时不限速回放吞吐** | **52.51 FPS**（完整秒 `≥30 FPS` 占比 **100%**） | Phase 4.7 接管版 `83f9ae3` 2h 不限速循环回放（[报告](docs/phase4-7-takeover.md)）；同版本原速 30 FPS 三轮整秒达标率均值 **83.17%**（未达 95% 目标，根因见 [Phase 4.8-B](docs/phase4-8-b-pacing.md)） |
| **模块单帧耗时（P95）** | 事件过滤 **3.89 ms** · `YOLO11n-640` FP16 **15.42 ms** · `Qwen3.5-2B` 端到端 **2.41 s** | 同一轮 `83f9ae3` 2h 长测；VLM 由独立进程异步执行，不让 2.4 s 模型推理反压主画面 |
| **事件调度收益与边界** | MOT17 省检测推理 **40.4 – 52.0%**、单帧能耗降 **15.1 – 19.0%**；合成静止场景达 **91.3%** / **68.8%** | 210 组 A–E 对照实验（不限速 D/A 对比；低帧率 KITTI 收益接近零）；有真值序列 Recall 最大降幅 `0.57 pp`、IDF1 最大降幅 `1.00 pp`（[Phase 4 报告](docs/phase4-report.md)） |
| **统一内存占用** | 2 小时回放峰值 **4995 MiB** / 7.4 GiB（`5d5b8b4` 为 **4943 MiB**），未发生 OOM | Phase 4.7 冻结配置（VLM `ctx=1024`）；当前 `ctx=4096` + 物品追踪常驻模板需独立长测 |
| **多端视频分发与画质** | HD `1280×720` / SD `640×360`（码率比 **0.412×**）/ live 双画面；**1961.0 s** 共同观看、**0 卡顿** | 同一笔记本 3 个隔离无头 Chrome 上下文 + 合成 RTSP 环回模拟，`watch_r4` `14/14` PASS（[Phase 5.0-R4 报告](docs/phase5-0-r4-report.md)） |
| **实机验收边界** | C922 Pro 已接入实机并提供常驻部署模板；带用户同意的实机盲测、真手机蜂窝 A2 及当前配置长测仍为 **待验（BLOCKED）** | 不宣称告警可作唯一安全手段，详见 [Phase 5.1-A4-R3 运维指南](docs/phase5-1-a4-r3-operator-guide.md) |

---

## 系统架构与可视化成果

![EventCamera 系统架构](docs/figures/system_architecture.png)

<table>
  <tr>
    <td width="50%">
      <img src="docs/dashboard.png" alt="Jetson 双模态监控台" />
      <p align="center"><sub>双模态监控台：彩色检测追踪 + 事件极性流</sub></p>
    </td>
    <td width="50%">
      <img src="docs/figures/r4/desktop_live_page.png" alt="Phase 5.0-R4 正式观看页" />
      <p align="center"><sub>Phase 5.0-R4 鉴权监控页（HD / SD / live 分档切换）</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/figures/p4_abcde_210_summary.png" alt="210 组 A-E 节能与精度对照" />
      <p align="center"><sub>210 组 A–E 对照：事件触发节省 40–91% 检测推理与 15–69% 能耗</sub></p>
    </td>
    <td width="50%">
      <img src="docs/figures/p35_accept_soak_2h_trends.png" alt="Phase 3.5 历史基线 2 小时稳定性趋势" />
      <p align="center"><sub>Phase 3.5 历史基线：Jetson 2 小时回放帧率、耗时与统一内存趋势</sub></p>
    </td>
  </tr>
</table>

---

## 核心工程亮点与设计权衡

1. **7.4 GiB 统一内存精算与异构加速**：在 C++17 中编写 CUDA 12.6 事件模拟与 BAF 核函数，结合 TensorRT 10 FP16 推理与 `llama.cpp` `Q4_K_M` 量化 `Qwen3.5-2B`（单并行槽位、关闭额外提示缓存池），在 `ctx=1024` 冻结配置下将 2 小时峰值内存压在 `5.0 GiB` 以下。
2. **双链路进程解耦（容量=1 覆盖队列 + Abstract UNIX Socket）**：
   - **常规 VLM 触发链路**：主循环生成四格图后经临时文件 + `flock` + 原子 `rename` 写入容量=1 的 `pending_trigger.json` 覆盖队列，由独立 `vlm_worker.py` 进程消费；将 2.4 秒大模型推理完全移出主循环，避免慢推理反压主画面与积压旧请求；
   - **手持目标追踪链路**：通过内存 Abstract UNIX Domain Socket（`src/object_ipc.h`）向异步复核模块传递候选框数据，不写盘。
3. **真实工程排障与评测可信度闭环**：
   - 定位并修复跨进程追踪 62 帧边界漂移（trace `ts_ms` 升至 17 位有效数字后 MOT17/KITTI **2329/2329 帧 0 差异**）；
   - 定位 `llama-server` 顶层 GBNF HTTP 500 与 `description` 重复循环截断问题，改用 JSON Schema 字段级 `maxLength` 实现 Phase 4.8 困难样本集 **10/10 首次有效**；
   - 建立独立复算器与 `input_manifest.json` 完整性校验，剔除跨机时钟阶跃产生的 0 ms 假延迟，并主动公开保留全部历史阶段勘误与负样本失败分析。
4. **鉴权监控网关与双端常驻模板**：`netcam/` 实现 HttpOnly Cookie 会话鉴权、单次邀请码注册、流循环逐轮校验会话撤销并断流，以及按档按需共享编码；提供 Jetson 6 单元 `systemd --user` 看门狗模板（[deploy/jetson-live](deploy/jetson-live/README.md)）与笔记本 USB/Wi-Fi 双上行 Tailscale Funnel 转发（[deploy/laptop-edge](deploy/laptop-edge/README.md)）。

### 系统能力 vs 当前常驻模板默认配置

| 功能 | 系统支持 | 当前 `deploy/jetson-live` 默认 |
|---|---|---|
| CUDA 事件生成 / TensorRT 检测 / VLM 研判 / 手持物追踪 | 支持 | 开启 |
| 告警抓拍与双画面录像落盘 | 支持 | 默认关闭（`--no-evidence`，防意外录制私人画面） |
| 离线音频事件分类（YAMNet） | 支持 | 默认关闭（按需加 `--audio-events`） |
| VLM 上下文窗口（`--vlm-ctx`） | 可配置（默认 `1024`） | `4096`（适配多视角手持物拼图） |
| 场景先验守卫（`--scene-profile`） | 支持（`room/road/kitchen/corridor/general`） | `room`（室内房间防跨场景幻觉） |
| 骨架追踪（`--pose-engine`） | 支持（`YOLO11n-pose` FP16 火柴人重合追踪） | 开启（每 2 帧按需推理，GPU `4.50 ms`） |

---

## 仓库结构

```text
EventCamera/
├── src/                  # C++/CUDA 事件模拟、TensorRT 检测、追踪、触发门控与 VLM 研判服务
├── netcam/               # Phase 5.0/5.1 网络监控网关、鉴权、注册、录像与 Web 播放器
├── config/               # 关注目标过滤配置 (focused_objects.json) 与相机配置模板
├── deploy/
│   ├── jetson-live/      # Jetson 6 个用户级 systemd 常驻服务与看门狗脱敏模板
│   └── laptop-edge/      # 笔记本双上行边缘代理、局域网与 Tailscale Funnel 部署模板
├── scripts/              # Jetson 安装、部署、启动、压测、相机自检与回滚脚本
├── benchmarks/           # MOT17 / KITTI 公开数据集评测与对照实验脚本
├── tools/                # 统一验收复算器、浏览器实测与 Phase 5.0/5.1 离线评测工具
├── tests/                # C++ 与 Python 单元测试、浏览器冒烟与端到端集成测试
├── docs/                 # 架构、API 与各阶段完整技术报告（详见 docs/README.md）
├── results/              # 阶段性汇总指标与脱敏证据（大体积原始日志/图像已 .gitignore）
└── models/               # 模型权重清单与重建命令（详见 models/README.md，大权重不进 Git）
```

## 实机硬件与软件栈（Jetson USB 实测核验）

| 组件 | 实机规格 / 版本 | 说明 |
|---|---|---|
| 计算平台 | Jetson Orin Nano Super（7.4 GiB 统一内存 + 3.7 GiB Swap） | L4T R36.4.4（`5.15.148-tegra`, `aarch64`），467 GiB NVMe |
| 加速与视觉栈 | CUDA 12.6.68 · TensorRT 10.3.0 · OpenCV 4.8.0（C++）/ 4.5.4（Python） | USB 连接默认网段 `192.168.55.1`（`ssh jetson`） |
| 摄像头与麦克风 | Logitech C922 Pro Stream Webcam（USB `046d:085c`） | 已接入 `/dev/video0` 与 ALSA `card 0`（USB Audio） |
| 推理模型 | `yolo11n_fp16.engine`（8.23 MiB）· `Qwen3.5-2B-Q4_K_M.gguf`（1.19 GiB）+ `mmproj-F16`（637.28 MiB）· `yamnet.tflite`（15.32 MiB） | 本地 `llama.cpp`（`08c00f2`），完整清单见 [models/README.md](models/README.md) |
| 线上服务拓扑 | 6 个用户级 systemd 单元（`ec-camera` / `ec-web@lan` / `ec-web@private` / `ec-private` / `ec-serve` / `ec-health`） | 运行于 `~/.local/share/eventcamera/live-r3`（按需启停），模板见 [deploy/jetson-live/README.md](deploy/jetson-live/README.md) |

## 网络监控网关与最新进展（Phase 5.0 / 5.1）

- **分档流与 Web 监控台（Phase 5.0-R4）**：支持 `/api/v1/stream/raw`（1280×720）、`/sd`（640×360）与 `/live`（彩色+事件并排），提供 `login.html` / `register.html` / `watch.html`、会话鉴权与单次邀请码注册。
- **手持目标与语义复核增强（Phase 5.1 A1–A4-R3）**：新增时序跌倒检测、小目标提示词与告警去重、关注目标过滤（`config/focused_objects.json`）、持续手持目标追踪与异步 VLM 复核；详见 [Phase 5.1-A4-R3 报告](docs/phase5-1-a4-r3-report.md) 与 [操作指南](docs/phase5-1-a4-r3-operator-guide.md)。
- **场景先验防幻觉与 17 关键点骨架追踪（`v1.1.0` / `v1.2.0`）**：针对 7.4 GiB 统一内存下 2B VLM 跨场景幻觉与 2D 框动作误报问题，新增轻量 Scene Profile（`config/scenes/{room,road,kitchen,corridor,general}.json` + `src/scene_policy.py`，仅增 ~30–60 tokens、零额外模型内存）实现推理前引导与推理后守卫（拦截房间“滑雪”、马路“做饭”等误判）；并在 C++/TensorRT 侧直接集成 **`YOLO11n-pose` FP16（9.2 MB）火柴人 17 关键点四肢/躯干重合追踪**（含跨帧 EMA 平滑、实时姿态标签 `[STAND/SIT/BEND/PLANK/LYING]` 及向 VLM 注入骨架姿态提示）。70 段真实 UR Fall 离线 `yolo11n-pose.onnx` 评测：全量 30 跌倒及时召回 **18/30（60.0%，命中样本 P50 延迟 232 ms）**、全量 40 ADL 误报 **10/40（25.0%）**，按 Phase 4.8 约定拆分 `fall-01..15` 达 **13/15（86.7%）**、非躺床日常 `adl-01..29` 误报 **1/29（3.4%）**；Jetson Orin Nano Super 实机编译并实测真实 `yolo11n-pose_fp16.engine` 单帧仅 **4.98 ms（GPU `4.50 ms` / P95 `4.94 ms`，`221.5 FPS`）**，双引擎 + `Qwen3.5-2B (ctx=4096)` 全部常驻后可用内存仍余 **`2518 MiB`**；详见 [场景先验与多动作最终报告](docs/pose-fall-final-report.md)。
- **边缘转发部署**：支持通过笔记本 USB/Wi-Fi 双上行隧道与 Tailscale Funnel 提供局域网/公网 HTTPS 访问，详见 [deploy/laptop-edge/README.md](deploy/laptop-edge/README.md)。

<details>
<summary><strong>历史阶段验收结论与数据勘误声明（Phase 3.5 – Phase 5.0-R4，点击展开）</strong></summary>

> [!WARNING]
> **Phase 3.5 历史数据更正说明**：为保证科研与工程可信度，特此标注以下旧阶段（Phase 2 / Phase 3）已知评测局限（原始历史文件均保留只读存档，新修复实测见 `results/phase3_5/` 与 [docs/phase3-5-conclusion.md](docs/phase3-5-conclusion.md)）：
> 1. 旧版 VLM v2 评测数值（`docs/vlm-evaluation-v2.md`）受 Prompt 类别描述泄露、合成图文字标记及自动 ROI 真值回退影响，不可作为严格盲测准确率结论；
> 2. 旧版 720P 稳定性报告（`results/phase3/stability_720p.json`）中的 `drop_rate_pct` 为硬编码常量 `0.0`；
> 3. 旧版 Phase 2 A–E 实验（`results/phase2/pipeline_abcde.json`）仅对 `rep == 1` 记录检测与追踪精度。

> [!WARNING]
> **Phase 5.0-R2 历史说明勘误（2026-12-19，详见 [docs/phase5-0-r3-report.md](docs/phase5-0-r3-report.md)）**：
> - `RESULT-R2.md` 的 **1899.207 s 模拟三端演练是传输层记录**：`tools/r2_rehearsal.py` 用 Python 按 MJPEG 字节读取计数，并未做浏览器解码/Canvas 绘制验证；卡顿字段为固定 0，T03 延迟为导入值 `120+i ms`，T01/T02 为同机发布到读取差值，**不得作为浏览器或实机性能依据**；
> - R2 验收工具存在两处完整性漏洞（删除 `e2e_import_batch` 汇总行、或修改逐帧 `e2e_latency_ms` 不更新摘要时仍可 PASS），已在 R3 修复并加入版本化封存输入清单与退出码 23；
> - R2 的正式 A2 仍为 **BLOCKED**（模拟逻辑终端，不是三台物理设备），本次未改变该结论。

> [!TIP]
> **Phase 5.0-R3 状态（2026-12-19，候选代码提交 `8f71484`，详见 [docs/phase5-0-r3-report.md](docs/phase5-0-r3-report.md) 与 [脱敏证据索引](docs/phase5-0-r3-evidence-index.json)）**：
> - **A 完整性修复**：批次块级校验（唯一尾部汇总、逐帧摘要按文件顺序从原始 JSON 数值重算、counts/batch_size/关联键/重复帧/未知帧、失败批次不得被合格样本掩盖）已同时落入主判定器与独立复算器；新增 `input_manifest.json` 输入封存清单（兼容旧 R2 `SHA256SUMS`，忽略输出条目）。基线 2 个反例由旧版 `exit 10/software=true/PASS` 变为 `exit 23/software=false/FAIL`，并报告精确文件名与批号；
> - **B 真实浏览器播放**：三个隔离的无头 Google Chrome 159 上下文经真实网关打开 `login.html`→`accept.html` 并运行 `player.js`（`createImageBitmap` 解码 + Canvas `drawImage` 提交），修复 `TextDecoder('latin-1')` 报错、重连定时器与初始误报人工刷新；像素级 OCR 核对合成帧号/时间码（150 帧循环，映射一致），加入基于 `/api/v1/test/clock-sync` 的真实时钟校准、冻结画面检测与重连自动恢复；
> - **C/D 实测（全为模拟环境：Jetson 环回网关 + 本机 127.0.0.1 SSH 隧道 + 合成 RTSP 1280×720@25）**：105 s 联合短测三端解码/绘制/终态/导入读回全部通过（软件预检 OK、算法因时长/样本阈值按预期 FAIL）；8 个故障注入场景（断流恢复、冻结旧帧、损坏图像、隐藏页面、手动刷新、连接切换、丢失心跳、网关重启）全部通过；**1960 s 长测有效共同观看 1957.992 s**，三端显示约 24.99 FPS、卡顿 0 次，P95 发布→Canvas 提交约 10.6/10.7/10.9 ms（误差界约 6–16 ms，仅本机环回软件路径），T03 30 帧像素取证离线导入逐帧读回一致；主判定与独立复算结论一致，正式 A2 仍为 **BLOCKED（模拟场景）**；
> - **边界**：全部为无头浏览器软件绘制与环回网络模拟，**不是**两台实体电脑+关闭 Wi-Fi 手机的蜂窝实机验收，未验证物理屏幕点亮、真实相机采集端到端或 24 小时长期运行；真实户外摄像头远程观看仍需真实相机、实体终端/蜂窝、授权私网入口与常驻部署。

> [!TIP]
> **Phase 5.0-R4 状态（2026-12-19，运行候选 `41ffc8a`，详见 [docs/phase5-0-r4-report.md](docs/phase5-0-r4-report.md) 与 [脱敏证据索引](docs/phase5-0-r4-evidence-index.json)）**：
> - **分档真实输出**：`/api/v1/stream/raw` 原生 **1280×720** 干净全幅、`/sd` **640×360** 等比、`/live` **1280×360**（彩色 640×360 + 事件 640×360 并排）；后端按档按需共享编码（1 路相机输入），帧头/尺寸/帧号/时间戳同快照，客户端解码尺寸与头不符即拒绝（`dimension_mismatch`）不显示；
> - **B2 画质**：四角/中心/帧号/时间码/左右运动块与参考 MAE 2.598；HD 条纹细节保留中位 **1.0007** vs 640×360 放大负对照 **0.6846**（差 **31.61pp**，42+42 帧）；TensorRT 检测到 person(0.92) 时 live 左半幅 4278 像素出现叠加而 raw/sd 变化 0；125 s 同场对照 HD **11.35 Mbps** / SD **4.71 Mbps**（比值 **0.415**，1 s 桶 P95 11.82/4.76）；
> - **正式页**：普通 viewer 登录→`/`（`watch.html`）直接播放，HD/SD/live 切换（10 次连点 P95 0.069 s）、全屏进出、重试、退出；1366×768/390×844/844×390 无横向溢出、按钮最小 58×44；离线旧画面遮罩+时间、恢复等待新有效帧、401/撤权清画布并引导登录；
> - **联合短测/故障**：150 s 三端正式页热身短测项全过（正式 1800 s 门因时长不足正确拒绝，`R4.latency_measurement` 本轮即 PASS、0 无效样本）；12 类故障 11 通过 + 真实桌面后台切换 1 项 BLOCKED（JS 模拟单列通过）；三组资源对照双 HD 观看 raw 编码 **24.60/s** 不翻倍，CPU 27–32%，温度 49–50 °C；
> - **长测**：冻结候选 `41ffc8a`，三端正式页**连续共同窗口 1961.0 s**（≥1800 s），`watch_r4` **14/14 检查全部 PASS**，主判定与独立复算一致，**软件判定 PASS（exit 10）**；发布→Canvas 提交 P95 中位 **16.93 / 16.70 / 12.90 ms**（上界 23.35 / 23.07 / 19.10 ms），有效样本 1961/1960/1960、**无效样本 0**，秒桶均值 24.99 FPS、卡顿 0；长测窗口同口径 HD **11.296 Mbps** vs SD **4.655 Mbps**（比值 **0.4121**）；
> - **过程中定位并修复的真实缺陷**：① 测量框架工作目录/构建目录共享导致旧轮次收尾误杀新轮次的 Jetson 栈（已按 run_id 隔离 + 按 `/proc/<pid>/cmdline` 校验归属）；② 跨机时钟参考阶跃时客户端把"测不出来"的延迟钳成 **0 ms** 上报（已改为剔除并计数，证据中可见剔除数）；③ B2 质量产物字段名 `frames_raw` 与验证器读取的 `frames_hd` 不一致导致 `R4.quality_b2` 恒判 FAIL（已兼容，阈值未动）。失败轮次全部原样保留并附根因分析；
> - **边界**：全部为无头 Chrome 软件绘制 + 环回模拟，**不是**实机相机/两实体电脑/关闭 Wi‑Fi 手机蜂窝/物理屏幕验收，真实 A2 仍 **BLOCKED**；跨机毫秒级延迟测量在两机独立授时的实验台上不具长期稳定性（详见报告 §7.2 / §9）。

> [!TIP]
> **Phase 4.8 阶段性交付（旧账号快速收尾，2026-12-18，板端候选 `d7d3dfc`，详见 [docs/phase4-8-report.md](docs/phase4-8-report.md)）**：
> **本段为换号交接的阶段性结果，不是完整验收结论。30 分钟测试 INTERRUPTED、2 小时测试 NOT_RUN、独立盲测 BLOCKED、原速三轮未达标；不得视为生产就绪。**
> - **B 原速调度诊断**：新增逐帧调度轨迹与统一口径复算器，精确复现 4.7 三轮 `250/299`、`246/299`、`250/299`；实测 **0 漏帧、0 重复、累计漂移 −0.06 ms**，唤醒间隔中位数精确 33.3334 ms。`relative` 方案帧率腰斩至 `16.22 FPS`，提前唤醒无改善。**未达标根因是 14.5 ms 检测/缓存帧耗时差与整数秒分桶边界耦合**，不是吞吐不足；分桶平移 ±100 ms 即可越过 95%（仅诊断）。原标准仍判失败；详见 [docs/phase4-8-b-pacing.md](docs/phase4-8-b-pacing.md)；
> - **C 语义研判输出可靠性**：根因确认为模型在 `description` 内重复循环（`160/224/256` token 全部 `finish_reason=length`），顶层 GBNF 在 `llama-server 1.1.1-dev` 返回 HTTP 500。修复为 JSON Schema 每字段 `maxLength`：困难样本 **10/10 首次有效**；40 条开发集严格 alert 召回 `9/15 → 11/15`、误报 `8/25` 不变、宏 F1 `0.6992 → 0.7571`；详见 [docs/phase4-8-c-vlm-output.md](docs/phase4-8-c-vlm-output.md)；
> - **E 视觉检测混合分辨率**：960 路径 P95 `33.3–35.4 ms`、混合 P95 `32.6–34.6 ms`，**超 20 ms 硬线**；精度三项达标（小目标汇总召回 `+4.05 / +4.15 pp`）但 ID 切换 MOT17-04 `67 → 196`。**判定：实验完成，保留 R1**；详见 [docs/phase4-8-e-detection.md](docs/phase4-8-e-detection.md)；
> - **F C922 Pro 验收准备**：`scripts/accept_c922.sh` 六种离线场景（无设备/设备忙/缺权限/不支持格式/正常协商/采集异常）全部返回规范状态；无设备标记 `BLOCKED_HW`，不回退合成输入；
> - **G 统一验收工具**：`tools/acceptance_check.py` 仓库内可复算入口（不依赖本机绝对路径），28 项测试；4.7 六轮金标准回归 **44 字段 0 不匹配**；
> - **D 独立盲测集 BLOCKED**：仅 30 个独立事件（需 ≥100）、**0 条 `warn`**、无独立人工复核；五项准确率目标全部 `NOT_EVALUABLE`；缺口表见 [docs/phase4-8-dataset-spec.md](docs/phase4-8-dataset-spec.md)。
> - **I 阶段实测（板端 `d7d3dfc`，全部为视频回放）**：`make test` 97 项、`integration.py`、`regression_test.sh` 全部 rc=0；A1 四序列 **2329 帧 0 差异**；60 秒短测 **7/7 通过**（`54.166 FPS`、`60/60 = 100%`、事件 `3.907 ms`、检测 `15.104 ms`、研判 `2.408 s`、RAM `4834 MiB`、`21 = 21+0+0`）；
> - **原速 5m×3 全部未达标**：`73.579% / 84.950% / 80.602%`（各 299 完整秒），三轮均 0 漏帧、0 重复、0 空秒，最长连续低秒恒为 1；其余六项通过，触发均为 `99 = 99+0+0`；
> - **30 分钟 INTERRUPTED**：仅运行 `1251.54 s`（目标 `1800 s`，缺口 30.5%）、`66363` 帧；`soak_summary.json` 的 `PASS` 与 `actual_elapsed_s=0.0` 属脚本未正常收尾产物，**不作为验收依据**；
> - **2 小时 NOT_RUN**；**两小时无 JSON 终态失败目标 NOT_RUN**（中断轮出现 1 次 JSON 失败、1 次重试未恢复，长时 JSON 可靠性尚未验证）；
> - **不得宣称告警可靠，不得把告警作为唯一安全手段**；截至该阶段测试时 C922 Pro 尚未到货（`BLOCKED_HW`）。

> [!TIP]
> **Phase 4.7 接管收尾：回放等价性根因修复、配置审计修复与完整验收（2026-12-18，冻结实验提交 `5d5b8b4`，加固提交 `83f9ae3`，详见 [docs/phase4-7-report.md](docs/phase4-7-report.md) 与 [docs/phase4-7-takeover.md](docs/phase4-7-takeover.md)）**：
> - **A1 回放等价性定案**：trace `ts_ms` 改 17 位有效数字后，MOT17-02/04/09 + KITTI 共 **2329/2329 帧 0 差异**（原 62 帧边界差异消除）；默认保持 `kalman (low_conf=0.10)`；
> - **配置接口与回归修复**：`event_sim` 读取完整 HTTP 请求（含 Content-Length 分段 body），`POST /api/config` 审计恢复；`make test` 44 项、`integration.py`、`regression_test.sh` 全部 rc=0；
> - **冻结候选 `5d5b8b4` 历史验收（7 项判定含事件 P95 与 telemetry RAM）**：30 分钟 `53.82 FPS / 100% ≥30FPS / 事件 3.87ms / 检测 15.07ms / VLM 2.41s / RAM 4994 MiB` 与 2 小时 `52.66 FPS / 100% / 3.89ms / 15.40ms / 2.43s / 4943 MiB` 全部通过；
> - **原速 30 FPS 整秒门控仍未达标**：三轮 ≥30FPS 完整秒 `87.29% / 79.60% / 82.27%`（均值 83.05% < 95%），累计滞后 P95 2.6–3.9ms，作为已披露失败项保留；
> - **语义研判证据不足**：40 条回归集 V0/V1/V2 误报 `60/60/44%`，同条件提示词对照 `32–60%`；历史 4% 低误报不可复现并撤回；`vlm_prompt_ctrl_norb` 40/40 失败标记 INVALID（准确率/误报率 N/A）；真实 `warn=0`；
> - **当时接管版本 `83f9ae3` 复测**：60s → 原速 5m×3 → 30m → 2h 完整重跑并单独归属（30m/2h/60s 通过，原速整秒未达标）；截至该阶段测试时 C922 Pro 尚未到货（硬件阻塞）、800 引擎阻塞、低频 960 未执行（Phase 4.8）。

> [!TIP]
> **Phase 4 告警复核与软件补验实测亮点（2026-12-17，Jetson Orin Nano Super，`YOLO11n-640` FP16 + `Qwen3.5-2B`，详见 [docs/phase4-report.md](docs/phase4-report.md) 与 [docs/phase4-alert-review.md](docs/phase4-alert-review.md)）**：
> - **2h 压测告警与错误全量复核**：`2377 = 2373 + 2 覆盖(23→24, 337→338) + 2 失败(22, 336)`；14/14 录像三件套（MJPG/CSV/zlib `.events`）与 22/22 抓拍全通过；定位 2 次失败为 `max_tokens=160` 截断并直接引发全部 2 次覆盖，定位 175/208/275 漂移根因为右下角红色事件图被误读及同图下 Prompt 变动；
> - **实机启动与压测配置统一 + 210 组合 A–E 完整对照**：消除 `run_jetson.py` 两处 YOLOv8n 硬编码，默认统一 `YOLO11n-640` 且缺引擎严禁静默回退；**210/210** 组合（105 `unlimited` + 105 `source`）全部完成，MOT17 省推理 `40.4–52.0%`、静止省 `91.3%`、能耗降 `15.1–68.8%`，全部 GT 序列 Recall 降幅 `≤0.57 pp`、IDF1 降幅 `≤1.00 pp`；
> - **40 条全新未见独立留出集盲测**：280/280 零解析失败；Mode E 纯文字召回 `0.0%` 证明零泄露；Mode A 严格 `alert` 召回 `46.7%` / 困难负样本误报 `4.0%`；Mode D 二分类异常召回 `66.7%`；
> - **硬件与三分类状态声明**：截至该阶段测试时 Logitech C922 Pro 尚未接入（硬件阻塞待验证），真实 `warn` 独立来源仍为 `0`（不宣称三分类能力与生产就绪）。

</details>

## 在现有设备上运行

笔记本与 Jetson 通过 USB 网络连接，笔记本已配置 `ssh jetson`。在笔记本仓库根目录运行以下命令，即可在没有摄像头时使用合成画面。

```bash
bash scripts/start_vlm_event_camera.sh synth
```

等模型加载完成，由于 `event_sim` 默认仅监听本机回环 `127.0.0.1:8080`，在笔记本另开终端建立 SSH 端口转发 `ssh -N -L 18088:127.0.0.1:8080 jetson` 后打开 `http://127.0.0.1:18088/` 即可查看本地调试监控台（无鉴权；正式带账号认证的网络监控台请通过 `netcam/gateway.py` 监听的 `18443`/`18444` 端口访问，详见 [deploy/jetson-live/README.md](deploy/jetson-live/README.md)）。左侧显示目标、轨迹和像素速度，右侧显示事件帧、时间表面或彩色叠加。按 Ctrl+C 结束本次运行。启动程序只管理自己的子进程，端口已占用时会报告冲突。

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

模型权重不进 Git。`bash scripts/build_trt_engine.sh` 默认构建 `yolo11n_fp16.engine`（详见 [models/README.md](models/README.md)）；`setup_vlm.sh` 会核验 Qwen3.5-2B Q4_K_M 和 F16 视觉投影文件的 SHA-256。推理使用单个并行槽位，关闭额外提示缓存池。旧版单服务模板 `scripts/event-camera.service` 仅作历史参考；当前正式 6 单元常驻服务部署见 [deploy/jetson-live/README.md](deploy/jetson-live/README.md)。

## 自检与压测

以下命令在 Jetson 项目根目录运行。压测前先结束其他占用 GPU 的模型服务。

```bash
make test
python3 tests/integration.py
python3 scripts/soak.py --seconds 1800
```

集成测试用本地模拟模型返回 alert，验证实际 TCP 输入、抓拍、录像及回放接口。压测使用真实 CUDA、TensorRT 和 Qwen3.5-2B，监听 18080 和 18081，启动时打印独立输出目录。结束后用 `python3 scripts/report_soak.py 输出目录` 查看指标。

当前 Jetson 已接入罗技 C922 Pro（`USB 046d:085c`，`/dev/video0` + ALSA `card 0`）。自检或更换机位时，先停止占用设备的采集进程（如 `systemctl --user stop ec-camera`），在 Jetson 运行 `bash scripts/check_camera.sh /dev/video0 60 1280 720`。该命令列出硬件格式与控制项，采集 600 帧 MJPG，检查协商分辨率、实测帧率、驱动序号缺口和错误标志，不发送或保存图像。接着运行 `bash scripts/tune_c922.sh /dev/video0` 关闭自动对焦与低光动态降帧，并按现场光线通过 `--exposure <值>` 固定曝光以减少假事件。正式运行时采集线程保留最新帧，网页显示应用跳过的帧数。驱动无丢帧和每帧都完成处理是两项独立指标。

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
