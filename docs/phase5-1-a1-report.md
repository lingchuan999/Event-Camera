# Phase 5.1-A1 整改前后对照报告

2026-12-20 · 单会话 DeepSeek-V4.1-Flash · 本地候选，未推送、未部署

## 0. 范围、基线与现场保护

- 功能分支 `feat/network-camera-v1`，起始 HEAD `f2e5020b84290eb072d878412e07df1f0b0a28fc`。本地工作区起始状态：4 个已修改文件（`netcam/web/watch.html`、`scripts/run_jetson.py`、`src/dashboard.html`、`src/vlm_worker.py`）和 3 个未跟踪文件（`scripts/setup_audio.py`、`src/audio_events.py`、`tests/test_audio_context.py`）。
- 现场保护：上述 7 个文件逐文件复制到 `/home/cuizhekai/Projects/EventCamera-DeepSeek-R2/phase5.1-a1-preserve/20261220-baseline/`，同目录保存 `tracked-files.diff`、`SHA256SUMS` 与 `HEAD`。未使用 `git reset` / `git clean`，未用旧交接包覆盖，未纳入 `.workbuddy`、历史压测 `samples.jsonl`、私人媒体、凭据或权重。
- 基线回归：`.venv-r3/bin/python -B -m unittest tests.test_audio_context tests.test_p48_vlm_output tests.test_runtime_config` → 22 项通过。
- 设备状态：`ssh -o BatchMode=yes -o ConnectTimeout=6 jetson '...'` → `Connection closed by 192.168.55.1 port 22`，退出码 255。Jetson 相机、麦克风、已安装 `~/.local/share/eventcamera/audio-v1` 均**未能核验**。全部实机项标 BLOCKED，离线工作未中断。
- 原 Phase 5.1 性能长测、上线与常驻部署继续暂停；没有向远端推送、没有创建 PR、没有修改 `main`。
- 本地形成两个提交：`3ec2c72 Phase 5.1-A1: temporal fall, small-object prompts, dedup, offline audio evaluation`、`ea43b4e Add Phase 5.1-A1 offline retest logs`。`.workbuddy/` 与两份历史 `samples.jsonl` 未纳入提交。

## 1. 跌倒漏报

### 改前
- `src/vlm_worker.py` 把每次 VLM 的单帧结论直接写入告警流；没有逐人时序状态，没有“落地—告警—恢复”追踪。单次 `normal` 即覆盖前一次语义，目标丢失与恢复无法区分。
- 用户提到的最近 85 条记录与 22:49:39 / 22:49:49 / 22:52:57 现场画面只在交接文字中出现；Jetson 不可达，本地仓库无对应 run 日志或快照。**真值、可见性、触发是否被覆盖均为未知**，不能据此计算召回率。

### 改后
- 新增 `src/fall_temporal.py`：纯标准库逐人状态机，状态为 `idle / candidate / suspected / alert / recovering`。判据包含相对高度下降、低画面位置、宽高比（躯干姿态代理）、落地静止持续、显式语义；全部按时间而非帧数计算。单条 `normal` 不清除已确认告警，目标丢失只保持不恢复；持续可见直立 1.0 s 才恢复。支持 0.4 s 内相似几何的 ID 接管，并保留 `trail`、`landed_ms`、`first_alert_ms`、`latency_ms` 与 `event_id`。
- `src/event_sim.cpp` 在触发 JSON 中新增可选 `boxes`（归一化 `cx/cy/w/h/id`）；旧触发回退到 `center`，缺失几何记为 None，不臆造关键点或躯干角度。
- `src/vlm_worker.py --fall-temporal` 默认关闭，开启后可在几何支持时把漏报升级为 `alert`；**不会因缺少几何而把原始 `alert` 降级**。原始 VLM 字段保存在 `raw_vlm`。
- 冻结的本地 UR Fall 事件清单：`results/phase5_1_a1/fall/dataset_manifest.json`，dev/heldout 不可交叉，共 70 个事件（15 fall dev、15 hard_negative dev、15 fall heldout、25 hard_negative heldout），逐帧 SHA-256 链。
- UP-Fall 发布页可达，但该数据集约 850 GB、无直接下载入口，本会话未取得；继续用已授权的 UR Fall 真实 RGB 事件，不要求用户真人摔倒。

### 指标与结论
- 确定性逻辑单测 `tests.test_fall_temporal` 9/9 通过，覆盖无声慢滑、快速起身、正常坐下/弯腰/蹲下/系鞋带、主动躺卧、低帧率、遮挡、ID 切换。合成轨迹**只验逻辑**，不计入召回。
- 同一注入向量下（`results/phase5_1_a1/before_after.json`），改前首次 `alert` 在 t=3200 ms，改后在 t=2600 ms；落地 t=2000 ms，注入的逻辑告警延迟 600 ms（≤3 s 门槛）。告警流的重复条目 6→3。
- **真实召回、困难负例误报、每小时误报、P95 延迟：BLOCKED**。原因：Jetson/VLM 不可用，UR Fall 仅 30 个独立跌倒事件（低于建议 50），且无实时逐人框/姿态标注。目标 ≥90% 召回、≤5% 困难负例误报均未验证，不宣称通过。

## 2. U 盘误报手机

### 改前
- 检测器 `src/trt_detector.cpp` 仍保留 COCO 的 `cell phone` 类别；已有未提交修改把传给语义模块的文字改成“待辨物体”，但拼图是否仍写类别标签、真实误报率未测。
- 交接记录称 7 条提到手机，其中 6 条检测提示已含 `cell phone`；不能一概判错，缺原始画面即未知。

### 改后
- `src/vlm_worker.py` 保留三种可切换提示：`original`（A，原样，仅供对照）、`current`（B，中性“待辨物体”）、`hand-crop`（C，提示优先使用右下角干净手部高清裁剪）。三种提示全文与 SHA-256 已封存在 `results/phase5_1_a1/before_after.json`。裁剪必须由上游真实提供，代码不伪造 ROI。
- 提示明确要求“看不清写手持物，勿推测品名”；检测原值仍保留在 `dets` 证据字段，不把手机一律替换成 U 盘。
- 准备 6 类公开样本各 30 张：Wikimedia Commons CC BY / 公有领域文件，清单 `phase5.1-a1-work/handheld/manifest.json`（180 条，含来源 URL、许可证、SHA-256）。这是图片帧，不是 30 段独立视频，不能冒充视频片段指标。

### 指标与结论
- A/B/C 提示差异与“不臆测品名”由 `tests.test_fall_temporal.TestPromptVariants` 与 `tests.test_audio_context.test_phone_hint` 验证通过。
- **U 盘误报手机 ≤5%、真手机召回 ≥85%、清晰 U 盘正确率、未知率、端到端延迟：BLOCKED**。没有可运行的 VLM/检测器，也没有 6 类各 30 段真实视频；不把提示文本改动当作准确率通过。失败样例编号与下一步小物品数据需求待设备恢复后补齐。

## 3. 重复播报

### 改前
- 代码库没有 TTS/语音播报组件。实际输出渠道是：Web Console 告警列表（`src/dashboard.html`、`netcam/web/watch.html`）、`runtime/alerts.json` 与 `logs/alerts.jsonl`，以及 `alert` 级快照/片段。同一目标连续触发会重复写入列表。
- 交接中“重复播报”按上述告警流重复条目理解；若用户所指为外部语音系统，该系统不在本仓库，需另行确认。

### 改后
- 新增 `src/alert_policy.py`：`AlertDeduplicator(10s)` 按“目标+动作”一对一匹配；同一普通事件 10 s 内不重复进入告警列表，`alert` 危险升级立即放行，不同目标、恢复后新事件不被吞。跌倒时序的 `event_id` 优先级高于文字动作，避免同一次跌倒因动作措辞变化再次播报。
- 被抑制记录仍完整写入 `alerts.jsonl`，附 `announce=false`、`dedup_reason`、`raw_vlm` 和 `event_key`，可逐条追踪；页面只显示 `announce=true` 的条目。

### 指标与结论
- `tests.test_alert_dedup` 6/6 通过。注入向量对照：跌倒告警流 6→3 条；手持物流 4→3 条（手机为不同目标仍放行，11 s 后 U 盘新事件放行）。这是发布策略的真实行为测试，不是现场误报率。
- 真实页面展示与实际播报一致性：BLOCKED（需实机）。

## 4. 麦克风与视觉告警联测

### 改前
- Codex 未提交的 `src/audio_events.py`、`scripts/setup_audio.py` 与页面/启动器改动已完整备份；`--audio-events` 默认关闭，只适用于 C922 且开启语义模块。Jetson 无法连接，无法核验已安装资产。

### 改后（离线，复用现有代码）
- 安装独立评测环境 `EventCamera-DeepSeek-R2/.venv-a1`（`ai-edge-litert 2.5.0`、numpy），未改项目 `.venv-r3` 或系统 NumPy。
- 使用官方 YAMNet TFLite（SHA `e193da5…`）与 class map（SHA `cdf24d1…`），与 `scripts/setup_audio.py` 固定校验值一致。
- 使用 ESC-10 子集（CC BY）四类 160 条音频：fold 1 开发，fold 2–5 独立评测，SHA 清单 `phase5.1-a1-work/esc50/audio_manifest.json`。
- 新增 `tools/phase5_1_a1_audio_eval.py`，窗口 15600 样本、步长 7680、分数阈值 0.1、16 kHz 单声道、峰值 0.9；逐窗口和逐片段原始判定写入 `results/phase5_1_a1/audio/audio_eval.json`。
- 新增 `--no-evidence` 隔离测试模式：不复制快照、不请求片段，仅保留告警 JSONL；`--audio-events` 进程退出只告警，不阻塞视觉。

### 实测结果（fold 2–5，32 条/类）
| 类别 | TP/32 | Recall | F1 |
|---|---|---|---|
| dog | 32 | 1.0000 | 1.0000 |
| rain | 29 | 0.9062 | 0.9508 |
| rooster | 32 | 1.0000 | 1.0000 |
| clock_tick | 21 | 0.6562 | 0.7925 |

- 宏 F1 = **0.9358**；静默对照 9 窗，仅 `Silence`，四类目标命中 0。
- 模型 invoke P95 **3.003 ms**（288 窗，不含每窗 480 ms 输入积累）；这不是端到端延迟。
- 狗叫相对雨声 -5 / 0 / +5 dB 各 32 对：片段内两类均出现 17 / 19 / 16，同一窗口同时命中 0 / 0 / 0。**这不是声源分离**，只说明多标签片段级命中。
- 离线声音候选关联视觉告警的 600 ms 对齐由 `tests.test_audio_context` 验证；缺失、过期、损坏 JSON 标 `unavailable`，不阻塞视觉、不把无声当安全。

### 结论
- 离线 YAMNet 多标签实验 **PASS（仅离线）**；实机声画联测、15 s 独占麦克风、≥120 s 联测、提示音不引发重复告警均 **BLOCKED**。

## 5. 实机

- SSH 两次握手失败，C922 视频/音频接口、Jetson `audio-v1` 资产、当前部署版本、85 条现场记录均无法核验。
- `src/event_sim.cpp` 的 `boxes` 字段改动在本机没有 TensorRT/CUDA 构建环境，未编译、未部署；仅作为可回退的实验候选。
- 因此真实跌倒视频、U 盘/手机实物、麦克风与视觉同时运行均为 **BLOCKED**。设备恢复后的复测命令见第 6 节；未经授权不保留私人媒体、不上传录音影像。

## 6. 一键离线复测与证据

在仓库根目录执行：

```bash
.venv-r3/bin/python tools/phase5_1_a1_offline_retest.py
```

脚本不联网、不调用摄像头，依次运行 8 个单元模块、ESC-10 离线音频评测、数据集清单校验，输出 `results/phase5_1_a1/retest/offline_retest.json` 与逐模块日志。本轮结果 `overall=PASS`，8 个模块返回 0，音频返回 0。

完整回归：`.venv-r3/bin/python -B -m unittest discover -s tests` → **332 项通过，2 项跳过**，耗时 33.03 s。`git diff --check` 通过。

设备恢复后的隔离实机命令（需用户授权，不保留私人媒体）：

```bash
A="$HOME/.local/share/eventcamera/audio-v1"
D=$(mktemp -d)
PYTHONPATH="$A/rt" python3 src/audio_events.py --assets "$A" --runtime-dir "$D" --seconds 15
python3 scripts/run_jetson.py c922 --no-tune --no-evidence --audio-events --fall-temporal
```

## 7. 代码修改清单

| 文件 | 变更 |
|---|---|
| `src/fall_temporal.py` | 新增逐人时序跌倒状态机、观测解析、事件 ID |
| `src/alert_policy.py` | 新增 10 s 一对一去重、危险升级、恢复放行、审计字段 |
| `src/vlm_worker.py` | 保留音频关联；新增 A/B/C 提示、跌倒策略、去重、`--no-evidence`；原始结论不丢 |
| `src/event_sim.cpp` | 触发 JSON 新增归一化逐人 `boxes`（未编译） |
| `scripts/run_jetson.py` | 新增 `--fall-temporal`、`--dedup-window-s`、`--prompt-variant`、`--no-evidence` 并转发 |
| `tests/test_fall_temporal.py` | 新增 9 项时序逻辑与提示测试 |
| `tests/test_alert_dedup.py` | 新增 6 项去重与审计测试 |
| `tools/phase5_1_a1_audio_eval.py` | ESC-10/YAMNet 离线评测与原始计数 |
| `tools/phase5_1_a1_before_after.py` | 冻结基线对照、提示 SHA、合成发布流 |
| `tools/phase5_1_a1_dataset_freeze.py` | 本地 UR Fall 事件清单与 SHA-256 链 |
| `tools/phase5_1_a1_offline_retest.py` | 一键离线复测 |
| `docs/phase5-1-a1-report.md` | 本报告 |

证据路径：`results/phase5_1_a1/{audio,fall,retest,before_after.json}`；基线备份：`EventCamera-DeepSeek-R2/phase5.1-a1-preserve/20261220-baseline/`；公开数据集工作区：`EventCamera-DeepSeek-R2/phase5.1-a1-work/`。

## 8. 五项最终判定

| 项目 | 改前 | 改后 | 目标 | 判定 | 证据 |
|---|---|---|---|---|---|
| 跌倒 | 单帧 VLM 直出，无常驻状态；注入向量首次 alert 3200 ms，重复 6 条 | 逐人状态机，注入向量首次 alert 2600 ms（落地后 600 ms），重复 3 条；9 项逻辑单测通过 | 及时召回 ≥90%，困难负例误报 ≤5%，落地至告警 ≤3 s | 逻辑 PASS；真实指标 BLOCKED | `tests/test_fall_temporal.py`、`before_after.json`、`fall/dataset_manifest.json` |
| 手持物 | `cell phone` 直接进入提示；准确率未知 | A/B/C 提示可切换，看不清写手持物；180 张 CC 样本清单 | U 盘误报手机 ≤5%，真手机召回 ≥85% | 提示 PASS；准确率 BLOCKED | `before_after.json` 的 prompts、`handheld/manifest.json` |
| 播报 | 无 TTS；告警列表重复条目 | 10 s 同目标同动作去重，危险升级放行，原始记录保留；注入流 6→3、4→3 | 同一普通动作 10 s 不重复 | 策略 PASS；实机展示 BLOCKED | `tests/test_alert_dedup.py`、`before_after.json` |
| 声音 | 默认关闭，未核验资产 | ESC-10 fold2–5 宏 F1 0.9358，静默 0/9 目标命中，invoke P95 3.003 ms，混音两类命中 17/19/16 | 多标签可测、无声不阻塞视觉、声画 ≤600 ms | 离线 PASS；联测 BLOCKED | `audio/audio_eval.json`、`tests/test_audio_context.py` |
| 实机 | SSH 失败，设备状态未知 | 未部署、未推送；`--no-evidence` 隔离方案就绪 | Jetson 独占麦克风 15 s + 声画 ≥120 s | BLOCKED | SSH 退出码 255、本报告第 5 节 |

## 9. 遗留问题

1. Jetson 不可达；85 条现场记录、22:49:39 / 22:49:49 / 22:52:57 的可见性与真值仍未知，不能认定命中或漏报。
2. 真实跌倒召回与困难负例误报未验证；现有 UR Fall 仅 30 个独立跌倒事件，未达建议 50。
3. 6 类手持物只有公开图片帧，没有每类 30 段独立视频，也没有 VLM 输出；U 盘/手机准确率无法给出。
4. `src/event_sim.cpp` 未在 Jetson 编译；`boxes` 为实验字段，旧构建会自动回退到 `center`。
5. 声音是单声道混合候选，不做声源分离；混音同窗同时命中为 0，不可称为分离能力。
6. 没有 TTS；需确认用户所说的“播报”是否指外部系统，否则本轮只覆盖 Web 告警流与 JSONL。
7. 全部改动保持本地候选状态，等待 Codex 复核；Phase 5.1 性能长测与上线继续暂停。
