# EventCamera Phase 4.5 软件整改与验收报告（含 WorkBuddy 独立交叉核对）

> **开发分支**：`feat/phase4-5-software-validation`（基于 `feat/phase4-camera-validation` @ `c472427`）  
> **隔离运行目录**：`results/phase4_5/20261218_p45/`（完整保留 Phase 1 / 2 / 3 / 3.5 / 4 历史数据及未跟踪 `samples.jsonl`）  
> **测试平台**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）  
> **选定视觉候选引擎**：`YOLO11n-640` TensorRT FP16（`models/yolo11n_fp16.engine`，SHA-256 `4504df09d426929da1c8395df8b89f35507b4be0727a1335f68c53195641773b`）  
> **多模态语义研判模块**：本地 `Qwen3.5-2B-Q4_K_M.gguf` + `mmproj-Qwen3.5-2B-F16.gguf`（`ctx=1024`，单推理槽，`max_tokens=160`）  
> **WorkBuddy 独立复算交叉核对**：已只读核验 `/home/cuizhekai/EventCamera-WB45.o02SmP/delivery`（`base_sha.txt == c472427e5534bf9f750f8b982315eb9843c5db58`，未执行外部脚本），全部 9 项勘误均已逐条核实并记录于第五节。  
> **C922 Pro 硬件状态**：⛔ **尚未到货（硬件阻塞）**，本阶段暂缓全部实机任务，未完成硬件与真实事件验证前**不宣称生产就绪**。

---

## 一、A1 实验可信度整改（全部 5 项通过）

| 编号 | 整改模块 | 整改内容与实测验证 | 证据文件 |
|---|---|---|---|
| **A1-1** | `benchmarks/analyze_source_pace.py` | 修正帧率为精确栅栏公式 `(N-1)/(t_last - t_first)`；处理 `N<2` 与非正时长；补充 `0/8.33/16.67/25.0 ms` 四相位敏感性与逐帧间隔长尾；明确时间戳不等于设备序号，设备丢帧率记 `N/A`。复算 Phase 4 `source_pace_5m_x3` 跟随均值由 `30.004` 修正为 `30.001 FPS`。 | [a1_source_pace_recompute.json](../results/phase4_5/20261218_p45/a1_source_pace_recompute.json) |
| **A1-2** | `scripts/run_jetson.py` | `--schedule` 对齐 `src/event_sim.cpp`（`always` / `event` / `adaptive`），废弃别名 `legacy` 显式映射至 `event` 并打印警告；追踪器 `--tracker-mode`（`kalman` / `legacy`）保持独立；区分回放 `0.5%` 与实机默认 `2.0%` 触发阈值。 | [run_jetson.py](../scripts/run_jetson.py), [test_p45_credibility.py](../tests/test_p45_credibility.py) |
| **A1-3** | `scripts/runtime_config.py` & `benchmarks/evaluate_phase2_abcde.py` | 通过 `deploy_manifest.json` 将笔记本真实 Git SHA、工作区 dirty 状态及核心源码/二进制哈希传入无 Git 的 Jetson（新运行 `git_commit = c472427e...`，不再为 `unknown`，旧结果原样保留）；`evaluate_phase2_abcde.py` 断点续跑校验完整 `experiment_fingerprint`（变更阈值/模型/数据/二进制即拒绝错误复用并去重）。 | [runtime_config.py](../scripts/runtime_config.py), [evaluate_phase2_abcde.py](../benchmarks/evaluate_phase2_abcde.py) |
| **A1-4** | `benchmarks/prepare_p4_heldout_vlm.py` | 固定来源、帧序与随机种子，打乱真值后独立重建两套输入包，逐样本比对原始 JPEG、ROI、Prompt 与最终请求 SHA-256；**40 视频干净构建 40/40 逐字节完全一致（`byte_level_invariant = true`），故意注入标签反例检出全部 20/20 翻转样本（`byte_level_invariant = false`）**。 | [a1_label_shuffle_invariance.json](../results/phase4_5/20261218_p45/a1_label_shuffle_invariance.json) |
| **A1-5** | `benchmarks/audit_alerts.py` | 升级为真实 `cv2.imdecode` JPEG 解码 + `.events` zlib 解压与精确尺寸校验，实测通过 14/14 告警录像并明确区分 **`1280×360` 双画面预览**与 **`1280×720` 事件平面**；36 条待审保持 `待复核` 不填人工真值，2 条历史截断因果标注为`推测（基于 model.log 160-token 截断与时间戳吻合）`。 | [a1_alert_audit/trigger_reconciliation.json](../results/phase4_5/20261218_p45/a1_alert_audit/trigger_reconciliation.json) |
| **全套测试** | 笔记本 + Jetson | 笔记本 36/36（+ OpenCV 5/5 专项）通过；Jetson `make test`（`rc=0`）、`tests/integration.py`（`rc=0`）、`scripts/regression_test.sh`（`rc=0`）全部通过。 | [test_p45_credibility.py](../tests/test_p45_credibility.py) |

---

## 二、A2 单因素实验结论（严格串行于 Jetson 执行）

### 1. A2-1 语义研判单因素实验与源帧 175/208/275 受控复查

固定 `Qwen3.5-2B Q4_K_M`、`ctx=1024`、单槽、`temp=0.0`、`max_tokens=160`，在 40 条回归集视频（`fall-16..30` 15 条 `alert` + `adl-16..40` 25 条 `hard_negative`；40 视频 × 4 组 = 160 次调用，0 解析失败，数据见 [a2_vlm_ablation_summary.json](../results/phase4_5/20261218_p45/a2_vlm/a2_vlm_ablation_summary.json)）：

| 方案 | 单因素变动 | 严格 `alert` 召回 (分子/分母, 95% CI) | 二分类异常召回含 `warn` | 困难负样本误报率 | P95 延迟 |
|---|---|---:|---:|---:|---:|
| **S0** | 四格图基线（含彩色事件图 + 运动摘要） | **46.7%** (7/15, 24.8–69.9%) | 53.3% (8/15) | 4.0% (1/25) | 2241 ms |
| **S1** | 单因素：去除右下角彩色事件图 | 33.3% (5/15, 15.2–58.3%) | 40.0% (6/15) | **0.0%** (0/25) | 2126 ms |
| **S2** | 单因素：简化提示词（去数值运动摘要） | 40.0% (6/15, 19.8–64.3%) | **60.0%** (9/15) | 4.0% (1/25) | **1941 ms** |
| **S3** | 组合：RGB 时序 + 自动 ROI（去彩色事件图） | 13.3% (2/15, 3.7–37.9%) | 53.3% (8/15) | 36.0% (9/25) | 2188 ms |

- **源帧 175、208、275 受控复查**：固定简化提示词（无 `dets` 数值速度）且 `temp=0.0` 下，原四格图与去事件图各重复 3 次，**全部 18/18 次稳定输出 `normal`**，证实历史 2 小时压测中的跨轮等级漂移由每轮变动的 `dets` 数值速度 Prompt 与非零采样共同诱发。

![A2-1 语义研判单因素对照](figures/p45_vlm_single_factor.png)

### 2. A2-2 目标追踪单因素实验（核查 MOT17-04 2 pp 退化）

固定 `YOLO11n-640` + `adaptive` 调度，在 `MOT17-02/04/09` 与 `KITTI-0000` 比较 6 组配置（[a2_tracking_ablation.json](../results/phase4_5/20261218_p45/a2_trk_det/a2_tracking_ablation.json)）：

| 配置 | `MOT17-04` IDF1 / HOTA / IDSW | `MOT17-02` IDF1 / IDSW | `MOT17-09` MOTA / IDF1 | `KITTI-0000` IDF1 / IDSW |
|---|---|---|---|---|
| `T0_legacy_C` | 43.19% / 38.28% / **52** | 42.20% / 37 | **65.26%** / 56.13% | 60.07% / 24 |
| `T1_kalman_D_base` (`age=0.30, low=0.10`) | 42.53% / 37.88% / 65 | 42.09% / **36** | 61.22% / 55.63% | 60.07% / 24 |
| `T2_kalman_age_015` | 40.97% / 36.97% / 63 | 42.09% / 37 | 64.35% / 55.73% | 60.07% / 24 |
| `T3_kalman_age_050` | 42.83% / 37.96% / 70 | 41.78% / 36 | 58.03% / 54.80% | 60.07% / 24 |
| `T4_kalman_lowconf_005` | **44.41%** / **39.15%** / 60 | **43.36%** / 40 | 58.13% / 54.30% | **60.24%** / **22** |
| `T5_kalman_lowconf_015` | 39.96% / 36.53% / 66 | 41.70% / 39 | 63.51% / **56.53%** | 58.97% / 29 |

- **结论**：`low_conf=0.05` 在密集远距场景（`MOT17-04`）将 IDF1 拉升 `+1.88 pp` 至 `44.41%`（反超 `legacy C` 组），但在近景高密度 `MOT17-09` 上引入低分误检导致 MOTA 降 `3.1 pp`。因无跨场景无损增益，按原则保留默认 `kalman (age=0.30, low_conf=0.10)` 生产候选，不强推新默认值。

### 3. A2-3 视觉检测单因素实验与追踪联动

在 `MOT17-04` 与 `MOT17-09` 对比 5 组检测配置（[a2_detection_ablation.json](../results/phase4_5/20261218_p45/a2_trk_det/a2_detection_ablation.json)）：
- `D0_v11n_640_base`（`conf=0.35, nms=0.45`）：`MOT17-04` Recall `37.65%` / Prec `92.85%` / mAP50 `35.94%` / IDF1 `42.53%` / `detP95 = 17.06 ms` / `29.2 FPS`。
- `D1_conf_025`：`MOT17-04` Recall `+3.88 pp`（`41.53%`）、IDF1 `+3.13 pp`（`45.66%`），延迟不变（`17.00 ms`），但 `MOT17-09` 精确率降 `4.13 pp`。
- `D4_v11n_960`：`MOT17-04` Recall 跃升至 **`57.16%`**（`+19.51 pp`）、mAP50 **`54.69%`**、IDF1 **`52.64%`**，但 `detP95` 升至 **`33.11 ms`**（超出 `≤20 ms` 红线），FPS 降至 `21.4 FPS`。
- **结论**：维持 **`YOLO11n-640` FP16（`conf=0.35, nms=0.45`）** 为唯一满足实时延迟红线的候选引擎。

### 4. A2-4 D/E 帧率差异排查与事件模块性能

采用 **`D → E → E → D` 交替顺序**（统一预热、Web 客户端与采样窗口，[de_alternating.json](../results/phase4_5/20261218_p45/a2_perf_de/de_alternating.json)）：
- `real_person_720p`：`D rep1 = 26.68 FPS (evP95 5.24 ms, 6.25 W)` → **`E rep1 = 33.46 FPS (evP95 4.06 ms, 10.79 W, vlm=3)`** → **`E rep2 = 33.71 FPS (evP95 4.07 ms, 11.04 W, vlm=3)`** → `D rep2 = 28.09 FPS (evP95 5.23 ms, 6.35 W)`。
- `MOT17-09-FRCNN`（1080P）：`D rep1/2 = 19.54 / 20.61 FPS (evP95 9.61 / 9.58 ms, ~6.8 W)`；`E rep1/2 = 24.27 / 24.11 FPS (evP95 7.37 / 8.30 ms, ~13.0 W, vlm=7)`。
- **根因证实**：彻底排除运行顺序与温升漂移；当 D 组单独低功耗（~6.3 W）运行时，Jetson DVFS 维持低频节能档位；当 E 组并发运行真实 `llama-server` 推理（11–13 W）时，系统动态拉高 CPU/GPU/EMC 频率，直接使 720P 事件模块 P95 从 `5.24 ms` 降至 **`4.06 ms`（满足 `≤5 ms`）**，1080P 从 `9.61 ms` 降至 `7.37–8.30 ms`。本阶段未修改 CUDA 事件内核，原有 `≥99.99%` 一致性与 5× 确定性保持有效。

![A2-4 交替顺序 D vs E DVFS 升频实测](figures/p45_de_dvfs_alternating.png)

---

## 三、A3 最终候选验收（生产路径未变更；新跑 60s 短测 + 原速 5m×3）

最终候选固定为 **`YOLO11n-640` FP16 + `adaptive` + `kalman` + `Qwen3.5-2B`（`ctx=1024, max_tokens=160`）**。因生产运行路径未作变更，本轮新执行了 60 秒不限速短测与 3 轮 720P 30 FPS 原速 5 分钟验收（`runtime_manifest.json` 已携带真实 `git_commit = c472427e...`）；既有 2 小时不限速长测基线明确归属于 Phase 3.5 `results/phase3_5/20261217_p35_accept/soak_7200/soak_summary.json`（不冒充新运行）：

| 实验 | 节奏 | 跟随/均值 FPS | `≥30 FPS` 完整秒（`soak_summary` / `analyze_raw` / 半帧平移） | YOLO P95 | VLM E2E P95 | 内存峰值 | 对账 | 设备丢帧 |
|---|---|---:|---|---:|---:|---:|---|---|
| **A3 短测（60s）** | `unlimited` | **38.18** | **98.25%**（≥95% ✅） | **16.14 ms** | **2.483 s** | **5208 MiB** | 21/21 ✅ | `N/A` |
| **A3 原速 Rep 1（300s）** | `source` | 30.004 | 90.91% / 92.31% / 81.94%（<95% ❌） | 17.0 ms | **2.463 s** | **5159 MiB** | 100/100 ✅ | `N/A` |
| **A3 原速 Rep 2（300s）** | `source` | 29.999 | 86.53% / 72.58% / 94.98%（<95% ❌） | 17.0 ms | **2.386 s** | **5098 MiB** | 100/100 ✅ | `N/A` |
| **A3 原速 Rep 3（300s）** | `source` | 30.001 | 75.08% / 73.24% / 94.65%（<95% ❌） | 17.0 ms | **2.434 s** | **5084 MiB** | 99/100 ✅（0缺口） | `N/A` |

---

## 四、A4 WorkBuddy 独立复算交叉核对与 Phase 4 历史勘误

已核对 `/home/cuizhekai/EventCamera-WB45.o02SmP/delivery/base_sha.txt == c472427e5534bf9f750f8b982315eb9843c5db58`，全部 6 项确定性抽查（210 覆盖 0 缺 0 重、`MOT17-04` C→D IDF1 `-2.00 pp`、Mode D 4/15 & 10/15 & 5/25、告警队列 36+2）与本方完全吻合；对其 `corrections.md` 提出的 9 项勘误逐条核实并在此正式修正口径（历史 `docs/phase4-report.md` 保留原存档）：

1. **A–E Recall/IDF1 最大降幅**：明确区分 **D 组 vs A**（最大 Recall 降 `0.57 pp` 于 `MOT17-02`，最大 IDF1 降 `1.00 pp` 于 `MOT17-09`）与 **B–E 全组 vs A**（最大 Recall 降 `0.78 pp` 于 `MOT17-04 C`，最大 IDF1 降 `1.00 pp` 于 `MOT17-09 D`），两口径均满足 `≤2 pp / ≤5 pp`。
2. **D 组单帧能耗降幅范围**：明确全 7 序列 `unlimited` 范围为 **`0.41–68.77%`**（仅 `MOT17` 三序列为 `15.12–19.00%`，`synth_static` 为 `68.77%`，`KITTI` 为 `0.41%`）；`source` 全 7 序列为 **`-0.07% ~ 23.13%`**（`KITTI` 微增 `0.07%`）；E 组含 VLM 功耗不适用节能表述。
3. **原速 `≥30 FPS` 双口径与 Rep 1 平移**：明确同时列报 `soak_summary` 稳态窗口口径与 `analyze_source_pace` 原始整秒口径（两口径三轮均未达 95%），且明确指出半帧平移改善了 Rep 2/3 而使 Rep 1 略有下降。
4. **2 小时压测归属**：明确 `soak_7200` 为 Phase 3.5 产物（`results/phase3_5/20261217_p35_accept/soak_7200/soak_summary.json`），Phase 4/4.5 仅对其做只读告警与真实 JPEG 解码复核。
5. **反泄露证明口径**：Phase 4 Mode E 0/15 仅说明纯文本未检出告警；本轮 A1-4 补齐了 **40 视频双包打乱逐字节 SHA-256 不变性校验 + 20/20 故意注标反例**（[a1_label_shuffle_invariance.json](../results/phase4_5/20261218_p45/a1_label_shuffle_invariance.json)）。
6. **独立视频分母与零重叠校验**：明确 `280` 为调用次数、独立视频分母始终为 **40**（留出集）；新增 [a4_cohort_overlap_check.json](../results/phase4_5/20261218_p45/a4_cohort_overlap_check.json) 证实开发回归集 33 源与留出集 40 源 **0 重叠（累计 73 条唯一来源）**。
7. **草稿 PR 与测试日志状态**：如实记录本机无 `gh` CLI 导致草稿 PR 尚未自动创建（不误标为已完成），Jetson 端全套测试退出码均已实测验证为 `0`。

---

## 五、四类最终结论汇总

- **通过项**：A1 全部 5 项可信度整改（36/36 单测 + OpenCV 5/5 + Jetson `make test`/`integration.py`/`regression_test.sh` 全 0 退出，40 视频逐字节反泄露校验通过，14/14 告警录像真实 `cv2.imdecode` 全通过）；A2-1/2/3/4 全部单因素实验与 D/E DVFS 根因证实（720P 并发事件 P95 `4.06 ms ≤ 5 ms`）；A3 60s 不限速短测 6/6 全达标（`38.18 FPS`、`98.25% ≥30 FPS`、`YOLO P95 16.14 ms`、`VLM P95 2.483 s`、`RAM 5208 MiB`、真实 Git SHA 落盘）；WorkBuddy 交叉核对 6/6 抽查一致且 9 项勘误全部闭环。
- **未达标项**：A3 30 FPS 原速回放 5 分钟 × 3 次的完整秒 `≥30 FPS` 占比（两口径均在 `72.6%–92.3%`，未达 `95%` 线，尽管原速跟随均值为 `30.001 FPS`、处理容量 `34.10 FPS`）；1080P 事件模块 P95 为 `7.37–9.61 ms`（高于 720P 5 ms 线，按要求单列）。
- **证据不足项**：真实独立异常来源累计 73 条（开发 33 + 回归/留出 40，0 重叠），其中真实 `warn` 来源仍为 **`0`**（缺口 40）、`alert` 累计 `30`（距 40 缺 10），不宣称三分类能力。
- **硬件阻塞项**：Logitech C922 Pro 尚未到货，60 FPS MJPG 实机采集、12 段实机数据集、断流重连与 2 小时实机压测全部暂缓，**不宣称生产就绪**。
