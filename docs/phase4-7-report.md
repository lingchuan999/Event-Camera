# EventCamera Phase 4.7 技术验证与长期压测报告

> **代码基线与部署版本**：分支 `feat/phase4-7-validation`，实测冻结提交 **`5d5b8b4`**（基于 Phase 4.6 基线 `3e80f69`）。  
> **硬件平台**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）；视觉检测模块 `models/yolo11n_fp16.engine`（FP16 640×640）；多模态语义研判模块 `Qwen3.5-2B-Q4_K_M` + `mmproj-Qwen3.5-2B-F16`（`ctx=1024`，单槽位，`max_tokens=160`）。  
> **实机声明**：Logitech C922 Pro 摄像头尚未到货，本报告仅覆盖软件算法验证与离线/循环回放长测，**不宣称实机摄像头验收通过或生产就绪**。

---

## 一、核心结论与四类判定

| 类别 | 项目 | 实测结论与证据 |
|---|---|---|
| **已达标** | **A1 目标追踪模块离线回放等价性** | `src/replay_tracker.cpp` 补齐 `color_bgr` 与 9 位精度 `filt_dets_out` 后，`KITTI-0000` 逐帧 **154/154 完全一致（0 px 差异）**；`MOT17-02/04/09` 聚合指标与 live 保留两位小数完全一致（残余 15–27 帧 1 px 差异归因于 `trace.csv` `ts_ms` 3 位小数截断）。 |
| **已达标** | **A3 新版 30 分钟正式长测（`5d5b8b4`）** | `1800.85 s`、`96,915` 帧（323 轮）、窗口均值 **`53.82 FPS`**（最低 `36.0`，`<30 FPS = 0.0%`）、YOLO P95 **`15.07 ms`**、VLM **`597/597`**（0 错误、`partition_valid=true`、P95 **`2.410 s`**）、内存峰值 **`4994 MiB`**、0 崩溃，**6/6 PASS**。 |
| **已达标** | **A3 新版 2 小时正式长测（`5d5b8b4`）** | `7200.26 s`、`379,185` 帧（1,263 轮）、窗口均值 **`52.66 FPS`**（最低 `32.0`，P5 `43.0`，`<30 FPS = 0.0%`）、YOLO P95 **`15.40 ms`**、VLM **`2381 成功 + 2 失败 + 2 覆盖 = 2385 写入`**（`partition_valid=true`、0 未解释缺口、P95 **`2.431 s`**、P99 `2.583 s`）、内存峰值 **`4943 MiB`**（前 10% 均值 `4867.1`、后 10% 均值 `4929.7`，无持续泄漏）、平均功耗 `14.6 W`、CPU/GPU 最高温度 `63.9 / 64.5 ℃`，**6/6 PASS**。 |
| **已达标** | **A1–A3 共享批次原子交付** | `ag/lab/20261218_lab_5d5b8b4`、`ag/short/20261218_short_5d5b8b4`、`ag/long/20261218_long30m_5d5b8b4`、`ag/long/20261218_long2h_5d5b8b4`、`ag/status/20261218_status_5d5b8b4` 均已通过 `SHA256SUMS` 校验并原子写入 `READY`。 |
| **未达标** | **A3 原速 30 FPS 完整秒 `≥95%` 门控** | `source_5m_x3` 三次平均跟随帧率 `30.002 FPS`、底层吞吐 `39.22 FPS`，但原始 1 秒完整窗口 `≥30 FPS` 均值 **`83.05%`**（`89.56% / 81.48% / 79.46%`，相位平移后 `95.43%`），因 `CACHE`（~8 ms）与 `YOLO`（~23 ms）帧完成时刻存在 ~15 ms 锯齿抖动导致跨秒分箱漂移，**按严口径维持未达标**。 |
| **未达标** | **A2-1 局部 ROI 放大补检实时性** | `roi_max_per_frame=1/2` 虽将 `MOT17-04` 召回率由 `36.58%` 提至 `46.15–52.47%`，但 YOLO 检测 P95 升至 **`35.63–53.57 ms`**（超 `≤20 ms` 红线），故默认保持 `roi_max_per_frame=0`。 |
| **未达标** | **Jetson `scripts/regression_test.sh` 第 4 步** | 笔记本 `unittest`（36 ran / 2 skipped）、`test_p45_credibility`（5/5）与 Jetson `make test`（rc=0）、`tests/integration.py`（rc=0）全通过；`regression_test.sh` 第 4 步返回 1，根因为 `src/event_sim.cpp` 单次 `recv()` 在 `POST /api/config` 头/体拆包时未读完请求体，未生成 `config_audit.log`（不影响压测与基准，如实记录待后续修复）。 |
| **证据不足** | **A2-3 多模态语义研判准确率与三分类** | 等质量 JPEG 重编码（`q=88`）下遮蔽彩色事件图将 40 条开发视频误报率降低 `16.0 pp`（`60.0% → 44.0%`），但仍远未达可用门槛，且真实 `warn` 样本数仍为 `0`，不宣称三分类或语义准确率达标。 |
| **证据不足** | **A2-2 `YOLO11n-800` 候选导出** | 仓库及本机未安装 `ultralytics` 或 `yolo11n.pt`，现有 `yolo11n.onnx` / `yolo11n_960.onnx` 均为静态输入维度，无法诚实导出 800×800 引擎，标记受阻待后续环境补齐。 |
| **硬件阻塞** | **Logitech C922 Pro 实机验收** | 摄像头尚未到货；四档格式协商、12 段真实场景采集、断流重连及 5m/30m/2h 实机长测全部暂缓。 |

---

## 二、A1：目标追踪模块回放一致性修复与冻结对照

1. **修复内容**：`src/replay_tracker.cpp` 新增 `--img-dir` 加载原始彩色帧并传入 `tracker.update(..., color_bgr)`；`src/event_sim.cpp` 导出 `filt_dets_out` 提升至 `std::setprecision(9)`，消除浮点截断。
2. **Live vs Replay 逐帧核验**（`results/phase4_7/20261218_p47/a1/a1_summary.json`）：
   - `KITTI-0000`：**`154/154` 帧 100% 逐像素一致**（`exact=true`，`max_box_diff=0 px`）；
   - `MOT17-02 / 04 / 09`：逐帧一致率 `573/600`（0 px）、`1030/1050`（≤1 px）、`510/525`（≤1 px）；聚合指标与 live 保留两位小数完全吻合（`MOT17-02 F2: IDF1 43.36%, HOTA 37.22%, IDSW 40`；`MOT17-04 F2: IDF1 44.41%, HOTA 39.15%, IDSW 60`）。残余 15–27 帧 1 px 差异来自 `trace.csv` 中 `ts_ms` 的 3 位小数截断在 `predict_only` 帧引入微小 `dt` 偏差。
3. **冻结输入追踪器对照**：在统一冻结检测输入下，`kalman (low_conf=0.05)` 虽在 `MOT17-02/04` 略有提升，但导致 `MOT17-09` MOTA 下降（`61.18% → 58.25%`）与 `KITTI-0000` MOTA 下降（`54.39% → 53.08%`）。**定案：维持默认 `kalman (low_conf=0.10, max_pred_age=0.30)`**。

---

## 三、A2：区分度候选实验

### 3.1 A2-1 局部 ROI 上限与间隔对照（`MOT17-04`，同引擎 `YOLO11n-640`）

| 实验组 | 调度与 ROI 配置 | Recall | IDF1 | 检测 P95 | 平均 FPS | 结论 |
|---|---|---:|---:|---:|---:|---|
| `R0_always_cap0` | 逐帧，`roi_cap=0` | 37.06% | 40.65% | 18.32 ms | 32.0 | 同引擎逐帧基线 |
| `R1_adapt_cap0` | 自适应，`roi_cap=0` | 36.58%（−0.48 pp） | 39.97%（−0.68 pp） | 18.43 ms | 37.2 | **默认定案**（满足 ≤20 ms） |
| `R2_adapt_cap1_int1` | 自适应，`cap=1, int=1` | 52.47% | — | **35.98 ms** | 25.1 | 超延迟红线，不采用 |
| `R3_adapt_cap1_int3` | 自适应，`cap=1, int=3` | 46.15% | — | **35.63 ms** | 32.3 | 超延迟红线，不采用 |
| `R4_adapt_cap2_int1` | 自适应，`cap=2, int=1` | — | — | **53.57 ms** | 20.5 | 超延迟红线，不采用 |

所有 `cap` 组逐帧 ROI 调用上限断言 100% 通过。

### 3.2 A2-3 等质量 JPEG 重编码（`q=88`）语义研判对照（40 条开发视频，0 错误）

| 组别 | 输入处理 | 严格 Alert 召回 | 二分类异常召回 | 负样本误报率 FPR | 延迟 P95 |
|---|---|---:|---:|---:|---:|
| `V0_orig_quad` | 原始四格图 | 13.3% | 93.3% | 60.0% | 2369 ms |
| `V1_reenc_full_quad` | 整图重编码 `q=88` | 0.0% | 93.3% | 60.0% | 2231 ms |
| `V2_reenc_masked_event` | 遮蔽事件格 + 重编码 `q=88` | 26.7% | 80.0% | **44.0%（−16.0 pp）** | 2160 ms |

在消除 JPEG 压缩差异后，遮蔽右下角彩色事件图仍使误报率下降 16.0 个百分点，但绝对误报率（44.0%）与真实 `warn=0` 表明当前 2B 模型及四格输入尚不足以宣称高准确语义分类。

---

## 四、A3：冻结候选 `5d5b8b4` 全量测试、短测、30 分钟与 2 小时正式长测

冻结配置：`models/yolo11n_fp16.engine`、`adaptive` 调度、`kalman (low_conf=0.10)`、`conf=0.35`、`nms=0.45`、`roi_cap=0`、`trigger_pct=0.5%`、1 帧异步 `--img-dir` 预取、`Qwen3.5-2B`（`ctx=1024, max_tokens=160`）、1 个活跃 Web 预览客户端，全部在 Jetson 上严格串行执行。

| 实验批次 | 节奏 | 实际时长 | 总帧数（循环轮数） | 稳态窗口均值 FPS（最低 / P5） | `<30 FPS` 完整秒占比 | YOLO P95 | VLM 完成 / 写入（对账） | VLM 端到端 P95 / P99 | 内存峰值（首尾 10% 均值） | 平均功耗 / 最高温 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `short_60s` | `unlimited` | 60.19 s | 3,238（10） | 53.96（37.0 / 46.0） | **0.0%** | 15.65 ms | 20 / 20（`valid=true`） | 2.401 s / 2.675 s | 4968 MiB（3638.5 → 4617.2） | 14.15 W / 60.9 ℃ | **PASS**（冒烟） |
| `source_rep1` | `source 30` | 300.07 s | 9,010（30） | 30.00（28.0 / 29.0） | 10.44% | 18.44 ms | 99 / 99（`valid=true`） | 2.449 s / 2.554 s | 4928 MiB（4609.6 → 4909.3） | 12.85 W / 61.9 ℃ | 严口径未达 95% |
| `source_rep2` | `source 30` | 300.07 s | 9,010（30） | 30.00（28.0 / 29.0） | 18.52% | 18.33 ms | 99 / 99（`valid=true`） | 2.374 s / 2.983 s | 4933 MiB（4672.2 → 4914.1） | 13.12 W / 62.3 ℃ | 严口径未达 95% |
| `source_rep3` | `source 30` | 300.08 s | 9,010（30） | 30.00（28.0 / 29.0） | 20.54% | 18.16 ms | 97 / 99（1 err, `valid=true`） | 2.384 s / 2.996 s | 4954 MiB（4693.8 → 4913.5） | 12.96 W / 62.9 ℃ | 严口径未达 95% |
| **`long_30m`（新版）** | `unlimited` | **1800.85 s** | **96,915（323）** | **53.82**（36.0 / 45.0） | **0.0%** | **15.07 ms** | **597 / 597**（0 err, `valid=true`） | **2.410 s** / 2.524 s | **4994 MiB**（4933.4 → 4972.1） | 14.90 W / 64.3 ℃ | **6/6 PASS** |
| **`long_2h`（新版）** | `unlimited` | **7200.26 s** | **379,185（1,263）** | **52.66**（32.0 / 43.0） | **0.0%** | **15.40 ms** | **2381+2err+2ov / 2385**（`valid=true`） | **2.431 s** / 2.583 s | **4943 MiB**（4867.1 → 4929.7） | 14.60 W / 64.5 ℃ | **6/6 PASS** |

> 所有 6 组运行均保持 `timestamp_regressions = 0`、`boundary_false_triggers = 0`、`decode_fails = 0`、`unexplained_gap_count = 0`、`crashes = 0`。

---

## 五、A4：WorkBuddy 历史勘误裁决与 GitHub/CI 核查

已只读审阅 WorkBuddy 历史复核摘要（`wb/history/20261218_p47r_3e80f69/BRIEF.md` 与 `errata.md`，共 12 条 / E1–E9），逐项确认并采纳如下：
1. **撤回 Phase 4.6 历史报告偏差**：确认 Phase 4.6 `source_rep1–3` 的 YOLO P95 实为 `18.26 / 18.28 / 18.31 ms`（非误抄的 `16.0 ms`）；按主口径 `rep1` 完整秒 `≥30 FPS` 为 `85.2843%`（撤回 PASS，归为 FAIL）；`short_60s`（`unlimited`）与 `source_5m_x3`（`source 30`）分口径独立汇报。
2. **修正历史表述边界**：确认旧 `soak_7200` 归属 Phase 3.5（本次 Phase 4.7 已在 `5d5b8b4` 独立重跑全新 30m 与 2h 长测并保存完整逐帧与遥测）；DVFS `306 → 726–752 MHz` 改述为“强相关/支持，未做锁频对照”；Phase 4.6 `D2` 四序列 ROI 补检合计 `2316` 次、总调用 `3632` 次（`+179.17%`）；`YOLO11n-640` 改述为“640 引擎的 D0 为默认候选”。
3. **真实 GitHub API 核查结果**：查询 `api.github.com/repos/lingchuan999/Event-Camera/pulls?state=all` 返回 **`PRs: []`**（因本机无 `gh` CLI，历史上各开发分支仅完成推送，**尚未创建草稿 PR**，本报告及进度表不再误标草稿 PR 为“已完成”）；查询 GitHub Actions API 确认此前 5 个开发分支（含 `feat/phase4-6-validation @ 3e80f69`）CI 均已 **`completed / success`**。


---

## 六、接管补验与最终收尾（2026-12-18，加固提交 `83f9ae3`）

> 本节为 Antigravity 阶段结束后的 WorkBuddy 接管补验与收尾记录；原第一至五节内容保留不改，冲突处以本节与 `final/02-errata.md`（E1–E10）为准。

### 6.1 版本、提交与哈希核验

- 冻结实验提交 `5d5b8b4b9bef6ccaabe9ad857276a1f4fbbf7932`；接管加固提交 `83f9ae3043e30058c45c390281d81a97ea6a99ce`。
- 加固提交仅修改 `src/event_sim.cpp`（HTTP 完整请求读取 + trace `ts_ms` 17 位有效数字）、导出器 v2、回归/部署脚本、测试与评估脚本，**不改事件/检测/追踪/调度主循环算法**。
- 部署核验（`results/phase4_7/20261218_p47_takeover/deploy_hash_check.json`）：21 个本机源码/脚本/测试文件与 Jetson 哈希 **0 不一致**；`deploy_manifest.json` `git_commit=83f9ae3…` / `git_dirty=false`；Jetson `build/event_sim` sha256 `2f582b66…`、`models/yolo11n_fp16.engine` `4504df09…`、VLM 权重哈希见证据文件（与 `5d5b8b4` 的二进制 `2e5d661c…` 不同）。
- 测试：本机 `unittest` 44 项（2 skipped）通过；Jetson `make test` 44 项通过、`integration.py` rc=0、`regression_test.sh` rc=0（含两段式 POST 拆包回归）；独立复算器 `check.py` 22 项边界测试通过。

### 6.2 A1 目标追踪回放一致性（62 帧差异根因与消除）

- 差异全部为 ±1 个预测 track 的计数差（共现 track box/字段 0 差异）；首次差异帧 16/25/52 的前序帧完全一致。根因是 `max_pred_age=0.30s` 恰落 9×1/30s=300ms 边界，trace 十进制 `ts_ms` 无法无损回读 double，使 live/replay 过期判定分居边界两侧（3 位小数 62 帧、9 位小数 79 帧差异印证边界敏感性）。
- trace `ts_ms` 改 `defaultfloat precision(17)` 后，四序列 **2329/2329 帧全部精确一致（0 px）**：MOT17-02 600/600、MOT17-04 1050/1050、MOT17-09 525/525、KITTI-0000 154/154。默认保持 `kalman (low_conf=0.10)`。

### 6.3 回归测试修复（config_audit）

- `serve_client` 单次 `recv()` 只读 HTTP 头，POST 体分到第二 TCP 段时被忽略 → 配置不生效且不写 `config_audit.log`。修复为循环读取至 `Content-Length` 完整（上限 16KiB，沿用 5s `SO_RCVTIMEO`），并在 `regression_test.sh` 第 4 步加入两段式 POST 回归；修复前 rc=1、修复后 rc=0。

### 6.4 语义研判提示词对照与失败实验

- 40 条视频 120 请求复算与 A2 一致：V0 严格 13.33%/含 warn 93.33%/任意非 normal 误报 60.0%；V1 0/93.33/60.0%；V2 26.67/80.0/44.0%。
- 同条件对照（同 40 图 A、同系统提示词/schema/temp=0/max_tokens=160/`--reasoning-budget 0`，仅改用户提示词）：Phase4 Mode A 提示词严格 60.0%/误报 32.0%（重复两次完全一致）；Mode F 提示词 40.0%/52.0%；A2 V0 提示词 13.3%/60.0%。历史 Phase 4 Mode A（46.7%/4.0%）在当前可记录配置下**不可复现**，撤回引用。
- 未传 `--reasoning-budget 0`：`P4_MODE_A` 40/40 请求失败 → 标记 **INVALID**，准确率/误报率一律 N/A（原始失败记录保留）。40 条为开发回归复用集、真实 `warn=0`，维持证据不足，不宣称三分类/生产就绪。

### 6.5 检测/800/960 与 rep3

- A2-1 总调用：R0=1575、R1=817、R2=1660、R3=1111、R4=2490；R2–R4 检测 P95 35.63–53.57ms 超 ≤20ms，维持 `roi_cap=0`。
- `YOLO11n-800`：ONNX 输入实测静态 `[1,3,640,640]` / `[1,3,960,960]`，本机与 Jetson 均无 `torch`/`ultralytics`/`yolo11n.pt` → 阻塞；低频 960 未执行（无调度路径、960 单次 P95 32–35ms 超红线），列入 Phase 4.8。
- rep3 41/42/43：41 命中 `max_tokens=160` 截断（model.log task 1664，唯一 `eval_tokens=160`，6995.59ms）→ 未闭合 JSON → `vlm_failed`→error 告警（7.054s）；42 被 43 覆盖未推理；43 normal（2.996s）；对账 99=97+1+1 有效；已补回归测试。

### 6.6 原速 30 FPS 锯齿（维持未达标）

- 三轮跟随均值 30.002–30.003 FPS，容量 39.22 FPS；整秒计数在 29/31 帧交替（29 帧秒 37/61/52，31 帧秒 38/62/55）；累计滞后 P95 2.6–3.9ms、最大 56–82ms，最长连续 <30FPS 1 秒。根因为 CACHE(~8ms) 与 YOLO(~23ms) 完成时刻 ~15ms 锯齿跨秒边界；未平移分桶、未降负载，维持未达标。

### 6.7 新版本（`83f9ae3`）完整验收结果

| 运行 | 节奏/时长 | 完整秒(主口径) | ≥30FPS 秒占比 | 平均 FPS | 事件 P95 | 检测 P95 | VLM P95 | telemetry RAM 峰值 | 触发 成功/失败/覆盖/写入 | 对账 | 独立 7 项判定 | 程序退出 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `short_60s` | unlimited / 60s | 60 | 100.0000% | 53.2731 | 3.8675 ms | 15.2509 ms | 2.3500 s | 4829.0 MiB | 21/0/0/21 | True | **True** | PASS |
| `source_rep1` | source 30 / 300s | 299 | 83.6120% | 30.0021 | 4.3241 ms | 18.2594 ms | 2.4620 s | 4855.0 MiB | 99/0/0/99 | True | **False** | PASS |
| `source_rep2` | source 30 / 300s | 299 | 82.2742% | 30.0023 | 4.3552 ms | 18.3353 ms | 2.4568 s | 4902.0 MiB | 97/1/1/99 | True | **False** | PASS |
| `source_rep3` | source 30 / 300s | 299 | 83.6120% | 30.0025 | 4.3728 ms | 18.1970 ms | 2.3972 s | 4912.0 MiB | 99/0/0/99 | True | **False** | PASS |
| `a3_long_30m` | unlimited / 1800s | 1800 | 100.0000% | 53.7564 | 3.8719 ms | 15.0713 ms | 2.4404 s | 4946.0 MiB | 597/0/0/597 | True | **True** | PASS |
| `a3_long_2h` | unlimited / 7200s | 7199 | 100.0000% | 52.5092 | 3.8911 ms | 15.4165 ms | 2.4110 s | 4995.0 MiB | 2383/1/1/2385 | True | **True** | PASS |

**`83f9ae3` 新版本验收结论（与 `5d5b8b4` 历史验收分开归属）**

- `short_60s`（unlimited 60s）：**7/7 通过**（100.0% ≥30FPS 完整秒、53.27 FPS、事件 P95 3.867ms、检测 P95 15.251ms、VLM P95 2.350s、RAM 4829.0 MiB、对账通过）。
- 原速 5m×3：平均跟随 30.0021–30.0025 FPS，但完整秒 ≥30FPS 为 **83.61% / 82.27% / 83.61%**（均值 83.17% < 95%）→ **未达标**；其余 6 项（FPS、事件 P95 4.32–4.37ms、检测 P95 18.20–18.34ms、VLM P95 2.40–2.46s、RAM 4855–4912 MiB、对账）均通过。
- `long_30m`（unlimited 1800s）：**7/7 通过**（53.76 FPS、100% ≥30FPS、事件 P95 3.872ms、检测 P95 15.071ms、VLM P95 2.440s、RAM 4946.0 MiB、597/597 成功）。
- `long_2h`（unlimited 7200s）：**7/7 通过**（52.51 FPS、100.00% ≥30FPS、事件 P95 3.891ms、检测 P95 15.416ms、VLM P95 2.411s、RAM 4995.0 MiB、触发 2385=2383+1+1）。
- 结论：新版本在 60s / 30m / 2h 上全部通过 7 项判定；原速 30 FPS 整秒门控仍未达标（与冻结版本一致的调度锯齿问题），如实保留失败记录。

### 6.8 GitHub / PR 状态

分支 `feat/phase4-7-validation` 已推送（`7167be2…`，远端 SHA 一致；`feat/phase4-6-validation` = `3e80f69…`，ahead_by=4、files=74），GitHub Actions `build-and-test` **completed success**（run 50276655341）。已有 PR 数为 0；`POST /pulls` 因本机无 GitHub token/`gh` 返回 **HTTP 401 Requires authentication**，草稿 PR 创建记为凭据阻塞，网页端 compare 链接与 PR 文案见 `docs/phase4-7-takeover.md` 第七节与 `wb/final/04-PR-title-body.md`；不合并 main。
