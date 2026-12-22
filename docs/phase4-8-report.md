# EventCamera Phase 4.8 阶段性报告（旧账号快速收尾版）

> **报告性质**：本报告是换号交接的**阶段性交付**，不是完整验收结论。
> 为快速换号，`scripts/accept_p48.sh` 的自动队列被停止，**30 分钟测试被中断、2 小时测试未执行**。
> 本报告严格按实际执行情况标注 PASS / FAIL / INTERRUPTED / BLOCKED / NOT_RUN，
> **不给不满时长的场次判通过**。

- **分支**：`feat/phase4-8-validation`
- **本地 HEAD**：`e743373`（`feat(phase4.8): independent recomputation entry for the I-stage acceptance rounds`）
- **Jetson 实测候选**：`d7d3dfc7cf380af5c1dab5e29ebf74eeefa5367b`（`deploy_manifest.json` 中 `git_dirty=false`）
- **本地与板端差异**：仅 `tools/recompute_p48_acceptance.py`（本地 `e743373` 已含，板端为 `d7d3dfc`）
- **板端证据目录**：`~/EventCamera/results/phase4_8/20261218_205639_d7d3dfc/`
- **本地实验资料目录**：`results/phase4_8/20261218_p48_11e94e1/`
  （**目录后缀 `11e94e1` 是资料目录名，不是运行版号**；其中的
  `i_recompute_RUNNING_SNAPSHOT.json` 是**运行中快照**（其 `long_30m` 条目仅覆盖 56 个完整秒），**不能作为最终结果**）
- **硬件平台**：NVIDIA Jetson Orin Nano Super（7.4 GiB 统一内存，`MAXN_SUPER`，
  JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）
- **视觉检测模块**：`models/yolo11n_fp16.engine`（FP16 640×640，SHA-256 `4504df09d426…`）
- **多模态语义研判模块**：`Qwen3.5-2B-Q4_K_M` + `mmproj-Qwen3.5-2B-F16`
  （`ctx=1024`、单槽位、`max_tokens=160`、`--reasoning-budget 0`）
- **实机声明**：Logitech C922 Pro 未到货；本报告全部为**视频回放**结果，
  **不宣称实机摄像头验收通过、不宣称告警可靠、不宣称生产就绪**。

---

## 一、A–J 逐项状态

| 任务 | 状态 | 证据 / 说明 |
|---|---|---|
| **A** 版本与历史收尾 | **PASS** | `results/phase4_8/20261218_p48_11e94e1/` 目录规范；ROADMAP 历史值归属勘误完成（`52.66 FPS`/`83.05%` 归 `5d5b8b4`；`83f9ae3` 为 `52.51 FPS`/`83.17%`）；GitHub PR 数实查为 0，草稿 PR 仍需网页端创建 |
| **B** 原速调度诊断 | **PASS**（诊断完成；验收 FAIL） | 精确复现 4.7 三轮 `250/299`、`246/299`、`250/299`；0 漏帧、0 重复、累计漂移 −0.06 ms；`relative` 帧率腰斩至 16.22 FPS；根因为 14.5 ms 检测/缓存帧耗时差与整数秒分桶边界耦合。详见 [docs/phase4-8-b-pacing.md](docs/phase4-8-b-pacing.md) |
| **C** 语义研判输出可靠性 | **PASS**（开发集口径） | 根因确认并修复（JSON Schema 每字段 `maxLength`）；困难样本 10/10 首次有效；40 条开发集严格召回 `9/15 → 11/15`、误报 `8/25` 不变、宏 F1 `0.6992 → 0.7571`。**两小时无 JSON 终态失败目标 NOT_RUN**。详见 [docs/phase4-8-c-vlm-output.md](docs/phase4-8-c-vlm-output.md) |
| **D** 独立标注与准确率 | **BLOCKED** | 仅 30 个独立事件（需 ≥100）、**0 条 `warn`**、无独立人工复核；五项准确率目标全部 `NOT_EVALUABLE`。详见 [docs/phase4-8-dataset-spec.md](docs/phase4-8-dataset-spec.md) |
| **E** 视觉检测与追踪实验 | **PASS（实验完成，保留 R1）** | 960 路径 P95 `33.3–35.4 ms`、混合 P95 `32.6–34.6 ms`，超 20 ms 硬线；精度三项达标（小目标 `+4.05/+4.15 pp`）但 ID 切换 MOT17-04 `67 → 196`。详见 [docs/phase4-8-e-detection.md](docs/phase4-8-e-detection.md) |
| **F** C922 Pro 验收准备 | **PASS（离线）/ BLOCKED_HW（实机）** | `scripts/accept_c922.sh` 六种离线场景全部返回规范状态；板端无 `/dev/video*`，实机标 `BLOCKED_HW`，未回退合成输入 |
| **G** 统一验收工具与资源统计 | **PASS** | `tools/acceptance_check.py` 仓库内可复算入口（不依赖本机绝对路径），28 项测试通过；4.7 六轮金标准回归 **44 字段 0 不匹配** |
| **H** 集成并冻结候选版本 | **PASS** | 笔记本 97 项单测（2 skipped：系统 Python 无 OpenCV）；板端 97 项通过；8 个关键文件本机与 Jetson 哈希 **0 不一致**；`deploy_manifest` `git_commit=d7d3dfc`、`git_dirty=false` |
| **I** 同版本正式验收 | **部分完成** | unit / integration / regression / a1 / short_60s / source_rep1–3 已完成；**long_30m INTERRUPTED**；**long_2h NOT_RUN**；blind BLOCKED |
| **J** 独立复算、报告与同步 | **部分完成** | 复算脚本已交付并对已完成轮次复算；本报告为阶段性交付；推送与远端核对见 `OLD-DONE.md` |

---

## 二、I 阶段各场次结果

**判定口径**：统一使用 `tools/acceptance_check.py` 从原始日志独立复算（预热 30 帧、
第 31 帧为零点、左闭右开 1 秒桶、尾部不完整秒单列、空桶计零、FPS=(N−1)/首尾时间、
线性插值分位数）。`soak_summary.json` 仅用于事后交叉核对，**不作为复算输入**。

### 2.1 功能与一致性测试

| 阶段 | 状态 | 实测 |
|---|---|---|
| `unit`（`make test`） | **PASS** | rc=0；97 项通过、2 项 skipped |
| `integration`（`tests/integration.py`） | **PASS** | rc=0 |
| `regression`（`scripts/regression_test.sh`） | **PASS** | rc=0（术语审计、构建、集成、令牌脱敏与健康检查全通过） |
| `a1`（回放一致性） | **PASS** | MOT17-02 `600/600`、MOT17-04 `1050/1050`、MOT17-09 `525/525`、KITTI-0000 `154/154`，**共 2329 帧 0 差异**（`max_box_diff_px=0`） |
| `blind`（独立盲测） | **BLOCKED** | Phase 4.8 D 独立盲测集不满足条件（30 条 < 100、0 条 warn、无人工复核） |

### 2.2 性能场次（七项硬指标逐轮判定）

| 场次 | 目标时长 | 实际时长 | 状态 | FPS | ≥30FPS 完整秒 | 事件 P95 | 检测 P95 | 研判 P95 | RAM 峰值 | 触发对账 |
|---|---|---|---|---|---|---|---|---|---|---|
| `short_60s` | 60 s | 60.20 s | **PASS** | 54.166 | **60/60 = 100.00%** | 3.907 ms | 15.104 ms | 2.408 s | 4834 MiB | 21 = 21+0+0（valid） |
| `source_rep1` | 300 s | 300.07 s | **FAIL** | 30.0022 | 220/299 = **73.579%** | 4.389 ms | 18.222 ms | 2.293 s | 4861 MiB | 99 = 99+0+0（valid） |
| `source_rep2` | 300 s | 300.07 s | **FAIL** | 30.0027 | 254/299 = **84.950%** | 4.378 ms | 18.376 ms | 2.272 s | 4853 MiB | 99 = 99+0+0（valid） |
| `source_rep3` | 300 s | 300.08 s | **FAIL** | 30.0019 | 241/299 = **80.602%** | 4.372 ms | 18.313 ms | 2.291 s | 4886 MiB | 99 = 99+0+0（valid） |
| `long_30m` | 1800 s | **1251.54 s（中断）** | **INTERRUPTED** | 53.03（不完整） | 不判定 | 不判定 | 不判定 | 不判定 | 不判定 | 415 = 414+1+0（不完整） |
| `long_2h` | 7200 s | — | **NOT_RUN** | — | — | — | — | — | — | — |

**原速三轮不能取均值代替逐轮判定**：三轮各自为 73.579% / 84.950% / 80.602%，
**全部未达到 ≥95% 门控**。

### 2.3 long_30m 为何判 INTERRUPTED

`soak_summary.json` 中 `status=PASS`、`criteria_passed=true`，但：

- `actual_elapsed_s = 0.0`（异常值，未被正常收尾流程填充）；
- `vision.log` 记录 `[SUMMARY] Frames=66363 | Elapsed=1251.54s | AvgFPS=53.03`；
- 目标时长 1800 s，实际仅 1251.54 s，**缺口 548.46 s（30.5%）**；
- 触发 415 = 414 成功 + 1 失败，1 次重试未恢复（`retry_trigger_count=1`、
  `retry_recovered_count=0`）。

中断原因是 `scripts/accept_p48.sh` 的 EXIT 清理在队列被停止时终止了本轮进程。
**该场次不满足目标时长，按规则不得判 PASS，改判 INTERRUPTED。**
`soak_summary.json` 中的 PASS 字段属于脚本未正常收尾的产物，**不作为验收依据**。

### 2.4 已完成轮次的资源与模块统计

| 项 | short_60s | source_rep1 |
|---|---|---|
| 事件模块 P95 | 3.907 ms | 4.389 ms |
| 检测前处理 P95 | — | 2.808 ms |
| 检测推理 P95 | — | 12.769 ms |
| 检测后处理 P95 | — | 2.952 ms |
| 追踪模块 P95 | 0.999 ms | 1.524 ms |
| 整帧 P95 | 29.665 ms | 39.781 ms |
| 事件原始数（稳态） | 306,913,996 | 841,539,558 |
| 事件过滤后（稳态） | 301,978,851 | 827,943,182 |
| 事件通过率 | 98.392% | 98.384% |
| YOLO 全量推理次数 | 1654 | 4640 |
| YOLO 调用比例 | 51.24% | 51.50% |
| 跳检率 | 48.76% | 48.50% |
| HTTP 请求数 | 21 | 99 |
| 重试触发数 | 0 | 0 |
| 整机 RAM 峰值 | 4834 MiB | 4861 MiB |
| 平均功耗 | 14.55 W | 13.05 W |
| CPU / GPU 最高温度 | 58.25 / 59.38 ℃ | 60.91 / 61.97 ℃ |

**整机 RAM 与 GPU 利用率不归到单个模块**；模块耗时分列见
`tools/recompute_p48_acceptance.py` 输出。

### 2.5 调度诊断数据（三轮原速）

| 轮次 | 漏帧 | 重复帧号 | 非单调 | 空秒 | 累计漂移 | 29/30/31 秒分布 | 最长连续低秒 |
|---|---|---|---|---|---|---|---|
| source_rep1 | 0 | 0 | 0 | 0 | −0.0681 ms | 78 / 140 / 79 | 1 |
| source_rep2 | 0 | 0 | 0 | 0 | −0.0623 ms | 45 / 208 / 46 | 1 |
| source_rep3 | 0 | 0 | 0 | 0 | +4.6124 ms | 58 / 182 / 59 | 1 |

三轮均无漏帧、无重复、无空秒，最长连续低秒恒为 1。**未达标不是丢帧或调度漂移所致**，
与 B 任务诊断结论一致（整数秒分桶边界与 14.5 ms 检测/缓存帧耗时差耦合）。

---

## 三、关键结论（对应任务书"最终交付必须回答"）

### 3.1 调度是否真的改善

**没有可靠改善。** 调度器本身正确且无漂移（0 漏帧、0 重复、累计漂移 −0.07 ms），
但原速整秒达标率三轮为 73.579% / 84.950% / 80.602%，**全部未过 95%**。

B 任务的单组对照实验（`deadline_lead0` 87.960%）高于 4.7 三轮（82.274–83.612%），
但该差距小于组间自然波动；I 阶段三轮（73.579–84.950%）并未稳定复现该优势。

**根因是统计边界而非吞吐不足**：平均帧率精确 30.002 FPS，29 帧秒与 31 帧秒成对出现，
分桶边界平移 ±100 ms 即可越过 95%（仅诊断，不用于验收）。
**原标准仍判失败**；替代指标建议（3 秒滑动窗口、分桶相位容差、29/31 配对数）
需独立评审后采纳，本阶段不擅自替换验收标准。

### 3.2 失败 JSON 能否复现及修复

**能复现，已修复（开发集口径）。**

- **根因**：服务端确实执行 JSON Schema（字段名与顺序正确），但模型在自由长度的
  `description` 字符串内陷入重复循环，`max_tokens` 160 / 224 / 256 全部以
  `finish_reason=length` 结束，JSON 字符串未闭合。**提高 token 预算无效。**
- **不可用方案**：顶层 GBNF `grammar` 在 `llama-server 1.1.1-dev`（commit `08c00f2`）
  返回 `HTTP 500 "Unexpected empty grammar stack after accepting piece"`，已从代码移除。
- **修复**：JSON Schema 每字段加 `maxLength`（target/action 8、description 24）。
  困难样本 **10/10 首次输出有效**，`finish_reason` 由 `length` 变为 `stop`。
- **开发集效果**：40 条全部有效；严格 alert 召回 `9/15 → 11/15`、误报 `8/25` 不变、
  宏 F1 `0.6992 → 0.7571`。
- **样本量限制**：两个"不同失败案例"（rep2 触发 41、a3_long_2h 触发 355）
  快照 SHA-256 完全相同，实为**同一画面**，因此独立困难样本只有 1 个。
  **不能宣称"两个独立失败案例均已修复"。**
- **未验证项**：两小时无 JSON 解析终态失败目标 **NOT_RUN**。
  中断的 30 分钟轮出现 1 次 JSON 失败（415 次触发中 1 次失败、1 次重试未恢复），
  该轮不完整，不作为结论依据，但**说明长时 JSON 可靠性尚未得到验证**。

### 3.3 误报与漏报各多少

**独立盲测 BLOCKED，无法给出独立准确率。** 仅有的合规数据是 40 条开发集
（已参与调参，不能作为独立验收）：

| 指标 | 基线 `baseline_160` | 候选 `maxlen_160` |
|---|---|---|
| 严格 alert 召回 | 9/15 = 60.0%（CI 95% [0.3575, 0.8018]） | 11/15 = 73.3%（CI 95% [0.4805, 0.8910]） |
| 含 warn 召回 | 12/15 = 80.0% | 12/15 = 80.0% |
| normal 误报 | 8/25 = 32.0%（CI 95% [0.1721, 0.5159]） | 8/25 = 32.0%（CI 95% [0.1721, 0.5159]） |
| 宏 F1 | 0.6992 | 0.7571 |
| 有效输出 | 40/40 | 40/40 |

**漏报**：候选把 15 条 alert 中的 4 条判为非 alert（3 条 normal、1 条 warn）。
**误报**：25 条 normal 中 8 条被判为非 normal（3 条 alert、5 条 warn）。

**独立盲测缺口**：需 ≥100 条独立事件（normal 40 / warn 30 / alert 30），
实测仅 30 条独立事件、**0 条 warn**、全部未经独立人工复核。
五项目标（严格召回 ≥70%、含 warn 召回 ≥85%、误报 ≤20%、warn 召回 ≥60%、
有效输出 100%）**全部 NOT_EVALUABLE**。

**不得宣称告警可靠，不得把告警作为唯一安全手段。**

### 3.4 960 是否值得启用

**不值得。保留 `YOLO11n-640 FP16`、`roi_cap=0`（R1）。**

| 晋级条件 | 要求 | H10（每 10 次） | H5（每 5 次） |
|---|---|---|---|
| 小目标汇总召回提高 | ≥ +2 pp | **PASS**（+4.05 pp） | **PASS**（+4.15 pp） |
| 每序列总体召回下降 | ≤ 2 pp | **PASS**（全部正增长） | **PASS**（全部正增长） |
| 每序列 IDF1 下降 | ≤ 5 pp | **PASS**（最差 −2.35 pp） | **PASS**（最差 −1.37 pp） |
| 任一路径及混合 P95 | ≤ 20 ms | **FAIL**（混合 34.54、960 路径 35.36） | **FAIL**（混合 34.57、960 路径 34.72） |
| 满足 I 阶段七项 | 必需 | **FAIL** | **FAIL** |

960 路径 P95 实测 33.3–35.4 ms，为 20 ms 硬线的 1.6–1.8 倍。
另有未列入晋级条件的代价：**ID 切换在 MOT17-04 由 67 激增到 196–198（约 3 倍）**。
H5 相比 H10 无额外价值（延迟几乎相同、ID 切换更差）。

### 3.5 最终部署哪个版本

**板端当前部署 `d7d3dfc`**（`deploy_manifest.json` `git_commit=d7d3dfc…`、`git_dirty=false`）。
配置为：事件模拟 + `YOLO11n-640 FP16`（`R1_adapt_cap0`）+ `kalman` 追踪 +
触发决策 + 本地 `Qwen3.5-2B` 语义研判，**保留 `maxLength` 输出约束**。

本地仓库 HEAD 为 `e743373`，与板端仅差 `tools/recompute_p48_acceptance.py`
（复算脚本，不影响运行行为）。

**该版本未完成完整验收**：30 分钟 INTERRUPTED、2 小时 NOT_RUN、
独立盲测 BLOCKED、原速三轮未达标。**不得视为生产就绪版本。**

### 3.6 哪些结论仍需 C922 Pro 验证

- 全部真实摄像头采集结论（720p60 协商、曝光/对焦、丢帧、断流恢复）；
- 摄像头输入 FPS、全链路 FPS、网页显示 FPS 与各处丢帧的实机分列；
- 12 段真实场景视频采集与标注；
- 2 小时实机压测（**不能用回放替代**）；
- 真实 `warn` 样本（当前为 0，三分类能力无法验证）。

**C922 Pro 未到货，实机验收标 `BLOCKED_HW`，不拖延软件交付。**

---

## 四、遗留问题与下一步

| 编号 | 问题 | 状态 | 下一步 |
|---|---|---|---|
| L1 | 原速 30 FPS 整秒 ≥95% 门控未达标（三轮 73.579 / 84.950 / 80.602%） | **FAIL** | 需独立评审替代指标；不得擅自降低标准 |
| L2 | 30 分钟稳定性验收 | **INTERRUPTED** | 需在同一版本上重跑完整 1800 s；修复 `accept_p48.sh` 的 EXIT 清理（只清理本轮拥有的 PID，禁止通配 `pkill`） |
| L3 | 2 小时稳定性验收 | **NOT_RUN** | 需在同一版本上重跑完整 7200 s |
| L4 | 独立盲测集不足（30 条 < 100、0 条 warn、无人工复核） | **BLOCKED** | 需新增 ≥70 个独立事件（含 ≥30 条 warn）、覆盖反光/光照/遮挡/失衡、完成独立第二人复核 |
| L5 | 两小时无 JSON 解析终态失败目标 | **NOT_RUN** | 随 L3 一并验证 |
| L6 | 960 混合分辨率超 20 ms 硬线 | **已否决** | 保留 R1；800 导出按任务书不扩项 |
| L7 | C922 Pro 实机验收 | **BLOCKED_HW** | 硬件到货后另开独占批次 |
| L8 | 草稿 PR 未创建 | **BLOCKED（凭据）** | 本机无 `gh` CLI / GitHub token；需网页端用 compare 链接创建（base `feat/phase4-7-validation`，draft，不合并 main） |
| L9 | `src/event_sim.cpp` 存在 `INADDR_ANY` 监听 | **未修复** | 公网发布前需评估；写接口 Bearer 不足以证明视频与证据受保护 |
| L10 | `accept_p48.sh` EXIT 清理使用通配 `pkill` | **待修** | 改为只清理本轮 PID；本阶段不修改（避免引入新变更） |

---

## 五、证据索引

| 内容 | 路径 |
|---|---|
| 板端验收证据目录 | `~/EventCamera/results/phase4_8/20261218_205639_d7d3dfc/`（保留在 Jetson） |
| 阶段结果台账 | 同上 `stage_results.jsonl` |
| A1 等价性 | 同上 `a1/` |
| 60 秒短测 | 同上 `short_60s/` |
| 原速三轮 | 同上 `source_rep1/`、`source_rep2/`、`source_rep3/` |
| 30 分钟（中断） | 同上 `long_30m/`（`vision.log` 记录 1251.54 s / 66363 帧） |
| 本地实验资料 | `results/phase4_8/20261218_p48_11e94e1/` |
| B 调度复算 | `b_recompute/b_all_recomputed.json`（原始 trace 保留在 Jetson） |
| C 输出可靠性 | `c_vlm/{run1,run2,devpack,devpack_p46}/` |
| E 混合分辨率 | `e_mixed/{e_env.json,e_trials.csv,e_summary.json}` |
| F 摄像头准备 | `f_c922/{c922_prep_summary.json,scenarios.jsonl}` |
| G 金标准回归 | `g_gold/gold_regression_p48.json`（原始日志保留在 Jetson） |
| I 运行中快照 | `i_recompute_RUNNING_SNAPSHOT.json`（**运行中快照，非最终结果**；文件内已加 `_WARNING`） |
| 复算工具 | `tools/recompute_p48_acceptance.py`、`tools/acceptance_check.py`、`tools/gold_regression_p48.py` |
| 验收脚本 | `scripts/accept_p48.sh`、`scripts/accept_c922.sh` |
| 专项报告 | `docs/phase4-8-b-pacing.md`、`docs/phase4-8-c-vlm-output.md`、`docs/phase4-8-e-detection.md`、`docs/phase4-8-dataset-spec.md` |

**原始大日志、模型、引擎、可识别影像均未提交**，保留在 Jetson 并在上表记录可访问路径。
