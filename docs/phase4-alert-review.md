# EventCamera Phase 4：两小时压测告警、警告与 JSON 解析错误全量复核报告

> **审计数据源（只读）**：Jetson `~/EventCamera/results/phase3_5/20261217_p35_accept/soak_7200`（`run_id = soak_7200`，7200.48 s，272,839 帧，909 轮 300 帧循环回放，`YOLO11n-640` FP16 + `Qwen3.5-2B`）  
> **审计脚本与单测**：[benchmarks/audit_alerts.py](../benchmarks/audit_alerts.py)、[tests/test_alert_audit.py](../tests/test_alert_audit.py)  
> **结构化交付**：[alert_audit.csv](../results/phase4/20261217_p4/alert_audit.csv)、[trigger_reconciliation.json](../results/phase4/20261217_p4/trigger_reconciliation.json)、[frame_cross_loop_analysis.json](../results/phase4/20261217_p4/frame_cross_loop_analysis.json)

---

## 一、2377 条触发全链路对账与存证完整性

| 对账指标 | 实测数量 | 核验结论 |
|---|---:|---|
| `written`（触发写入总数） | **2,377** | 全量按 `(run_id, trigger_id)` 关联 |
| `vlm_succeeded`（研判成功） | **2,373** | `normal = 2,337`，`warn = 22`，`alert = 14` |
| `overwritten`（队列覆盖） | **2** | 精确替换对：`23 → 24`、`337 → 338` |
| `vlm_failed`（解析失败） | **2** | 精确失败 ID：`22`、`336` |
| `incomplete_at_exit`（退出未完成） | **0** | 四类终态互斥且完备（`partition_valid = true`） |
| 14 个 `alert` 三件套录像（MJPG/CSV/events） | **14 / 14 通过** | 逐帧校验 JPEG SOI/EOI、CSV 相对时间戳单调性、帧序号连续性与全部 zlib `.events` 极性平面解压 |
| 22 个 `warn` 抓拍图片 | **22 / 22 存在** | 全部抓拍文件存在且 SHA-256 可追溯 |

---

## 二、2 次 JSON 解析失败与 2 次覆盖的因果链定位

通过只读关联 `worker.log`、`run/trigger_accounting.jsonl` 与 `llama-server` 的 `model.log`，已 100% 定位两起失败及其连锁覆盖：

| 失败 ID | 源帧位置（循环） | `worker.log` 错误信息 | `model.log` 实测证据 | 端到端耗时 | 引发的连锁覆盖 |
|---:|---|---|---|---:|---|
| **22** | 源帧 51（第 8 轮） | `Unterminated string starting at: line 1 column 44 (char 43)` | `task 841 \| eval time = 5584.27 ms / 160 tokens`（精确触达 `max_tokens=160` 上限） | 6.14 s | 超过 3.0 s 冷却期，导致 `old_id = 23` 被 `replaced_by = 24` 覆盖 |
| **336** | 源帧 47（第 129 轮） | `Unterminated string starting at: line 1 column 44 (char 43)` | `task 13600 \| eval time = 6507.80 ms / 160 tokens`（精确触达 `max_tokens=160` 上限） | 7.06 s | 超过 3.0 s 冷却期，导致 `old_id = 337` 被 `replaced_by = 338` 覆盖 |

**因果结论**：
- 整个 2 小时运行中，`model.log` 里**恰好只有 2 次**生成触及 `160 tokens` 截断上限（`finish_reason = length`），与 `trigger_id = 22`、`336` 一一对应；HTTP 状态为 200（`http_non200_lines = []`），失败发生在 JSON 解析阶段（`"description"` 字段从第 43 字符开始生成过长/重复中文被 160 token 截断）。
- 正是这两次长达 6.14 s 与 7.06 s 的长尾生成，超过了 3.0 s 触发冷却周期，直接导致了 2 小时内**全部 2 次队列覆盖**（`23 → 24` 与 `337 → 338`）。
- 回归单测 [test_alert_audit.py](../tests/test_alert_audit.py) 已覆盖截断 JSON、非法 JSON、非法等级字段，确认失败记录绝不静默降级为 `normal`。

---

## 三、源帧 175、208、275 跨循环等级漂移根因分析

因该测试源为 300 帧无解码失败循环回放，按 `src_frame = ((frame_idx - 1) % 300) + 1` 映射并与 `trace.csv` 的 `loop_idx` 交叉核验：
- 14 次 `alert` 分布于 **10 个**源帧位置；22 次 `warn` 分布于 **9 个**源帧位置；并集共 **16 个**源帧位置（按 ≤5 帧邻近去重后归并为 13 个源帧区间，位置数量不等于独立现实事件数，严禁按循环频次外推每小时误报率）。
- 源帧 **175、208、275** 在不同循环中同时出现过 `normal`、`warn`、`alert` 三种等级，跨轮上下文对比如下：

| 源帧 | 2h 触发总次 | 等级分布 (`normal/warn/alert`) | 唯一四格图 SHA-256 数 | 唯一 Prompt 上下文哈希数 | `past_frames` | 典型非正常描述与根因定位 |
|---:|---:|---|---:|---:|---|---|
| **175** | 12 | `9 / 2 / 1` | **1**（完全同图） | **12**（每轮不同） | `[2]` | 同图（`dbb6fced2dfbaa8b`）在 9 轮判 `normal`，2 轮因速度差判 `warn`（"行人快速移动与缓慢移动对比"），1 轮（ID 1385）幻觉为 `alert`（"行人行走中有人倒地"）。 |
| **208** | 15 | `8 / 5 / 2` | **1**（完全同图） | **15**（每轮不同） | `[2]` | 同图（`c1ac55a8f24a6eda`）在 8 轮判 `normal`，5 轮连描述文案都与 `normal` 完全一致（"画面右下角有红色蓝色线条特效"）却判 `warn`，2 轮（ID 731/1008）幻觉为 `alert`（"有人倒地疑似危险"）。 |
| **275** | 21 | `11 / 9 / 1` | **2**（非正常 10 次全同图） | **21**（每轮不同） | `[2]` | 同图（`acdeb916299c10b0`）在 **11/21 轮**将右下角**红色负极性事件图**误读为 **"红色火焰状物体，疑似火情"**（9 次 `warn` + 1 次 `alert` ID 239 + 1 次 `normal` ID 122）。 |

**两类核心根因**：
1. **四格图右下角事件极性面板被 VLM 误读为真实物体**：在 22 次 `warn` 中，有 10 次将红色负极性像素团误认为"火焰/火情"，另有 10 次将红蓝事件图误认为"红色蓝色线条特效/光点闪烁/异常数据/轨迹异常"。
2. **完全相同输入图像下的 Prompt 文本漂移与小模型随机性**：源帧 175 与 208 跨轮输入四格图 SHA-256 **逐比特完全一致（`uniq_snaps = 1`）**，但每轮目标追踪 ID 递增及帧间隔微抖动导致 `dets` 像素速度字符串每轮唯一（`uniq_prompts = 12 / 15`），叠加 Qwen3.5-2B 在高 `dx/dy` 速度数字提示下的语义敏感性，产生"行人倒地"幻觉。

> **复核口径声明**：[alert_audit.csv](../results/phase4/20261217_p4/alert_audit.csv) 已保留全部 36 条非正常记录与 2 条失败记录的完整上下文；在缺少逐帧人工真值复核签字前，所有 `alert/warn` 均标记为 `待复核`，绝不预先直接宣称误报，亦绝不将 300 帧循环视频的触发频次外推为真实部署每小时误报数。
