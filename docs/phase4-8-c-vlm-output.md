# Phase 4.8 C ｜ 语义研判输出可靠性报告

复算入口：`benchmarks/evaluate_p48_vlm_output.py`（第一轮）、`benchmarks/evaluate_p48_vlm_output_r2.py`（第二轮）、
`benchmarks/evaluate_p48_devpack.py`（40 条开发集）
证据：`results/phase4_8/20261218_p48_11e94e1/c_vlm/{run1,run2,devpack,devpack_p46}/`
失败样本：`results/phase4_8/20261218_p48_11e94e1/c_failcase/`
模型：`models/vlm/Qwen3.5-2B-Q4_K_M.gguf`，`llama-server` 1.1.1-dev（commit `08c00f2`），
`--reasoning-budget 0`、`-c 1024`、`--parallel 1`、`-ngl 99`，`temperature=0`

## 1. 失败样本提取与重建（C.1）

| 项 | rep2 触发 41 | a3_long_2h 触发 355 |
|---|---|---|
| 原始快照 | `rep2/logs/snapshots/trig_..._41.jpg` | `a3_long_2h/logs/snapshots/trig_..._355.jpg` |
| 快照 SHA-256 | `ce9f2784fb0f46a0…` | `ce9f2784fb0f46a0…` |
| 端到端耗时 | 7.241 s | 7.053 s |
| HTTP 往返 | 7191.55 ms | 7023.45 ms |
| 载荷字节 | 62903 | 62903 |
| 活动度 | 5.42% | 5.42% |
| 检测上下文 | 7 个 person（`#632/#625/#626/#630/#636/#633/#628`） | 7 个 person（`#9784/#9777/#9778/#9782/#9788/#9785/#9780`） |
| 历史帧数 | 2 | 2 |

**两个"不同案例"的快照 SHA-256 完全相同**，检测上下文结构一致（仅 track_id 不同，
速度向量逐一对应）。原因是两轮压测使用同一份 `real_person_720p` 300 帧循环回放，
触发 41 与触发 355 落在同一帧画面。

**因此本阶段实际只有 1 个可恢复的困难样本，而非 2 个独立样本。**
这不改变修复结论，但样本量结论必须按 1 个计。两份原始 alerts.jsonl 与快照均已按哈希去重保留。

**重建能力：完整。** 原始请求的图像字节、检测上下文字符串、历史帧数、
`max_tokens=160`、`temperature=0`、系统提示词全部可从快照与 alerts.jsonl 重建，
无需近似复现。

## 2. 根因确认（C.1）

第一轮实验（2 案例 × 6 候选 × 10 次）显示：

| 候选 | 有效率 | finish_reason | 生成 token |
|---|---|---|---|
| `current_160`（现实现，OpenAI 包装 json_schema） | **0/10** | `length` ×10 | 160 |
| `jsonschema_160` | **0/10** | `length` ×10 | 160 |
| `jsonschema_224` | **0/10** | `length` ×10 | 224 |
| `jsonschema_256` | **0/10** | `length` ×10 | 256 |
| `grammar_160` | 0/10 | HTTP 500 | — |
| `grammar_256` | 0/10 | HTTP 500 | — |

原始返回（`current_160`）：

```json
{"target":"目标","action":"移动","description":"商场内人员走动、奔跑、跳跃、倒地、碰撞、火情、
运动器材、速度变化、轨迹变化、运动器材、人员倒地、碰撞、火情、运动器材、速度变化、轨迹变化、…
```

**根因不是 token 预算不足，而是模型在自由长度的 `description` 字符串内陷入重复循环。**

关键证据：

1. **schema 确实生效**：字段名与顺序完全正确（`target` → `action` → `description` → `level`），
   说明服务端确实按 schema 约束生成。
2. **约束探针证实 schema 被执行**：`constraint_probe` 用一个额外必填常量字段
   `probe: "P48_SCHEMA_ENFORCED"` 探测，模型输出中不含该字段且直接陷入重复 —
   这与"schema 约束生效但字符串长度无界"一致。
3. **提高 max_tokens 无效**：160 → 224 → 256 全部 `finish_reason=length`，
   重复循环填满任何预算。生成 token 数精确等于上限。
4. **顶层 GBNF 在本服务端不可用**：`grammar` 载荷返回
   `HTTP 500 "got exception: Unexpected empty grammar stack after accepting piece: G (38)"`，
   精简版 GBNF（去掉可选空白规则）同样 500。**该模式已从 `vlm_worker.py` 移除。**

## 3. 第二轮单变量候选（C.2）

固定模型、图像、提示词、温度、上下文与 `--reasoning-budget 0`，每个候选只改一个因素：

| 候选 | 改动 | rep2_id41 有效 | long2h_id355 有效 | finish | token | P50 延迟 |
|---|---|---|---|---|---|---|
| `baseline_160` | 对照（无改动） | 0/10 | 0/10 | `length` | 160 | 6077 / 5924 ms |
| `maxlen_160` | schema 每字段加 `maxLength` | **10/10** | **10/10** | `stop` | 36 / 35 | 2219 / 1925 ms |
| `maxlen_256` | 同上 + 256 token | **10/10** | **10/10** | `stop` | 36 / 35 | 2224 / 1924 ms |
| `repeat_160` | `repeat_penalty=1.15` | **10/10** | **10/10** | `stop` | 30 / 30 | 2164 / 2153 ms |
| `dry_160` | `dry_multiplier=0.8` | **10/10** | **10/10** | `stop` | 47 / 65 | 3536 / 3960 ms |
| `maxlen_repeat_160` | maxLength + repeat_penalty | **10/10** | **10/10** | `stop` | 30 / 30 | 2114 / 2082 ms |
| `gbnf_nows_160` | 精简 GBNF | 0/10 | 0/10 | HTTP 500 | — | 186 / 180 ms |

**困难样本 10/10 首次输出有效的候选：maxlen_160、maxlen_256、repeat_160、dry_160、maxlen_repeat_160。**

### 3.1 输出内容质量对比

| 候选 | 实际输出 |
|---|---|
| `baseline_160` | 重复循环，JSON 字符串未闭合 |
| `maxlen_160` | `{"target":"目标","action":"移动","description":"商场内人员走动、奔跑、跳跃、倒地、碰撞、火情、火","level":"alert"}` |
| `repeat_160` | `{"target":"目标","action":"移动","description":"商场内人员走动、奔跑，有人倒地疑似危险","level":"alert"}` |
| `dry_160` | 描述退化为复述系统提示词，且 long2h 案例等级翻转为 `normal` |

`maxlen_160` 的描述在长度边界处被硬截断（以"火"结尾），语义不完整；
`repeat_160` 的描述自然完整；`dry_160` 出现等级翻转，**排除**。

## 4. 40 条开发集验证（C.2 / D 选型前置）

用 `benchmarks/evaluate_p47_vlm_prompt_ctrl.py` 的 `P4_MODE_A` 用户提示词。
为与 4.7 基线可比，分别用 `p46`（4.6/4.7 对照系统提示词）与 `worker`（现网系统提示词）各跑一次。

### 4.1 `p46` 系统提示词（与 4.7 基线同条件）

| 候选 | 有效输出 | 严格 alert 召回 | 含 warn 召回 | normal 误报 | 宏 F1 | P95 延迟 |
|---|---|---|---|---|---|---|
| `baseline_160` | 40/40 | **9/15 (60.0%)** | **12/15 (80.0%)** | **8/25 (32.0%)** | 0.6992 | 2420 ms |
| `maxlen_160` | 40/40 | **11/15 (73.3%)** | 12/15 (80.0%) | 8/25 (32.0%) | **0.7571** | 2212 ms |
| `repeat_160` | 40/40 | 2/15 (13.3%) | 9/15 (60.0%) | 4/25 (16.0%) | 0.5038 | 3126 ms |
| `maxlen_repeat_160` | 40/40 | 3/15 (20.0%) | 10/15 (66.7%) | 7/25 (28.0%) | 0.5250 | 2679 ms |

**`baseline_160` 精确复现 4.7 的 `9/15`、`12/15`、`8/25`**，证明本实验条件与 4.7 一致。

### 4.2 `worker` 系统提示词（现网提示词）

| 候选 | 有效输出 | 严格 alert 召回 | normal 误报 |
|---|---|---|---|
| `baseline_160` | 40/40 | 0/15 | 0/25 |
| `maxlen_160` | 40/40 | 0/15 | 0/25 |
| `repeat_160` | 40/40 | 3/15 | 3/25 |
| `maxlen_repeat_160` | 40/40 | 3/15 | 3/25 |

现网 `worker` 提示词在该开发集上把全部样本判为 `normal`（严格召回 0），
说明**现网系统提示词与 4.7 的 `p46` 对照提示词不等价**，两者不可混用比较。

## 5. 候选选型

| 候选 | 困难样本 | 严格召回 | 误报 | 判定 |
|---|---|---|---|---|
| `maxlen_160` | 10/10 | 73.3%（↑13.3pp） | 32.0%（不变） | **选用** |
| `repeat_160` | 10/10 | 13.3%（↓46.7pp） | 16.0% | 淘汰：召回崩塌 |
| `maxlen_repeat_160` | 10/10 | 20.0%（↓40pp） | 28.0% | 淘汰 |
| `dry_160` | 10/10 | — | — | 淘汰：等级翻转 |
| `gbnf_nows_160` | 0/10 | — | — | 淘汰：服务端 HTTP 500 |

**选定 `maxlen_160`：JSON Schema 每字段加 `maxLength`（target/action 8、description 24），
`max_tokens` 保持 160。**

选型理由：

1. 困难样本 10/10 首次输出有效，`finish_reason` 由 `length` 变为 `stop`。
2. 在 40 条开发集上**严格 alert 召回由 9/15 提升到 11/15，误报保持 8/25 不变**，
   宏 F1 由 0.6992 提升到 0.7571 —— 不劣于同批基线。
3. 延迟 P95 由 2420 ms 降至 2212 ms（生成 token 由 160 降到 36）。
4. 纯 schema 层约束，不改动采样器，不引入等级翻转风险。

**局限（如实记录）：** `maxlen_160` 的 `description` 在长度边界被硬截断，
语义可能不完整；`repeat_160` 描述更自然但召回崩塌。两者不可兼得时优先保证
输出有效与分类不劣化。

## 6. 落地实现

`src/vlm_worker.py`：

- 新增 `ALERT_SCHEMA_MAXLEN`（每字段 `maxLength`），`--response-mode` 默认改为 `maxlen`；
- 移除 `grammar` 模式（服务端 HTTP 500，已由测试锁定不可选）；
- `max_tokens` 默认由 256 回到 **160**（256 无额外收益且增加截断风险）；
- 保留 `current` / `jsonschema` 两种旧模式供对照回放。

`scripts/soak.py`：新增 `--vlm-response-mode`（默认 `maxlen`）与 `--vlm-max-attempts`（默认 2），
并写入 `runtime_manifest.json`。

## 7. 重试与记账（C.3）

`src/vlm_worker.py` 已实现：

- 最多一次有界重试：首试 `--timeout`（默认 30 s），重试 `--retry-timeout`（默认 4 s）；
- 重试沿用同一 `trigger_id`，使用独立 `attempt_id`（1 / 2）；
- 记账阶段：`http_sent` → `attempt_failed` → `retry_scheduled` → `http_sent` →
  `vlm_succeeded` / `vlm_failed`；
- 失败**绝不**被当作正常：JSON 解析失败产出 `level="error"` 告警；
- 原始响应的 `finish_reason`、`completion_tokens`、响应 SHA-256 写入 `attempt_log`。

统计口径（`benchmarks/trigger_reconcile.py` 与 `tools/acceptance_check.py` 均已支持）：
首试成功数、重试恢复数、最终失败数、覆盖数、HTTP 请求数、重复阶段记账数。

**同一 `(run_id, trigger_id, stage, attempt_id)` 重复出现会被计为 `duplicate_stage_attempt`
并使 `partition_valid=false`，不会被重复写入与缺失写入相互抵消。**

## 8. 新增测试（C.3）

`tests/test_p48_vlm_output.py` 共 17 项，全部通过：

| 类别 | 用例数 |
|---|---|
| 截断 JSON | 1 |
| 空响应 | 1 |
| 非法枚举 | 1 |
| 缺失/多余字段 | 1 |
| 空字符串字段 | 1 |
| 非字符串字段 | 1 |
| 合法输出 | 1 |
| maxLength 约束覆盖每个字符串字段 | 1 |
| 默认模式为 maxlen | 1 |
| 旧模式仍可用 | 1 |
| grammar 模式不可选 | 1 |
| 超长值解析行为 | 1 |
| attempt_id 仅在给出时记录 | 1 |
| 重试耗尽只产生一个终态 | 1 |
| 重试恢复只产生一个成功终态 | 1 |
| HTTP 错误与解析错误可区分 | 1 |
| detail 长度有界 | 1 |

## 9. 目标达成情况

| 目标 | 要求 | 实测 | 判定 |
|---|---|---|---|
| 候选各困难样本首次输出有效 | 10/10 | `maxlen_160` 10/10 | **PASS** |
| 原 40 条开发集有效输出 | 40/40 | 40/40 | **PASS** |
| 两小时无 JSON 解析终态失败 | 0 | 待 I 阶段 `long_2h` 验证 | **NOT_RUN** |
| 研判 P95 ≤ 3 s | ≤3 s | 开发集 2.212 s | **PASS**（待 I 阶段确认） |
| 输出有效与分类准确分开判定 | 必需 | 已分开统计 | **PASS** |

**注意：** 由于两个失败案例实为同一画面（第 1 节），"候选各困难样本 10/10"
实际只有 1 个独立困难样本。**复现证据不足以宣称"两个独立失败案例均已修复"，
只能宣称"该失败模式在唯一可恢复样本上 10/10 修复，且在 40 条开发集上 40/40 有效"。**
