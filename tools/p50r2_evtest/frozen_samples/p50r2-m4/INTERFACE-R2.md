# INTERFACE-R2.md ｜ Phase 5.0-R2 冻结接口（第一次交接）

> `schema_revision = p50r2`
> 发布方：MiniMax-M4（产品修复与联合验收）
> 消费方：DeepSeek-V4.1-Flash（解析器、反例、独立复算、一键预检）
> 基线：`feat/network-camera-v1` @ `2e70fd9`
> 状态：**已冻结**。字段、单位、状态、时钟、样例校验值由本文件与 `SHA256SUMS` 固定。
> 本文件不含任何密钥、凭据、Cookie、会话令牌、完整 IP 或内网地址。

本文件是 `INTERFACE-R1.md` 的**增量**，只覆盖 R2 本轮范围：数据关联、延迟采样落盘与复算、联合验收。
R1 未变更的条款继续有效。**R1 日志仅供回归，不得升级为通过。**

---

## 0. 本轮修复的两个缺陷（整改依据）

| 编号 | R1 缺陷 | 后果 | R2 处理 |
|---|---|---|---|
| **D1** | `/api/v1/test/e2e-import` 只写 `samples=len(samples)` | 逐帧值、误差、源帧序号、证据引用全部丢失；"20 个样本"无法核对 | 逐帧落盘为 `e2e_import_sample` 行 + 批次摘要 `e2e_import_batch` |
| **D2** | `client_seq` 仅在存在时校验 | 客户端可整列省略序号，仍被当作连续证据 | **每条客户端记录强制**，正整数、连续无缺号 |
| **D3** | 关联字段未逐类型强制 | 记录可能无法归属到连接与源帧 | 每种事件有明确必填集，缺一即整批拒绝 |

---

## 1. 关联键（每条记录必带）

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema_revision` | string | 固定 `"p50r2"` |
| `run_id` | string | `run_<16hex>`。不同 run 禁止拼接 |
| `candidate_sha` | string | 40 位 hex Git SHA |
| `scenario` | string | `real` \| `simulated`。**不得混报** |
| `gateway_clock_id` | string | `gwc_<16hex>`，网关进程启动时生成。**重启即变**，禁止跨重启拼接 |
| `terminal_id` | string | `T01`…`T99` 脱敏登记编号 |
| `connection_id` | string | `con_<16hex>`，服务端逐连接签发 |

**按完整键匹配，不得从其他文件补写缺失值。**
登记记录先于连接，按终端键校验；会话、网络证明、延迟导入再严格匹配 `connection_id`。
重连换新连接，网关重启换时钟实例。**多份冲突证明不得任选一条。**

**禁止记录**：会话令牌、Cookie、`Authorization`、流地址凭据、RTSP userinfo、完整客户端 IP。

---

## 2. 物理终端登记

同时核实：独立物理终端映射、登记方法、证明引用、有效期限。

- **会话号、IP、设备别名都不代表物理设备。**
- 相同证明文件被多端复用时，缺少可逐端区分的核验信息则 **BLOCKED**。
- 网络证明必须覆盖对应连接的合格观看区间。
- 实机缺原始证明或受限本地清单核验时**禁止 PASS**。
- **严禁将原始私密影像纳入 Git。**

登记记录（`logs/test_registry.jsonl`）：

```json
{"schema_revision":"p50r2","ts_unix":1797610000.0,"ts_mono":100.0,
 "event":"terminal_registered","run_id":"run_0a1b2c3d4e5f6071",
 "candidate_sha":"2e70fd9dd15edf838a6d3f020509da5d1ae48ebd","scenario":"simulated",
 "gateway_clock_id":"gwc_1122334455667788","terminal_id":"T01",
 "expected_kind":"desktop","expected_network":"lan",
 "verification_method":"operator_photo_and_serial",
 "verification_ref":"evidence/terminals/T01-verification.jpg",
 "verified_unix":1797609900.0,"verified_until_unix":1797620000.0,
 "registered_by":"admin1","counts_as_device":true}
```

| 字段 | 说明 |
|---|---|
| `verification_method` | `operator_photo_and_serial` \| `operator_attested` \| `none` |
| `verification_ref` | 证据引用；`none` 时为 `null` |
| `verified_unix` / `verified_until_unix` | 证明有效期；未核实为 `null` |
| `counts_as_device` | `verification_method != none` |

---

## 3. client_seq（**本轮收紧**）

**在同一连接内**，`client_first_display`、`playback_heartbeat`、`latency_sample`、
`client_event` **共用**从 1 开始的严格递增正整数 `client_seq`。

| 规则 | 处置 |
|---|---|
| 缺失（`null` 或字段不存在） | 整批拒绝 `400`，`client_seq_missing` |
| 布尔 / 浮点 / 字符串 | 整批拒绝 `400`，`bad_client_seq` |
| 0 或负数 | 整批拒绝 `400`，`bad_client_seq` |
| 回退或重复（`seq <= last`） | 整批拒绝 `400`，`client_seq_not_increasing` |
| **缺号**（`seq != last + 1`） | 整批拒绝 `400`，`client_seq_gap` |
| 首条不是 1 | 整批拒绝 `400` |

**按接收顺序校验，不排序掩盖乱序。**
缺号、重复、回退、整列缺失或批次丢失**不得形成连续合格证据**。

**不施加浏览器序号的对象**：服务器终态 `session_end`、管理员证明
`terminal_registered` / `network_evidence`、导入行 `e2e_import_*`。

需凭借**原始连接和源帧**定位到客户端显示记录。

---

## 4. 每种事件的必填字段

所有客户端记录另需 §1 全部关联键 + `event` + `ts_unix` + `ts_mono`（**网关**时钟）
+ `client_seq` + `source_frame_seq`。

| 事件 | 额外必填 |
|---|---|
| `client_first_display` | `client_request_start_mono_ms`、`client_first_display_mono_ms`、`first_display_latency_ms`、`visible`、`frame_fresh` |
| `playback_heartbeat` | `client_mono_ms`、`visible`、`frame_fresh`、`displayed_frames`、`stall_count`、`stall_ms` |
| `latency_sample` | `sample_index`、`client_display_mono_ms`、`visible`、`frame_fresh` |
| `client_event` | `client_mono_ms`、`kind` |

- `visible` 与 `frame_fresh` 在心跳中**必须是布尔值**。
- `source_frame_seq` 为**非负整数**，缺失即拒绝（`source_frame_seq_missing`）。
- 数值字段须非负、有限；`clock_offset_ms` 例外（偏移天然有符号）。
- `client_event.kind` ∈ `manual_refresh | stream_disconnect | stream_reconnect |
  network_change | visibility_change | decode_error | clock_resync`。

### 4.1 `proxy_first_frame`（仅排查）

网关收到上游首帧。**不参与判定**，不得顶替 `client_first_display`。

---

## 5. 离线端到端导入（**本轮重做**）

### 5.1 规则

- 仅 `admin` 可写。
- **整批预校验**，任一样本不合格则整批拒绝，**不写任何行**。
- 每个样本必须关联到**同一连接内真实显示的 `latency_sample`**；未知源帧拒绝（`409`）。
- 相同批号 + 相同内容重试**不增加计数**（返回 `duplicate`）；相同批号 + 不同内容**拒绝**（`409`）。
- 写入按批原子：先构造全部行再写，异常时不留可被误计的半批。
- **不能把采集后的导入时间当显示时间。**
- 只有样本总数、时钟不可比或仅代理延迟**均不能计入**。
- 模拟测试可用带时间码的合成源，但**声明和证据都必须标模拟**。

### 5.2 请求

`POST /api/v1/test/e2e-import`

```json
{"connection_id":"con_9f2c1a3b4d5e6f70","terminal_id":"T01",
 "batch_id":"imp_0a1b2c3d4e5f6071",
 "method":"same_screen_video",
 "evidence_ref":"evidence/e2e/T01-samescreen.mp4",
 "verified_unix":1797612000.0,
 "samples":[{"source_frame_seq":95740,"e2e_latency_ms":118.0,"e2e_error_ms":33.0,
             "frame_ref":"frame_000123","method":"same_screen_video"}]}
```

| 字段 | 校验 |
|---|---|
| `batch_id` | `imp_<16hex>` |
| `method` | `same_screen_video` \| `calibrated_clock` |
| `evidence_ref` | 非空字符串 |
| `samples` | 非空数组，≤500 条 |
| 每样本 `source_frame_seq` | 非负整数，且**该连接确实显示过** |
| 每样本 `e2e_latency_ms` / `e2e_error_ms` | 非负有限数 |
| 每样本 `frame_ref` | 非空，定位帧 |
| 批内 `source_frame_seq` | 不得重复 |

### 5.3 响应

| 状态码 | 含义 |
|---|---|
| `200` | `{"status":"accepted","batch_id":...,"samples":N,"digest":...}` |
| `208` | `{"status":"duplicate",...}` 相同批号相同内容，**不重复计数** |
| `400` / `409` / `413` | 拒绝，原始行与原因见 `logs/test_rejects.jsonl` |

### 5.4 落盘（`logs/test_e2e_import.jsonl`）

**逐帧行** `e2e_import_sample`——每样本一行，保留全部原始值：

```json
{"schema_revision":"p50r2","ts_unix":1797612010.0,"ts_mono":2010.0,
 "event":"e2e_import_sample","run_id":"run_0a1b2c3d4e5f6071",
 "candidate_sha":"2e70fd9dd15edf838a6d3f020509da5d1ae48ebd","scenario":"simulated",
 "gateway_clock_id":"gwc_1122334455667788","terminal_id":"T01",
 "connection_id":"con_9f2c1a3b4d5e6f70","batch_id":"imp_0a1b2c3d4e5f6071",
 "method":"same_screen_video","batch_method":"same_screen_video",
 "evidence_ref":"evidence/e2e/T01-samescreen.mp4",
 "source_frame_seq":95740,"e2e_latency_ms":118.0,"e2e_error_ms":33.0,
 "e2e_basis":"same_screen_import","frame_ref":"frame_000123",
 "operator":"admin1","verified_unix":1797612000.0,
 "batch_digest":"<sha256>","batch_size":20}
```

**批次摘要** `e2e_import_batch`：含 `batch_id`、`samples`、`batch_digest`、全部关联键。

`batch_digest` 是规范化样本数组的 SHA-256，供复核批内一致性与去重。

---

## 6. 延迟口径

两条测量路径：**`calibrated_clock`** 与 **`same_screen_import`**。

- 运行前**固定每端采用哪一路**，保留两份原始记录，**禁止覆盖或选更快值**。
- **同源帧只计一次。**
- `proxy_latency_ms` 只由网关同进程同时钟计算，**不得顶替端到端值**。
- `e2e_latency_ms` 非空时必须同时有 `e2e_basis` 与 `e2e_error_ms`。
- 无可比源时钟时 `e2e_latency_ms` **留空**（`null`），不得填 0。
- **禁止跨机器或跨进程相减单调时钟。**

**P95**：每端线性插值，索引 `(n−1)×0.95`，毫秒比较，**不先取整**。
分别对 `max(0, 值−误差)`、`值`、`值+误差` 求 P95：
**上界达标才通过，下界超标失败，区间跨线 BLOCKED。**

门槛：电脑 ≤2000 ms、蜂窝手机 ≤5000 ms、首帧 ≤8000 ms。

---

## 7. 时间字段

所有时间字段标明单位与时钟：

| 后缀 | 时钟 | 单位 |
|---|---|---|
| `_unix` | 墙钟 | 秒 |
| `_mono` | 单调 | 秒 |
| `_ms` | 单调派生 | 毫秒 |

三端连续区间用**同一网关单调时钟**并复核客户端连续性。
**禁止跨机器相减单调时钟。**

---

## 8. 判定状态

`PASS | FAIL | BLOCKED | INTERRUPTED | NOT_RUN`，另列 `algorithm_verdict`。

- 已知违规 → `FAIL`
- 证据不足 → `BLOCKED`
- 未执行、中断 → 单列
- **模拟即使算法通过，实机 A2 仍为 BLOCKED**
- 出现关键数据缺失**不得默认为合格**

---

## 9. 联合验收同一标准

- 固定两台不同电脑和一部手机：电脑 `lan`/`wifi`，手机 `cellular`。
  正式实机需确认手机关闭 Wi-Fi。**模拟时仅使用三个不同的逻辑终端，严禁称为三台实机。**
- 心跳约 1 秒一次，**相邻证据间隔 ≤3 秒**。
- 逐端要求：页面可见、源帧和显示计数确实前进。
- 断流、冻结、手动刷新、切网、重新连接或超限缺口**切断区间**。
- 三端取交集**最长连续段 ≥1800 秒**，**禁止相加**，**禁止人工刷新**；声明时长只做交叉检查。
- 必须有首帧、终态、实际显示 FPS、卡顿次数及持续时间。
- 每端首次新帧解码并提交显示 ≤8 秒；合格窗口内每端 **≥20 个不同源帧**的有效延迟样本。

**两套算法一致性**：用同一份原始日志跑正式 CLI 和独立复算，设备数、有效帧集合、
排除原因与结论一致；**重叠时长差 ≤0.001 秒，P95 差 ≤1 ms**；阈值两侧结论不得因容差改变。
正例必须可通过算法，所有反例必须按预期原因拦截。

---

## 10. 最小样例

| 文件 | 内容 |
|---|---|
| `samples/r2_success_import.jsonl` | 真实网关生成：一次成功逐帧导入 |
| `samples/r2_reject_wrong_connection.jsonl` | 真实网关生成：错误连接拒绝 |
| `samples/r2_reject_missing_seq.jsonl` | 真实网关生成：缺序号拒绝 |

**必须经真实网关代码生成，不得手写成功日志。短例只验格式。**

`SHA256SUMS` 覆盖本文件与三个样例。哈希不一致时以本文件为准，
通过本地交接说明处理，**不得静默更改约定**。

---

## 11. 与 R1 的兼容

- R1 记录（`schema_revision = p50r1`）**可读但不得升级为通过**。
- 判定只采用 `p50r2` 记录。
- R1 的 `client_seq` 可选规则**已废止**；p50r2 记录必须满足 §3。

---

## 12. 变更规则

破坏性变更必须递增 `schema_revision` 并在 `p50r2-m4/` 放置 `INTERFACE-R2-CHANGE.md`。
不得静默修改字段语义、单位或状态取值。
