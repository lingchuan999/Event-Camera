# 字段映射（INTERFACE-R2 `schema_revision=p50r2` → evtest）

- 冻结来源：`../p50r2-m4/INTERFACE-R2.md`
- 冻结哈希：`ab02cbe2d6b5c475a630f22f3fd7f1aae4fbcb71b113a4977665a3f189e7a0c3`
- 冻结样例（已复制并校验）：`frozen_samples/p50r2-m4/`（4 个 JSONL + INTERFACE + SHA256SUMS）
- 机器可读：`contract/interface_contract.json` → `interface_r2` / `p50r2` / `log_files`
- 解析实现：`evtest/a2_ingest.py`；归一化：`evtest/a2.py`；独立复算：`evtest/independent.py`（不引用主模块）

> 判定只采用 `schema_revision == "p50r2"`；p50r1/旧日志可读但不得升级为通过。

## 1. 关联键（每条记录必带，按完整键匹配；缺失不补写）

| 字段 | 说明 | 缺失处置 |
|---|---|---|
| `schema_revision` | 固定 `p50r2` | 旧格式 → `A2.schema_revision=BLOCKED` |
| `run_id` | `run_<16hex>` | 缺失 → `A2.association_fields=BLOCKED`；不匹配 → 记录排除且 `A2.provenance=FAIL` |
| `candidate_sha` | 40 位小写 hex | 同上（按 40 位精确比较） |
| `scenario` | `real` \| `simulated` | 同上 |
| `gateway_clock_id` | `gwc_<16hex>`，重启即变 | 同上；同设备多值 → `A2.clock_instance=FAIL` |
| `terminal_id` | `T01`…`T99` | 缺失 → 不入判定；未登记 → `A2.device_identity=FAIL` |
| `connection_id` | `con_<16hex>` | 缺失 → 不入判定；同连接多终端 → `A2.device_identity=FAIL` |

## 2. 运行清单（run manifest）

冻结契约未定义日志文件；本工具按「操作方冻结的运行清单」处理，来源优先级：

1. 证据根 `run_manifest.json`（或 `run_manifest.jsonl`，event=`run_manifest`）；
2. `--declared` JSON 中同时具备 `run_id`、`candidate_sha`、`scenario`、
   `gateway_clock_id`、`terminals`（可含 `latency_path`、`schema_revision`）时视为清单。

字段：

| 字段 | 说明 |
|---|---|
| `schema_revision` | 必须 `p50r2` |
| `run_id` / `candidate_sha` / `scenario` / `gateway_clock_id` | 本轮完整关联键；所有记录/登记/网络/导入按此匹配 |
| `terminals` | 固定 3 个终端编号（`T01`…`T03`） |
| `latency_path` | 每端固定延迟路径：`calibrated_clock` \| `same_screen_import`（运行前固定，禁止覆盖/选更快值） |

清单缺失 → `A2.run_manifest=BLOCKED`；与 `declared` 冲突 → `FAIL`。

## 3. 客户端会话 `logs/client_sessions.jsonl` → `Rec`

### 3.1 公共必填（§3/§4）

`event`、§1 关联键、`ts_unix`、`ts_mono`（网关时钟，秒）、`client_seq`、
`source_frame_seq`；客户端四类事件共享 `client_seq`。

**`client_seq` 严格性**（`a2_ingest._rec_from_row` + `a2.validate_client_sequences`）：

| 输入 | 解析 / 判定 |
|---|---|
| 缺失或 `null` | `client_seq_state=missing`；整列缺失 → `BLOCKED`；单条缺失 → `FAIL` |
| `true/false`、`5.0`、`"5"` | `bad_type:*` + `type_errors` → `A2.<T>.client_seq=FAIL`、`A2.data_quality=FAIL` |
| `0`/负数 | `client_seq_not_positive` → `FAIL` |
| 重复/回退 | `client_seq_duplicate_or_regress` → `FAIL` |
| 跳号 / 首条非 1 | `client_seq_gap_or_start` → `FAIL` |
| 跨事件类型重复（心跳/样本/事件混用序号） | 同连接统一校验 → `FAIL` |
| 新连接从 1 开始 | 合法（按连接分组校验） |

按**文件/接收顺序**校验，不排序掩盖乱序；违规点写入 `issue_lines`，
覆盖区间在违规处切断（`covers 条件` 见 §5）。

### 3.2 各事件额外必填（`A2.<T>.required_fields`）

| 事件 | 额外必填 |
|---|---|
| `client_first_display` | `client_request_start_mono_ms`、`client_first_display_mono_ms`、`first_display_latency_ms`、`visible`(bool)、`frame_fresh`(bool) |
| `playback_heartbeat` | `client_mono_ms`、`visible`(bool)、`frame_fresh`(bool)、`displayed_frames`、`stall_count`、`stall_ms` |
| `latency_sample` | `sample_index`、`client_display_mono_ms`、`visible`(bool)、`frame_fresh`(bool) |
| `client_event` | `client_mono_ms`、`kind`（7 种） |
| `session_end`（服务器终态） | 不要求 `client_seq`；`reason`、`displayed_frames`、`stall_count`、`stall_ms`、`duration_client_mono_ms` |
| `proxy_first_frame` | 仅排查，不参与判定 |

`visible`/`frame_fresh` 必须是布尔值；`source_frame_seq` 非负整数；数值非负有限
（`clock_offset_ms` 可有符号）。

## 4. 登记 / 网络 / 离线导入

### 4.1 `logs/test_registry.jsonl` → `RegistryEntry`

`event=terminal_registered`；`terminal_id`、`expected_kind`（desktop/mobile）、
`expected_network`、`verification_method`（`operator_photo_and_serial` 或
`operator_attested` 才计入；`none` 不计）、`verification_ref`、
`verified_unix`、可选 `verified_until_unix`、`counts_as_device`（缺省按 method）。
另需 §1 关联键与 `ts_unix`/`ts_mono`。

校验：登记关联键须匹配清单；同一 `verification_ref` 被多个终端复用 → `BLOCKED`；
`verified_unix` 晚于该端最早 `ts_unix` → `FAIL`；`verified_until_unix` 过期 → `FAIL`；
已核实设备须为 2 desktop + 1 mobile；登记终端须与清单 `terminals` 一致。

### 4.2 `logs/test_network_evidence.jsonl` → `NetworkEvidence`

`event=network_evidence`；`terminal_id`、`connection_id`、`network_kind`、
`method`（仅 `operator_photo` / `gateway_ip_observation` 可单独成立；
`client_self_report` 不可）、`evidence_ref`、`verified_from_unix`、
`verified_to_unix` + §1 关联键。

校验：
- 与清单或连接归属不匹配（跨批次/跨连接/跨终端引用）→ `FAIL`；
- 必须有与**合格窗口对应 connection_id** 的证明，且有效期覆盖该连接合格区间
  （区间 ± 该连接 `median(ts_unix - ts_mono)` 偏移换算到墙钟）→ 否则 `FAIL`；
- 同一连接覆盖区间的多份证明 `network_kind` 不一致 → `BLOCKED`（不得任选一条）；
- 手机心跳出现 wifi/lan → `FAIL`，未出现 cellular/unknown → `BLOCKED`；
- 电脑不强制独立证明（心跳 `lan/wifi` 即可），unknown → `BLOCKED`。

### 4.3 `logs/test_e2e_import.jsonl` → `ImportRow`

事件：`e2e_import_sample`（逐帧，参与判定）；`e2e_import_batch`（批次摘要，不参与逐帧）。

| 字段 | 用途 |
|---|---|
| `batch_id` | 批号；幂等重试同批同内容只计一次，同批不同内容 → `conflict` 整批隔离 |
| `method` | `same_screen_video` 等（`IMPORT_METHODS`） |
| `evidence_ref` / `frame_ref` | 证据引用 / 定位帧（缺失不计） |
| `source_frame_seq` | 源帧序号，须绑定到**同连接已显示的 `latency_sample`** |
| `e2e_latency_ms` / `e2e_error_ms` | 逐帧值与误差（缺失/负数/非有限不计） |
| `e2e_basis` | 若存在须为 `same_screen_import` |
| `batch_size`（别名 `batch_total`） | 批次样本总数；与唯一帧数不等 → `incomplete_batch` |
| `batch_digest` | 同批摘要一致才视为可重复；不一致 → `conflict` |
| `batch_complete`（可选） | `false` → 不完整 |

不计入的原因（`detail.latency.<T>.import.reasons`）：
`summary` 行不算样本（另计 `summary_rows`）、`invalid_method`、`invalid_e2e_basis`、
`missing_evidence_ref`、`missing_frame_ref`、`missing_or_invalid_value`、
`missing_error_basis`、`no_display_record`、`display_outside_window`、
`display_not_valid`、`display_not_in_qualified_connection`、`conflict_batch`、
`incomplete_batch`、`conflicting_frame_value` 等。

## 5. 覆盖区间与交集

心跳相邻对 `h_i → h_{i+1}` 覆盖该区间当且仅当：同 `connection_id`；
`ts_mono` 严格递增且间隔 ≤ 3.0 s；`client_seq` 递增且区间内无序号违规；
`source_frame_seq` 前进；`displayed_frames` 前进；两端 `visible=true` 且
`frame_fresh=true`；`network_kind` 相同；区间内无 `manual_refresh` /
`stream_disconnect` / `stream_reconnect` / `network_change` /
`visibility_change` / `decode_error` / `clock_resync` 事件。
无 `session_end` 的连接不计入。三端各取一条连续区间（同一连接）求交取最长 →
`A2.overlap`；要求 ≥ 1800 s，**不相加**。声明 `multi_client_overlap_s` 仅核对
（矛盾 → `A2.declared_overlap=FAIL`）。

## 6. 延迟与门槛

- 路径由清单 `latency_path[T]` 固定：
  - `calibrated_clock`：用 `latency_sample.e2e_latency_ms`（`e2e_basis=calibrated_clock`，
    需 `e2e_error_ms`，`visible`/`frame_fresh=true`，合格窗口内，同目标连接，唯一源帧）；
  - `same_screen_import`：用逐帧导入绑定后的值；自动样本即使更快/更慢也不计分
    （两路原始记录都保留在 `detail.latency.<T>.auto/.import`）。
- 每端 ≥ 20 个不同源帧有效样本。
- P95：线性插值 `(n−1)×0.95`，先不取整；对 `max(0,v−e)`、`v`、`v+e` 分别求 P95；
  上界 ≤ 门槛 → PASS，下界 > 门槛 → FAIL，否则 BLOCKED。
  门槛：desktop ≤ 2000 ms、cellular ≤ 5000 ms；首帧 `first_display_latency_ms ≤ 8000 ms`。

## 7. 判定状态

- 内部状态：`PASS / FAIL / BLOCKED / NOT_RUN / INTERRUPTED`（另有 `algorithm_verdict`）。
- 正式 A2 `status` 仅在 `--environment real` **且** 清单/记录 `scenario=real` 时为
  `PASS`；模拟即使算法 PASS 仍为 `BLOCKED`。
- `declared` 仅可提供清单字段（完整时）与 `multi_client_overlap_s`；只改标签不能升级。

## 8. 字段名别名（便于兼容与平滑迁移）

`a2_ingest.IMPORT_FIELD_ALIASES` 支持 `batch_id`/`import_batch_id`、
`batch_size`/`batch_total`、`method`/`batch_method`、`e2e_error_ms`/`error_ms` 等别名；
主字段以 INTERFACE-R2 冻结名为准（样例中为 `batch_id`、`batch_size`、`e2e_basis`、
`batch_digest`、`batch_method`）。
