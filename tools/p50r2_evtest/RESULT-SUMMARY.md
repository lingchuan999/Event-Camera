# Phase 5.0-R2 结果摘要（DeepSeek-V4.1-Flash）

> 本文件是软件验收与工具自测摘要，**不是实机上线通过证明**。
> 真实三端（两台电脑 + 一部手机）与蜂窝网络尚未接入，实机 A2 为 **NOT_RUN/BLOCKED**。
> 所有夹具均为虚拟时间合成数据，`repro/*` 中的 `positive_real` 仅验证判定算法路径，
> **永久标注模拟来源**，不得当作真实设备通过。

## 1. 契约与哈希

| 项 | 值 |
|---|---|
| 冻结契约 | `../p50r2-m4/INTERFACE-R2.md`，`schema_revision=p50r2` |
| 契约 SHA-256 | `ab02cbe2d6b5c475a630f22f3fd7f1aae4fbcb71b113a4977665a3f189e7a0c3` |
| 冻结样例校验 | 5 项 `sha256sum -c SHA256SUMS` 全部成功（副本在 `frozen_samples/p50r2-m4/`） |
| 契约哈希核对 | 预检实测 `interface_r2.match = true`（读取真实 `INTERFACE-R2.md` 计算） |
| 基线仓库 | `feat/network-camera-v1`；读取时 HEAD `2e70fd9`（未由本包改动） |
| 工具版本 | `evtest 1.2.0-r2`（仅 Python 标准库） |

## 2. 测试统计（基线 → 增量 → 最终）

| 模块 | 项数 | 说明 |
|---|---|---|
| `test_numstat.py` | 15 | 原 R0 |
| `test_verdict.py` | 30 | 原 R0 |
| `test_analysis.py` | 60 | 原 R0 |
| `test_authz.py` | 34 | 原 R0 |
| `test_contract_loaders.py` | 46 | 原 R0 |
| `test_p50.py` | 41 | 原 R0 |
| **原基线小计** | **226** | 全部保留 |
| `test_a2_r1.py` | 60 | R1 的 13 类（fixtures 迁至 p50r2，断言不变） |
| **R1 小计** | **286** | 与新引擎一起通过 |
| `test_a2_r2.py` | 63 | **R2 新增 A–J 矩阵**（见 §3） |
| `test_independent.py` | 15 | **R2 新增** 独立复算隔离/手算/P95 边界/预检退出码 |
| **最终合计** | **364** | **0 失败 / 0 错误 / 0 跳过**（约 79 s） |

单元测试入口：`python3 -B -m unittest discover -s tests -t .`

### 一键自测（`bash run_selftest.sh` → `python3 -B -m evtest selftest --out out`）

| 项 | 结果 |
|---|---|
| 单测 | 364 项通过，0 失败 0 跳过 |
| Phase 4.8 夹具 | **9/9** 符合预期 |
| Phase 5.0 旧（v1）夹具 | **5/5** 符合预期（legacy 判定：A2 必须非 PASS；基线非 A2 项无失败） |
| 故障注入 | 基线无失败，**7/7 反例全部判非 PASS** |
| `SELFTEST_OK` | `true`，退出码 0 |

## 3. D4 必测矩阵（A–J）覆盖

| 组 | 覆盖变体（`tests/test_a2_r2.py`） | 预期/实测 |
|---|---|---|
| A 运行关联 | registry / network / import 各改 `run_id`、`candidate_sha`、`scenario`、`gateway_clock_id`；各字段缺失；会话记录改四字段与缺字段 | 全非 PASS，对应 `device_registry/network/latency_samples/provenance/association_fields` ✅ |
| B 连接归属 | 同终端第二连接的证明；错误终端；错误连接；有效期只覆盖部分窗口；缺失证明；重连切网；冲突网络类型 | 全非 PASS（`A2.T03.network` FAIL/儿 BLOCKED、overlap<1800）✅ |
| C 序号 | 整列缺失、单条缺失、null、0、负、bool、float、str、重复、回退、跳号、跨事件重复；新连接从 1 合法 | 违规 `A2.<T>.client_seq` FAIL/BLOCKED + `data_quality` FAIL；新连接从 1 PASS ✅ |
| D 身份 | 同设备多次登录不增设备；仅手机；无独立证明（method=none）；同图三端复用；三台电脑无手机 | 前两者可参与/其余 BLOCKED 或 FAIL ✅ |
| E 导入 | 完整逐帧生效（P95 来自导入值）；仅数量（batch 摘要）；截断（batch_size 不符）；无误差；无定位帧；冲突批次；未显示帧；缺连接；缺值 | 仅完整正例 PASS，其余全非 PASS 且原因对应 ✅ |
| F 双来源 | 自动路径忽略更快的导入值；导入路径忽略更快的自动值；导入行顺序无关；同批重试只计一次 | 采用固定路径值；顺序/重复不影响帧集合与 P95 ✅ |
| G 采样与时长 | 19/20 帧；1799.999/1800/1800.001；心跳间隔 3.0s 合法 / 3.001s 切断；首帧 8s/8.001s；窗口外样本；冻结/掉线/人工刷新/多段相加 | 边界精确判定；违规均非 PASS ✅ |
| H 误差边界 | 2000/5000 ms 误差 0 恰好通过；+0.001 失败；上界跨线 BLOCKED；下界超标 FAIL；NaN/Inf/负值检出 | 三界 P95 全部按预期 ✅ |
| I 来源 | 模拟算法 PASS/正式 BLOCKED；实机声明（合成）PASS；混旧日志；仅改 declared real；仅改清单 real；缺核验清单 | 不得升级，对应 FAIL/BLOCKED ✅ |
| J 联合入口 | 真实网关短例解析与不足项；完整自动正例；完整离线正例；副本删 `client_seq` 由 CLI/API/独立复算同时定位；篡改 network run_id | 短例可解析且预期不足；正例 preflight exit 0；篡改均非 PASS 且三方一致 ✅ |

## 4. 独立复算（D3 额外任务一）

- 模块：`evtest/independent.py`（AST 检查：**无 evtest 主包 import、无相对导入**，
  不读取主报告；仅标准库 + 原始 JSONL/契约）。
- 与主算法不同的实现：
  - 覆盖交集采用**时间边界扫描法**（端点排序 → 基本区间 → 三端是否被同一连续区间覆盖），
    主算法用区间三元笛卡尔积；
  - 独立序号/类型/批次/导入绑定/P95/误差三界实现。
- 一致性结果（同一份原始日志）：

| 场景 | 主算法 | 独立复算 | 重叠差 | P95 差 | 差异检查 |
|---|---|---|---|---|---|
| 自动路径正例（合成 real） | PASS / PASS | PASS / PASS | 0 | 0 | `diff_ok=true` |
| 离线导入正例（T01 import） | PASS / PASS | PASS / PASS | 0 | 0 | `diff_ok=true` |
| 模拟正例 | PASS / BLOCKED | PASS / BLOCKED | 0 | 0 | `diff_ok=true` |
| 错峰无公共段 | FAIL / FAIL | FAIL / FAIL | 0 | — | `diff_ok=true` |
| 仅两两重叠（三端交集 600s） | FAIL / FAIL | FAIL / FAIL | 0 | 一致 | `diff_ok=true` |
| 删除 client_seq | FAIL / FAIL | FAIL / FAIL | — | — | `diff_ok=true` |
| 篡改 network run_id | FAIL / FAIL | FAIL / FAIL | — | — | `diff_ok=true` |

- 手算小样例（40 秒公共区间）与 P95 手算（`[10,20,30,40] → 38.5`）见
  `tests/test_independent.py::TestHandComputableSmallCase`、`TestP95Boundaries`。
- 按终端汇总差异表：`out/diff_table/DIFF-TABLE.md`（机器可读 `per_terminal_diff.json`）。

## 5. 一键交接预检（D3 额外任务二）

入口：`python3 -B -m evtest preflight --evidence-root <dir> [--declared <json>] [--environment simulated|real] --out <dir>`

退出码：

| 码 | 含义 |
|---|---|
| `0` | 软件预检通过 **且** 正式 A2 == PASS（实机证据齐全） |
| `10` | 软件预检通过，但正式 A2 非 PASS（模拟样例 / 证据不足 / 未达阈值 —— 正常） |
| `20` | 契约或哈希不一致 |
| `21` | 必需证据缺失 / 无法解析 / schema 版本不一致 |
| `22` | 主算法与独立复算结论或数值差异超限 |
| `1` | 内部异常 |

实测结果（`out/preflight_*`）：

| 场景 | software_preflight_ok | formal_a2_status | algorithm_verdict | exit |
|---|---|---|---|---|
| 自动路径正例（合成 real） | true | PASS | PASS | **0** |
| 离线导入正例（合成 real） | true | PASS | PASS | **0** |
| 模拟正例 | true | BLOCKED | PASS | **10** |
| 删除 client_seq 副本 | true | FAIL | FAIL | **10** |
| 篡改 network run_id 副本 | true | FAIL | FAIL | **10** |
| 篡改契约哈希 | false | — | — | **20** |
| 空目录/缺证据 | false | — | — | **21** |
| 模拟差异不一致 | true(其余) | — | — | **22** |

每个 `preflight` 输出：`preflight.json`、`preflight.md`、`independent_result.json`、
`main_a2.json`、`diff.json`；并打印可直接执行的 MiniMax 复测命令。

## 6. 已验证范围 vs 实机待测项

| 类别 | 状态 |
|---|---|
| 冻结契约解析（真实网关短样例） | **已验证可解析**，不足项与说明相符（8 条记录、1 登记、4 条导入 = 3 逐帧 + 1 批次摘要） |
| 完整离线导入正例 / 完整自动正例（虚拟时间） | **算法与预检通过**（仅合成路径） |
| 5 个 Codex 反例（D1–D5） | **已固化并修复**（BEFORE 4 误通过 + 1 漏判 → AFTER 0 误通过） |
| 主算法 vs 独立复算一致性 | **已验证**（重叠差 0 ≤0.001s，P95 差 0 ≤1ms） |
| 真实户外相机 / 两台实体电脑 + 一部手机蜂窝 | **NOT_RUN**（设备与授权入口未就绪） |
| 真实网关 30 分钟模拟三端联合演练 | **NOT_RUN（由 MiniMax M3 执行）** |
| 真实 24 小时 / 2 小时长测 | **未执行（本轮不要求）** |
| 公网端口外部扫描 / 真实权限负测 | **NOT_RUN**（仅模拟环境自测） |
| `positive_real` 等夹具的实机效力 | **无**：虚拟时间合成数据，永久标注模拟来源 |

## 7. 本轮不做的事

- 不修改产品仓库、不访问 SSH/Jetson、不操作真实摄像头或凭据、不执行正式 GPU 测试；
- 不将模拟/合成结果计为实机通过；
- 不降低任何门槛（1800s、20 样本、8s、2000/5000ms、3s 心跳间隔、误差三界规则）。
