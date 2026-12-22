# BEFORE-AFTER ｜ R2 反例固化与整改（D1）

- 工作目录：`flash/p50r2/`（独立副本；`flash/p50r1/` 与 `flash/` 原包保持只读）
- 起点：R1 交付包（`flash/p50r1`，286 项单测）
- 冻结接口：`../p50r2-m4/INTERFACE-R2.md`（`schema_revision=p50r2`，
  SHA-256 `ab02cbe2…a0c3`，`sha256sum -c` 5 项成功）
- 复现脚本：`repro/defect_repro.py`（旧 R1 代码，BEFORE）、
  `repro/defect_after.py`（新 R2 代码，AFTER）
- 机器可读对照：`repro/defects/BEFORE_SUMMARY.json`、`AFTER_SUMMARY.json`、
  `COMPARE.json`

> **重要说明**：R1 旧代码只支持 `p50r1` 冻结格式；BEFORE 用 `p50r1` 完整正例
> （`scenario=real`，仅合成路径，永久标注模拟来源），逐个只改一个因素。AFTER 按
> R2 冻结契约把同一因素迁移到 `p50r2` 格式。两者因素一致、schema 按轮次冻结要求不同。

---

## 一、旧版基线

| 项 | 值 |
|---|---|
| 复制输入哈希 | `repro/INPUT-HASHES.txt`（46 个文件） |
| 旧版单测 | `python3 -B -m unittest discover -s tests -t .` → **286 项全通过**（未改代码前） |
| 旧版完整正例 | A2 `status=PASS` / `algorithm_verdict=PASS`（R1 positive_real） |

## 二、5 个缺陷：旧版表现、触发位置、修复后

| ID | 反例（每次只改一个因素） | 旧版 R1 代码真实输出 | 旧版触发位置 | 预期/修复后（p50r2） |
|---|---|---|---|---|
| **R2-D1** | 删除全部 `client_seq` | **A2=PASS（误通过）** | `evtest/a2.py:352`：`if prev.client_seq is not None and cur.client_seq is not None`（缺失即跳过校验） | 非 PASS：整列缺失 `A2.T01.client_seq=BLOCKED`；`A2.data_quality=FAIL`；覆盖区间全部切断 → `A2.overlap=FAIL` |
| **R2-D2** | 网络证明 `run_id` 改为其他批次 `run_ffffffffffffffff` | **A2=PASS（误通过）** | `evtest/a2_ingest.py:154` `network_evidence_from_rows` 只保留 terminal/connection/network/method/ref/时间；`a2.py:820` 只按 `n.terminal_id == tid` 过滤 | 非 PASS：`A2.T03.network=FAIL`（网络证明与运行清单/运行批次不匹配，跨批次引用禁止） |
| **R2-D3** | 网络证明 `connection_id` 改为其他连接 `con_9999…` | **A2=PASS（误通过）** | 同上：`connection_id` 读入但从未参与判定 | 非 PASS：`A2.T03.network=FAIL`（无与合格区间 `connection_id` 对应的证明） |
| **R2-D4** | 终端登记 `schema_revision=p50r0`、`candidate_sha=000…0`（跨版本登记） | **A2=PASS（误通过）** | `a2_ingest.py:134` `registry_from_rows` 丢弃 `schema_revision/run_id/candidate_sha/scenario/gateway_clock_id`；判定从未核对登记归属 | 非 PASS：`A2.device_registry=FAIL`（登记关联键不匹配本轮清单） |
| **R2-D5** | T01 自动样本 `e2e_latency_ms=null`，仅提供完整逐帧离线导入（20 帧，`same_screen_import` 路径） | **A2=FAIL（误拒）**：旧版无 `test_e2e_import.jsonl` 解析，20 个有效离线样本被忽略 → `latency_samples=FAIL` | `evtest/a2.py:999` 只认 `latency_sample.e2e_latency_ms` 非空；全模块无 `e2e_import` 引用 | **A2=PASS**：逐帧导入绑定到 T01 同连接已显示源帧，20 个唯一有效样本，P95 生效（`T01.latency_path=same_screen_import`） |

### 复跑命令（唯一 ID 对应目录）

```bash
cd /home/cuizhekai/Projects/EventCamera-Handoff-P48/flash/p50r2

# BEFORE（旧 R1 代码，原始输出已保存；如需重跑请对照 git 历史或使用 --before 版本脚本）
#   目录：repro/defects/<ID>/before_out/；汇总：repro/defects/BEFORE_SUMMARY.json

# AFTER（新代码，逐个可重跑，唯一 ID 即目录名）
for ID in R2-BASE-positive_real R2-D1-client_seq_removed \
          R2-D2-network_run_id_other R2-D3-network_connection_other \
          R2-D4-registry_cross_version R2-D5-offline_import_complete; do
  python3 -B -m evtest acceptance \
    --evidence-root repro/defects/$ID \
    --run-id $ID \
    --declared repro/defects/$ID/declared.json \
    --environment real \
    --out repro/defects/$ID/after_out
done

# 或整体重现 AFTER 结果与对照表
python3 -B repro/defect_after.py
```

### 前后对照（`repro/defects/COMPARE.json` 摘录）

| 反例 | BEFORE A2 | AFTER A2 | AFTER algorithm_verdict | 是否修复 |
|---|---|---|---|---|
| `R2-BASE-positive_real`（对照） | PASS | PASS | PASS | 基线不变 |
| `R2-D1-client_seq_removed` | **PASS（错）** | FAIL | FAIL | ✅ |
| `R2-D2-network_run_id_other` | **PASS（错）** | FAIL | FAIL | ✅ |
| `R2-D3-network_connection_other` | **PASS（错）** | FAIL | FAIL | ✅ |
| `R2-D4-registry_cross_version` | **PASS（错）** | FAIL | FAIL | ✅ |
| `R2-D5-offline_import_complete` | FAIL（漏判） | **PASS** | PASS | ✅ |

旧版预期误通过数：**4**（D1–D4）；新版预期误通过数：**0**。
正例未被统一拒绝（基线仍 PASS，D5 合法离线路径可通过）。

---

## 三、原 R1 反例与完整正例（保留）

- R1 13 类（`tests/test_a2_r1.py`，60 项）在 p50r2 下**全部保留并通过**：
  误判手机+声明、设备组合、重复身份、时长边界、错峰、断点、虚假声明、样本、
  延迟边界、网络、缺证据、数据质量、完整正例、集成与 CLI 一致性。
- R1 的 `positive_real` 仅为合成路径测试，**永久标注模拟来源**（本包内
  `repro/defects/R2-BASE-positive_real`、`repro/positive_simulated` 等均为虚拟时间夹具，
  不构成实机验收）。
- 「仅一部手机 + 声明 1800 秒」复跑仍为非 PASS（见 `tests/test_a2_r1.py::TestR1_01`；
  `repro/case_phone_only` 为旧 v1 格式样例，R2 下判 `FAIL`）：

```bash
python3 -B -m evtest a2 --evidence-root repro/case_phone_only \
  --declared repro/case_phone_only/declared.json --environment simulated
# 预期：A2 status=FAIL, algorithm_verdict=FAIL
```

---

## 四、测试与夹具迁移说明（未删除/未跳过/未降低门槛）

| 项 | 变更 | 原因 |
|---|---|---|
| `fixtures/make_p50r1_fixtures.py` | `SCHEMA` 由 `p50r1` → `p50r2`；新增 `make_manifest`、完整关联键（registry/network）、`import_rows`（冻结字段 `batch_id`/`batch_size`/`batch_digest`/`e2e_basis`）；`write_case` 写 `run_manifest.json` 与 `logs/test_e2e_import.jsonl` | R2 冻结接口要求 `p50r2` + 运行清单 + 逐帧导入 |
| `tests/test_a2_r1.py` | 仅更新 `run()` 辅助（传 `manifest`/`imports`）与手工构造的 case 补 `manifest`；**所有断言与预期不变** | 适配新判定函数签名；覆盖与标准不变 |
| `tests/test_verdict.py` / `test_numstat.py` / `test_analysis.py` / `test_authz.py` / `test_contract_loaders.py` / `test_p50.py` | 未改动 | 保留原 226 项 |
| `evtest/p50_fixture_runner.py` | 未改；旧 v1 夹具 `legacy_v1_fixture=True` 仍要求 `A2` 非 PASS，基线只统计非 A2 项 | R1 说明：v1 夹具 A2 非 PASS 属预期（收紧） |

结果：原 226 项 + R1 60 项 = **286 项全部保留通过**；新增 R2 矩阵 63 项、
独立复算/预检 15 项，最终 **364 项 / 0 失败 / 0 跳过**。
