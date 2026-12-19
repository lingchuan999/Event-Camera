# READY-R2 ｜ Phase 5.0-R2 Flash 验收包交付

> **状态：READY**
> 判据：联合短例可解析 ✅、自测无意外失败 ✅、主算法与独立复算一致 ✅。
> 发布方：DeepSeek-V4.1-Flash ｜ 消费方：MiniMax-M4（核对哈希→临时副本复测→独占集成/演练）
> 交付时间：2026-12-19 10:05（+08:00）
> 唯一写入目录：`flash/p50r2/`（`flash/p50r1/` 与 `flash/` 保持只读）
> **本包不构成实机 A2 通过证明**：真实相机、两台实体电脑 + 一部手机蜂窝与授权入口未接入。

---

## 一、冻结契约与校验

| 项 | 值 |
|---|---|
| 契约 | `../p50r2-m4/INTERFACE-R2.md`，`schema_revision = p50r2` |
| 基线 | `feat/network-camera-v1` @ `2e70fd9dd15edf838a6d3f020509da5d1ae48ebd`（读取时 HEAD `2e70fd9`） |
| 契约 SHA-256 | `ab02cbe2d6b5c475a630f22f3fd7f1aae4fbcb71b113a4977665a3f189e7a0c3` |
| `r2_success_import.jsonl` | `03f9762d7014f6ee157698b5cd449177b4827c84ed3b79adc020b24a35554983` |
| `r2_client_sessions.jsonl` | `355bd391f2810886818b61dcc2845d607ca064172577a9611371e09fb83cb807` |
| `r2_registry.jsonl` | `ca15ceb0e68c0b44b6a31c52f973c2e6e7ac61e58181378e802f14923721914f` |
| `r2_rejects.jsonl` | `93317f9a8d71e04f7b6f1a4ddb6a150124727fdb1bddbf9018fcb89600a4f68a` |
| 样例副本 | `frozen_samples/p50r2-m4/`（`sha256sum -c SHA256SUMS` 5 项成功） |
| 预检实测 | 读取真实 `INTERFACE-R2.md` 计算哈希：`interface_r2.match = true` |
| 工具版本 | `evtest 1.2.0-r2`（仅 Python 标准库） |
| 交付哈希清单 | `SHA256SUMS`（142 个文件；排除 out/、缓存、自身与 READY-R2.md） |

---

## 二、交付内容

| 路径 | 说明 |
|---|---|
| `evtest/a2.py` | A2 唯一判定引擎（p50r2）：运行清单、严格类型、client_seq 连续、登记/连接/网络/导入关联、误差三界 P95 |
| `evtest/a2_ingest.py` | 冻结格式解析：client_sessions / registry / network_evidence / e2e_import / run_manifest（别名兼容） |
| `evtest/independent.py` | **独立原始日志复算器**（时间边界扫描法；仅标准库；不 import evtest；AST 测试保证隔离） |
| `evtest/preflight.py` | **一键交接预检**：契约哈希、五类证据、版本/时钟、主入口+独立复算+差异、退出码与命令 |
| `evtest/adapters/acceptance.py` | A1–A7；A2 调 `judge_a2`（传 manifest/imports）；A2 不污染 A1/A3–A7 |
| `evtest/adapters/p50.py`、`evtest/multidevice.py` | 共享 `judge_a2` 入口与 R2 证据桥接 |
| `evtest/cli.py` | 新增 `independent`、`preflight` 子命令；`a2`/`acceptance` 同一判定函数 |
| `contract/interface_contract.json` | `interface_r2`（哈希/schema/样例哈希）、`p50r2` 字段、`log_files.run_manifest` |
| `fixtures/make_p50r1_fixtures.py` | R2 迁移版虚拟时间夹具：manifest、完整关联键、逐帧导入（冻结字段） |
| `tests/test_a2_r1.py` | R1 13 类 60 项（保留；仅适配 manifest/imports 签名） |
| `tests/test_a2_r2.py` | **R2 A–J 矩阵 63 项** |
| `tests/test_independent.py` | 独立复算隔离/手算/P95 三界/sweep/预检退出码 15 项 |
| `tests/` 其余 6 文件 | 原 226 项（未改） |
| `frozen_samples/p50r2-m4/` | M 发布契约与真实网关样例的本地只读副本（已校验） |
| `repro/` | D1 误判/修复证据：`INPUT-HASHES.txt`、`defect_repro.py`、`defect_after.py`、`defects/BEFORE_SUMMARY.json`、`AFTER_SUMMARY.json`、`COMPARE.json`、`case_phone_only/`、`positive_simulated/` |
| `out/` | 自测与预检产物（不列入 SHA256SUMS；可由命令重建） |
| `FIELD-MAPPING.md` | 冻结字段 → Rec/条目映射、规则与别名 |
| `BEFORE-AFTER.md` | 5 个缺陷的前后对照、唯一 ID、复跑命令、触发位置 |
| `RESULT-SUMMARY.md` | 测试基线/增量/最终、矩阵覆盖、独立复算与预检结果、待测项 |
| `run_selftest.sh` | 一键自测（等价 `python3 -B -m evtest selftest --out out`） |

---

## 三、精确复跑命令

```bash
cd /home/cuizhekai/Projects/EventCamera-Handoff-P48/flash/p50r2

# 0) 交付哈希（142 文件）
sha256sum -c SHA256SUMS

# 1) 冻结契约/样例哈希（只读副本）
(cd frozen_samples/p50r2-m4 && sha256sum -c SHA256SUMS)

# 2) 全量单测（364 项）
python3 -B -m unittest discover -s tests -t .

# 3) 一键自测（单测 + P48/P50 夹具 + 故障注入）
bash run_selftest.sh

# 4) 5 个反例的前后对照（AFTER 重跑）
python3 -B repro/defect_after.py
#   单个反例（唯一 ID 即目录名）：
python3 -B -m evtest acceptance --evidence-root repro/defects/R2-D1-client_seq_removed \
  --run-id R2-D1-client_seq_removed \
  --declared repro/defects/R2-D1-client_seq_removed/declared.json \
  --environment real --out repro/defects/R2-D1-client_seq_removed/after_out

# 5) 一键交接预检（正例 / 模拟 / 反例）
python3 -B -m evtest preflight --evidence-root repro/defects/R2-BASE-positive_real \
  --declared repro/defects/R2-BASE-positive_real/declared.json \
  --environment real --out out/preflight_positive_real
python3 -B -m evtest preflight --evidence-root repro/positive_simulated \
  --declared repro/positive_simulated/declared.json \
  --environment simulated --out out/preflight_positive_sim
python3 -B -m evtest preflight --evidence-root repro/defects/R2-D5-offline_import_complete \
  --declared repro/defects/R2-D5-offline_import_complete/declared.json \
  --environment real --out out/preflight_positive_import

# 6) 独立复算（可附 --with-main 与主入口做差异表）
python3 -B -m evtest independent --evidence-root repro/defects/R2-BASE-positive_real \
  --environment real --with-main --out out/independent_positive_real
python3 -B -m evtest independent --evidence-root repro/positive_simulated \
  --environment simulated --out out/independent_positive_sim

# 7) 真实网关短例解析（冻结样例）
python3 - <<'PY'
import shutil, pathlib
d = pathlib.Path('out/short_sample_evidence'); shutil.rmtree(d, ignore_errors=True)
(d/'logs').mkdir(parents=True)
src = pathlib.Path('frozen_samples/p50r2-m4/samples')
for a, b in (('r2_registry.jsonl','test_registry.jsonl'),
             ('r2_client_sessions.jsonl','client_sessions.jsonl'),
             ('r2_success_import.jsonl','test_e2e_import.jsonl')):
    shutil.copy(src/a, d/'logs'/b)
PY
python3 -B -m evtest a2 --evidence-root out/short_sample_evidence --environment simulated
```

> MiniMax 正式使用时：把 `--evidence-root` 指向真实网关生成的证据目录（`logs/*.jsonl` +
> `run_manifest.json`，或在 `--declared` 中提供完整清单字段）；`--environment real`。

### 预检退出码

| 码 | 含义 |
|---|---|
| 0 | 软件预检通过且正式 A2 == PASS |
| 10 | 软件预检通过，正式 A2 非 PASS（模拟/证据不足/未达阈值，正常） |
| 20 | 契约或哈希不一致 |
| 21 | 必需证据缺失/无法解析/版本不一致 |
| 22 | 主算法与独立复算结论或数值差异超限 |
| 1 | 内部异常 |

---

## 四、测试结果（基线 / 增量 / 调整原因 / 最终）

| 阶段 | 项数 | 说明 |
|---|---|---|
| 原基线（R0） | 226 | 6 个测试文件未改 |
| R1 保留 | 60 | 13 类断言不变；fixtures 迁移 p50r2、`run()` 传 manifest/imports |
| R2 新增矩阵 | 63 | A–J 十组 |
| R2 新增复算/预检 | 15 | 隔离、手算、P95 三界、sweep、退出码 |
| **最终** | **364** | **0 失败 / 0 错误 / 0 跳过**（约 79 s） |

调整原因（仅适配，未删/未跳/未降低门槛）：
- `fixtures/make_p50r1_fixtures.py` → `schema_revision=p50r2`、补 `run_manifest`、
  完整关联键、冻结字段逐帧导入；
- `tests/test_a2_r1.py` 的 `run()` 与手工 case 补 `manifest`；断言与预期一律未改；
- `evtest/p50_fixture_runner.py` 对旧 v1 夹具仍要求 A2 非 PASS（收紧）。

一键自测：`bash run_selftest.sh` → `SELFTEST_OK=true`；P48 夹具 9/9、旧 P50 夹具 5/5、
故障注入基线无失败、7/7 反例判非 PASS。

---

## 五、Codex 5 个反例（D1/D2 前后对照）

| ID | 旧 R1 代码 | 新 R2 代码 | BEFORE 目录 / AFTER 目录 |
|---|---|---|---|
| `R2-D1-client_seq_removed` | **PASS（误）** | FAIL | `repro/defects/R2-D1-client_seq_removed/{before_out,after_out}` |
| `R2-D2-network_run_id_other` | **PASS（误）** | FAIL | 同上 |
| `R2-D3-network_connection_other` | **PASS（误）** | FAIL | 同上 |
| `R2-D4-registry_cross_version` | **PASS（误）** | FAIL | 同上 |
| `R2-D5-offline_import_complete` | FAIL（漏拒） | **PASS（算法/正式）** | 同上 |
| `R2-BASE-positive_real`（对照） | PASS | PASS | 基线不变 |

- 旧版预期误通过数 4；新版 **0**。
- 详细触发代码位置、复跑命令、迁移说明见 `BEFORE-AFTER.md`。
- 原「仅一部手机 + 声明 1800 秒」仍非 PASS（`tests/test_a2_r1.py::TestR1_01`）。
- 说明：`R2-BASE-positive_real` 与 `out/preflight_positive_real` 是**虚拟时间合成证据**，
  仅验证「实机证据齐全时判定可通过」的算法路径，**不是**真实设备通过。

---

## 六、独立复算与差异（D3）

- `evtest/independent.py`：仅 stdlib；AST 测试确认**无主模块 import/相对导入**；
  交集用时间边界扫描法；独立实现序号/类型/批次/导入绑定/P95/三界。
- 与主算法在 7 组场景一致（重叠差 0 ≤0.001 s，P95 差 0 ≤1 ms，结论相同）：
  正例（自动/离线/模拟）、错峰无公共段、仅两两重叠（交集 600 s）、删 `client_seq`、篡改 network `run_id`。
- 手算样例：公共区间 40 s；`P95([10,20,30,40])=38.5`；三界 `1985/1995/2005 → BLOCKED`。
- 按终端汇总差异表：`out/diff_table/DIFF-TABLE.md`、`per_terminal_diff.json`。

预检实测：

| 场景 | software_ok | formal A2 | algorithm | exit |
|---|---|---|---|---|
| 自动路径正例（合成 real） | true | PASS | PASS | **0** |
| 离线导入正例（合成 real） | true | PASS | PASS | **0** |
| 模拟正例 | true | BLOCKED | PASS | **10** |
| 删 client_seq 副本 / 篡改 network run_id 副本 | true | FAIL | FAIL | **10** |
| 契约哈希错误 | false | — | — | **20** |
| 空证据目录 | false | — | — | **21** |
| 主/独立差异 | — | — | — | **22** |

---

## 七、已验证范围 vs 实机待测项

**已验证**：冻结契约解析（真实网关短样例 8 条会话记录 / 1 登记 / 4 条导入=3 逐帧+1 批次摘要，
0 解析错误、0 误报字段，预期不足项正确：缺清单/单端/仅 1 心跳/网络 unknown）；
完整离线与自动正例（虚拟时间）；5 个反例修复；A–J 矩阵；独立复算一致；预检退出码。

**未实测（明确列为待测/阻塞）**：
1. 真实户外 RTSP 相机输入、两台实体电脑 + 一部手机蜂窝真机证据 → **NOT_RUN**；
2. 真实网关 30 分钟以上模拟三端联合演练（MiniMax M3 执行）；
3. 真实 24 小时 / 2 小时长测（本轮不要求）；
4. 公网端口外部扫描、真实权限负测；
5. 真实设备上的 `positive_real`（本包所有 real 场景均为合成夹具，永久标注模拟来源）。

---

## 八、停写声明

- 本文件（`READY-R2.md`）以临时文件原子改名写入后，`flash/p50r2/` 不再写入。
- 未修改产品仓库、未 Git 写操作、未 SSH/Jetson、未操作真实摄像头或凭据、未执行正式 GPU 测试。
- 请用户通知 MiniMax 继续 M3：核对契约与交付哈希 → 独立临时副本复测（单测/自测/反例/预检/独立复算）→ 独占集成与联合演练。
