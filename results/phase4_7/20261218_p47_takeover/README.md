# Phase 4.7 接管版本（`83f9ae3`）验收与补验证据索引

- **分支**：`feat/phase4-7-validation`；冻结实验提交 `5d5b8b4b9bef6ccaabe9ad857276a1f4fbbf7932`；接管加固提交 `83f9ae3043e30058c45c390281d81a97ea6a99ce`。
- 本目录只保存**脱敏摘要、manifest、复算表与失败/无效记录**；原始 `trace.csv`、`model.log`、`stats.log`、`alerts.jsonl`、`samples.jsonl` 与逐帧 `frames.csv` 留在 Jetson `~/EventCamera/results/phase4_7/20261218_p47_takeover/`，均未删除。
- 旧版本（`5d5b8b4`）原始证据位于 `results/phase4_7/20261218_p47/` 与 `~/EventCamera-P47-3e80f69/ag/`，同样保留未改。

## 文件说明

| 路径 | 说明 |
|---|---|
| `deploy_hash_check.json` | 本机 21 个源码/脚本/测试文件与 Jetson 哈希核验（0 不一致）、deploy_manifest、二进制/引擎/VLM 哈希 |
| `a1_verify_17g/` | A1 追踪回放重验（trace ts 17 位有效数字）：四序列 2329/2329 帧 0 差异 |
| `vlm_prompt_ctrl/` | Qwen 提示词同条件对照 120 行原始记录与汇总（P4-Mode A / P4-Mode F / A2-V0） |
| `vlm_prompt_ctrl_rep2/` | Mode A 提示词重复运行对照（结果完全一致，验证服务贪心可复现） |
| `vlm_prompt_ctrl_norb/` | **无效实验**：未传 `--reasoning-budget 0`，40/40 失败；`INVALID.md` 明确准确率/误报率为 N/A，禁止按 0% 解读 |
| `rep3_414243_evidence.md` | 冻结版本 rep3 请求 41（160 token 截断）/42（被43覆盖）/43（normal）因果链核实 |
| `onnx_800_check.json` | YOLO11n-800 阻塞核查（ONNX 静态 640/960、无 torch/ultralytics/.pt） |
| `a3_short_60s/`、`a3_source_5m_x3/rep{1,2,3}/`、`a3_long_30m/`、`a3_long_2h/` | 新版本（`83f9ae3`）验收的 `soak_summary.json` 与 `runtime_manifest.json`（`git_commit=83f9ae3…`, `git_dirty=false`） |
| `summary/*_recheck.csv` | 独立复算器（7 项判定，含事件 P95≤5ms、telemetry RAM≤5632MiB）输出 |
| `summary/accept_short.csv`、`accept_long.csv`、`accept_long_5min_segments.csv` | 独立复算的整秒分布、滞后、事件通过率、请求对账、5 分钟分段 |
| `summary/driver.log.txt` | Jetson 串行验收驱动时间线（60s → 300s×3 → 1800s → 7200s） |
| `test_logs/*.txt` | `83f9ae3` 上 Jetson `make test`（44 项 OK）、`integration.py`、`regression_test.sh`（rc=0）脱敏日志 |

## 新版本（`83f9ae3`）验收结论

- `short_60s`：**7/7 通过**（60 完整秒，100% ≥30FPS，53.273 FPS，事件 P95 3.867ms，检测 P95 15.251ms，VLM P95 2.350s，RAM 4829 MiB，触发 21/21）。
- 原速 5m×3：平均跟随 30.0021–30.0025 FPS；完整秒 ≥30FPS **83.6120% / 82.2742% / 83.6120%**（均值 83.17% < 95%）→ **未达标**；其余 6 项通过；rep2 触发 99=97+1+1（`partition_valid=true`）。
- `long_30m`：**7/7 通过**（1800.83s、96805 帧、53.756 FPS、100%、事件 3.872ms、检测 15.071ms、VLM 2.440s、RAM 4946 MiB、597/597）。
- `long_2h`：**7/7 通过**（7200.15s、378074 帧、52.509 FPS、100%、事件 3.891ms、检测 15.416ms、VLM 2.411s、RAM 4995 MiB、触发 2385=2383+1+1）。
- 自动验收流水线（`check.py`）四项分离：`program_exit_status=PASS`、`evidence_status=VERIFIED`、`performance_criteria_passed`、`request_success_rate` 分别输出；原速三轮仅 `criteria_sec_ge_30_ge_95pct=False`。

## 复跑命令

```bash
# 独立复算（笔记本）
python3 tools/check.py --input-dir batches_takeover/short/20261218_short_83f9ae3 --out review_takeover/short/recheck.csv
python3 tools/check.py --input-dir batches_takeover/long/20261218_long30m_83f9ae3 --out review_takeover/long30m/recheck.csv
python3 tools/check.py --input-dir batches_takeover/long/20261218_long2h_83f9ae3 --out review_takeover/long2h/recheck.csv
python3 tools/analyze_new_accept.py --batches-dir batches_takeover --out-dir review_takeover
```
