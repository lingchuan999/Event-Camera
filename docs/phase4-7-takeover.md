# EventCamera Phase 4.7 接管进度与收尾台账

- **分支**：`feat/phase4-7-validation`
- **冻结实验提交（历史验收证据）**：`5d5b8b4b9bef6ccaabe9ad857276a1f4fbbf7932`
- **接管加固提交**：`83f9ae3043e30058c45c390281d81a97ea6a99ce`
- **部署核验**：`deploy_manifest.json` 中 `git_commit=83f9ae3…`、`git_dirty=false`；21 个本机源码/脚本/测试文件与 Jetson 哈希 0 不一致（`results/phase4_7/20261218_p47_takeover/deploy_hash_check.json`）；Jetson `build/event_sim` sha256 `2f582b66…`、引擎 `4504df09…`。
- **原则**：不删除原始记录；旧版本（`5d5b8b4`）与新版本（`83f9ae3`）结果分开归属；程序退出、证据完整性、性能判定、请求成功率分开列示。

## 一、任务状态总表

| 任务 | 状态 | 实测版本 | 证据/说明 |
|---|---|---|---|
| 代码/工具整改与边界测试 | ✅ 完成 | `83f9ae3` | HTTP 完整请求读取、trace ts 17 位、导出器 v2、A1 重验/VLM 对照脚本、`test_export_p47`、rep3 回归；本机 44 项 Python 测试（2 skipped）通过；`check.py` 22 项边界测试通过 |
| Git 代码提交 | ✅ 完成 | `83f9ae3` | 首提交只含代码/测试/部署脚本；文档与验收结果另提收尾提交 |
| 重新部署与哈希核验 | ✅ 完成 | `83f9ae3` | 21 文件 0 不一致；deploy_manifest=true；二进制/引擎/VLM 哈希见上 |
| Jetson 全量测试 | ✅ 完成 | `83f9ae3` | `make test` 44 项 OK；`integration.py` rc=0；`regression_test.sh` rc=0（含两段式 POST 回归） |
| A1 回放一致性复核 | ✅ 完成 | `83f9ae3`（脚本） | trace ts 17 位后 MOT17-02/04/09+KITTI **2329/2329 帧 0 差异**；原 62 帧边界差异根因确认 |
| 冻结版本历史验收复核 | ✅ 复用 | `5d5b8b4` | 60s/原速 5m×3/30m/2h 经 7 项判定复算：30m/2h/60s 全通过；原速整秒 87.29/79.60/82.27% 未达标；见 `review/` |
| 新版本验收复测（60s→原速 5m×3→30m→2h） | ✅ 完成 | `83f9ae3` | 60s/30m/2h 7 项全通过；原速整秒 83.61/82.27/83.61%（均值 83.17%）未达标；`results/phase4_7/20261218_p47_takeover/`（`summary/*.csv`、`a3_*/soak_summary.json`） |
| Qwen 控制实验与失败记录 | ✅ 完成 | — | 同条件对照与 INVALID 标记（`vlm_prompt_ctrl`、`vlm_prompt_ctrl_norb/INVALID.md`） |
| 正式报告/勘误/索引/README/ROADMAP/DECISIONS | ✅ 完成 | — | `docs/phase4-7-takeover.md`、`docs/phase4-7-report.md` 第六节、`README.md`、`ROADMAP.md`、`results/phase4_7/20261218_p47_takeover/README.md`、`wb/final/` |
| GitHub 推送/CI | ✅ 完成 | `7167be2` | 远端 `feat/phase4-7-validation` = `7167be2f0702ff6a85d45c1c3874a69ffc629efc`；Actions `build-and-test` **completed success**（https://github.com/lingchuan999/Event-Camera/actions/runs/50276655341）；基准 `feat/phase4-6-validation`=`3e80f69`，compare ahead_by=4/files=74 |
| 增量草稿 PR | ⛔ API 认证阻塞 | — | 本机无 `gh` CLI、无 GitHub token/`.netrc`；`POST /pulls`（head=`feat/phase4-7-validation`, base=`feat/phase4-6-validation`, draft=true）返回 **HTTP 401 Requires authentication**；已有 PR 数=0。需用户在网页端一键创建：compare 链接与 PR 标题/正文见 `docs/phase4-7-takeover.md` 第七节与 `wb/final/04-PR-title-body.md` |

## 二、版本差异与归属

- `5d5b8b4`：原 Phase 4.7 实验冻结版本，产出 A1/A2 lab 数据、60s、原速 5m×3、30m、2h 与 `ag/*` 批次；`build/event_sim` hash 与 `83f9ae3` 不同，其验收仅代表该版本。
- `83f9ae3`：在 `5d5b8b4` 基础上修改 `src/event_sim.cpp`（HTTP 完整请求读取 + trace `ts_ms` 17 位有效数字）、`benchmarks/export_p47_batch.py`（v2）、`scripts/regression_test.sh`、`scripts/deploy_to_jetson.sh`、测试与评估脚本；**未改事件/检测/追踪/调度主循环算法**。按接管要求在该版本上重新执行 60s→原速 5m×3→30m→2h 验收，不将旧版本长测冒充新版本。

## 三、整改与复核要点

1. **A1 回放等价性**：根因是 `max_pred_age=0.30s` 恰落在 300ms 边界，trace 十进制 `ts_ms` 无法无损回读 double；17 位有效数字后 4 序列 0 差异（max_box_diff=0px）。生产追踪参数不变（`kalman, low_conf=0.10`）。
2. **`regression_test.sh` 第 4 步**：`serve_client` 单次 `recv()` 漏读分段 POST body；已修复并加入两段式 POST 回归；修复前 rc=1、修复后 rc=0。
3. **交接批次**：旧 `ag/*`（短 SHA `code_sha`/`base_ref_sha`）原样保留；v2 批次使用完整 40 位 `base_sha`/`candidate_sha`、逐轮 `runtime_manifest` 版本校验、`exporter_version`/`exporter_sha256`、`supersedes`，5 批次 42 文件 SHA256SUMS 全部通过。
4. **独立复算器**：`check.py` 将事件 P95≤5ms 与 telemetry 峰值 RAM≤5632MiB 纳入总判定，输出 `program_exit_status`/`evidence_status`/`performance_criteria_passed`/`request_success_rate` 分离字段；22 项测试通过（含恰好卡线、超线、缺内存、混版本、空 READY 反例）。
5. **rep3 41/42/43**：41 因 `max_tokens=160` 截断导致 JSON 未闭合 → `vlm_failed` → error 告警（7.054s）；42 被 43 覆盖未推理；43 normal（2.996s）；对账 99=97+1+1 有效；新增回归测试。
6. **语义研判**：V0/V1/V2 复算与 A2 一致；同条件提示词对照 FPR 32–60%；历史 Phase 4 4% 误报不可复现，撤回引用；`vlm_prompt_ctrl_norb` 40/40 失败 → INVALID，准确率/误报率 N/A；真实 warn=0，证据不足。
7. **检测候选**：R0–R4 总调用 1575/817/1660/1111/2490；R2–R4 P95 35.63–53.57ms 超红线；维持 `R1_adapt_cap0`。`YOLO11n-800` 阻塞（ONNX 静态 640/960，无 torch/ultralytics/.pt）；低频 960 未执行（Phase 4.8）。

## 四、新版本（`83f9ae3`）验收结果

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
- `long_2h`（unlimited 7200s）：**True**（52.51 FPS、100.00% ≥30FPS、事件 P95 3.891ms、检测 P95 15.416ms、VLM P95 2.411s、RAM 4995.0 MiB、触发 2385=2383+1+1）。
- 结论：新版本在 60s / 30m / 2h 上全部通过 7 项判定；原速 30 FPS 整秒门控仍未达标（与冻结版本一致的调度锯齿问题），如实保留失败记录。

## 五、复现命令

```bash
# 部署并生成 deploy_manifest.json（含真实 Git SHA 与哈希）
bash scripts/deploy_to_jetson.sh

# Jetson 上全量测试（隔离端口）
cd ~/EventCamera && make test && python3 tests/integration.py && bash scripts/regression_test.sh

# 新版本验收（Jetson 串行；短测→原速 5m×3→30m→2h）
cd ~/EventCamera
SRC="--img-dir /home/jetson/datasets/derived/real_person_720p/img1 --source-fps 30 --loop --loop-reset-state 1 --width 1280 --height 720 --engine models/yolo11n_fp16.engine --trigger-pct 0.5 --web-clients 1"
python3 scripts/soak.py --seconds 60 --pace unlimited $SRC --out-dir results/phase4_7/20261218_p47_takeover/a3_short_60s
for r in 1 2 3; do python3 scripts/soak.py --seconds 300 --pace source $SRC --out-dir results/phase4_7/20261218_p47_takeover/a3_source_5m_x3/rep$r; done
python3 scripts/soak.py --seconds 1800 --pace unlimited $SRC --out-dir results/phase4_7/20261218_p47_takeover/a3_long_30m
python3 scripts/soak.py --seconds 7200 --pace unlimited $SRC --out-dir results/phase4_7/20261218_p47_takeover/a3_long_2h

# A1 等价性重验（需公开数据集）
python3 benchmarks/verify_p47_a1_equivalence.py --out-dir results/phase4_7/20261218_p47_takeover/a1_verify_17g
```

## 六、未解决项

- 原速 30 FPS 整秒门控未达标（锯齿调度问题，Phase 4.8 单因素验证）。
- 语义研判真实 `warn=0`、无未见独立盲测集（证据不足）。
- 800 引擎环境阻塞；低频 960 未实现；C922 Pro 未到货（Phase 5）。
- 草稿 PR 依赖 GitHub API 凭据（本机无 `gh`/token，`POST /pulls` 返回 HTTP 401）；分支已推送且 CI success，网页端创建链接见第七节。


## 七、GitHub 推送、CI 与草稿 PR 状态

- **远端分支**：`feat/phase4-7-validation` → `7167be2f0702ff6a85d45c1c3874a69ffc629efc`（含 `83f9ae3` 代码修复 + 收尾文档/结果提交）；基准 `feat/phase4-6-validation` → `3e80f692934cafaa744d3e4f751cfdfe14bb6b82`；`main` 未改动（`38dad8c…`）。
- **增量范围**：GitHub compare API `feat/phase4-6-validation...feat/phase4-7-validation` → `ahead_by=4`、`behind_by=0`、`files=74`。
- **GitHub Actions**：`build-and-test` 在 `7167be2` 上 **completed / success**（run 50276655341：https://github.com/lingchuan999/Event-Camera/actions/runs/50276655341）。
- **草稿 PR**：已有 PR 查询（`state=all`）数量为 **0**；本机无 `gh` CLI、无 token/`.netrc`，未认证 `POST /repos/lingchuan999/Event-Camera/pulls` 返回 **HTTP 401 Requires authentication** → 记为凭据阻塞。请用户在网页端点击以下 compare 链接并选择 "Create draft pull request"（base 选 `feat/phase4-6-validation`，不要合并 main）：

  https://github.com/lingchuan999/Event-Camera/compare/feat/phase4-6-validation...feat/phase4-7-validation?expand=1

  PR 标题与正文见 `wb/final/04-PR-title-body.md`。
