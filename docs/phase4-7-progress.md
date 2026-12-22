# EventCamera Phase 4.7 执行进度台账

- **开发分支**：`feat/phase4-7-validation`（基线 `3e80f69`）
- **实测冻结提交**：`5d5b8b4`（已部署 Jetson 并校验干净工作区）
- **共享交接目录**：`~/EventCamera-P47-3e80f69/ag/`（WorkBuddy 只读消费，所有批次已验证 `SHA256SUMS` 并原子写入 `READY`）

| 阶段 | 任务项 | 状态 | 关键证据与输出路径 |
|---|---|---|---|
| **A1** | 目标追踪回放一致性修复（`color_bgr` + 9 位 `filt_dets_out`）与冻结对照 | ✅ 完成 | `results/phase4_7/20261218_p47/a1/a1_summary.json`；`KITTI` 154/154 精确一致；保留默认 `kalman(low_conf=0.10)` |
| **A2** | 区分度候选实验（ROI cap `0/1/2`、800 ONNX 核查、等质量 `q=88` VLM 回归、原速锯齿定位） | ✅ 完成（800 受阻） | `results/phase4_7/20261218_p47/a2/a2_summary.json`；保留 `roi_cap=0`；`YOLO11n-800` 缺 `ultralytics`/`.pt` 如实标阻 |
| **A2 交接** | 导出并发布 `ag/lab` 批次 | ✅ `READY` | `~/EventCamera-P47-3e80f69/ag/lab/20261218_lab_5d5b8b4`（7 文件，`SHA256SUMS` 通过） |
| **A3-1** | 全量自动化测试 + `short_60s`（unlimited）+ `source_5m_x3`（3×5m 原速） | ✅ 运行完成（`regression` 第 4 步待修） | `results/phase4_7/20261218_p47/a3_short/`；`unittest`/`make test`/`integration` 通过；`regression_test.sh` 第 4 步 rc=1（单次 `recv` 拆包） |
| **A3-1 交接** | 导出并发布 `ag/short` 批次 | ✅ `READY` | `~/EventCamera-P47-3e80f69/ag/short/20261218_short_5d5b8b4`（21 文件，`SHA256SUMS` 通过） |
| **A3-2** | 新版 **30 分钟（1800s）unlimited 正式长测** + `ag/long`（30m）发布 | ✅ **6/6 PASS** + `READY` | `results/phase4_7/20261218_p47/a3_long_30m/soak_summary.json`；`53.82 FPS`，`0.0% <30s`，`597/597`，`4994 MiB`；`ag/long/20261218_long30m_5d5b8b4` |
| **A3-3** | 新版 **2 小时（7200s）unlimited 正式长测** + `ag/long`（2h）与 `ag/status` 发布 | ✅ **6/6 PASS** + `READY` | `results/phase4_7/20261218_p47/a3_long_2h/soak_summary.json`；`52.66 FPS`，`0.0% <30s`，`2381+2+2/2385`，`4943 MiB`；`ag/long/20261218_long2h_5d5b8b4` & `ag/status/20261218_status_5d5b8b4` |
| **A4** | 审阅 WorkBuddy `BRIEF.md`/`errata.md`、更新报告与 README/ROADMAP、推送分支并核查 CI | ✅ 完成（草稿 PR 需网页端点击创建） | `docs/phase4-7-report.md`、`README.md`、`ROADMAP.md`；本机无 `gh` CLI，GitHub API 核实当前 `PRs: []`，不虚标 PR 完成 |
| **实机** | Logitech C922 Pro 摄像头实机采集与长测 | ⛔ 硬件阻塞 | 摄像头尚未到货，暂缓 |


## 接管阶段（2026-12-18，commit `83f9ae3`）

| 任务 | 状态 | 证据 |
|---|---|---|
| A1 回放 62 帧差异根因与修复 | ✅ 完成 | trace ts 17 位后 2329/2329 帧 0 差异；`results/phase4_7/20261218_p47_takeover/a1_verify_17g/` |
| HTTP 配置审计拆包修复 + 回归测试 | ✅ 完成 | `src/event_sim.cpp`、`scripts/regression_test.sh`；Jetson rc=0（修复前 rc=1） |
| 导出器 v2 与 5 个修正版交接批次 | ✅ 完成 | 完整 40 位 SHA、逐轮版本核验、supersedes；42 文件 SHA256SUMS 通过 |
| 独立复算器 7 项判定 + 22 项边界测试 | ✅ 完成 | 新增事件 P95≤5ms、telemetry RAM≤5632MiB；事件 12ms/内存 5633/缺失/卡线/混版本/空 READY 反例 |
| rep3 41/42/43 核实与回归 | ✅ 完成 | `results/phase4_7/20261218_p47_takeover/rep3_414243_evidence.md`、`tests/test_alert_audit.py` |
| Qwen 提示词同条件对照与失败记录 | ✅ 完成 | `results/phase4_7/20261218_p47_takeover/vlm_prompt_ctrl{,_norb}/`；norb 标记 INVALID（N/A） |
| 冻结版本 `5d5b8b4` 验收复核 | ✅ 复用 | 30m/2h/60s 7/7 通过；原速整秒 83.05% 未达标（`wb/takeover/.../review/`） |
| 新版本 `83f9ae3` 验收复测 | ✅ 完成 | 60s→原速 5m×3→30m→2h；结果见 `docs/phase4-7-takeover.md` 与 `results/phase4_7/20261218_p47_takeover/` |
| 正式报告/勘误/索引/README/ROADMAP/DECISIONS | ✅ 完成 | `docs/phase4-7-takeover.md`、本报告第六节、`README.md`、`ROADMAP.md` |
| GitHub 推送 / CI / 草稿 PR | 推送与 CI ✅；草稿 PR ⛔ 凭据阻塞（HTTP 401） | 远端 `7167be2…`；Actions success（run 50276655341）；compare ahead_by=4/files=74；见 `docs/phase4-7-takeover.md` 第七节 |
