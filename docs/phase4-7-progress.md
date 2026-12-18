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
