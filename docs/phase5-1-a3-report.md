# Phase 5.1-A3 收尾报告（待 Codex 复核）

日期：2026-12-20 · 仓库：`/home/cuizhekai/Projects/EventCamera` · 分支：`feat/network-camera-v1` · 基线：`20eb1bc`

本报告只记录本地工作。没有推送 GitHub，没有部署正式版本，没有改网络/路由/防火墙。Jetson 仍不可达，所有涉及实机的项目标为 BLOCKED。A4 开发记录见 `docs/phase5-1-a4-report.md`（单独提交）。

---

## 0. 接管核对与现场保护

- 交接目录 `/home/cuizhekai/Projects/EventCamera-Handoff-DeepSeek-A3`：`sha256sum -c SHA256SUMS` 全部成功。
- `git status -sb`：`feat/network-camera-v1...origin/feat/network-camera-v1 [ahead 6]`，HEAD `20eb1bc`。
  `git bundle verify committed.bundle` 通过（HEAD = 20eb1bc）。
- `git apply --reverse --check A3-tracked.patch` 通过：旧账号的 A3 修改已存在，**未反向应用**、未覆盖。
- 旧账号已完成并保留：`src/event_sim.cpp`、`src/fall_tracker.py`、`src/vlm_worker.py` 的 A3 改动，2 个 A3 测试与 3 个 A3 工具，`results/phase5_1_a3/` 原始证据，`.workbuddy/` 记忆目录。
- 运行测试前把新证据写入 `results/phase5_1_a3/retest_final/`，测试临时目录改用 `tempfile.mkdtemp` 私有目录，**不再覆盖**原始 `results/phase5_1_a3/` 下的旧证据。
- `c922.patch`：检查 `src/live_capture.h` 仅有 `next(cv::Mat&)`、`src/event_sim.cpp` 无 `source_frame_seq` 写入 → 确认缺失；`git apply --check` 通过后应用。

## 1. 本轮补齐的 A3 工作

### 1.1 测试噪声与资源泄漏

- `tests/test_phase5_1_a3_integration.py`：`MockModel` 写回客户端时捕获 `BrokenPipeError/ConnectionResetError`；测试服务改为 `daemon_threads` 的 `QuietHTTPServer`；`WorkerHarness.stop()` 关闭子进程 stdout 管道并 `server.shutdown() + server_close()`。临时目录改为每测试独立 `mkdtemp` 并清理。
- `tests/test_phase5_1_a2_no_evidence.py`：同样修复未关闭的 socket / stdout 管道与模型服务写回噪声。
- 复跑时加 `-W error::ResourceWarning`，无 ResourceWarning、无 BrokenPipe 堆栈（`results/phase5_1_a3/retest_final/a3_tests.log`、`a1_a2_87.log`、`all_tests.log`）。

### 1.2 正式页面 `netcam/web/watch.html` 回归与计时

旧测试只验证 `src/dashboard.html`，不能代表正式页面。本轮：

- `netcam/web/watch.html` 的 `/api/v1/alerts` 轮询从 15 s 改为 1 s，使新告警在 3 s 内可见（端点仅本机回环、记录数上限 200）。
- `tests/test_phase5_1_a3_page_timing.py` 改为加载正式 `netcam/web/watch.html`，并单独测量：
  - 连续轨迹写入 → `alerts.json` 更新时间；
  - 连续轨迹写入 → 正式页面 `#alerts` 实际出现「告警 / 倒地」时间。
- 新增「原始正常、最终告警」真实页面回归：mock 模型返回 `normal/人员静止`，连续轨迹与触发同人几何吻合时升级为 `alert`；检查接口记录 `level=alert`、`text==description` 含「倒地」、`raw_vlm.level=normal`，并检查正式 `watch.html`（`.lv-alert` 显示「告警」、描述「倒地」）与旧 `dashboard.html`（`#feed` 显示「倒地/告警」且不再显示「人员静止」）。
- 两页面均增加实验功能提示：跌倒时序告警未达离线目标，不能作为可靠安全告警单独依赖（dashboard 内嵌 HTML 也同步更新）。

实测（`results/phase5_1_a3/retest_final/page_timing.json`，正式 `watch.html`）：

| 指标 | 结果 | 目标 |
|---|---:|---:|
| 轨迹写入 → `alerts.json` 更新 | 42.48 ms | ≤3000 ms |
| 轨迹写入 → 正式页面可见「告警/倒地」 | 994.57 ms | ≤3000 ms |
| 告警条数 | 1 | 恰好 1 |

### 1.3 C922 USB 序号与断流语义

- 已应用 `c922.patch`：`LiveCapture::next(frame, source_seq)` 在同一把锁内取 `read_` 与最新帧；`event_sim` 为 USB 源写 `source_kind=usb / source_protocol=v4l2 / source_frame_seq`。
- 新增 `src/frame_seq.h`（`FrameSequenceGate`，纯 C++）并在 `event_sim.cpp` 接入：
  - 全零序号不接受；旧/重复序号不接受；跳号合法；
  - 超过 1.5 s 无新序号 → 离线；断流期间不处理、不发布、不伪造新帧；
  - 恢复后首个**真正前进**的序号才重新上线；
  - `reconnect_attempts`（尝试）与 `reconnect_successes`（成功）分开统计。
- `src/live_capture.h`：读帧失败后持续尝试重连（每次 500 ms），成功重开只记成功后仍须等新帧才显示在线；`next()` 超时返回 false，不再让 `event_sim` 退出。
- `src/event_sim.cpp`：USB 无新帧时写 `stream_state=offline/reconnecting`、`source_fps=0` 并继续主循环；服务层沿用既有 `X-Frame-Fresh: 0` 重发旧快照（不推进 `X-Frame-Seq`）。
- 新增 `tests/test_frame_seq.cpp`（编译运行）与 `tests/test_phase5_1_a3_usb_seq.py` 包装测试：覆盖全零、跳号、静态新帧、重复旧帧、停止与恢复、USB 物理断连、attempt/success 分开计数；并静态校验 `next()` 同锁读写与 `event_sim` 离线分支。
- C++ 语法检查：`g++ -std=c++17 -fsyntax-only -Wall -Wextra` 使用 Jetson rootfs 的 OpenCV 4.5 头文件检查 `src/event_sim.cpp` 通过（仅语法，不是 Jetson 构建/运行）。
- **BLOCKED**：Jetson 实机 C922、USB 物理断连实测、`usb_watch_smoke.py` 三视口冒烟（桌面 2 + 手机尺寸 1，不是三台实体设备）需设备在线后执行。

## 2. 跌倒评测与风险结论（沿用并复核旧结果，未改阈值）

### 2.1 真实 YOLOv8n ONNX（笔记本 CPU）结果

模型：`models/yolov8n.onnx`，onnxruntime CPU；**不是 Jetson YOLO11n TensorRT**，不能当作实机指标。检测只取第一人且 ID 固定为 1，接入生产 `src/fall_temporal.py`，100 ms 节拍。

| 指标 | 分子/分母 | 结果 | 门槛 | 状态 |
|---|---:|---:|---:|---|
| 落地 [0,3000] ms 及时命中 | **16 / 30** | 0.533 | ≥0.90（≥50 例） | FAIL，样本不足 |
| 困难负例误告 | **9 / 40** | 0.225 | ≤0.05（≥100 例） | FAIL，样本不足 |

- 误告事件：`adl-10, adl-11, adl-30, adl-31, adl-32, adl-34, adl-35, adl-37, adl-38`；推理耗时均值 19.51 ms / P95 20.95 ms（4004 帧，笔记本 CPU）。
- 失败原因已拆分（`results/phase5_1_a3/fall_failure_analysis.json`，背景差分代理几何 + 完整 70 段序列）：
  - 30 次跌倒中：严格 [0,3000] ms 命中 5；提前预警 0；**姿态证据不足 23**；发布失败 2；
  - 40 次困难负例误告 5（`adl-11, adl-30, adl-38, adl-39, adl-40`）。
  - 与 YOLOv8n ONNX 的差异来自几何来源不同（代理框 vs 检测框），两者均未达标。
- 结论：召回/误报门槛 **FAIL**；样本量不足（30 正例 / 40 负例）；按人员隔离 **BLOCKED**（UR Fall 无受试者标识）。`--fall-temporal` 保持默认关闭（实验开关），页面已明确提示，不得当作可靠安全告警。真实 Jetson 跟踪、独立人员测试和页面可见时间重评 **BLOCKED**。

### 2.2 手持物裁剪审计（A3 工具结果，供 A4 参考）

- `results/phase5_1_a3/crop_audit.json`：180 张样本，原始像素裁剪最小 10×16、最大 330×148，覆盖率最小 0.0274 / 均值 0.0613；离线静态审计算法归因错误 0/180。运行期错误归属率 **BLOCKED**（无相机帧）。
- 已复核 `event_sim.cpp`：无确认人员时不选取物体（`hand_crop_person < 0` → `reason=no_person_box`），修复了「无人时任意选物」风险；现有 2% 人体框重叠过滤与 COCO 白名单仍会漏掉 U 盘，A4 以独立候选与连续追踪解决。

## 3. 测试与复现

- A3 测试（15 项，`-W error::ResourceWarning`）：`tests.test_phase5_1_a3_integration`（10）、`tests.test_phase5_1_a3_page_timing`（2）、`tests.test_phase5_1_a3_usb_seq`（3）→ OK，`results/phase5_1_a3/retest_final/a3_tests.log`。
- A1/A2 保留 87 项 → OK，`results/phase5_1_a3/retest_final/a1_a2_87.log`。
- 全量套件：`Ran 381 tests ... OK (skipped=2)`，`results/phase5_1_a3/retest_final/all_tests.log`。
- C++ 单元测试 `tests/test_frame_seq.cpp` 编译运行 PASS；`g++ -fsyntax-only` 检查 `event_sim.cpp` 通过。

复现命令（仓库根目录）：

```bash
A3_PAGE_TIMING_OUT=results/phase5_1_a3/retest_final/page_timing.json \
  .venv-r3/bin/python -B -W error::ResourceWarning -m unittest -v \
  tests.test_phase5_1_a3_integration tests.test_phase5_1_a3_page_timing \
  tests.test_phase5_1_a3_usb_seq

.venv-r3/bin/python -B -W error::ResourceWarning -m unittest -v \
  tests.test_alert tests.test_alert_audit tests.test_alert_dedup tests.test_audio_context \
  tests.test_eval_metrics tests.test_fall_temporal tests.test_p48_vlm_output tests.test_recorder \
  tests.test_phase5_1_a2_alert_feed tests.test_phase5_1_a2_fall_stream \
  tests.test_phase5_1_a2_no_evidence tests.test_phase5_1_a2_regressions

.venv-r3/bin/python -B -W error::ResourceWarning -m unittest discover -s tests

# 跌倒/裁剪/声音审计（离线，原始证据保持不变时只需读取）
.venv-r3/bin/python tools/phase5_1_a3_yolo_eval.py --model models/yolov8n.onnx \
  --sequences /home/cuizhekai/datasets/EventCamera/urfall_sequences \
  --out results/phase5_1_a3/yolo_onnx
.venv-r3/bin/python tools/phase5_1_a3_failure_analysis.py
.venv-r3/bin/python tools/phase5_1_a3_crop_audit.py
```

## 4. 逐项状态

| 项 | 状态 | 说明 |
|---|---|---|
| 交接完整性与现场保护 | PASS | sha256、bundle、reverse check 全部通过；未覆盖旧证据 |
| 进程级告警链路（11 项旧测 + 新增） | PASS | 连续轨迹独立发布、模型阻塞不阻断、多人去重、重启隐藏、会话切换、轮转、长流、文案统一 |
| 正式页面 `watch.html` 可见计时 | PASS | 994.57 ms（≤3 s），恰好 1 条 |
| 测试资源泄漏与 BrokenPipe 噪声 | PASS | 去掉 `-W error::ResourceWarning` 通过 |
| C922 序号补丁与纯逻辑回归 | PASS | 补丁已应用；`frame_seq` 用例通过；`event_sim.cpp` 语法检查通过 |
| Jetson/C922 实机与 USB 断流实测 | BLOCKED | `ssh jetson` 握手被关闭；路由经 Mihomo，未改网络 |
| 跌倒召回/误报（离线） | **FAIL** / 部分验证 | YOLOv8n ONNX 16/30、9/40；代理几何 5/30、5/40；均未达门槛，保持实验开关并在页面明示 |
| 推送/部署/上线 | 未执行 | 按要求等待 Codex 复核 |
