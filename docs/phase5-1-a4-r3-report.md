# Phase 5.1-A4-R3 整改与验收报告

日期：2026-12-21。工作区：`/home/cuizhekai/Projects/EventCamera`，分支 `feat/network-camera-v1`，基线 `66676c7`，R2 本地提交 `9be5281`。本轮仅本地提交与隔离测试：不推送 GitHub、不替换正式部署、不改网络配置、不开启常驻服务。临时 Qwen 仅绑定 Jetson 回环并经 SSH 本地转发，退出后端口与进程已复查释放。

## 1. 结论总览

| 验收面 | 状态 | 证据 |
| --- | --- | --- |
| 先补失败测试再修筛选 | PASS | `results/phase5_1_a4_r3/repro/r3_tests_before.log`：修复前 `Ran 11 tests ... FAILED (failures=10, errors=5)`；修复后 `r3_tests_after.log` 17 项 OK。 |
| 原框坐标/边缘截断/目标像素质量 | PASS（离线逻辑） | 扩边背景不再计入面积、清晰度、细节与反光；`tests/test_phase5_1_a4_r3.py` 全通过，`event_sim.cpp` 输出 `crop_rect` 且仅在原框∩裁剪∩帧内计算质量。 |
| 同源平移/镜像/压缩去重与 150 ms 间隔 | PASS | 平移 2 px、镜像、JPEG35 只算 1 个视角；质量序 1000/1300/1040 ms 不再选中 40 ms 对；静止自动保持“未确定”、手动点选可立即复核；转动物体选到有间隔的不同视角。 |
| 六组合成扩边压力（自动路径） | PASS | 真实 Qwen 自动复核：6 组 `model_requests=0`、`notifications=0`、6/6 未命名、状态 `uncertain`，没有任何无效请求或确定播报。 |
| 清晰恢复正例（真实 Qwen） | PASS（含 1 个模型错误） | 6 组各 1 次真实请求、6/6 解析成功、5/6 正确；`usb_003 → 其他`，如实列为失败，不调阈值掩盖。 |
| R2 原始记录保留与勘误 | PASS | R2 audit 60 条 / 36 请求 / 24 拒绝，ABC 36 条 / 36 请求；`auto_review/erratum_r2_audit.json` 明确勘误旧口径“48 条/12 图”，并单列 `user_selected=True`。 |
| 1024 vs 4096 上下文与拼图截断 | PASS（记录差异）/ FAIL（1024 大拼图） | 4096 下三档拼图全部 200/解析成功、`truncated=0`；1024 下标准拼图通过，两张大拼图 1200/1384 tokens 超过上下文，服务端 HTTP 400（不是静默截断）。 |
| Jetson 隔离版本与编译 | PASS | 17/17 文件哈希与本地一致；CUDA sm_87 + TensorRT 编译 `FULL_BUILD=0`；4 个 C++ 测试通过；Jetson Python 63 项 OK（skipped=4）。 |
| 15 秒 C922 双声道有效信号 | BLOCKED | 脚本与只读 dry-run 已就绪（Jetson 上 `ready_for_capture=true`），未获用户同意，未打开采集。 |
| 120 秒声画联合 | BLOCKED | 脚本与只读 dry-run 已就绪，未获同意，未打开采集；物理拔插另行约定。 |
| 实机物品全链路与独立盲测 | BLOCKED | 需用户在 C922 前操作 U 盘/手机并同意录制；无合格视频分母，冻结门槛全部保持 BLOCKED。 |
| 第二台电脑 / 真手机 / 跌倒 / 正式部署 | BLOCKED | 未执行；跌倒沿用历史 16/30、误报 9/40，不作安全保证。 |

## 2. 先复现后修复

基线新增 11 项 R3 测试，在改动前留存 `Ran 11 tests ... FAILED (failures=10, errors=5)`（`repro/r3_tests_before.log`）。失败的每一类都有对应实现改动：

1. `src/event_sim.cpp`：候选 JSON 新增 `crop_rect`（原框之外每边扩 `max(6, side/4)` 的实际裁剪坐标）；质量指标改为只在 `c.box & img_rect` 上计算，背景不参与 sharpness/saturation/reflection。
2. `src/object_evidence.py`：新增 `split_target_crop(image, rect_px, crop_rect_px, frame_w, frame_h)`，用原框∩裁剪∩帧界得到 `effective_rect_px`；`CropItem` 记录 `crop_rect_px`/`effective_rect_px`/`geometry_error`；面积、清晰度、细节、反光与视图特征只在目标像素上计算。几何不一致时保留占位证据并在 `select()` 以 `invalid_geometry` 拒绝。
3. 视角去重：`view_feature`（32×32 灰度零均值）+ `view_similarity`（允许镜像与 ±2 格平移）+ `same_view(threshold=0.93)`；选帧与**所有已选帧**逐一检查视角与 `abs(Δts) < 150 ms`。自动需 2 个清晰不同视角，手动点选 `user_selected=True` 只需 1 个；静止/同视图保持“未确定”，新清晰证据到来自动复核。
4. `src/object_review.py`：候选解码后立刻拆分原目标并覆盖 `sharpness`/`mean_saturation`/`reflection`；`add_crop` 传原框与 `crop_rect`；证据元信息增加 `target_pixels_only/native_pixels_only/upscaled=false`。
5. 测试夹具修正而非放宽断言：`tests/test_phase5_1_a4_objects.py` 原先用 1–2 px 平移模拟新时刻，被 R3 去重判为同视图，改为交替 0°/18° 旋转；`tests/test_phase5_1_a4_worker.py` 的 stale 用例在满负载全量测试下偶发未派发，仅把喂帧窗口 0.9 s 放宽到 1.2 s、等待 3 s 放宽到 5 s，仍要求 3 个不同视角与 `discarded_stale ≥ 1`。
6. `scripts/run_jetson.py` 新增可选 `--vlm-ctx`（默认仍为 1024，不改正式默认），便于隔离实机以 4096 上下文运行大拼图；`--vlm-ctx < 512` 显式拒绝。

## 3. 真实 Qwen 自动复核（`user_selected=False`）

隔离服务：Jetson `llama-server 1.1.1-dev (commit 08c00f2)`，模型 `Qwen3.5-2B-Q4_K_M.gguf` SHA256 `aaf42c8b…9223`，投影 `mmproj-Qwen3.5-2B-F16.gguf` SHA256 `7035e9cb…30c7`，`--reasoning off --reasoning-budget 0`；口径与正式提示词/拼图一致。逐条原始记录：`results/phase5_1_a4_r3/auto_review/qwen_r3_eval.json`。

| 条件 | n | 真实 HTTP 请求 | 解析成功 | 正确 | 错误 | 未命名 | 通知 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 合成扩边 48×36（六组 U 盘、cell phone 提示） | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| 清晰恢复（原生 96×72，0°/15° 两视角） | 6 | 6 | 6 | 5 | 1 | 0 | 6 | 1.629 s |
| 无框片段 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- 六组压力样本按 R2 复现几何构造：公开审计图等比 `thumbnail((48,36))` 放入灰色 72×54 画布，第二帧水平移 2 px，原框 `(100,100,48,36)`，1000/1250 ms 两帧，`select 1300 ms`；R2 下六组被当作可用证据并回答“其他”，R3 下全部在质量门等待。
- 清晰恢复唯一的错误：`usb_003 → 其他`（模型看到了“棕色挂绳/黑色包”），已保留原始 structured output、usage 与拼图布局，未重试掩盖。
- 无框片段 3 行无候选，`no_box_rows=3`、0 请求、0 通知，原始记录保留。

## 4. 静态 `user_selected=True` 单列与 R2 勘误

| 条件 | n | 请求 | 解析成功 | 正确 | 错误 | 质量门拒绝 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neutral（640×640） | 12 | 12 | 12 | 12 | 0 | 0 | 1.791 s |
| packet（240×180） | 12 | 12 | 12 | 12 | 0 | 0 | 1.799 s |
| mid（96×72） | 12 | 12 | 12 | 11 | 1 | 0 | 1.616 s |
| small（48×36） | 12 | 0 | 0 | 0 | 0 | 12 | 0 |
| small_nohint（48×36 无候选） | 12 | 0 | 0 | 0 | 0 | 12 | 0 |

- R3 代码下复跑的静态探针合计 60 条、36 请求、24 拒绝，与 R2 原始记录一致；`mid/phone_023 → 耳机盒` 仍为唯一静态错误。逐条：`results/phase5_1_a4_r3/static_user_selected/qwen_static_eval.json`。
- 这些是静态探针且 `user_selected=True`，与第 3 节自动路径分开列示，不计入冻结视频门槛。
- `auto_review/erratum_r2_audit.json` 从 R2 原始 JSON 自动汇总：R2 audit **60 条 / 36 次请求 / 24 次拒绝**，ABC **36 条 / 36 次请求**；明确勘误交接材料中“48 条记录仅 12 张图”的旧口径。R2 原始文件未改动。

## 5. 上下文 1024 与 4096 的标清差异

用生产 `build_review_packet(max_width=1600, jpeg_quality=90)` + `build_review_prompt` + `call_vlm_bytes(max_tokens=640)`，三档拼图各发一次真实请求：

| 拼图 | 尺寸 / 字节 | prompt tokens | 4096 | 1024 |
| --- | --- | ---: | --- | --- |
| standard_3x96x72 | 336×302 / 14.7 KB | 457 | 200，parse_ok，`finish=stop` | 200，parse_ok |
| large_3x480x360 | 1472×590 / 72.7 KB | 1200 | 200，parse_ok，`truncated=0` | HTTP 400：`request (1200 tokens) exceeds the available context size (1024 tokens)` |
| max_3x480x480 | 1472×710 / 91.4 KB | 1384 | 200，parse_ok，`truncated=0` | HTTP 400：`request (1384 tokens) exceeds the available context size (1024 tokens)` |

- 三档 `packet_layout.upscaled=false`、`scale=1.0`，拼图自身无放大/截断；服务端日志 `truncated = 0`（4096）。
- 1024 不是静默截断而是直接 400：正式 `run_jetson.py` 默认 `-c 1024` 在 3×480 原生裁剪场景会失败。隔离实机脚本因此显式加 `--vlm-ctx 4096`；这是已知限制/后续项，不通过降低门槛掩盖。逐条：`context_compare/context_probe_ctx{4096,1024}.json`。

## 6. 隔离版本、编译与测试

- 本地工作树 17 个 R3 相关文件逐文件 SHA256 导出到 Jetson `/tmp/ec_r3_build`，`tools/phase5_1_a4_r3_verify_hashes.py` 复核 `checked=17, matched=17, status=PASS`；清单见 `results/phase5_1_a4_r3/version_manifest.json`。未覆盖 `/tmp/ec_r2_build_frozen` 或 `~/EventCamera` 正式树。
- Jetson 隔离编译：CUDA `sm_87` + TensorRT，`FULL_BUILD=0`；`test_object_ipc / test_gate / test_tracker / test_frame_seq` 全通过（`jetson_r3_build.log`）。`scripts/run_jetson.py` 后续仅改 Python 参数，C++ 源码未再变化。
- 测试：R3+工具 17 项 OK；A4/R1/R2/R3 核心 85 项 OK（skipped=2）；全量 `unittest discover` **466 项 OK（skipped=4）**；Jetson Python **63 项 OK（skipped=4）**。本机跳过：系统 Python 无 OpenCV 2 项、`EC_R1_VLM_URL` 未设 1 项、`EC_R2_VLM_URL` 未设 1 项；Jetson 跳过：公共审计图不在该主机 2 项、`EC_R2_VLM_URL` 未设 1 项、playwright 未安装 1 项。`git diff --check` 通过。
- 临时 VLM 收尾：`vlm_cleanup_check.log` 记录 `LOCAL_PORT_18099=FREE` / `JETSON_LLAMA_SERVER=NONE` / `JETSON_PORT_18099=FREE`。

## 7. 已准备的实机脚本与 BLOCKED 项

以下均为离线就绪、未打开摄像头/麦克风：

| 脚本 | 用途 | 当前状态 |
| --- | --- | --- |
| `tools/phase5_1_a4_r3_audio_signal_check.py` | 15 s 双声道：采样率、每声道 RMS/能量/峰值、削波、丢帧、overrun | Jetson `--dry-run` `ready_for_capture=true`；真实执行需 `--consent-capture`，未执行 → BLOCKED |
| `tools/phase5_1_a4_r3_av_joint_check.py` | 120 s 声画：有效帧率、帧间隔/丢帧、音频缺口、同步偏差、内存、断流恢复 | Jetson `--dry-run` `ready_for_capture=true`；物理拔插另约，未执行 → BLOCKED |
| `tools/phase5_1_a4_r3_object_acceptance.py` | `snapshot/record/blind/evaluate/selftest`：自动模式全链路、盲测与门槛评分 | 离线 mock 自测通过；真实物品操作未开始 → BLOCKED |
| `docs/phase5-1-a4-r3-operator-guide.md` | U 盘晃动→停住→转动露接口→短遮挡→拿走→换手机、负例与 30+30 盲测操作提示 | 已交付，待用户同意 |

同意前所有真实采集命令都以退出码 2 拒绝（`--consent-capture` / `--consent-record`）；脚本只保存聚合统计，不保存图像、原图、PCM/录音或凭据。冻结门槛沿用 `results/phase5_1_a4/thresholds_frozen.json`：清晰 U 盘召回 ≥80%、U 盘误判手机 ≤5%、手机召回 ≥85%、IoU≥0.5 ≥85%、页面 P95 ≤5 s、10 s 内重复通知 0、每类 ≥30 独立视频且按物品/批次隔离；未命名数、错绑、换 ID、请求数与分母由 `evaluate` 自动汇总。缺真值框时 IoU 门 BLOCKED，不会跳过后报 PASS。

## 8. 失败清单与后续

1. **真实模型错误**：`clear_recovery/usb_003 → 其他`，已保留原始输出；不是筛选问题，不通过改阈值掩盖。
2. **静态错误**：`mid/phone_023 → 耳机盒`，与 R2 一致。
3. **1024 上下文不足**：大拼图 1200/1384 tokens 直接 HTTP 400；隔离实机用 4096，正式默认值未改。
4. **全量测试偶发**：满负载下 worker stale 用例曾 1 次未派发；仅加长喂帧/等待窗口后复跑全量 OK，断言未放宽。
5. **实机全部 BLOCKED**：待用户同意后按操作手册执行；未获许可项目不写 PASS。
6. **跌倒告警 / 正式部署 / 多端**：沿用 BLOCKED，未替换服务、未推送仓库。

## 9. 复现、回退与隐私

复现脚本：`tools/phase5_1_a4_r3_repro.sh`（`EC_R3_VLM_URL` 未设时不重跑真实模型，仅保留既有原始记录；`EC_R3_CTX_LABEL` 指定 1024/4096 标签）：

```bash
bash tools/phase5_1_a4_r3_repro.sh
```

关键文件 SHA256（完整清单见 `results/phase5_1_a4_r3/version_manifest.json`）：

```text
59c855831a1f984a72a308838b67b26b9d8fc4d88cf0f14ca94c223f0f721b6b  src/event_sim.cpp
e96772c2f4a71ed4136a3cd1b757d5938038d9f2f3e1f9d940581eb7bbbbd8df  src/object_evidence.py
f2c5da19ede7789642089835670f56c1d7f1ac7c5bef32b98c6a5bf0493255a7  src/object_review.py
c684a50fae605f18b76a6f0533935d934e1d6ae42ab443afef059b4e60a874d9  tests/test_phase5_1_a4_r3.py
6b4e570cf9af854864e341725afa5f459777c50e322b1cf847e2d2941ebd1057  results/phase5_1_a4_r3/auto_review/qwen_r3_eval.json
b33d57bedce625fde24b6c501b36fa4654a07b4660a261ac5ff1d347406ba285  results/phase5_1_a4_r3/context_compare/context_probe_ctx4096.json
```

回退：本轮提交将在本地生成，提交号见文末；`git revert <R3提交>` 即可，不改写历史。运行期不做静默降级：恢复上一提交才能关闭新的质量门。

隐私：未提交家庭画面、原始录音、模型权重、凭据或设备地址；公开图仅用于合成筛选压力测试，明确标注不是实机证据。临时 VLM 只监听 Jetson 回环，退出后已复查端口释放。

R3 本地提交号：`f001304caecc18234dcee62d2e52a79c97a599b0`（代码与证据）；紧随其后的文档补记提交仅记录本提交号与交付物 SHA256。
