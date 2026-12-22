# Phase 5.1-A4-R1 整改与验收报告

日期：2026-12-20。执行范围：`/home/cuizhekai/Projects/EventCamera`。本轮只做本地提交，不推送 GitHub、不部署正式服务、不修改网络配置、不修改历史提交。

## 1. 结论总览

| 验收面 | 状态 | 说明 |
| --- | --- | --- |
| 模拟逻辑 / 单元回归 | PASS | R1 失败用例先复现后修复，22 项 R1 测试 + 49 项基线测试通过；全量测试另列。 |
| 正式进程（统一启动入口、内存 IPC） | PASS（隔离环境） | 子进程命令、清单、开关依赖有测试；Jetson 隔离目录完成 CUDA/TensorRT 编译与 C++ 测试。未切换正式进程。 |
| 图像隐私 | PASS（源码 + IPC 单测） | 默认关闭导出，摘要式 abstract UNIX socket，无 `object_candidates.jsonl`；无磁盘回退。 |
| 真实 Qwen 模型调用链 | PASS | 真实 `Qwen3.5-2B-Q4_K_M` + mmproj，12 张公开授权图片的 A/B/C 实际 HTTP 推理，非 Mock。 |
| 冻结识别门槛（U 盘召回等） | BLOCKED | 真实独立视频U盘/手机各 ≥30 段缺失；静态图片仅作补充，不降低门槛。 |
| 实机（C922 / 物理物品操作） | PARTIAL | C922 可见且无独占占用；无法远程手持、遮挡、换物，相关视频项 BLOCKED。 |
| 多端（电脑/手机/其他电脑/蜂窝） | PARTIAL | 正式页经网关登录、桌面点击与移动端仿真的闭环通过；第二台电脑、蜂窝网络、远程权限未验收。 |
| 跌倒告警 / 音频 | BLOCKED（沿用既有结论） | 跌倒离线 16/30、误报 9/40 未达标；本轮不宣称可作安全保障。 |

## 2. 复现：先写失败测试再改代码

修复前证据保存在 `results/phase5_1_a4_r1/`：

- `repro_expiry_before.log`：以 `ObjectWorkerHarness` 默认参数每 200 ms 喂 U 盘 + 人物行 2.6 s，停止写候选 6.2 s 后 `object_tracks.json` 仍为 `confirmed/U盘`；补一条空候选心跳后才变为 `[]`。
- `r1_tests_before.log`：`Ran 8 tests ... FAILED (failures=4, errors=3)`，覆盖过期、启动开关、隐私、页面选择等缺口。
- `real_model_schema_before.log`：真实 Qwen 在生产 `json_object` schema 下 180 token 返回空 `content`，`parse_failed`。
- `real_model_384_probe.log`、`real_model_640_probe.log`、`real_model_strict_before_retry.log`：按阶段保留 384/640 token、严格 schema 前后的真实失败数据，未删除或掩盖。

失败用例固化为 `tests/test_phase5_1_a4_r1.py`（20 项离线 + 2 项真实模型相关）；先看到失败再改实现。

## 3. 代码整改

### 3.1 持续追踪与过期

- `src/object_tracking.py`：`retire_expired(now_ms, reason)` 独立于输入行清理；`ingest_row(..., present_keys=...)` 让在位静止物体保持 `last_seen_ms`，不误标遮挡。
- `src/object_review.py`：`tick(now_ms, force_publish)` 每 50 ms 由 worker 调用，先到期清理再读用户选择；`_presence_keys()` 用行级 320×180 context 的颜色直方图复核轨迹位置（背景≈0.445、物体≈0.99，阈值 0.55），只保持已有轨迹，不恢复旧标签。正常输入下最后有效观测 +1 s 容忍期后 2 s 内撤销过期确认。
- 结果：停止写候选、空候选心跳、连续静止、移出画面、整路停流、换物与换相机均有回归用例。

### 3.2 统一启动入口与图像隐私

- `scripts/run_jetson.py`：新增 `--object-tracking/--object-config`；`resolve_object_tracking()` 在 `--no-vlm` 时显式禁用并写明 `vlm_disabled_by_no_vlm`；开启时后端加 `--object-export --object-ipc <name>`，worker 加同名 `--object-ipc`，关闭时加 `--no-object-export` 且 worker 不带图像参数；清单记录开关、原因、配置 SHA256、IPC 名、模型与权重/投影文件 SHA256。
- `src/object_ipc.h`：Linux abstract UNIX socket（无文件系统节点），4 字节长度前缀帧、2 MiB 上限、非阻塞；无消费者/慢消费者/断连/超限整帧丢弃并计数，关闭慢客户端。
- `src/event_sim.cpp`：`object_export` 默认 `false`；仅消费者已连接且显式开启时才裁剪编码；每 tick 都发送含空 `candidates` 的心跳及行级 `context_b64`；删除 `object_candidates.jsonl` 写盘路径，无磁盘回退。关闭或无消费者时零额外编码。
- `src/vlm_worker.py`：`--object-ipc` 为默认输入源，`--object-candidates` 仅用于离线合成测试；`object-reader`、`object-tick`、`object-review` 三线程独立运行；危险告警忙碌时普通物品不派发。

### 3.3 正式页闭环

- `netcam/web/watch.html`：点击跟踪框与拖拽框选（≥8 px 区分），`mapClientToSource()` 处理 `object-fit: contain` 黑边、side-by-side 左半幅、旋转 0/90/180/270；POST `/api/v1/object_select` 带源帧像素坐标，1.5 s 同 key 节流与在途互斥；无框与失败有明确 toast，视频继续播放。
- `getState()` 中 `overlay_visible` 只定义一次（断流遮罩），新增 `object_overlay_visible`（物品框遮罩）；四种开关组合用真实 canvas 验证。
- 旧响应失效：`objectPollSeq/objectAppliedSeq` 单调序号 + `OBJECT_TRACK_STALE_MS=2200`，轮询失败/超时清框并提示“识别暂不可用（视频继续播放）”。
- `netcam/gateway.py`：`POST /api/object_select` 校验 JSON 必须为对象，否则 400；匿名/过期会话 401。
- `src/object_review.py`：`object_select.json` 校验 mtime ≤5 s、camera/session 匹配现役轨迹、track_key 或 rect IoU+中心包含匹配；拒绝原因与计数进入统计。
- 闭环测试：经网关正式登录 → 点框 → worker 复核 → 页面显示 `U盘`；同时断言 runtime 内无 `crop_b64`。

### 3.4 真实 Qwen 模型结构化输出（本轮新发现并修复）

真实 Jetson llama-server 行为与 Mock 不同，按阶段实测：

1. 原 `json_object` + 无界 `visible_evidence`、180 token：空 `content`（推理耗尽预算），`parse_failed`。
2. 有界字符串 + 384/640 token、`json_object`：服务端**忽略 schema**，仍出现截断字符串。
3. 改用严格 `json_schema` 后仍会因长 system prompt 耗尽推理预算；将 `OBJECT_REVIEW_SYSTEM` 缩短为指令式，并保留单轨细节在 `build_review_prompt()`。
4. `call_vlm_bytes()` 增加一次有界重试；`stats['requests']` 如实统计每次真实 HTTP 请求。
5. C 条件把三张裁剪拼成一张大图时，模型仍耗尽推理预算（7/12 解析失败）；改为三个独立 `image_url` 输入后，模型真正收到多帧图像，C 条件重跑结果单独保存在 `results/phase5_1_a4_r1/real_model_C_multiframe.log`，失败前数据保留在 `before_multiframe_fix/`。
6. 根因确认：该 llama-server 对 Qwen3.5 默认 `reasoning=auto`， thinking 会吞掉生成预算。隔离服务器加 `--reasoning off --reasoning-budget 0` 后，同一输入 2.9 s 返回完整 JSON；这是真实模型运行配置要求，不通过预设答案规避。最终 A/B/C 见 `real_model_abc_infer_final.log`，开启 reasoning 的失败数据保留在 `before_reasoning_off/`。

修改文件：`src/object_review.py`（`OBJECT_REVIEW_SYSTEM`、`OBJECT_REVIEW_SCHEMA`、`call_vlm_bytes()`）、`tools/phase5_1_a4_r1_abc_infer.py`、`tests/test_phase5_1_a4_r1.py`。

## 4. 测试与证据

| 项目 | 结果 | 日志 |
| --- | --- | --- |
| R1 回归（含真实模型用例） | `Ran 22 tests in 30.836s ... OK` | `results/phase5_1_a4_r1/r1_tests_after.log` |
| 基线 A3/A4 五模块 | `Ran 49 tests in 48.217s ... OK` | `results/phase5_1_a4_r1/baseline_after.log` |
| 全量 `unittest discover -s tests` | `Ran 437 tests in 142.739s ... OK (skipped=3)` | `results/phase5_1_a4_r1/all_tests_after.log` |
| C++ 内存 IPC（本机） | `test_object_ipc OK (sent=4, dropped=4, slow=1)` | `Makefile` / `build/test_object_ipc` |
| C++ 隔离编译（Jetson） | `BUILD_EXIT=0`，CUDA sm_87 + TensorRT 链接成功 | `results/phase5_1_a4_r1/jetson_isolated_build_redacted.log` |
| C++ 测试（Jetson 隔离目录） | `test_object_ipc/test_gate/test_tracker/test_frame_seq` 全通过 | `results/phase5_1_a4_r1/jetson_cxx_tests_redacted.log` |

全量测试中的 skipped 单列（3 项，均非本轮失败）：
1. `test_p45_credibility.TestPhase45Credibility.test_a1_4_label_shuffle_invariance_and_negative_control` — 系统 python 无 OpenCV；
2. `test_p45_credibility.TestPhase45Credibility.test_a1_5_real_jpeg_decode_distinguishes_preview_vs_event_plane` — 同上；
3. `test_phase5_1_a4_r1.TestRealQwenStructuredOutputR1.test_real_qwen_multimodal_response_is_structured_not_preset` — 未设置 `EC_R1_VLM_URL` 时跳过；本轮已设置该变量并单独跑通（见上表 22 项）。

## 5. 真实模型评测

### 5.1 环境与隔离方式

- 通过 SSH 别名 `jetson-wifi` 可达（未改网络）；`jetson` 的 USB 直连链路仍返回 `Connection closed ... port 22`。
- Jetson：`jetson-desktop`，L4T R36.4.4，aarch64，Python 3.10.12，Pillow 9.0.1，NumPy 1.21.5，CUDA 12.6。
- C922 Pro 映射到 `/dev/video0`、`/dev/video1`；`fuser -v /dev/video0 /dev/video1` 无占用者（退出码 1）。
- 模型：`models/vlm/Qwen3.5-2B-Q4_K_M.gguf` 与 `mmproj-Qwen3.5-2B-F16.gguf`；`llama-server 1.1.1-dev (commit 08c00f2)`；以隔离端口 18099 启动，未占用/切换正式 8080/8081。最终评测使用 `--reasoning off --reasoning-budget 0`；默认 reasoning 的失败证据亦保留。
- 源码在 `/tmp/ec_r1_build` 隔离目录编译，未覆盖 Jetson 部署二进制。

### 5.2 输入数据与 A/B/C

- 12 张 Wikimedia Commons 公开授权图片（U 盘 6、手机 6），逐张记录来源页面、许可、作者与 SHA256，见 `results/phase5_1_a4_r1/public_samples_manifest.json`。
- A：原始提示（含可能错误的检测器标签“手机”）；B：中性提示（无检测器标签）；C：同一轨迹 3 帧原生裁剪拼接 + 多帧复核提示。三者使用相同源图，`tools/phase5_1_a4_r1_abc_infer.py` 通过生产 `call_vlm_bytes()` 发起真实 HTTP 请求。
- 失败阶段、原始响应片段、请求次数、耗时、服务端 RSS 均落盘；无 `MockObjectModel` 参与。

### 5.3 结果与门槛

最终运行（隔离服务 `--reasoning off --reasoning-budget 0`，12 张公开图 × 3 条件）真实结果：

| 条件 | 实际 HTTP 请求 | 解析成功 | 平均耗时 | 正确标签 | 未知率 | U盘误报手机 |
| --- | --- | --- | --- | --- | --- | --- |
| A 原始提示 | 12 | 12/12 | 1.72 s | 12/12 | 0 | 0/6 |
| B 中性提示 | 12 | 12/12 | 1.77 s | 12/12 | 0 | 0/6 |
| C 三帧独立图像复核 | 12 | 12/12 | 3.02 s | 12/12 | 0 | 0/6 |

- 模型权重 SHA256：`aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`；投影文件 SHA256：`7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7`。
- 服务端推理进程 RSS 约 2.0–3.1 GiB，采样时 CPU 12.6%（`results/phase5_1_a4_r1/real_model_probe.json` 与 CPU 采样记录）。
- 逐条原始响应片段、提示词、图像 SHA256、请求次数与失败阶段见 `abc_{A,B,C}_detail.json`；聚合结果见 `abc_{A,B,C}_predictions.json`。
- 这些数据只证明真实 Qwen 收到图像、返回结构化 JSON 且在这 12 张公开静态图上分类正确，**不是**冻结门槛的验收数据。

冻结门槛来自 `results/phase5_1_a4/thresholds_frozen.json`（清晰 U 盘召回 ≥80%、U 盘误报手机 ≤5%、真手机召回 ≥85%、可见框 IoU≥0.5 ≥85%、页面命名 P95 ≤5 s、10 s 内重复通知 0、每类 ≥30 独立视频段）。`tools/phase5_1_a4_eval.py` 输出 `results/phase5_1_a4_r1/eval_status.json` 为 **BLOCKED**：12 张公开静态图不是独立视频段，不可计入任何门槛分母。IoU、页面时延、重复通知亦无真实视频真值，仍为 BLOCKED。

## 6. 未通过 / 阻塞项（不降低标准）

1. 真实独立视频：U 盘、手机各 ≥30 段（按物理物品与拍摄批次隔离），手持晃动/停住/转动/短遮挡/拿走/换手机、YOLO 无框、误报手机、钥匙、遥控器、耳机盒、空手、多人交叉、反光、断网等场景未采集；远程无法操作实体物品，BLOCKED。
2. 180 张静态图片只作补充，不能替代视频段；本轮 12 张仅用于证明真实模型调用链与结构化响应。
3. 实机 15 秒双声道、≥120 秒音画联测、USB 断流恢复未执行；跌倒 16/30、误报 9/40 仍未达标。
4. 第二台授权电脑、蜂窝手机、远程权限与连续播放未验收；正式服务未切换。
5. 事件后端 CPU 占用：源码上仅消费者连接时编码，Jetson 隔离编译通过；未在运行中的正式进程上做 A/B CPU 对比，故不写具体数值。

## 7. 复现与回退

复现脚本：`tools/phase5_1_a4_r1_repro.sh`（需 `.venv-r3`；设置 `EC_R1_VLM_URL` 后才跑真实模型，否则明确标 BLOCKED）。关键命令：

```bash
.venv-r3/bin/python -B -W error::ResourceWarning -m unittest tests.test_phase5_1_a4_r1 -v
.venv-r3/bin/python -B -W error::ResourceWarning -m unittest \
  tests.test_phase5_1_a4_objects tests.test_phase5_1_a4_worker \
  tests.test_phase5_1_a3_integration tests.test_phase5_1_a3_page_timing \
  tests.test_phase5_1_a3_usb_seq
make test_object_ipc && ./build/test_object_ipc
```

回退：

- 不启动物品追踪：省略 `--object-tracking`；后端会带 `--no-object-export`，worker 不接收图像输入。
- 已启动但需关闭：停止进程后以 `--no-object-export` 重启；内存 IPC 随进程退出释放，无文件残留。
- 若需回退代码：本轮提交前的 HEAD 为 `a394f1d`；`git revert <本轮提交>` 即可，不改写历史。

## 8. 交付与隐私

- 新文件：`src/object_ipc.h`、`tests/test_object_ipc.cpp`、`tests/test_phase5_1_a4_r1.py`、`tools/phase5_1_a4_r1_{fetch_public_samples,abc_infer,repro}.py|sh`、`docs/phase5-1-a4-r1-report.md`。
- 证据：`results/phase5_1_a4_r1/`（含修复前失败日志、真实模型逐阶段结果、公开图片与许可清单）。
- 文档中的旧设备网络标识已改为 SSH 别名占位（`jetson-usb` / `<local-proxy-gateway>`），未修改历史提交；功能代码中的默认地址未改。
- 未提交家庭画面、原始录音、凭据或模型权重；公开图片带许可与来源，权重只在 Jetson 本地读取并记录 SHA256。

### 关键文件 SHA256

```
96d48b3b4948ece3afe58c97009e6b8d2a058a7a686f12bdc4bcfba8ef61b956  src/object_ipc.h
e305c1a15702c37e17eb4352a0fdbb2a19612d988f036d71bc81de043124ae20  src/event_sim.cpp
4e985c85ffa6be0d6ee1130f29644a02a3f3ada5ba37e0c5d217d7e8c1a19d05  src/object_review.py
e7a5914462a0066bd2a6f3d9a388f1c3aa616c59098135c65e24a0d1a432e798  src/object_tracking.py
9b9ceefa117813955d90b70ea2077a5aa3773ef3a6e0f0bbc3c0725c0c234a12  src/vlm_worker.py
9100a1b9e0bd863d09367f5aa1d5db80a6fc534e090cde8b76f2ee966928f937  scripts/run_jetson.py
327629a1d4a868b8359c261d1fb3cf96f595d4a11ec7a864ef0b93bf622ff8fb  netcam/web/watch.html
66751ddf70d6aa4619047b30d02428aaa759ea16ea8c627060c1742ce17aba99  netcam/gateway.py
7251a6630c1713ad5302e411f4e4f2fa0f447df1bc7047c9c8fe21464f6b90d4  tests/test_phase5_1_a4_r1.py
467a64713b5a177536da3ff271c95ed4231c55d8bb57bff10c8cc35116d16c7e  tools/phase5_1_a4_r1_abc_infer.py
8e944cf73e4bbb4103cde231835414b60d28461bb76a21d5bfa5869f2116f495  tools/phase5_1_a4_r1_fetch_public_samples.py
```

本报告自身及全部证据的 SHA 以提交后的 git object 为准：`git rev-parse HEAD:<path>`。
