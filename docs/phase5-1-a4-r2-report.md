# Phase 5.1-A4-R2 整改与验收报告

日期：2026-12-20。工作区：`/home/cuizhekai/Projects/EventCamera`，复核基线 `d1e6b82`，R2 本地提交 `9be5281`。本轮仅本地提交，不推送 GitHub、不替换常驻服务、不改网络、不开放公网。临时 VLM 绑定 Jetson 回环并经 SSH 本地转发，退出后已复查端口释放。

## 1. 结论总览

| 验收面 | 状态 | 结论与证据 |
| --- | --- | --- |
| 版本固定与隔离构建 | PASS | 当前源码导出到 Jetson `/tmp/ec_r2_build_frozen`，逐文件 SHA256 对齐；CUDA sm_87 + TensorRT 全量编译成功，C++ 测试全通过，Jetson 上 A4/R2 Python 测试 39 项 OK（skipped=1）。见 `results/phase5_1_a4_r2/jetson_frozen_build.log`、`jetson_frozen_py_tests.log`、`version_manifest.json`。 |
| 失败用例复现 | PASS | 先写 10 项 R2 失败用例，修复前 `Ran 9 tests ... FAILED (failures=6, errors=3)`，保留在 `r2_tests_before.log`。 |
| 小目标细节与误判逻辑 | PASS（离线逻辑） | 低原生像素裁剪、反射、重复/镜像帧不再进入模型；模糊等待新证据，超时/证据不足显示未知。10 项离线 + 1 项真实模型 R2 用例通过。 |
| 真实 Qwen 静态回归 | PASS（非冻结门槛） | 48 条审计条件重跑：neutral/packet 12/12 正确；mid 11/12（phone_023→耳机盒，如实列为失败）；small 与 small_nohint 12/12 在质量门拒绝、模型请求 0。A/B/C 各 12/12 解析成功且正确。 |
| 冻结识别门槛 | BLOCKED | 缺按物品与拍摄批次隔离的 U 盘/手机各 ≥30 段真实视频；IoU、页面 P95、10 秒去重无视频真值。静态公开图不得替代。 |
| 实机端到端（C922 + 物理物品） | BLOCKED | C922 可见且无独占占用，但无人手持 U 盘/手机完成晃动、停住、转动、短遮挡、拿走、换手机等操作，未录制私人场景。需用户配合。 |
| 正式部署 / 多端 / 音频 | BLOCKED | 未替换正式服务；第二电脑、真手机蜂窝、远程权限、15 秒音频与 120 秒声画联测未执行。 |
| 跌倒告警 | BLOCKED（沿用） | 历史离线 16/30、误报 9/40 未达标；本轮不宣称可作安全保障。 |

## 2. 先复现、后修复

修复前失败证据保留在 `results/phase5_1_a4_r2/r2_tests_before.log`：

- 48×36 小裁剪被当作可用证据并返回 `ok`，没有等待更清晰帧；
- 同一帧及镜像帧被当作 2 张独立证据；
- 反光裁剪未被拒绝；
- 小 U 盘在“cell phone”提示下触发模型并被标成手机；
- 低清证据仍把 YOLO 候选提示发给模型；
- 无框行、候选/裁剪/筛选/模型/发布各阶段没有可观测计数与耗时。

新增 `tests/test_phase5_1_a4_r2.py` 固化上述反例，随后才改实现。已有 A4/R1 测试中的合成帧同步改为不同时刻视角（像素平移/不同角度），避免用完全相同的帧冒充真实多帧确认；没有降低原有断言。

## 3. 代码整改

### 3.1 原生细节与独立帧

修改 `src/object_evidence.py`：

- 新增基于原生像素的裁剪预算：`min_crop_side=32`、`min_effective_pixels=2048`、`min_detail_score=0.02`。这是视觉编码器会插值小 ROI 的输入保真约束，不是从 R1 审计的 48×36 样本反推的阈值。小裁剪显示“未确定/待确认”，等更清晰证据，不靠放大伪造细节。
- 新增镜像不变的 `view_fingerprint()`；同一帧、镜像帧、重复帧只算一次独立观测。
- 新增反射裁剪拒绝；`src/vlm_worker.py` 传递的 `reflection` 标志进入证据筛选。
- 独立帧需满足 `min_frame_gap_ms=150`、不同 `view_hash`；不足时返回 `insufficient_independent_frames`，不进入模型。
- 证据包 `build_review_packet()` 默认最大宽度提升到 1600，使 3 张 480px 原生裁剪无需先缩小；仍只缩小、不放大。
- 全局裁剪缓存上限 `max_total_crops=120`，叠加每轨 40 张/3 秒窗口，限制内存占用。
- `EvidenceConfig` 可通过 `object_config={"evidence": {...}}` 调参，不会被 `from_dict()` 忽略。

### 3.2 提示词与阶段可观测性

修改 `src/object_review.py`：

- `build_review_prompt()` 在低细节证据下不向模型提供检测器候选，并明确“不要参考检测器标签、证据不足选未知”；普通证据仍给出明确标为可能错误的候选，禁止仅凭标签下结论。
- 阶段计数：`no_box_rows`、`crops_decoded`、`crops_rejected`、`low_detail_deferred`、`published`、`model_http_requests`；阶段耗时：`ingest`、`evidence_select`、`packet`、`prompt`、`model`、`publish`。
- `call_vlm_bytes()` 记录每次真实 HTTP 请求、finish reason、reasoning 字符数与 usage；有界重试仍为一次，计数不低估。
- 证据不足时显示 `uncertain/未确定`，不发布确定类别；无新证据不得恢复旧标签。

### 3.3 未改变但已复验的约束

- 候选通道仍是 abstract UNIX socket 内存 IPC，默认关闭导出，无 `object_candidates.jsonl` 落盘；普通事件触发 JPG 的 `cleanup_trigger_image()` / `sweep_trigger_images()` 路径沿用 A2 测试。
- 单轨在途、有界队列、危险告警忙碌时普通物品不派发、2 秒内撤旧确认、同物同结论不重复通知等 R1 约束保持，回归通过。

## 4. 测试与证据

| 项目 | 结果 | 日志 |
| --- | --- | --- |
| R2 失败用例（修复前） | `Ran 9 tests ... FAILED (failures=6, errors=3)` | `results/phase5_1_a4_r2/r2_tests_before.log` |
| R2 回归（含真实 Qwen） | `Ran 12 tests ... OK` | `results/phase5_1_a4_r2/r2_tests_after.log` |
| A3/A4 基线五模块 | `Ran 49 tests ... OK` | `results/phase5_1_a4_r2/baseline_after.log` |
| 全量 `unittest discover -s tests` | `Ran 449 tests ... OK (skipped=3)` | `results/phase5_1_a4_r2/all_tests_after.log` |
| A4/R1 合并回归 | `Ran 56 tests ... OK (skipped=1)` | `results/phase5_1_a4_r2/a4_r1_after_core.log` |
| Jetson 隔离 C++ 编译 | `FULL_BUILD=0`；`test_object_ipc/test_gate/test_tracker/test_frame_seq` 全通过 | `jetson_frozen_build.log` |
| Jetson 冻结 Python 测试 | `Ran 39 tests ... OK (skipped=1)` | `jetson_frozen_py_tests.log` |
| `git diff --check` | 通过 | 命令输出 |

全量 skipped 单列：

1. `test_p45_credibility...test_a1_4_label_shuffle_invariance_and_negative_control`：系统 Python 无 OpenCV；
2. `test_p45_credibility...test_a1_5_real_jpeg_decode_distinguishes_preview_vs_event_plane`：同上；
3. `test_phase5_1_a4_r1.TestRealQwenStructuredOutputR1...`：本轮设置的是 `EC_R2_VLM_URL`，R1 用例要求的 `EC_R1_VLM_URL` 未设置；R2 自身真实 Qwen 用例已通过，未用 Mock 替代。

## 5. 真实 Qwen 静态回归

### 5.1 隔离方式

- Jetson：`jetson-desktop`，L4T R36.4.4；C922 映射 `/dev/video0`、`/dev/video1`，无独占占用。
- 模型：`Qwen3.5-2B-Q4_K_M.gguf` SHA256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`；投影 `mmproj-Qwen3.5-2B-F16.gguf` SHA256 `7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7`。
- llama-server `1.1.1-dev (commit 08c00f2)`，参数 `--host 127.0.0.1 --port 18099 -c 4096 -ngl 99 --reasoning off --reasoning-budget 0 --no-webui`。本机经 SSH 本地转发访问，退出后 `JETSON_PORT_FREE` / `NO_SERVER` / `LOCAL_PORT_FREE`，见 `vlm_cleanup_check.log`。
- 推理入口：`tools/phase5_1_a4_r2_eval.py` 调用生产 `call_vlm_bytes()`、`build_review_packet()`、`build_review_prompt()`，保留原始结构化输出、usage、finish reason、耗时、请求次数、图像/提示词 SHA256 与许可来源。没有 `MockObjectModel` 参与。

### 5.2 48 条审计条件（12 张公开图）

| 条件 | 模型请求 | 解析成功 | 正确 | 错误 | 质量门拒绝 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| neutral（640×640 单图，B 中性提示） | 12 | 12 | 12 | 0 | 0 | 1.825 s |
| packet（240×180 组图） | 12 | 12 | 12 | 0 | 0 | 1.660 s |
| mid（96×72 组图） | 12 | 12 | 11 | 1 | 0 | 1.534 s |
| small（48×36 组图） | 0 | 0 | 0 | 0 | 12 | 0 |
| small_nohint（48×36 无候选） | 0 | 0 | 0 | 0 | 12 | 0 |

- R1 审计中 U 盘在 small / small_nohint 为 0/6；R2 对这两组 12 条全部在质量门拒绝，模型请求 0，因此不再产生“U盘→手机”的确定错误标签，也不把拒绝伪装成正确。
- 唯一静态错误：`mid/phone_023` 被识别为“耳机盒”，与审计中 neutral 的同类误判一致，已列入失败清单，未调阈值掩盖。
- 逐条记录：`results/phase5_1_a4_r2/qwen_audit/qwen_static_eval.json`；日志：`qwen_audit.log`。

### 5.3 A/B/C 单列

| 条件 | 模型请求 | 解析成功 | 正确 | 错误 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 原始提示 | 12 | 12 | 12 | 0 | 2.019 s |
| B 中性提示 | 12 | 12 | 12 | 0 | 1.727 s |
| C 轨迹多帧复核 | 12 | 12 | 12 | 0 | 2.514 s |

逐条记录：`results/phase5_1_a4_r2/qwen_abc/qwen_static_eval.json`。这些仍是静态公开图探针，不是独立视频段，不计入冻结门槛。

## 6. 失败清单与阻塞项

1. **静态回归失败**：`mid/phone_023 → 耳机盒`。类别集合中存在耳机盒，模型在较小图上的细粒度区分仍不稳定；不据此调低门槛或改真值。
2. **冻结门槛 BLOCKED**：U 盘/手机各 ≥30 段独立真实视频缺失；清晰 U 盘召回 ≥80%、U 盘误报手机 ≤5%、手机召回 ≥85%、IoU≥0.5 ≥85%、页面 P95 ≤5 s、10 秒内同物同结论重复通知 0 均无合格分母。
3. **实机 BLOCKED**：需用户持 U 盘/手机在 C922 前完成晃动、停住、转动、短遮挡、拿走、换手机、多人交叉、反光等场景；未获同意不录制私人场景。
4. **音频与多端 BLOCKED**：15 秒双声道、120 秒声画联测、USB 断流恢复、第二台授权电脑、蜂窝手机与远程权限未验收。
5. **跌倒告警 BLOCKED**：历史 16/30、误报 9/40 未达标，独立整改。
6. **正式部署 BLOCKED**：未替换常驻服务，未推送 GitHub。

### 需要用户配合

正式实机联合验收需要你在摄像头前操作：手持 U 盘晃动 → 停住 → 转动露出接口 → 短遮挡 → 拿走 → 换手机，每段独立视频约 5–10 秒，并确认背景与物品可公开采集。收到确认后才会启动 C922 采集与真实 Qwen 全链路；在此之前该项保持 BLOCKED。

## 7. 复现、回退与隐私

复现脚本：`tools/phase5_1_a4_r2_repro.sh`。关键命令：

```bash
.venv-r3/bin/python -B -W error::ResourceWarning -m unittest tests.test_phase5_1_a4_r2 -v
EC_R2_VLM_URL=http://127.0.0.1:18099 .venv-r3/bin/python tools/phase5_1_a4_r2_eval.py \
  --vlm-url http://127.0.0.1:18099 \
  --conditions neutral,packet,mid,small,small_nohint \
  --out-dir results/phase5_1_a4_r2/qwen_audit
```

回退：本轮提交为 `9be5281`，提交前 HEAD 为 `d1e6b82`；`git revert 9be5281` 即可，不改写历史。运行期若需关闭新质量门，不通过降低门槛，而是恢复上一提交；本项目不做静默降级。

隐私与隔离：未提交家庭画面、原始录音、凭据、模型权重或设备地址；公开图片仅带来源/许可与 SHA256。临时 VLM 在 Jetson 回环监听并经 SSH 转发，退出后端口与进程均已复查释放。

### 关键文件 SHA256

```text
c0e069c54121a94caa7757ff9d2092c0eae70745c09e76724999b54e7ae32962  src/object_evidence.py
100801914eb721b337eab086044f7471aa94e7915a68533f11e9d7d7bd585f4d  src/object_review.py
c2715e81af99d6289e879bcfec5cbb95ea6b5aa5ba8275a924bffec5029bafb9  tests/test_phase5_1_a4_r2.py
a25bd8cb1651cba807055c8f6351d5dc112861fbca0c68fd23f2e7c7c79ad842  tools/phase5_1_a4_r2_eval.py
6dc86b9492dd36061a87ba5b3786a3d9bd8f3b73ea357add91fb6d9efd218166  tools/phase5_1_a4_r2_repro.sh
cc4e1cdea849af981f89edd322c2b8ec25e42e55586a36996768525fe85cf002  results/phase5_1_a4_r2/qwen_audit/qwen_static_eval.json
5524f68d34cb03394e8f38c75a3de1b20812abc2a77d629e658c39fb455fa59d  results/phase5_1_a4_r2/qwen_abc/qwen_static_eval.json
```
