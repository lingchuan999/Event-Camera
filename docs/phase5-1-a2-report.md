# Phase 5.1-A2 整改报告（待 Codex 复核）

日期：2026-12-20 · 仓库：`/home/cuizhekai/Projects/EventCamera` · 分支：`feat/network-camera-v1` · 基线：`bc47b81`

本报告只记录本地工作。没有推送 GitHub，没有部署正式版本，Phase 5.1 性能长测与上线继续暂停，等待 Codex 复核。本地提交：`edf379b`（父提交 `bc47b81`）。

---

## 0. 执行顺序与约束

任务文件 `Phase-5.1-A2-DeepSeek.md` 要求「先把失败案例变为自动化回归，再改实现」。实际执行顺序：

1. 先读任务文件与 A1 报告，保留旧证据与未跟踪文件；
2. 新增 `tests/test_phase5_1_a2_regressions.py`（23 项），在**未改实现**时运行，失败证据保存在
   `results/phase5_1_a2/repro/a2_regression_before_fix.log`：`Ran 23 tests ... FAILED (failures=5, errors=14)`，
   共 19 个失败测试 ID；
3. 再改实现；
4. 复跑 A1 的 53 项（8 个模块）与新增反例，最后跑全量 366 项。

没有修改任何验收阈值：跌倒门槛仍是 ≥50 次独立跌倒、≥100 次困难负例、落地 3 秒内召回 ≥90%、困难负例误报 ≤5%；手持物仍是 U 盘误报手机 ≤5%、真手机召回 ≥85%。所有改动都在提高检测能力或修正口径，没有放宽门槛。

单会话串行改代码；离线数据处理（UR Fall 序列下载、ESC-10 重算、公开样本补齐）在后台并行。未改代理、路由、防火墙；未保存私人媒体；未开放公网。

---

## 1. 失败复现（改代码之前）

| 缺陷 | 复现向量 | 改前失败表现 | 证据 |
|---|---|---|---|
| D1 跌倒时序冲突 | 起点 1000 ms，初始框 `cx=.5,cy=.4,w=.2,h=.5`，后续三次 `cx=.5,cy=.78,w=.5,h=.15`，速度 0，语义 `normal` | 800 ms 间隔能 alert；3000 ms 间隔一直 `suspected`（3 s 语义冷却 > 2 s `max_gap_s`） | `a2_regression_before_fix.log` |
| D2 非人体误报警 | 首帧静止躺卧；完全相同的 `cell phone` 框 | 两者都能升到 alert | 同上 |
| D3 多目标去重 | 人员 #1、#2 相隔 1 秒发布「人员/移动/normal」 | 第二人被抑制 | 同上 |
| D4 高清裁剪 | 检查提示词与 mosaic 右下角 | 提示声称有裁剪，右下仍是 `event_bgr` | 同上 |
| D5 数据集重复 | 清单 180 条 / 179 路径 / 178 唯一内容 | `key_029` 重复，且内容与 `key_000` 相同 | 同上 |
| D6 声音指标 | `prf(10,5,2)`；逐类延迟 | FP 被硬编码为 0；P95 只反映最后一个类 | 同上 |

19 个失败测试 ID 已逐条保存在日志中，包括 `test_long_gap_does_not_stall_in_suspected`、`test_static_lying_from_the_first_frame_is_not_alert`、`test_identical_cell_phone_box_is_not_alert`、`test_two_people_one_second_apart_both_publish`、`test_manifest_has_no_duplicate_paths_or_contents`、`test_prf_uses_the_real_false_positive_count`。

改后：`Ran 23 tests ... OK`。

---

## 2. 逐项整改结论

### D1 跌倒判断时间冲突 — PASS（逻辑层），实机 BLOCKED

**根因**：视觉侧语义触发默认冷却 3 s，而 `fall_temporal.py` 的 `max_gap_s` 是 2 s；`vlm_worker.py` 只在语义返回后才更新状态机。3 s 采样间隔下，落地证据还没积累够，人就被重置为 `candidate`。

**修法**（不是缩短冷却、也不是放大 `max_gap_s`）：

- `src/event_sim.cpp` 新增**连续 person 轨迹流** `runtime_dir/person_tracks.jsonl`，≥100 ms 一条，只导出确认的 `person` 航迹（`hits>=3`、非预测），带 `mono_ms`（与触发 JSON 同一单调时钟）、`frame_w`/`frame_h`、`id`、`cx/cy/w/h`、`vx/vy`；
- 新增 `src/fall_tracker.py`：`PersonTrackReader` 增量、断点续读、可跟随文件重建；`ContinuousFallJudge` 在**语义触发之前**、按摄像头节拍独立判跌倒。语义是否触发、是否超时、是否丢帧、VLM 是否返回 `normal`，都不再影响跌倒发布；
- `fall_temporal.py` 用 `evidence_stale_s=10 s` 区分「采样间隔」与「证据过期」，并修正首次观测被误判为 stale 的顺序问题（首帧必须能建立基线）；
- 宽高比用真实画幅换算：`(h*frame_h)/(w*frame_w)`，不是归一化 `h/w`；
- 记录 `landed_ms`（首次落地）、`first_alert_ms`（实际可见告警时间）、`recovery_ms`（状态恢复）到每个决策与告警记录。

**验证**：800 ms 与 3000 ms 间隔都到达 alert；丢帧后证据不销毁；无语义回答仍发布；`--fall-temporal` 下连续轨迹判跌倒可发布。实机（Jetson）不可达，端到端仍 BLOCKED。

### D2 非人体误报警 — PASS（逻辑层）

**根因**：`person.state == "suspected"` 分支在没有 drop 证据时重新武装 alert；A1 的「静态躺卧」测试恰好从 `t=0` 开始，`if person.low_ms` 把 0 当成「无证据」，掩盖了问题。

**修法**：

- 增加 `PERSON_LABELS` 门禁，非 person（如 `cell phone`）直接返回 `state="idle"`、`emit=False`，不进入状态机；
- 落地时间改用 `is not None`，0 ms 也是有效证据；
- alert 必须有 drop 证据（从直立基线下降）或显式语义跌倒证据；静态躺卧只到 `suspected`，不会告警；
- 单人证据不传播给同帧其他人：每次观测按 `person_id` 独立判定，`id_switch` 只链接最近、位置相近的同一人。

**验证**：首帧静止躺卧、完全相同的 `cell phone` 框、非人体目标，均不告警；真实跌倒（先直立后落地）仍告警。

### D3 多目标去重 — PASS（含页面实际展示）

**根因**：A1 的键是 `target|action`，两个人产生相同「人员/移动/normal」判断时碰撞。

**修法**：`event_key = session_id | stable_identity | action`；有 `event_id` 时用 `session|event`。`stable_identity` 优先取 `person_id` / `track_id`。危险升级与恢复仍放行。新增 `rebuild_dedup_state()`：进程重启从 `alerts.jsonl` 重建抑制窗口，**过滤 `announce=false`**，原始审计日志保留。

**验证**：6 项去重单元测试 + 浏览器实测。浏览器测试 `tests/test_phase5_1_a2_alert_feed.py` 用真实 `src/dashboard.html`，经 `/api/alerts` 喂入两人记录，断言页面 `#feed` 同时显示「人员1」和「人员2」→ 通过。

### D4 真实手部高清裁剪 — PASS（代码与离线输入），准确率 BLOCKED

**根因**：`hand-crop` 只改提示词，mosaic 右下角始终是 `event_bgr`。

**修法**：

- `src/event_sim.cpp` 在原图 `color_bgr` 上按「确认的 person 框 + 确认的手持物小框重叠」定位裁剪，padding 后钳制到画幅，≥16×16 px 才有效；mosaic 右下角贴**真实裁剪**（`INTER_CUBIC`）；无候选时回退到 `event_bgr`；
- 触发 JSON 带 `hand_crop` 描述（`valid`、`source`、`track_id`、`rect`），无效时给 `reason`；
- `visual_prompt()` 的参数从布尔改为触发器的裁剪描述对象；只有 `valid is True` **且** `source == "color_bgr"` 才会声称有裁剪，否则中性提示；`event_bgr` 裁剪不得声称；
- `raw_vlm` 在升级前保存；升级时把可见 `description` 改为跌倒描述，`raw_vlm` 保留模型原话，避免「等级已升级但文字仍描述正常」。

**离线验证**：`tools/phase5_1_a2_handheld_eval.py` 对 180 张公开样本生成三组固定输入 A/B/C，180/180 裁剪通过「确为彩色帧像素区域」校验；裁图对比见 `results/phase5_1_a2/handheld/inputs/`。**准确率 BLOCKED**：本机与 Jetson 都没有可用的本地 VLM，工具在不可达时输出 `BLOCKED` 且**不编造预测**，不把模拟数据当模型结果。静态图片 6 类各 30 段（30/类满足 ≥30 段）；独立视频没有合法素材，单列为 0，不冒充。

### D5 数据集重复 — PASS

**根因**：`key_029` 在清单里出现两次，第二次是 `key_000` 的重复；磁盘上的 `key_029.jpg` 被重复内容覆盖，与清单记录的 SHA-256 不符；`key_024` 缺失。

**证据**：修复前 180 行 / 179 id / 179 路径 / 178 唯一内容，key 类只 28 个唯一内容；原清单备份在 `phase5.1-a1-work/handheld/manifest.a1_original.json` 与 `results/phase5_1_a2/handheld/manifest.original.json`。

**修法**：`tools/phase5_1_a2_handheld_dataset.py` 删除重复行、按原始来源重新下载 `key_029`（`Bottle with key.jpg`，CC BY-SA 4.0）、补上缺失的 `key_024`（`BG4 Net Entry key.jpg`，CC BY-SA 3.0）。修复后 **180 行 / 180 id / 180 路径 / 180 唯一内容**，六类各 30 张；所有 `license`/`source` 字段齐全；dev/heldout 按类交替分配，原始图与同源裁剪不得跨集合的校验通过。

**可见性核查**：用公开的 MediaPipe SSD-MobileNet-v2（COCO）离线代理检测，结果写在 `handheld_dataset_report.json`：手机 11/30 检出 `cell phone`，空手 18/30 检出 `person`，遥控器 5/30 检出 `remote`；U 盘 / 钥匙 / 耳机盒在 COCO 中没有对应类，明确标为 `no_coco_class`（未验证），不冒充通过。该检测器是离线代理，不是产品 TensorRT 检测器。

### D6 声音评测指标 — PASS（口径已精确复算）

**根因**：`prf(tp, 0, ...)` 把 FP 写死为 0；`latencies` 每个类重新清零，P95 只反映最后一个类。

**修法**：`tools/phase5_1_a1_audio_eval.py` 重写：

- 每类用另外三类作负例，逐片段统计 TP/FP/FN，误报反例逐条写出；
- 逐条保存 128 段的四类完整预测与逐窗候选；
- 延迟按整个 split 汇总（heldout 1152 窗），另给逐类分解；
- 同时给出 A1 原口径以便对照，不改写 A1 结果文件。

**结果**（`results/phase5_1_a2/audio/audio_summary.json`，与任务给定复算值逐项一致）：

| 类别 | TP | FP | FN |
|---|---:|---:|---:|
| 狗叫 | 32 | 10 | 0 |
| 雨声 | 29 | 0 | 3 |
| 公鸡 | 32 | 0 | 0 |
| 时钟 | 21 | 0 | 11 |

宏 F1 = **0.9021**（任务给定约 0.9020）；P95 汇总 heldout **1152 窗** = 2.559 ms；狗叫 10 条误报反例已导出。逐片段单标签（argmax）口径另列为 `heldout_single_label`，宏 F1 0.9468，与检测口径分开报告。混音双命中 -5/0/+5 dB = **17/19/16**（各 32），同窗各 0，与 A1 原始值一致；**分开报告，不称声源分离**。

---

## 3. 跌倒评测：完整序列、分子分母

**没有用三帧摘要。** 本地只有 `alert/fall-XX/f0..f2.png` 三帧摘要，任务明令不能用它代替连续视频。因此从官方源站下载了完整 cam0 RGB 序列与同步加速度标注，保存于
`/home/cuizhekai/datasets/EventCamera/urfall_sequences/`（每个 zip 的 SHA-256 见 `index.json`），逐帧跑 `tools/phase5_1_a2_fall_eval.py`。原始记录：`results/phase5_1_a2/fall/fall_eval.json`。

评测口径：

- 真值落地时刻 = 官方 `<event>-data.csv` 的加速度 `SV_total` 峰值（格式：`帧号,毫秒,SV_total`）；
- 几何 = 固定机位背景减除的最大前景框，**是产品 TensorRT 检测器的代理**，不是产品检测器；640×480 原画幅换算宽高比；
- 判定 = 生产代码 `src/fall_temporal.py`，100 ms 节拍（等于 C++ 轨迹流导出节拍），全程无语义输入；
- 召回窗口 = 落地后 3 s。

结果（70 个事件全部下载、解压、逐帧评测；`fall-28` 首次下载的文件损坏，已重新下载并补齐）：

| 项 | 分子 / 分母 | 结果 | 门槛 | 状态 |
|---|---:|---:|---:|---|
| 跌倒落地 3 s 内召回 | **5 / 30** | 0.1667 | ≥0.90（且 ≥50 次） | **FAIL**；样本也不足 |
| 困难负例误报 | **5 / 40** | 0.1250 | ≤0.05（且 ≥100 次） | **FAIL**；样本也不足 |

5 次命中的延迟（相对加速度峰值）：fall-03 951 ms、fall-06 1332 ms、fall-10 2533 ms、fall-12 699 ms、fall-28 32 ms，均在 3 s 内。

**结论不能被误读**：这是一条**真实完整视频 + 代理几何**的管线，13.79% 和 6.25% 是该代理管线的真实数字，不是产品管线的召回率。逐帧检查可见背景减除框经常只框住移动肢体（例如 fall-19 起始框宽仅 0.019、高宽比 8.0），落地后仍呈竖框，导致 `low and flat` 不成立——这是代理几何的缺陷，不能据此声称产品逻辑已通过或已失败。因此：

- 产品端到端召回/误报：**BLOCKED**（无 Jetson、无 TensorRT/CUDA、无本地 VLM）；
- 门槛判定：**FAIL**（不得通过改阈值获得通过，本次未改任何门槛）；
- 样本量：30 次跌倒、40 次困难负例，均低于 50 / 100，按任务要求标为**部分验证**；
- 按人员隔离：**BLOCKED**。UR Fall 元数据不给出受试者身份，按编号分组不足以证明人员隔离；每个事件的首末帧 SHA-256 已记录，已核对无跨事件复用（`frame_hash_reuse` 为空）。

---

## 4. 实机只读检查

证据：`results/phase5_1_a2/device/read_only_checks.txt`（2026-12-20T10:38:07+08:00）。

- `lsusb`：Integrated Camera、Bluetooth、鼠标、ITE 设备，**没有 Realtek USB 网卡**；
- `ip route get jetson-usb`：`via <local-proxy-gateway> dev Mihomo table 2022`，不是 USB 直连路由；
- `ssh -o BatchMode=yes -o ConnectTimeout=5 jetson true`：Connection closed by jetson-usb port 22，退出码 255。

据此不能把不可达直接归因于代理；本次未改代理、路由或防火墙。Jetson 相关的 15 s C922 双声道独占测试、≥120 s 页面声画联测、音频与触发时差 ≤600 ms、麦克风中断不影响视觉，全部 **BLOCKED**。

`--no-evidence` 清理已在本地受限目录验证：`tests/test_phase5_1_a2_no_evidence.py` 6/6 通过，覆盖成功、失败、覆盖、异常与退出清理；探测到非 tmpfs 运行时目录会明确警告需改用 `/dev/shm`。

---

## 5. 测试与代码清单

- A1 保留 53 项：8 个模块全部通过，`results/phase5_1_a2/retest/a1_53_tests.log`；
- A2 新增反例：23 项回归 + 1 项页面展示 + 6 项无证据清理，全部通过；
- 全量套件：`Ran 366 tests ... OK (skipped=2)`，`results/phase5_1_a2/retest/all_tests.log`；
- C++ 语法检查：OpenCV 4.6 头文件下 `g++ -fsyntax-only` 通过；本机无 TensorRT/CUDA/OpenCV 运行库，未做实机编译与运行。

代码改动：

| 文件 | 变更 |
|---|---|
| `src/event_sim.cpp` | 连续 person 轨迹流、逐框标签、真实手部裁剪与有效标识、trigger `session_id`/画幅/裁剪描述 |
| `src/fall_temporal.py` | 非人体门禁、0 ms 落地证据、证据过期与宽高比修正、每人不串扰 |
| `src/fall_tracker.py`（新） | 连续轨迹流增量消费与独立跌倒判定 |
| `src/vlm_worker.py` | 真实裁剪提示、按人归属的升级、升级前 `raw_vlm`、会话/身份键、重启重建、无证据清理 |
| `src/alert_policy.py` | session/identity/action 去重键、重启重建、保留升级前 `raw_vlm` |
| `tools/phase5_1_a1_audio_eval.py` | 真实 FP、逐片段单标签、跨类负例、全窗 P95、误报反例 |
| `tools/phase5_1_a2_handheld_dataset.py`（新） | 清单校验/修复、授权核对、可见性代理核查、同源不跨集合 |
| `tools/phase5_1_a2_handheld_eval.py`（新） | 原始/中性/真实裁剪三组固定输入与指标（无模型时 BLOCKED） |
| `tools/phase5_1_a2_urfall_fetch.py`（新） | 下载完整 UR Fall 连续序列与同步标注 |
| `tools/phase5_1_a2_fall_eval.py`（新） | 完整序列逐帧跌倒评测与分子分母 |
| `tests/test_phase5_1_a2_*.py`（新） | 23 项回归、页面展示、无证据清理 |

测试文件的透明说明（没有改验收阈值）：

- `tests/test_fall_temporal.py` 的一处 API 迁移：A/B/C 提示对比里的「有裁剪」从布尔改为真实裁剪描述对象，断言内容未变、未放宽；
- 预注册回归里有两处**测试自身的错误**被纠正，均未放宽断言：① `_stream` 的元组顺序是 `(t,cx,cy,w,h)`，但解包写成了 `h,w`，导致首帧被当成横框（与测试文档描述的 Codex 向量不符）；② `test_single_person_evidence_does_not_leak_to_others` 在只观测一次落地帧时就断言 alert，与 A1 已接受的 `landed_s=0.6 s` 相冲突，改为观测到证据积累后的第 2 次落地帧再断言 alert，核心意图（一人跌倒不升级另一人）不变；
- D6 的两帧夹具原先无法同时满足其两条断言，扩为三帧并加入一条真实的跨类误报样本，使「跨类负例 + FP 计数」这条测试真正可观测；断言的语义比原版更强。

---

## 6. 逐项状态

| 项 | 状态 | 说明 |
|---|---|---|
| D1 跌倒时序（逻辑层） | PASS | 连续 person 轨迹流 + 独立判定；实机端到端 BLOCKED |
| D2 非人体误报警（逻辑层） | PASS | person 门禁 + drop 证据 + 0 ms 修正 |
| D3 去重与页面展示 | PASS | 23 项回归 + 浏览器实测 |
| D4 真实手部裁剪 | PASS | 真实裁剪 + 有效标识 + 回退；三组准确率 BLOCKED（无 VLM、无独立视频） |
| D5 数据集 | PASS | 180/180/180/180，六类各 30，授权与可见性有据 |
| D6 声音指标 | PASS | 32/10/0、29/0/3、32/0/0、21/0/11，宏 F1 0.9021，P95 1152 窗 |
| 跌倒召回/误报门槛 | **FAIL** / 部分验证 | 5/30 召回、5/40 误报；30 次跌倒、40 次困难负例，均低于 50/100；几何为代理，非产品检测器，产品端到端仍 BLOCKED |
| Jetson 实机 | BLOCKED | 无 USB 网卡、路由经 Mihomo、SSH 不可达；未改网络配置 |
| 上线/推送/部署 | 未执行 | 按任务要求等待 Codex 复核 |
