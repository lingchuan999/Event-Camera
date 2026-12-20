# Phase 5.1-A4 开发与测试报告（待 Codex 复核）

日期：2026-12-20 · 仓库：`/home/cuizhekai/Projects/EventCamera` · 分支：`feat/network-camera-v1`

本报告只记录本地工作。**没有推送 GitHub，没有部署正式版本，没有改网络/路由/防火墙。** A4 是实验功能：默认关闭，回退只需去掉 `--object-tracking`。真实视频样本与本地 VLM 当前不可用，A4 验收门槛全部如实标为 **BLOCKED**，没有伪造任何识别指标。

---

## 0. 交付范围与开关/回退

| 项 | 开关/默认 | 回退 |
|---|---|---|
| 连续物品追踪 + VLM 兜底复核 | `vlm_worker.py --object-tracking`，**默认关闭** | 去掉该参数重启 worker（保持 `--fall-temporal` 等原有参数不变） |
| 复核参数覆盖 | `--object-config <json>`（`ReviewConfig` 字段） | 不传该参数即用默认值 |
| 视觉后端候选流 `object_candidates.jsonl` | 默认开启（仅内存编码裁剪、节拍写 JSONL，8 MB 自动截断） | `event_sim ... --no-object-export` 或 `--no-export`；导出节拍 `--object-export-interval-ms` |
| 网页物品叠加 | 正式页 `watch.html` 工具栏「物品叠加」；高清原画默认干净（关），省流/检测与事件默认开 | 点击按钮关闭；不改后端 |
| 验收评测工具 | `tools/phase5_1_a4_eval.py` | 独立脚本，运行期不依赖 |

新增/修改文件：

- 新增：`src/object_tracking.py`、`src/object_evidence.py`、`src/object_review.py`、`tools/phase5_1_a4_eval.py`、`tests/test_phase5_1_a4_objects.py`、`tests/test_phase5_1_a4_worker.py`、`results/phase5_1_a4/`。
- 修改：`src/event_sim.cpp`、`src/vlm_worker.py`、`netcam/gateway.py`、`netcam/web/watch.html`、`netcam/web/player.js`。
- 测试卫生修复（全量套件零 ResourceWarning）：`tests/test_mock_rtsp_source.py`、`tools/mock_rtsp_source.py`（`Log.close()` 与上下文管理）、`tests/test_phase5_1_a2_alert_feed.py`（`server_close()`）。

## 1. 实现链路：发现 → 跟踪 → 选清晰帧 → 异步复核 → 结果归属 → 页面展示

### 1.1 视觉后端候选抽取（`src/event_sim.cpp`）

- 新增 `--camera-id`（默认 `cam0`）、`--object-export-interval-ms`（默认 200 ms）、`--no-object-export`。
- 每个导出节拍写一行 `runtime_dir/object_candidates.jsonl`，字段：
  - 行级：`ts_ms`、`mono_ms`、`camera_id`、`session_id`、`frame_w`、`frame_h`、`persons[]`（含归一化 `vx/vy`）、`candidates[]`；
  - 候选级：`source`、`box{x,y,w,h}`（原图像素）、`label_hint`（检测器标签仅作提示）、`occluded/occluded_reason`、`background`、`reflection`、`sharpness`（亮度 4 邻域拉普拉斯方差）、`mean_saturation`、`crop_b64`、`context_b64`（仅首个候选携带 320×180 上下文）、`det_track_id`。
- 候选来源：
  - `detector`：所有已确认非 person 检测框（手机/遥控器/鼠标/键盘/瓶子/杯等，**标签仅作 hint，不做白名单截断**；面积超过画面 35% 忽略；框被画面边界裁掉 >20% 记 `occluded_partial`）；
  - `hand_motion`：与已确认人员框邻域重叠 ≥25% 的帧间局部运动连通域（手腕/手掌邻域小区域运动候选）；
  - `motion_region`：其余新运动区域（非手持、新进入后停留的稳定区域候选；仍由 Python 跟踪器做稳定性/代次判定）；
  - 固定背景因需要帧间运动而不会进入流；高亮低饱和（亮度 >232 且饱和度 <0.10）标记 `reflection=true` 交 Python 过滤；阴影由 Python 的低饱和+低清晰度兜底规则过滤。
- 裁图为**原始彩色 `color_bgr` 的克隆局部，不缩放、不放大**（`cv::Mat crop = color_bgr(crop_rect).clone()`；边界按原像素裁剪；最大边 480 仅裁剪不缩放）；JPEG 在内存中 `cv::imencode` + 自实现 base64，**不在磁盘写任何裁剪/原图文件**。
- 候选去重（IoU ≥0.35）并按 `detector > hand_motion > motion_region` 优先，最多 6 个/行；文件超 8 MB 截断而非无限增长（`PersonTrackReader` 能检测截断并重置偏移）。
- 新增后端接口：
  - `GET /api/object_tracks`：返回 worker 发布的 `object_tracks.json`（无文件时返回空列表 + `vlm_available=false`）；
  - `GET /api/object_events`：返回最近 100 条 `object_events.jsonl`（仅确认/换物事件）；
  - `POST /api/object_select`：校验并原子写入 `object_select.json`（用户框选/点选复核入口）。
- C++ 语法检查：`g++ -std=c++17 -fsyntax-only -Wall -Wextra`（Jetson rootfs OpenCV 头文件）通过；**不是 Jetson 实机构建/运行**。

### 1.2 持续追踪与结果归属（`src/object_tracking.py`）

- 轨迹键 `camera|session|track_id|generation`；每代次独立标签，重建代次清空旧标签并记录 `lineage_replaced_track_id`。
- 短遮挡 ≤1.0 s 按速度预测位置并保持同轨迹同代次；超过恢复窗退出，5 s 内同位置重现则 `generation+1`。
- 人员仅用于归属：`attribute_person` 用归一化手部锚点距离 + 相对运动 + 框内含奖励；两可时返回 `ambiguous` 或在有历史归属时保留原持有人，不固定选第一人；支持多人移交/交叉场景（单元测试覆盖）。
- 候选过滤：拒绝过小/过大/背景/遮挡/倒影/阴影样候选，记录 `dropped_candidates` 原因计数。
- `normalize_label` 中性词表：手机、U盘、钥匙、遥控器、耳机盒、其他、未知；别名映射（如 `cell phone → 手机`、`USB flash drive → U盘`），未知答案不猜。
- 快照字段：`state`（`tracking/identifying/uncertain/confirmed`）、`label`、`display_text`（跟踪中/正在识别/未确定/确认类别）、`display_detail`（不确定时 `手持物，类别不确定`）、`box/box_px/frame_w/frame_h`、`owner_person_id/owner_reason`、`review_pending`、`occluded`、`notified_label` 等。

### 1.3 清晰帧证据选择（`src/object_evidence.py`）

- 每轨迹内存环形缓冲保留最近 3 s 原生裁剪（最多 40 帧），不落盘；记录实际像素、`rect_px`、清晰度、遮挡原因、角度标记。
- 拒绝遮挡、过小（短边 <20 px 或等效像素 <480）、模糊（清晰度 <10）帧；全部不合格返回 `wait` 及 `low_clarity/occluded/too_small/insufficient_frames` 原因，由调用方展示「未确定」而不是猜。
- 按清晰度排序，结合颜色直方图多样性（相似度 <0.975）选最多 3 张不同角度/时刻帧；多样性不足时用不同时刻的次清晰帧补齐，最少强证据 2 帧（用户点选可 1 帧）。
- 复核包 `build_review_packet`：原生裁剪横排 + CONTEXT 区块（仅环境参考）；超过最大宽度只整体缩小、**绝不放大**；meta 记录 `native_pixels_only=true`、`upscaled=false`、每帧 `px/rect_px/sharpness`。

### 1.4 异步复核（`src/object_review.py` + `src/vlm_worker.py`）

- 现有本地 Qwen 接口（`/v1/chat/completions`，`response_format json_object+schema`），提示词要求：轨迹关联（camera/session/track_id/generation）、候选类别封闭词表、检测器 hint「可能错误，不是正确答案」、可见依据、无法区分时填未知且 `cannot_distinguish=true`、不硬编码 U 盘/手机。响应严格校验字段与 `track_id` 匹配，越界标签转未知。
- 调度不变量：
  - 每轨迹最多 1 个在途；初始冷却 5 s；确认稳定后停止重复推理（仅显著换物 / 更清晰证据 ≥1.5× / hint 冲突 / 30 s 周期复测 / 用户点选才重开）；
  - 队列上限 8，满时丢最旧并计 `dropped_queue`，轨迹仍保留显示；
  - `dangerous_busy`（语义触发占用或 `pending_trigger.json` 存在）时不派发普通物品复核，不挤占跌倒告警路径；
  - 过期结果（超过 `max_result_age_s=12 s`、轨迹结束、换物换代、切相机/会话）丢弃并计 `discarded_stale`；超时/不可用计 `timeouts/failed` 并置 `vlm_available=false`；
  - 标签更新：未知/冲突不擦除稳定标签，连续两次冲突才降级不确定；首次确认需强证据（≥2 原生帧且最清晰度达标）或 2 次稳定投票；已确认标签改为其他类别需强证据且连续 2 次稳定投票；
  - 通知：同轨迹同代次同结论只发一次 `confirmed`/`changed` 事件（`object_events.jsonl`），不写入危险告警 `alerts.json`。
- 统计 `stats`：`rows/candidates/requests/vlm_calls/queued/completed/failed/timeouts/dropped_queue/discarded_stale/wait_deferred/notifications/label_changes`、延迟均值/P95、`crop_buffer_bytes`、`evidence_rows_fps`、`vlm_available`。
- worker 修复：`ObjectReviewService` 正确传入 `--vlm-url`；心跳线程改到对象读线程创建之后启动，避免“心跳已ready但候选行被当历史跳过”的启动竞态；`trigger_busy` 在语义触发占用期间阻止普通物品复核派发。
- 默认仅内存裁剪，不写原图/复核包/录音。

### 1.5 网关与正式页面

- `netcam/gateway.py`：`READ_ROUTES` 增加 `/api/object_tracks`、`/api/object_events`（VIEWER）；新增 `/api/v1/object_tracks`、`/api/v1/object_events` JSON 代理与 `/api/v1/object_select` POST 代理（限制 ≤4096 字节）。
- `netcam/web/watch.html`：
  - 画布上方叠加层 `#trackLayer`，按真实 `<canvas>` 内容矩形（含 `object-fit: contain` 黑边、缩放、全屏、切档）定位；live 并排布局只映射左半彩色区域，纯事件布局不显示物品框；支持可选 `X-Rotation` 旋转框坐标换算（`player.js` 读取 `rotationDeg`，当前后端不旋转，默认 0）。
  - 标记文案：`跟踪中` / `正在识别` / 确认类别（如 `U盘`）/ `未确定 · 手持物，类别不确定`；边框状态区分。
  - 高清原画默认不叠加（画面干净），工具栏「物品叠加」可随时开关；省流/检测与事件默认开。
  - 每 600 ms 轮询 `/api/v1/object_tracks` 与 `/api/v1/object_events`；`vlm_available=false` 或接口失败显示「识别暂不可用（视频继续播放）」，视频播放器不停止；事件首次轮询只记录历史不重播，新事件按 `track_key+generation+label+event+notified_ms` 去重后提示（页面 toast + 可选浏览器通知），普通物品不进入危险告警列表。
  - `window.__netcamWatch.getState()` 暴露 `overlay_enabled/object_tracks/object_notifications/object_vlm_available/object_notice` 供验收检查。

## 2. 真实测试结果

### 2.1 自动化测试（全部真实运行）

| 套件 | 结果 | 证据 |
|---|---|---|
| A4 单元 + 流水线 + 必测故事 `tests.test_phase5_1_a4_objects`（27 项） | **OK** | `results/phase5_1_a4/a4_tests.log` |
| A4 进程级 + 页面 + 源码接线 `tests.test_phase5_1_a4_worker`（7 项） | **OK** | 同上（合计 34 项） |
| 全量套件 `unittest discover -s tests`（`-W error::ResourceWarning`） | **Ran 415 tests, OK (skipped=2)**，日志中 0 条 `ResourceWarning` / `BrokenPipe` | `results/phase5_1_a4/all_tests.log` |
| C++ 语法检查 `event_sim.cpp`（Jetson rootfs OpenCV 头文件，`-Wall -Wextra`） | 通过（仅语法，不是实机构建） | 本报告记录 |

A4 测试覆盖点：

- **词表与过滤**：别名归一、越界答案→未知、背景/倒影/阴影/过小拒绝、背景候选不建轨迹。
- **人员归属**：最近手部而非固定首人、相对运动破平局、无历史模糊平局不猜、移交给运动更新负责人。
- **跟踪与代次**：短遮挡 0.6 s 恢复同轨迹同代次；超时重建 `generation+1`、清空旧标签并记录谱系；交叉轨迹保持身份。
- **证据选择**：清晰度排序、模糊返回 `low_clarity` 等待、遮挡/过小拒绝、复核包不放大、3 s 窗口、仅内存无媒体文件。
- **提示词与解析**：轨迹关联、候选标签为“可能错误”、不硬编码 U 盘、拒绝错 `track_id`/缺字段/非 JSON。
- **复核调度与修正**：低清晰度先等待→未确定→转清晰确认；单在途 + 5 s 冷却 + 稳定不重复 + 30 s 周期；危险事件占用时不派发；错误“手机”经两次稳定 U 盘证据修正且仅通知 2 次/`label_changes=1`；无法区分→未确定；换物后旧结果丢弃；VLM 不可用→`vlm_available=false`/未确定；队列上限丢弃但轨迹保留；仅内存无文件。
- **必测故事** `test_acceptance_story_usb_shake_stop_occlude_then_phone`：U 盘摇动→停住→转动露接头（首次被误判“手机”）→两次稳定清晰 U 盘证据修正→短时遮挡保持同轨迹同代次同标签→再次出现不重复播报→换手机期间旧 U 盘在途结果被丢弃且不覆盖新轨迹→新轨迹确认“手机”。结果：轨迹 `track_key/generation` 连续，事件依次 `手机 → U盘 → 手机`，`notifications=3`、`label_changes=1`，无媒体文件落盘。
- **真实 worker 进程（mock VLM）**：`--object-tracking` 确认 U 盘一次、同轨迹同结论不重复调用/通知，runtime 无 jpg/png；物品复核 VLM 阻塞 6 s 期间注入连续轨迹跌倒，3.5 s 内发布 `fall_track_stream` 告警且物品轨迹仍显示“正在识别”；VLM 不可达时标记 `vlm_available=false`/“未确定/手持物，类别不确定”且 worker 存活不发标签；超时/过期结果 `discarded_stale≥1` 且不确认标签。
- **浏览器页面（Playwright，mock 接口）**：raw 默认叠加关闭；点击开关后 2 个框渲染，标签为 `U盘` 与 `未确定 · 手持物，类别不确定`，框百分比位置按 1280×720 原始像素正确缩放（500/1280=39.06%，300/720=41.67%）；新增 `changed` 事件只通知一次且重复事件被去重；`vlm_available=false` 显示“识别暂不可用（视频继续播放）”，播放器保持挂载。

### 2.2 A4 验收门槛（测试前已冻结）

门槛文件：`results/phase5_1_a4/thresholds_frozen.json`（`frozen_before_testing=true`，在跑任何数据前写入）。
评测结果：`results/phase5_1_a4/eval_status.json`，总状态 **BLOCKED**。

| 门槛 | 目标 | 结果 | 状态 / 原因 |
|---|---:|---|---|
| 每类独立真实视频段（实物+批次隔离） | usb、phone 各 ≥30 段 | 0 段（无 `dataset_manifest.json`） | **BLOCKED** |
| 清晰 U 盘正确识别率 | ≥80% | 未计算 | **BLOCKED**（无真实片段与 VLM 输出） |
| 所有 U 盘中误报手机比例 | ≤5% | 未计算 | **BLOCKED** |
| 真手机召回率 | ≥85% | 未计算 | **BLOCKED** |
| 未知率 / 未产生候选漏检率 | 列出（分母含无候选应识别片段） | 未计算 | **BLOCKED** |
| 可见帧框 IoU≥0.5 比例（含 ID 切换计数） | ≥85% | 未计算 | **BLOCKED** |
| 首次稳定展示到网页正确命名 P95 | ≤5 s | 未计算（无真实链路） | **BLOCKED** |
| 同轨迹同结论 10 s 内重复通知 | 0 | 真实链路未计算；合成/进程测试为 0 | **BLOCKED** |
| A/B/C 对照（A 原始提示 / B 中性提示 / C 轨迹多帧高清复核） | 同固定输入集 | 未运行 | **BLOCKED**（本地 VLM `http://127.0.0.1:8081/v1/models` 返回 **HTTP 502 Bad Gateway**；无真实片段预测文件） |
| 180 张静态图 | 仅补充，不能替代视频段 | 记录 180 张（`results/phase5_1_a2/handheld/crops`） | 仅补充，未作为验收证据 |
| Jetson/C922 实机候选抽取与 VLM 实测 | 真实硬件 | 未执行 | **BLOCKED**（Jetson 不可达，沿用 A3 网络现状未改动） |

说明：模型输出分数未校准，本报告不使用“准确率”结论；只报告阈值命中/失败。`tools/phase5_1_a4_eval.py` 已实现冻结门槛、样本充分性/批次隔离校验、混淆计数、未知率、漏检候选率、IoU 比例、ID 切换、P95 延迟与重复通知统计；输入缺失时输出 `BLOCKED` 且不生成伪造数值。

## 3. 复现命令

```bash
# A4 全部自动化测试（单元/流水线/故事 + 进程级 + 页面）
.venv-r3/bin/python -B -W error::ResourceWarning -m unittest -v \
  tests.test_phase5_1_a4_objects tests.test_phase5_1_a4_worker

# 全量测试
.venv-r3/bin/python -B -W error::ResourceWarning -m unittest discover -s tests

# C++ 语法检查（仅语法）
g++ -std=c++17 -fsyntax-only -Wall -Wextra \
  -I/home/cuizhekai/jetson_flash/r36.4.4/Linux_for_Tegra/rootfs/usr/include/opencv4 \
  -Isrc -Ibuild src/event_sim.cpp

# A4 门槛冻结与 BLOCKED 状态评测
.venv-r3/bin/python tools/phase5_1_a4_eval.py --freeze-thresholds \
  --static-images results/phase5_1_a2/handheld/crops \
  --out results/phase5_1_a4/eval_status.json

# 启用实验功能（默认关闭）
python src/vlm_worker.py --runtime-dir /tmp/event_camera \
  --log-dir ~/EventCamera/logs --vlm-url http://127.0.0.1:8081 --object-tracking
# 回退：去掉 --object-tracking；后端可选 --no-object-export
```

## 4. 已知限制与风险

1. **真实验收仍缺失**：没有 30 段/类独立真实视频、没有可用本地 VLM、Jetson 实机不可达，所有识别/时序/IoU/命名延迟门槛尚未取得真实数值，必须按 BLOCKED 处理，不能当作已达标上线。
2. **候选来源启发式**：后端 `hand_motion` 使用人员框邻域帧间运动连通域，不是姿态/手部关键点模型；稳定区域/反光/阴影过滤为保守规则，真实场景的误检/漏检率需要用真实片段评测确认。
3. **C++ 只做语法检查**：未在 Jetson 编译运行，TensorRT/OpenCV 实机构建、性能和 `object_candidates.jsonl` 实际吞吐待设备在线验证。
4. **旋转**：页面支持可选 `X-Rotation` 头换算，但当前后端不输出旋转视频，真实旋转相机未实测。
5. **用户框选**：后端 `/api/object_select` 与 service 消费 `object_select.json` 已实现并单测覆盖 `user_selected` 强制复核；真实浏览器点选到后端再回读的端到端链路未在真实页面上做手工/自动实测。
6. **A3 遗留**：跌倒时序告警仍为实验功能（A3 评测 FAIL），页面提示保留；本轮未改动其门槛或结论。
7. **推送/部署**：按要求未推送 GitHub、未部署正式版本，等待 Codex 复核。
