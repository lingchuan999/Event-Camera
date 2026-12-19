# EventCamera Phase 5.0-R3 报告｜批次完整性与真实浏览器播放联合验收

> 执行日期：2026-12-19（UTC 06:15–08:33）· 唯一执行人：WorkBuddy（DeepSeek-V4.1-Flash）
> 代码候选提交（冻结并用于正式短测/故障注入/长测）：**`8f714843ad08079a04529a499a04288464d3fb7a`**
> 分支：`feat/network-camera-v1`（基线 `bf877f4`，未合并 `main`）
> 环境性质：**全部为模拟环境** —— Jetson `/tmp/r3build` 临时构建 + 127.0.0.1 环回网关 + 笔记本仅监听 127.0.0.1 的 SSH 隧道 + 带可见帧号/时间码的合成 RTSP/H.264 源（1280×720@25）；三个**无头 Chrome** 逻辑客户端运行在同一台笔记本上，**不是三台物理设备，不是真实相机，也不是真实蜂窝网络**。

## 0. 结论摘要（四列结论）

| 判定列 | 结论 | 依据 |
|---|---|---|
| 证据完整性（批次/文件封存） | **PASS** | R2 两个旧反例（缺汇总、改逐帧值不改摘要）现均被拦截：主算法 FAIL、独立复算 FAIL、`software_preflight_ok=false`、退出码 **23**，并定位文件与批号；A3 矩阵 19 个离线反例全部拦截；输入封存清单 `input_manifest.json` 46 个文件核验通过；主算法与独立复算差异表 `ok=true` |
| 浏览器播放（模拟源） | **PASS（模拟、无头、软件绘制）** | 3 个独立无头 Google Chrome 159 上下文经真实网关 `login.html`→`accept.html`→`player.js`（`createImageBitmap` 解码 + Canvas `drawImage` 提交）；每端 981 次像素级 OCR 核对（帧号+时间码）100% 成功、映射一致（`visible=(source_seq-1) mod 150`）、0 不匹配；30 张 T03 逐帧画布 PNG 全部与 JS 读取一致；显示约 24.99 FPS，卡顿 0 次 |
| 可比延迟（模拟环回，发布→Canvas 提交） | **PASS（仅模拟环回口径）** | 每端每 8 s 调用 `/api/v1/test/clock-sync` 做真实往返校准（RTT 中位 1.99 ms、最大 3.98 ms、误差界含量化/漂移约 3–4 ms）；长测 1957.992 s 窗口内 P95：T01 10.60 ms（误差界 6.08–15.28）、T02 10.75 ms（6.20–15.36）、T03 逐帧离线导入 30 帧 10.88 ms（6.43–16.02）。该值是**网关发布到浏览器 Canvas 提交的软件路径延迟**，不是相机采集端到端、不是物理屏幕点亮、不是真实蜂窝 |
| 实机 A2 | **BLOCKED** | 无真实 RTSP 相机、无两台实体电脑、无关闭 Wi-Fi 的实体手机与独立蜂窝证明、无授权私网入口；模拟场景按契约永不升级为正式 PASS（`scenario=simulated` → 正式状态 `BLOCKED`，`algorithm_verdict=PASS`） |

正式整体状态：**BLOCKED（模拟前置通过，实机证据缺失）**；软件项全部通过，未把模拟表述为实机通过。

## 1. 边界、环境与未改动项

- 正式项目仓库 `/home/cuizhekai/Projects/EventCamera`；历史交接区 `/home/cuizhekai/Projects/EventCamera-Handoff-P48` 保持只读，交接 `p50r2-m4/evidence_final` 母本未改（仅在 `/tmp` / 本地证据目录建副本）。
- 板端正式部署 `~/EventCamera` 仍为 `d7d3dfc`（Phase 4.8 部署清单），**未覆盖**；所有联调仅在 `/tmp/r3build`、`/tmp/r3run`、`/tmp/r3faults` 临时目录。
- 未开放公网端口（网关/后端/模拟源均绑定 127.0.0.1，仅通过 `ssh -N -L 127.0.0.1:<port>:127.0.0.1:<port> jetson` 访问）；未改系统服务、功耗、防火墙或 Tailscale；未索取或记录真实口令；测试只使用每轮临时生成的测试账号。
- 保留原始交接目录与既有数据；Git 仅提交代码、测试、工具、脱敏报告与索引；原始日志/探针/PNG 证据保存在本机 `/home/cuizhekai/Projects/EventCamera-R3-Evidence/`（不入库）。
- 未执行 Phase 4.8 历史任务、未做 24 小时实机长测、未合并 `main`。

## 2. A｜批次与文件完整性（先复现，再修复）

### 2.1 旧代码复现（基线证据，未改母本）

从 `H/p50r2-m4/evidence_final` 复制三份并运行**修复前**工具（基线提交 `bf877f4`）：

| 副本 | 旧工具退出码 | 软件预检 | 算法 | 正式状态 |
|---|---|---|---|---|
| `case_original`（原样） | 10 | true | PASS | BLOCKED |
| `case_no_summary`（删除 `e2e_import_batch` 汇总行） | 10 | **true** | **PASS** | BLOCKED |
| `case_tamper_value`（首条 T03 `e2e_latency_ms` 120→10，摘要不变） | 10 | **true** | **PASS** | BLOCKED |

证据：`/home/cuizhekai/Projects/EventCamera-R3-Evidence/baseline_r2/run_r2_baseline_20261219T061742Z/`（含 `out_*/preflight.json`、stdout、副本与命令元数据）。确认 Codex 指出的两个漏洞存在。

### 2.2 修复内容（生产端 + 验收端）

- **规范化摘要**：按 `netcam/evidence.py` 实际写入逻辑，从原始行的五个冻结字段（`source_frame_seq, e2e_latency_ms, e2e_error_ms, frame_ref, method`）按**文件原始顺序**、保留原始整数/浮点 JSON 类型、`sort_keys=True, ensure_ascii=False, separators=(",", ":")` 重建数组做 SHA-256；禁止按帧号重排、禁止用 `batch_method` 替代 `method`。已对冻结真实网关样例验证摘要一致（`941be3b2…a70c1b`）。
- **主判定器 `evtest/a2.py`**：全局块级校验后按连接绑定：按完整键分组；每批有且仅有一个位于批尾的 `e2e_import_batch` 汇总；逐行核对 `batch_size`、汇总 `samples`、实际唯一帧数、各行与汇总摘要值、摘要重算值、批次元数据；缺摘要/前置/重复摘要/半批/重复帧/未知帧/类型错/非有限值/跨批交错/串批/批号或关联冲突均整批拒绝并定位批号，且产生 `A2.import_integrity` FAIL（不被其他合格批次掩盖）。
- **独立复算 `evtest/independent.py`**：不 import 主模块，独立实现同样的块级校验与摘要重算；输出 `integrity_violations` 并使 `algorithm_verdict=FAIL`，与主算法有效帧集合/结论一致。
- **封存输入清单 `evtest/preflight.py`**：支持新 `input_manifest.json`（只覆盖原始输入：run_manifest、logs、browser 原始证据），校验缺文件/哈希不符/清单缺项/未列出的 logs 文件并报告**精确文件名**；兼容旧 R2 `SHA256SUMS`（只校验其输入条目、忽略输出条目，因此未生成报告前也能复算）。新增退出码 **23**（输入/批次完整性不符）；21 用于清单/关键文件缺失；0/10 仅保留给软件合格情况；`software_preflight_ok` 在完整性失败时为 false。保留 `--interface-r2`、帮助与退出码说明。
- **生产端**：`JsonlLog.emit_many` 单次写入整批（逐帧行 + 汇总行），失败向上抛出并记录 `write_failed`，不得报告 accepted；`RotatingJsonlLog` 转发 `emit_many`。新增规范化摘要与原子写入测试。

### 2.3 修复后验证

| 场景 | 文件层（原 SHA256SUMS 不变） | 解析层（重签清单后） |
|---|---|---|
| 原始 R2 20 帧完整批次 | exit 10，software=true，算法 PASS，正式 BLOCKED | 同左 |
| 删除汇总行 | **exit 23**，`input_file_mismatch logs/test_e2e_import.jsonl` + `missing_batch_summary/incomplete_batch` | 重签后仍 integrity FAIL（缺摘要） |
| 改延迟不改摘要 | **exit 23**，`input_file_mismatch logs/test_e2e_import.jsonl` + `digest_mismatch` | 重签后 exit 23 + `evidence_integrity_violation` |

A3 离线矩阵（`tools/p50r2_evtest/tests/test_r3_integrity.py`，28 项，主算法+独立复算双跑）：缺摘要、重复摘要、摘要前置、删一行、半批截断、插入重复帧、改延迟/误差/帧序/帧引用/样本方法不改摘要、全部填写同一错误摘要、汇总数量错、行 `batch_size` 错、批号不符、跨批交错、自洽摘要但未知帧、坏批次与好批次并存、缺清单、改输入文件、缺关键文件、旧 `SHA256SUMS` 忽略缺失输出条目等 **全部通过**（正常正例仍 PASS）。反例均 `algorithm_verdict=FAIL`、`integrity_violations` 非空，主/独立有效帧集合一致。

## 3. B｜真实浏览器播放与测量（从 MJPEG 字节到 Canvas 绘制）

- **驱动**：项目隔离 venv（`.venv-r3/`，`requirements-r3.txt` 锁定 `playwright 1.66.1` / `pillow 13.0.0` / `greenlet 3.5.6`；未改全局 Python），复用 `/usr/bin/google-chrome`（Chrome **159.0.8154.58**，headless），三个独立 BrowserContext：T01/T02 桌面 UA，T03 移动 UA（iPhone Safari UA），视口分别 1366×900 / 1440×900 / 390×844。
- **真实页面路径**：每端 `login.html` 表单登录 → `accept.html` 表单绑定终端（`/api/v1/test/enroll`）→ 点击开始播放 → `player.js` 真实读取 `/api/v1/stream/live` 的 multipart 流，`createImageBitmap` 解码失败记 `decode_error`，成功则 `ctx.drawImage` 提交 Canvas 后才计数。修复了 R2 遗留的 `new TextDecoder('latin-1')` 在 Chrome 抛 `RangeError` 导致真实页面无法播放的问题（改 `iso-8859-1`）。
- **像素级交叉核对**：合成源 `tools/make_r3_fixture.py` 用 GStreamer `x264enc` 生成 150 帧 1280×720@25 H.264，每帧带大号 `Fdddddd` 帧号与 `THH:MM:SS.mmm` 时间码（经后端 0.5 倍预览后位于 Canvas 左侧 640×360）。浏览器每 2 s 用 `getImageData` 解码画面中的帧号/时间码，校验 `visible=(source_seq-1) mod 150` 与时间码一致性；长测每端 **981/981 次成功、0 不匹配**，三端独立得到同一映射偏移 1。
- **冻结/损坏帧**：播放器增加左侧彩色半幅 32×18 降采样指纹与 JPEG 字节指纹；字节继续到达但画面冻结时 `displayedFrames`/有效帧不增加，heartbeat 在超过 1 s 无新有效绘制时报告 `frame_fresh=false`（单帧传输重复不再误切连续区间；真正冻结 1 s 仍切断）；损坏 JPEG 解码失败不计显示帧。
- **时钟校准与延迟口径**：每个浏览器通过同源 `/api/v1/test/clock-sync` 每 8 s 做 5 次往返，记录偏移/往返/误差/漂移（长测每端 247 组校准历史）。测试环境 Jetson 时钟比笔记本慢约 9.44 s，单次同步 RTT 中位 1.99 ms、最大 3.98 ms；误差界 = RTT/2 + 2 ms 量化 + 实测漂移×时间 + 1 ms。延迟值为 **网关帧发布时间 → 浏览器 Canvas 绘制提交**，带误差界；不冒充相机采集到人眼。
- **离线逐帧导入（T03）**：按 6 个等长时段每段 5 帧共 30 次显式采样，调用 `player.sampleNow()` 与 `canvas.toDataURL('image/png')` 同一 JS 任务同步取得同一绘制帧并保存 PNG；Python 用 Pillow 对保存 PNG 再做 OCR 并与 JS 读取交叉核对（30/30 PNG 有效、30/30 帧号一致、30/30 时间码一致）；随后以管理员经真实 `/api/v1/test/e2e-import` 导入（batch `imp_85e21564b20408b3`，HTTP 200，剩余 30 条逐帧值与误差与请求逐字段完全一致；T03 路径 `same_screen_import`，T01/T02 路径 `calibrated_clock`）。
- **重连与异常处理**：`accept.html` 修复初始开始误报 `manual_refresh`、重连后定时器仍绑定旧播放器导致无心跳/上报的问题；断流自动重连每 2 s 重试、新连接重新从 `client_seq=1` 开始；停止后 `pagehide` 不再重复终态。
- `tools/r2_rehearsal.py` 保留用于传输夹具，本轮未用它证明浏览器/实机。

## 4. C｜联合短测与故障注入

### 4.1 105 s 正常短测（`runs/r3_short_official_8f71`，run_id `run_3528f7c3930f8798`）

- 三端均登录、绑定、打开真实页面并首帧显示：首帧 `first_display_latency_ms` T01 35.1 ms、T02 21.8 ms、T03 20.5 ms；每端 53 次像素探针 100% 成功、各自至少 3 个不同可见帧、0 不匹配；有效共同播放 **103.063 s**；终态均 `client_closed`。
- 每端延迟样本 T01 102、T02 101、T03 导入 18（6 段×3）；T03 导入读回 18/18 完全一致。
- 预检 `exit 10`、`software_preflight_ok=true`、`files_ok=true`、`integrity_ok=true`、`diff_ok=true`；算法判定 **FAIL**（`T03:latency_samples_18_below_20`、`overlap_103.063s_below_1800s`）——按预期不会把短测误判为正式通过；`blocked_reasons=[]`。

### 4.2 故障注入（单独批次，单客户端 T01；候选 `8f71484`，全部 8/8 PASS）

| 场景 | 观测结果 | 证据目录（`/home/.../EventCamera-R3-Evidence/faults/`） |
|---|---|---|
| 断流恢复（杀后端再启动） | 断流后 **0.401 s** 显示离线（≤5 s）；恢复供流后 **1.900 s** 自动重连并继续绘制（≤30 s）；新旧连接 ID 不同 | `stream_drop_20261219T075513Z_ad7e` |
| 冻结旧帧（源持续发同一 AU，字节未停） | 冻结窗 34 次探针可见帧恒为 1 个；`displayedFrames` 增量 **0**；`X-Frame-Seq` 仍 310→725 推进；heartbeat `frame_fresh` 全为 false | `frozen_old_frames_20261219T075539Z_412c` |
| 损坏图像（真实 Chrome 解码路径） | 3 帧中第 2 帧故意非法 JPEG：`createImageBitmap` 拒绝 → `decode_error` 1 条，`displayedFrames=2`（坏帧未计） | `corrupted_image_20261219T075621Z_0441` |
| 隐藏页面 | 触发标准 `visibilitychange` 后 `player.visible=false`，日志出现 3 条 `visible=false` 心跳；恢复可见后重新为 true（**限制**：无头 Chrome 页面均被浏览器报告 visible，无法产生真实标签页隐藏，本项通过标准事件路径+覆盖 `visibilityState` 验证，不代表 OS 级切后台） | `hidden_page_20261219T075624Z_52b1` |
| 手动刷新 | `client_event kind=manual_refresh` 入日志（client_seq 连续、带连接/源帧）；随后页面刷新产生 `session_end reason=page_unload` 与代理流关闭 | `manual_refresh_20261219T075651Z_9a1b` |
| 连接切换 | `network_change` 事件入日志；短暂断流重连后新连接 ID 不同，两个连接各自 `client_seq` 从 1 开始（无旧 ID 拼接） | `connection_switch_20261219T075716Z_3161` |
| 丢失心跳 | 阻断 `/api/v1/test/report` 6.5 s 后恢复：日志最大心跳间隔 **7.589 s**（>3 s，足以切断区间），恢复后绘制继续 | `lost_heartbeat_20261219T075743Z_985b` |
| 网关重启 | 网关被杀后 **0.402 s** 页面离线；旧 Cookie 在新网关返回 401；**2.81 s** 后浏览器跳转 `login.html`；新登录/新流得到新 `gateway_clock_id` 与新连接 ID，旧连接未在新时钟实例复用 | `gateway_restart_20261219T075820Z_20f7` |

说明：过程中早先的调参轮次（包括网关重启前两次因测试脚本轮询方式误报的失败、以及 `runs/r3_long_official` 因单次心跳瞬时非新鲜导致 1508 s 分段的失败批次）均**原样保留**未删除；`runs/r3_official_short` 因早期脚本允许复用同名目录造成混合证据，被新预检正确判为完整性失败（exit 23），已修复为拒绝复用目录并改用新目录重跑；`faults/` 下同名旧轮次亦保留，上表只列最终候选 `8f71484` 的正式通过目录。

## 5. D｜冻结版本 1960 s 三浏览器长测与两套复算

候选 `8f714843ad08079a04529a499a04288464d3fb7a`，证据 `runs/r3_long_official_8f71`（run_id `run_48df3cd43cb2dfa0`）：

- 预检退出码 **10**：`software_preflight_ok=true`、`files_ok=true`、`integrity_ok=true`、`diff_ok=true`、`problems=[]`；`algorithm_verdict=**PASS**`，`formal_a2_status=**BLOCKED**`（模拟场景）。
- 共同观看窗口：`overlap = **1957.991630 s**`（≥1800 s），窗口 `[24190.849804, 26148.841434]`；三端各自最长连续段 1958.026 s，break 列表为空。

| 端 | 路径 | 首帧 ms | 有效样本 n | P95 下界/中位/上界 ms | 显示 FPS | 卡顿次数/时长 | 6 段样本分布 |
|---|---|---|---|---|---|---|---|
| T01（无头桌面 Chrome） | `calibrated_clock` | 61.7 | 1957 | 6.080 / **10.603** / 15.276 | 24.993 | 0 / 0 ms | 326/326/326/325/326/328 |
| T02（无头桌面 Chrome） | `calibrated_clock` | 43.6 | 1954 | 6.204 / **10.750** / 15.362 | 24.992 | 0 / 0 ms | 325/326/326/325/326/326 |
| T03（无头移动 UA Chrome，**模拟蜂窝标签**） | `same_screen_import` | 26.5 | 30 | 6.429 / **10.877** / 16.020 | 24.993 | 0 / 0 ms | 5/5/5/5/5/5 |

- 三端均满足每段 ≥3 个有效样本、≥20 个唯一帧、首帧 ≤8 s、P95 上界远低于 2000 ms；`diff.json` 九项比较全部 `ok=true`（重叠差 0 s、P95 差 0 ms、有效帧集合、结论与状态一致）。
- 像素证据：每端 981 次像素探针（100% OCR 成功、0 不匹配、全部探针 `visibility=visible`），三端同一映射偏移 1；T03 30 张 PNG 与 JS OCR 30/30 一致、时间码 30/30 一致；T03 在线导入 batch `imp_85e21564b20408b3` HTTP 200、30/30 逐帧值/误差/引用读回一致；6 段每段 5 帧。
- 时钟校准：每端 247 组记录，RTT 中位 1.99 ms、最大 3.98 ms，基准误差中位约 2.995 ms、最大约 3.99 ms；窗口内偏移从约 −9450 ms 到 −9423 ms（Jetson 与笔记本系统时钟漂移+噪声，由每 8 s 重校准与误差界覆盖，漂移率估计 0.11–0.15 ms/s 计入界内）。
- 证据封存：`evidence/input_manifest.json` 覆盖 **46** 个原始输入文件（15,499,973 字节；logs 原始 JSONL + 浏览器探针/捕获 PNG/请求/证据 + `run_manifest.json`），清单 SHA-256 `b656129d1fe8bb22de03c224474130546b77e1d9929488962d963444a07fb028`；输出清单单独在 `eval/outputs_manifest.json`；只读对照副本 `readonly_reference/`（47 文件，含清单）复跑预检得到相同结果（exit 10、算法 PASS、正式 BLOCKED）。
- 进程清理：仅结束本轮 3 个自有 PID（mock/backend/gateway），`remaining_after_kill=[]`、残留匹配进程 `[]`；SSH 隧道已关闭；板端 `~/EventCamera` 未动。

## 6. E｜测试、依赖与提交

| 入口 | 结果 | 说明 |
|---|---|---|
| `python3 -B -W always::ResourceWarning -m unittest discover -s tests -p 'test_net*.py'` | **175 通过，0 失败，0 警告** | 基线 169 → +6（5 项产品完整性/原子写法 +1 项日志轮转批量写） |
| `python3 -B -m unittest discover -s tools/p50r2_evtest/tests -t tools/p50r2_evtest` | **392 通过，0 失败** | 基线 364 → +28 项 R3 完整性/文件清单矩阵；R1/R2 既有覆盖保留（4 个旧断言按 R3 收紧契约调整：行序/重复批次不再视为可通过，改为验证拦截） |
| `.venv-r3/bin/python -B -m unittest tests.test_r3_browser` | **7 通过（含真实 Chrome 冒烟）** | 6 项静态检查 + 真实浏览器解码/冻结/损坏/校准采样冒烟；系统 Python 无 Playwright 时该真实浏览器项按依赖跳过，静态 6 项仍运行 |
| `.venv-r3/bin/python -B -m unittest discover -s tests` | **301 运行，OK，skipped=2** | 2 项跳过为既有 `test_p45_credibility` 需要 OpenCV（系统 venv 未装；CI 安装 python3-opencv）；新测试无新增 ResourceWarning；日志中 2 条既有警告来自未改动的 `test_mock_rtsp_source` |
| 本地系统 Python 全量 `discover -s tests` | 2 项既有 benchmark 模块因缺 numpy 导入失败 | 笔记本系统 Python 环境未装 numpy；CI 安装 `python3-numpy`，不作为代码失败 |

新增/修改工具与测试：`tools/make_r3_fixture.py`、`tools/r3_browser_lab.py`、`tools/r3_browser_run.py`、`tools/r3_faults.py`、`tests/test_netcam_r3_integrity.py`、`tests/test_r3_browser.py`、`tools/p50r2_evtest/tests/test_r3_integrity.py`；修改 `netcam/{auth,evidence,logrotate}.py`、`netcam/web/{player.js,accept.html}` 及既有测试 6 处适配。

### 可直接复跑的命令（笔记本；需要 `ssh jetson`、`/tmp/p50build/build/event_sim`、`/usr/bin/google-chrome`、已按 `requirements-r3.txt` 安装的 `.venv-r3`）

```bash
cd /home/cuizhekai/Projects/EventCamera
# 依赖（一次性）：python3 -m venv .venv-r3 && .venv-r3/bin/pip install -r requirements-r3.txt

# 105 s 联合短测（Jetson 临时构建，环回隧道；退出码 0 = 流程完成，结果见 summary.json/preflight）
python3 tools/r3_browser_run.py --mode short --source commit \
  --candidate-sha 8f714843ad08079a04529a499a04288464d3fb7a \
  --duration 105 --captures-per-segment 3 --run-tag r3_short_<unique>

# 1960 s 联合长测（约 33 分钟）
python3 tools/r3_browser_run.py --mode long --source commit \
  --candidate-sha 8f714843ad08079a04529a499a04288464d3fb7a \
  --duration 1960 --captures-per-segment 5 --run-tag r3_long_<unique>

# 8 个故障注入场景（约 4 分钟）
.venv-r3/bin/python tools/r3_faults.py --scenarios all --sha 8f714843ad08079a04529a499a04288464d3fb7a

# 只读复算/预检（不修改证据；输出目录必须在证据之外）
cd tools/p50r2_evtest
python3 -B -m evtest preflight \
  --evidence-root /home/cuizhekai/Projects/EventCamera-R3-Evidence/runs/r3_long_official_8f71/readonly_reference \
  --environment simulated \
  --interface-r2 /home/cuizhekai/Projects/EventCamera-Handoff-P48/p50r2-m4/INTERFACE-R2.md \
  --out /tmp/r3_recheck
# 退出码：0 软件通过且正式 PASS；10 软件通过但正式非 PASS（模拟/阈值/不足，正常）；
# 20 契约不符；21 证据/清单缺失或无法解析；22 主/独立不一致；23 输入文件或批次完整性不符；1 内部异常。
```

## 7. 证据路径索引（全部在本机，未提交原始数据）

| 内容 | 路径 / 校验 |
|---|---|
| R2 基线复现（旧工具三副本） | `EventCamera-R3-Evidence/baseline_r2/run_r2_baseline_20261219T061742Z` |
| 修复后对同三副本复跑 | `EventCamera-R3-Evidence/baseline_r2/new_tool_check_20261219T062739Z`（original exit 10；no_summary/tamper exit 23） |
| 正式短测 | `EventCamera-R3-Evidence/runs/r3_short_official_8f71/`（`summary.json`、`evidence/input_manifest.json` sha `ee6906a6…06a0`、`eval/preflight/`、`readonly_reference/`） |
| 正式长测 | `EventCamera-R3-Evidence/runs/r3_long_official_8f71/`（`summary.json`、`evidence/input_manifest.json` sha `b656129d…b028`、`eval/preflight/`、`eval/recheck_readonly/`、`readonly_reference/`） |
| 故障注入 8 项 | `EventCamera-R3-Evidence/faults/` 各时间戳目录（见 §4.2 表） |
| 失败/调参保留记录 | `faults/gateway_restart_20261219T065601Z_6db3`、`...065732Z_805f`；`runs/r3_long_official`（95aae 代码，单次心跳非新鲜，最长 1507.975 s，FAIL）；`runs/r3_official_short`（目录复用混合证据，被新预检 exit 23 拦截） |
| 脱敏索引 | `docs/phase5-0-r3-evidence-index.json` |

## 8. 与 R2 数字不可直接比较的原因

1. R2 的 1899.207 s 由 Python 按 MJPEG 字节读取计数得到，没有浏览器解码、Canvas 提交或像素核对；R3 的 1957.992 s 来自三个无头 Chrome 真实解码并绘制后的心跳/像素证据；两者客户端与证据链不同。
2. R2 的 T03 延迟为固定导入值 `120+i ms`，T01/T02 为同机发布到读取差值，卡顿字段恒为 0；R3 延迟为浏览器 `Date.now()` 经真实时钟往返校准后对网关 `X-Frame-Unix` 计算，携带 RTT/漂移误差界，卡顿由真实绘制间隔统计。
3. R3 仍在本机环回链路（笔记本↔SSH↔Jetson 环回）和无头软件绘制上测得约 10 ms P95，**不能**与真实 Wi-Fi/蜂窝或真实相机采集端到端时延比较，也不能据此宣称手机蜂窝时延达标。

## 9. 尚未解决的问题（正式上线前仍需完成）

1. **实机 A2（BLOCKED）**：真实户外 RTSP/H.264 相机、两台实体电脑 + 关闭 Wi-Fi 的实体手机走蜂窝、独立可核验的设备与网络证明、真实首帧 ≤8 s、电脑 P95 ≤2 s、蜂窝 P95 ≤5 s、连续共同观看 ≥1800 s 且无人工刷新；本报告全部为模拟。
2. **物理显示与环境**：无头 Chrome 仅证明软件解码/绘制/Canvas 像素；未证明物理屏幕点亮、GPU/硬件解码、真实移动网络切换、屏幕感知时延；隐藏页面项仅通过标准 `visibilitychange` 事件路径验证。
3. **延迟口径限制**：测得的是“网关发布→浏览器 Canvas 提交”的软件路径延迟（含时钟校准误差界），不含相机曝光/编码/RTSP 传输与物理显示扫描；真实采集端到端仍需带时间码的实机同屏/外部摄像证据。
4. **部署与远程访问**：网络监控网关/后端仍只在 Jetson `/tmp/r3build` 临时运行；`~/EventCamera` 正式部署仍为 `d7d3dfc`，`netcam` 服务未安装/未启用，未安装 Tailscale 或等价授权私网入口，未做开机自启与常驻；需要授权后另行实施。
5. **24 小时长测与稳定性**：未执行（本轮明确不做）；真实网络抖动、断流恢复、存储/日志轮转在实机长时表现待验证。
6. **其他**：未创建草稿 PR（仅按授权同步分支）；`main` 未合并；Phase 4.8 性能债 L1–L5 原样保留。

## 10. 交付提交与 CI

- 代码候选（用于全部正式运行）：`8f714843ad08079a04529a499a04288464d3fb7a`（在 `bf877f4` 基础上 4 个本地提交：`772c21f`、`1ce3843`、`95aae4b`、`8f71484`）。
- 长测后仅做了测试/脚本关闭本地 HTTP server socket 的小修（`47d04e9`）与文档/索引提交（`14fa550`），不改变候选产品运行行为。
- 已按授权正常推送 `feat/network-camera-v1`（fast-forward，未强推）：远端 `14fa5506e87fe64950f1e8c59df2338daeed2dd3`，与本地一致；`main` 保持 `38dad8c3daa1a2058c3d6beb139f68a5b9d02207` 未合并、未改动。
- GitHub Actions `build-and-test` 对 `14fa550` 结果 **success**（workflow run `50466084546` / job `155716439581`，https://github.com/lingchuan999/Event-Camera/actions/runs/50466084546）。后续仅文档勘误提交不改变代码候选与本次实测结论。
