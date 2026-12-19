# EventCamera Phase 5.0-R4 报告｜正式监控页、高清原画与浏览器播放验收

> 执行日期：2026-12-19（UTC 09:18–14:13）· 执行人：WorkBuddy（DeepSeek-V4.1-Flash，单模型独立执行）
> 运行候选提交（所有正式实验的冻结点）：**`41ffc8a692a7349ed4a31b67443f0fc7ba072c58`**
> 冻结谱系：`51734e45cd693abe6eb79edc7312bf99e532120a`（R3 基线）→ `0657a1c`（R4 首版）→ `4c087ed`（修正首秒桶几何字段）→ `86864f2`（补齐离线/加载遮罩样式类）→ `20b18da`（**产品修复**：跨机时钟参考失稳时不再把不可测的延迟钳制为 0，改为剔除并计数）→ `41ffc8a`（**测试修复**：断言不可测样本被剔除而非被钳制）。最终候选 `41ffc8a` 的全部正式实验（画质/短测/资源/故障/截图/长测）**全部重新执行**；此前候选的官方轮次与失败轮次均原样保留，不覆盖、不删除。
> 板端产品树与冻结候选逐字节一致：正式实验一律 `--source commit --sha 41ffc8a…` 部署（`git archive` 导出该提交后编译），本地记录的 `tree_hash` 为 `64bf05abe062…`、可执行文件 `binary_sha256` 为 `07073341e1c6…`。
> 传输链路：正式轮统一使用 `R4_SSH_HOST=jetson-wifi`（Wi‑Fi 路径）；原因见 §7.3（笔记本侧 USB RNDIS 网卡在长测中发生重枚举）。
> 分支：`feat/network-camera-v1`（未合并 `main`；`main` 保持 `38dad8c3daa1a2058c3d6beb139f68a5b9d02207`）
> 环境性质：**全部为模拟环境** —— Jetson `/tmp/r4build` 临时构建 + 127.0.0.1 环回网关/后端/模拟 RTSP + 笔记本仅监听 127.0.0.1 的 SSH 隧道 + 合成 H.264 输入（主测试源 1280×720@25、750 帧循环；细节源、静态噪声源、确定性人物检测源）；三个隔离的**无头 Google Chrome 159** 上下文运行在同一台笔记本上。**不是**实体相机、实体电脑、真实手机蜂窝、真实物理屏幕或 24 小时实机测试。

## 0. 结论总览（A–G 与正式四列）

| 任务 | 状态 | 结论 |
|---|---|---|
| A 固定 R3 遗留与反例 | **PASS** | 复现 raw/live 同为 1280×360 拼接、watch.html `<img>` 标签取 cam 宽高、R3 缺 browser 证据仍 exit 10；R4 新入口拒绝该反例 |
| B 高清原画/省流/AI 辅助分发 | **PASS（模拟）** | `/stream/raw`=原生 1280×720 干净全幅；`/stream/sd`=640×360 等比；`/stream/live`=1280×360（彩色 640×360 + 事件 640×360）；按档共享按需编码、快照一致头与尺寸；细节保留 HD 1.0007 vs 负对照 0.6846（差 31.61pp） |
| C 正式监控页 watch.html | **PASS（模拟）** | 普通 viewer 登录→`/` 直接播放；HD/SD/live 切换、全屏进出、重试、退出；真实解码尺寸、离线遮罩、自动重连；桌面/竖屏/横屏无横向溢出，按钮最小 58×44 |
| D watch_r4 验收工具与反例 | **PASS** | 新 `--mode watch_r4`；主判定与独立复算仅共享冻结规范；26 项正负例回归全过；缺 browser 目录→BLOCKED/exit 21；数据冲突→FAIL/exit 23；主/独立差异表 20 项一致 |
| E 短测/画质/资源/故障 | **PASS（模拟）** | 150 s 三端正式页热身所有短测项通过（正式门因 150<1800 正确拒绝，且 `R4.latency_measurement` 本轮即 PASS、0 无效样本）；画质与 125 s 带宽对照通过；3 组资源对照通过（双 HD 观看时 HD 编码 24.601/s，不翻倍）；12 类故障 11 通过 + 真实桌面后台切换 1 项 BLOCKED（JS 模拟单列通过） |
| F 三端正式页 1800 s 联合验收 | **PASS（软件，模拟环境）** | 冻结候选 `41ffc8a`，三端正式页**连续共同窗口 1961.0 s**（≥1800 s），`watch_r4` **14/14 项检查全部 PASS**，主判定与独立复算一致（diff 20/20），软件判定 PASS / exit 10，实机 A2 按契约仍为 BLOCKED；详见 §7 |
| G 报告/GitHub/CI | **PASS** | 报告 `docs/phase5-0-r4-report.md` 与脱敏证据索引 `docs/phase5-0-r4-evidence-index.json` 入库；11 张脱敏截图入库 `docs/figures/r4/`；推送至 `feat/network-camera-v1`（`8dd4911`），GitHub Actions 运行 #20 **success**；未合并 `main`、未创建草稿 PR |

**四列正式结论**

| 判定列 | 结论 | 依据 |
|---|---|---|
| 看板功能（正式页） | **PASS（软件，模拟环境）** | 普通 viewer 登录 → `/` 直达正式 `watch.html` 即播；长测窗口 1961.0 s 内 T01/T02 全程真实解码 1280×720、T03 全程 640×360，与帧头 `X-Frame-Width/Height` 逐帧一致，无尺寸不符（`dimension_mismatches=0`）、无手动刷新、无换连接；终态 `user_logout`，收尾仅结束本轮 3 个 PID、残留进程为空 |
| 高清细节与视野 | **PASS（软件，模拟环境）** | 原生 1280×720 解码与 Canvas 像素一致；四角标记/中心靶/帧号/时间码/左右运动块全部可核验（raw 与参考 MAE 2.598）；HD 细节保留中位 1.0007（42 帧，逐帧达标率 1.0），640×360 放大负对照 0.6846，差 31.61pp；检测开关隔离：TRT 检测到 person(0.92)/chair(0.16) 时 live 左半幅 4278 像素出现叠加差，raw/sd 变化 0 |
| SD 带宽 | **PASS（软件，模拟环境）** | 长测 1961 s 全窗口同口径：HD（T01/T02）11.2961 / 11.2963 Mbps，SD（T03）4.6546 Mbps，比值 **0.4121** ≤0.60，且每秒均有流量；画质对照 125 s 同时对照：HD 11.352 Mbps（1 秒桶 P95 11.8168）、SD 4.714 Mbps（P95 4.7561），比值 0.4153；raw 3124 / SD 3125 帧无冻结缺帧 |
| 浏览器连续播放 | **PASS（软件，模拟环境）** | 三端探针各 981 次（2 s 间隔）覆盖 1961.0 s、最大间隔 ≤5 s；心跳 1 s 间隔；OCR 帧号/时间码 100% 且三端循环映射一致；端到端真实绘制样本 1961/1960/1960（6 段各 326–327 个，均 ≥3），**P95 发布→Canvas 提交（含误差界）16.93 / 16.70 / 12.90 ms（上界 23.35 / 23.07 / 19.10 ms）**，渲染回调 P95 29.69 / 27.99 / 25.51 ms；卡顿 0、无效延迟样本 0 |
| 测量独立性 | **PASS（口径明确）** | R4 三端延迟均为浏览器真实 `/api/v1/test/clock-sync` 校准后的网关发布→Canvas 提交，误差界含 RTT/量化/漂移；PNG 抽样仅做帧身份（`identity_only`，JS 与 Python 分别 OCR 一致）；未把同一校准值包装为独立同屏；反例“自动值复制为独立同屏”“跨机直接相减”均被拒绝；旧 R3 T03 导入值未复用 |
| 实机 A2（真实相机/两电脑/手机关 Wi‑Fi 蜂窝） | **BLOCKED** | 本轮无真实相机、实体电脑、实体手机蜂窝与授权私网入口；`scenario=simulated` 按契约永不升级实机 PASS |

正式整体状态：**软件侧全部通过（模拟环境）：A–F 全绿，`watch_r4` 14/14 检查 PASS、主/独立复算一致、软件判定 PASS（exit 10）；实机 A2 依契约仍为 BLOCKED（无真实相机/两台实体电脑/关闭 Wi‑Fi 实体手机蜂窝/授权私网入口）。**

## 1. 环境与边界

- 正式产品仓库 `/home/cuizhekai/Projects/EventCamera`；历史交接目录 `/home/cuizhekai/Projects/EventCamera-Handoff-P48` 与 R3 证据目录只读未改。所有 R4 原始证据在仓库外 `/home/cuizhekai/Projects/EventCamera-R4-Evidence/`。
- 板端 `~/EventCamera` 正式部署保持 `d7d3dfc7cf380af5c1dab5e29ebf74eeefa5367b` 未改动、未覆盖；临时联调仅在 `/tmp/r4build`、`/tmp/r4fixtures`、`/tmp/r4work`；每轮结束只结束本轮 PID 并验证无残留进程（各 `summary.json` 的 `cleanup` 记录 `leftover_after_stop=[]`）。
- 未开放公网端口（后端/网关/模拟源均绑 127.0.0.1，仅本机环回 SSH 隧道访问）；未改系统服务、防火墙、Tailscale；未合并 `main`。
- 测试凭据为本轮临时生成/既有测试账号，仅用于环回测试；日志与截图不包含口令、令牌、完整访问头或含凭据 URL；文档截图均来自合成场景。

## 2. A ｜ 固定 R3 遗留问题与反例

证据：`EventCamera-R4-Evidence/baseline_r3/`（`baseline_r3.json`、`raw_frame*.jpg`、`live_frame*.jpg`、`missing_browser_repro/`）。

- **R3 基线与遗留复现**（候选 `51734e4` 临时栈 + R3 编号源）：
  - `/api/v1/stream/raw` 与 `/api/v1/stream/live` 均返回 **1280×360**（raw 并非 720p 原生；两者均来自同一个拼接后缩放输出，彩色区仅 640×360）；
  - `netcam/web/watch.html` 使用 `<img id="view">` 直接设 `src`，分辨率标签来自 `camera.width/height`（输入规格而非真实解码）；
  - R3 网关把 live/raw 都映射为 `/stream`；R3 长测证据中 T03 的“离线导入”延迟 30 帧与自动校准为同一组时钟值，不能作为独立测量并列。
- **缺浏览器证据反例复现**：在私有副本上同时删除整个 `browser/` 并同步从 `input_manifest.json` 删除 `browser/` 条目（封存仍自洽），R3-era 通用 preflight 仍输出：`exit=10`、`software_preflight_ok=true`、`algorithm_verdict=PASS`、`formal=BLOCKED`（`missing_browser_repro/`）。该反例已在 R4 `watch_r4` 模式下变为：`R4.browser_summary` BLOCKED（`browser_evidence_missing`）、`evidence_complete=false`、`exit=21`（见 §4、§8）。
- 新测试源/档位/阈值/证据文件清单在开发前冻结于 `tools/p50r2_evtest/evtest/watch_r4_spec.py`（`overlap≥1800s`、首帧≤8s、均速≥24fps、≥95% 秒≥23 帧、卡顿 0、P95 上界≤2000ms、每端 6 段各≥3 样本、探针 2s/≥95%/最大间隔≤5s、OCR≥99%、细节 HD≥70% 且较负对照高≥20pp、SD≤HD 60% 等），manifest 只能复述不得改写。

## 3. B ｜ 高清原画、省流与 AI 分发

### 3.1 输出协议（与任务书推荐映射一致，兼容 R3）

| 页面选项 | 网关路径 → 后端路径 | 1280×720 输入时实际解码内容 | 关键帧头（同快照） |
|---|---|---|---|
| 高清原画 HD | `/api/v1/stream/raw` → `/stream/raw` | 原生 **1280×720** 全幅彩色，无 AI 框/轨迹/服务端文字/事件拼接 | `X-Stream-Tier: raw`, `X-Frame-Width: 1280`, `X-Frame-Height: 720`, `X-Layout: single;source=1280x720` |
| 省流 SD | `/api/v1/stream/sd` → `/stream/sd` | **640×360** 全幅等比降采样（同视野） | `sd`, 640/360, `single;scale=0.5;source=1280x720;out=640x360` |
| 检测与事件 live | `/api/v1/stream/live` → `/stream/live`（旧 `/stream` 兼容=live） | **1280×360** 并排拼接：彩色 640×360 + 事件视图 640×360 | `live`, 1280/360, `side_by_side;color=640x360;event=640x360;total=1280x360` |

- 后端 `src/event_sim.cpp`：单一路相机采集；每档独立容量 1 的 drop-oldest 队列与编码线程，只有该档存在订阅者时才编码；同档多观看者共享同一编码快照；停止订阅即清空排队帧；快照一并保存 JPEG、源帧号、档位、实际输出宽高、布局、发布 Unix/Mono 时间与新鲜度，发送时只读同一快照（`X-Frame-Seq`/`X-Preview-Seq`/`X-Frame-Width`/`X-Frame-Height`/`X-Layout`/`X-Frame-Fresh` 同源），无新帧 1 s 后仅以 `X-Frame-Fresh: 0` 重发旧快照。`/api/stats` 新增 `tier_subscribers/tier_encoded/tier_overwrites/tier_fps`。
- 网关 `netcam/gateway.py`：白名单路由三档（每档均需 viewer 会话）；转发新增几何头；`stream_open` 记录 tier/连接/角色/run/clock；登出/过期/撤权在下一次循环立即切断 relay 并写 `stream_cut`；流式 socket 设 5 s 超时回收不读数据的慢客户端。

### 3.2 B2 四关实测（官方 `quality/r4_quality_official4`，候选 `41ffc8a`）

1. **尺寸**：真实 JPEG/Canvas 解码：raw 1280×720（42 帧）、sd 640×360（42 帧）、live 1280×360 且声明 color=640×360/event=640×360；帧头 `X-Frame-Width/Height` 与解码尺寸一致；客户端播放器在任何情况下先核对（不一致记 `dimension_mismatch` 且不显示/不计数，已由真实 Chrome 冒烟验证）。
2. **视野与内容**：主测试源（四角不同色标记 TL 红/TR 绿/BL 蓝/BR 黄、中心同心靶、F 帧号与时间码、左右运动块、4 组不同相位/周期 6/8/12/16 高对比条纹）。raw 编码前参考逐项核对：`corners/center/frame_text/timecode/left_right_motion/orientation` 全 true；raw 与编码前参考粗网格 MAE 2.598；SD 角标/OCR 正常；raw/sd `has_overlay=false`；live 左半幅与 raw 降采样 MAE 5.96（同视野彩色），右半幅事件视图与 raw 降采样 MAE 59.54、平均亮度 18.8（独立可见内容）。
3. **细节**（固定 720p 条纹图，真实 RTSP H.264→后端→JPEG 全链路；指标：条纹区灰度水平梯度 RMS 保留率 = 解码梯度能量 / 编码前同帧参考）：
   - HD 原生路径 42 帧：中位保留率 **1.0007**，逐帧 ≥0.70 达标率 **1.000**；
   - 640×360 解码后双线性放大到 720p 的负对照 42 帧：中位 **0.6846**；
   - 差值 **+31.61 个百分点**（要求 ≥20pp），两者均≥30 帧且 ≥90% 帧达标 → **PASS**；样本裁剪存 `quality/detail_hd_crop.png` 与 `quality/detail_sd_upscaled_crop.png`，对比图见 `docs/figures/r4/detail_hd_vs_sd_comparison.png`。
4. **检测隔离**（同一确定性人物画面，TensorRT `yolov8n_fp16.engine`，`--schedule always --conf 0.15`）：检测开启 `det_count=2`、`det_summary="#1 person(0.92), #2 chair(0.16)"`、`trt_loaded=true`；关闭 `det_count=0`。同一帧对比：raw 变化像素 0（MAE 0.266）、sd 变化像素 0（MAE 0.325）→ **HD/SD 无叠加**；live 左半幅 4377 个像素差 >25（1.90% 画面、最大差 207）→ **live 有确定性检测框叠加**（4278 像素，1.90% 画面，最大差 207）。
5. **带宽**（同场景/帧率/时段同时刻，125 s，真实流字节计数）：HD 平均 **11.352 Mbps**（1 s 桶 P95 11.8168），SD **4.714 Mbps**（P95 4.7561），**SD/HD=0.4153** ≤0.60；1 s 桶序列 raw 3124 / SD 3125 帧，无靠冻结/跳帧/少播达标。

## 4. C ｜ 正式监控页（`netcam/web/watch.html` + 共享 `player.js`）

- 正常入口：普通 viewer 在 `login.html` 登录 → 浏览器落到 `/`（网关返回 `watch.html`，`data-page="watch"`），页面自动开始正式播放；**无需**终端登记、管理员权限、`accept.html` 或调试播放器。测试遥测仅在测试上下文通过启动前标志 `__NETCAM_R4_TELEMETRY__` 开启，普通用户默认关闭且不调用测试上报接口；取流、解码、绘制、切档、重连路径完全一致。
- `player.js` 统一供 `watch.html` 与旧 `accept.html` 使用：流式解析 multipart，`createImageBitmap` 解码，`canvas.drawImage` 提交后才计数；核对 `X-Stream-Tier`/`X-Frame-Width`/`X-Frame-Height`/`X-Layout` 与真实解码宽高；记录接收、成功解码、绘制提交、后续 `requestAnimationFrame` 渲染回调与各阶段时间戳；冻结判定按布局区分：live 使用左半幅彩色视觉指纹（右半事件视图变化仍能检出左幅冻结），raw/sd 用整帧 JPEG 字节同一性（合法静态场景的新编码字节不同 → 继续计数，不误判离线）；去重结构上限 512，队列有界。
- **遥测诚实性**（R4 新增）：延迟样本只有在跨机校准参考可信时才成立。若换算出的 publish→draw 为**物理上不可能的负值**（画布提交早于帧发布），该样本被标记为不可测量并从遥测中**剔除**，同时记录事件与计数；某次校准相对上一次跳变超过 30 ms 时，用该校准 epoch 测得的样本一并清除。**任何情况下都不会把"测不出来"写成 0 ms**。剔除数量写入 `browser_summary.json`，可逐轮审计（本轮正式长测为 0/0/0）。
- 页面控件与状态：三档按钮（高清原画/省流/检测与事件，`aria-pressed`）、全屏（进入后提供可见“退出全屏”按钮，Escape 亦可）、重试、退出登录；显示连接状态、AI 状态（AI 离线时明确“AI 离线（原画仍可观看）”，raw 继续播放）、当前档位、实际解码尺寸、网页有效帧率、接收/解码/绘制/渲染回调/卡顿、最后有效帧时间。离线/停滞时旧画面加半透明遮罩并显示最后有效帧时间，恢复必须等到新有效帧绘制才清除遮罩；401/会话失效/撤权时停止重试、清空 Canvas 并引导登录；切档立即停止旧请求与回调，旧帧不会覆盖新档；默认档位桌面 HD、窄屏 SD 并记忆手选（`localStorage`）。
- 响应式与可操作实测（官方 `screenshots_manifest.json`）：1366×768、390×844、844×390 下 `scrollWidth==innerWidth` 无横向溢出，按钮最小 **58×44 CSS px**；全屏进入/退出成功；断流遮罩实际出现；桌面 HD/SD/live、移动竖屏 SD、移动横屏 SD、全屏态与三档 Canvas 原始裁切共 **11 张 PNG** 已复制到 `docs/figures/r4/`（合成场景，无凭据/个人信息）。

## 5. D ｜ 验收工具与固定反例（`evtest` watch_r4 模式）

- 新模式：`python3 -m evtest preflight --mode watch_r4 --evidence-root <dir> --environment simulated|real --out <out>`；独立复算入口 `watch-r4-recompute`。旧默认 `--mode legacy` 保留 R2/R3 行为；旧 transport_only/accept 证据无法获得 R4 正式页通过，缺证据不会降级到 legacy。
- 冻结规范 `evtest/watch_r4_spec.py`；主判定 `evtest/watch_r4.py` 与独立复算 `evtest/watch_r4_independent.py` 只共享常量，各自实现载入、插值 P95、区间交集与判分；`preflight` 做 20 项主/独立差异表（状态、正式状态、终端集合、重叠差≤0.001s、每端 P95 差≤1ms、样本数、均速、14 项子检查状态）。
- 强制证据：封存清单 `input_manifest.json`（原始输入文件哈希/长度；缺文件/坏哈希/清单不完整单独报错）；`run_manifest.json`（冻结阈值、三端档位计划、输入规格）；`browser/browser_summary.json`；每端 `probes/samples/buckets/heartbeats/clock` 原始 JSONL；每端 6 段 PNG 抽样索引（`capture_basis=identity_only`，PNG 尺寸/哈希/JS+Python 双 OCR 一致）；`quality/b2_summary.json`；网关访问/会话日志。逐项校验身份（run_id/candidate_sha/gateway_clock_id/终端/连接/档位/布局/尺寸）、探针覆盖≥95% 且最大间隔≤5s、OCR≥99% 且 F 帧号与时间码及循环编号映射全局一致、心跳 ~1s 且间隔≤3s、窗口内 6 等分样本各≥3 与每端≥20 不同源帧、渲染回调存在、PNG 可独立复读、带宽与质量证据阈值、终态。
- 状态与退出码：`PASS/FAIL/BLOCKED/NOT_RUN/INTERRUPTED`；缺必要证据/浏览器目录→`BLOCKED` 且 exit **21**；输入哈希/数据篡改/档位尺寸冲突/伪 720p/原画带叠加→`FAIL` 且 exit **23**；主/独立不一致 exit **22**；契约/哈希不符 exit **20**；模拟场景软件全过为 exit **10** 且 `formal_a2_status=BLOCKED`；仅真实场景+真实环境可正式 PASS exit **0**。
- **固定反例回归**：`tools/p50r2_evtest/tests/test_watch_r4.py` 26 项（合成正例树，非法数据均为测试夹具，非测量）：正例（模拟→软件 PASS/正式 BLOCKED/exit10；真实声明→正式 PASS/exit0）；阈值上界通过/跨线 BLOCKED/下界超标 FAIL；阈值篡改；清单层未重签→exit23；删除 browser+清单条目→exit21 且报告 `browser_evidence_missing`；缺单端探针→BLOCKED；PNG 缺失/损坏（含重签哈希）→FAIL 并定位终端与文件；单端探针复制→拒绝；缺质量证据→BLOCKED；只留首分钟→重叠不足；隐藏/冻结时段→区间切断；仅 drawImage 无渲染回调→FAIL；accept 页/替换页→FAIL；HD 标称 SD 解码/伪 720p/raw 带拼接叠加/切档错帧/OCR 帧号冲突→FAIL；自动校准值复制为独立同屏→provenance FAIL；跨机直接相减→FAIL；旧 R3 manifest 与 legacy 模式不能接受 R4 缺 browser 证据。**全部 26 项通过**（`report_assets/negatives/negative_matrix.json`），合成正例差异表 20 项一致。
- R2/R3 批次摘要/摘要重算/逐帧导入完整性反例仍由既有 392 项 evtest 测试覆盖并全部通过（现总计 418 项）。

## 6. E ｜ 短测、画质/带宽、资源对照与故障注入（全部模拟环境）

### 6.1 150 s 三端正式页热身（官方 `runs/r4_short_official6`，候选 `41ffc8a`）

- 先单端（T01）真实按钮切换 `raw→sd→live→raw`：首帧 **0.000 / 0.067 / 0.066 / 0.072 s**，实际解码 1280×720 / 640×360 / 1280×360 / 1280×720，布局头分别为 `single;source=1280x720` / `single;scale=0.5;…` / `side_by_side;…`，旧连接均更换（`switch/switch_probe.json`）。
- 三端同时进入正式页 150 s：普通 viewer 登录→`/`；T01/T02 桌面默认 HD raw，T03 移动默认 SD；三端公共连续窗口 **150.000 s**；每端探针 76（期望 75，最大间隔 ≈2.0 s）、心跳 1 s 间隔且 bad=0；OCR 帧号/时间码 100%，三端循环映射残差一致；端到端真实绘制样本 **149 / 150 / 150**（6 段各 24–25 个，均 ≥3），P95（发布→Canvas 提交，含误差界）T01 **20.46 ms**（上界 26.24）、T02 **17.97 ms**（上界 24.69）、T03 **14.58 ms**（上界 20.22）；渲染回调 P95 约 25–27 ms；**无效延迟样本 0/0/0**，`R4.latency_measurement` 本轮即 PASS；卡顿 0、刷新 0、终态 `user_logout`，收尾仅结束本轮 3 个 PID、残留进程为空（`cleanup.leftover_after_stop=[]`）。
- 短测所有短测项通过（`short_eval.short_window_ok=true`）；正式 watch_r4 门按契约拒绝：仅 `R4.display_continuity` FAIL（`overlap_150.000s_below_1800s`），`R4.quality_b2` 因短测未附质量证据而 BLOCKED（正式轮才需要），整体 `formal_status=FAIL/exit 21`，未把热身当正式通过。

### 6.2 资源与带宽对照（官方 `resources/r4_resources_official3`，每组约 122–125 s，同确定性输入，候选 `41ffc8a`）

| 场景 | 观看者 | 后端 raw/sd/live 编码每秒 | 源解码 FPS | 最大订阅 raw/sd/live | 送达总流量 Mbps | CPU 忙均值 | load1 末 | 可用内存 MiB | 温度 °C | 结果 |
|---|---|---|---|---|---|---|---|---|---|---|
| 单端 HD | 1×raw | 24.766 / 0 / 0 | 25.196 | 1/0/0 | raw 11.172 | 28.69% | 1.70 | 4862 | 49–50 | PASS |
| 双端 HD | 2×raw | 24.601 / 0 / 0 | 25.278 | 2/0/0 | raw 22.210 | 26.91% | 1.46 | 4852 | 49–50 | PASS |
| 双 HD + 单 SD | 2×raw+1×sd | 24.521 / 24.537 / 0 | 25.300 | 2/1/0 | raw 22.138 + sd 4.563 | 32.39% | 1.91 | 4856 | 49–50 | PASS |

- 第二路 HD 观看者加入后 raw 编码仍 **24.601 次/s**（≈源 25 FPS，未翻倍）；每档只拉一路相机源；出站流量随观看者数线性增加（每观众约 11.28–11.30 Mbps HD、4.65 Mbps SD），编码线程共享；`second_hd_viewer_does_not_double_encode=true`、`sd_encodes_present=true`、`no_client_errors=true`，三组均 `all_pass=true`。
- GPU 利用率（tegrastats `GR3D_FREQ`）本轮采样不可用/N/A（正式流默认 CPU 事件管线、未启用 TRT；TRT 仅在质量隔离项短暂加载）。

### 6.3 故障注入（官方 `faults/r4_faults_official3`，候选 `41ffc8a`，独立演练不混入长测）

| 场景 | 结果 | 关键观测 |
|---|---|---|
| 断流恢复（杀后端再启动） | PASS | 断流后出现离线遮罩/离线徽标；恢复供流后自动重连并显示新有效帧；新旧连接 ID 不同 |
| 冻结重复帧（源持续重复同一 AU） | PASS | 26 次探针可见帧恒定 1 个、有效绘制计数停止前进，同时接收帧仍增加、`frame_fresh` 转 false；遮罩/画面停滞徽标出现 |
| 合法静态场景（静态几何+细微噪声+OSD，新编码字节不同） | PASS | 10 s 内绘制/接收各 +240 帧，无离线遮罩、无卡顿、保持“实时” |
| 右半幅运动（左侧彩色冻结、右侧事件画面变化，真实 Chrome 播放器仿真流） | PASS | 仅计首帧，`displayedFrames=1`，连续 `stale`/视觉指纹重复判定 ≥2 次（右半运动未能掩盖左幅冻结） |
| 损坏 JPEG（真实 Chrome 解码路径） | PASS | 非法 JPEG 记 `decode_error`，显示帧只计 2 个合法帧 |
| 切档连点（10 次快速点击） | PASS | 最终稳定在最后档 SD 640×360，稳定耗时 **0.004 s**，无尺寸/头不匹配，旧连接全部回收 |
| 手动刷新（页面 reload） | PASS | 恢复首帧 **0.084 s**，新连接 ID，旧流关闭 |
| 授权撤销（管理员撤销设备） | PASS | 撤销后 **1.959 s** 内浏览器被引导登录；旧 Cookie 对 raw/sd/live 三档均 401；网关日志 `stream_live`/`stream_cut` 有记录 |
| 慢客户端（停止读取 9 s） | PASS | 网关 5 s 写超时回收慢连接，**9.82 s** 后连接已关闭且后端订阅归零（不阻塞其他观看者/编码器） |
| 浏览器后台再回前台 | **BLOCKED（真实桌面切换）** + JS 模拟单列 PASS | 无头环境无法真实切换桌面标签页/最小化；JS 覆盖 `visibilityState` 触发标准 `visibilitychange` 时 `player.visible=false→true` 与事件记录正常（仅单列，不替代真实后台验收） |
| AI 暂停/离线 | PASS | 后端无 VLM 心跳时页面显示“AI 离线（原画仍可观看）”，5 s 内 raw 继续 +131 帧、无离线遮罩、“实时”保持 |
| 网关重启 | PASS | 杀网关 **0.730 s** 离线；新网关启动后旧会话 Cookie 401，**2.389 s** 浏览器被引导登录，新连接 ID 不同 |

## 7. F ｜ 冻结候选 1960 s 正式页三端联合长测

### 7.1 正式长测（`runs/r4_long_official6/`，候选 `41ffc8a`，**PASS**）

- **冻结点**：`--source commit --sha 41ffc8a692a7349ed4a31b67443f0fc7ba072c58`，`run_id=run_c4e19a7b3f25d801`（与 B2 质量证据同 run_id、同候选），计划 1960 s，实际播放窗口 **1961 s**；板端 `tree_hash=64bf05abe062…`、`binary_sha256=07073341e1c6…`；传输 `ssh_host=jetson-wifi`。
- **三端设置**：T01 桌面 1366×768 → HD `raw` 1280×720；T02 桌面 → HD `raw` 1280×720；T03 移动 390×844 → SD `sd` 640×360；均以普通 viewer 登录后直达 `/`（正式 `watch.html`，未使用 `accept.html` 或调试播放器）。
- **连续性与播放**：三端公共连续窗口 **1961.000 s**（≥1800 s 冻结阈值）；每端探针 981 次（2 s 间隔，最大间隔 2.005/2.022/2.024 s ≤5 s，覆盖 99.9%）；心跳 1961/1960/1960 条、最大间隔 0 s；秒桶有效帧均值 **24.987 / 24.982 / 24.989**，**99.9% 的秒 ≥23 帧**（冻结阈值 ≥95%）；卡顿 **0**、手动刷新 **0**、重连 **0**、离线遮罩未出现；每端真实绘制 **49026 / 49014 / 49003** 帧、渲染回调 49025/49014/49003 次；首帧延迟 **113.3 / 63.0 / 59.2 ms**；终态 `user_logout`，页面错误 0。
- **延迟（发布→Canvas 提交，含误差界）**：样本 **1961 / 1960 / 1960**（6 段各 326–327，均 ≥3），**无效样本 0**；P95 中位 **16.93 / 16.70 / 12.90 ms**，下界 10.79/10.80/6.97 ms，上界 **23.35 / 23.07 / 19.10 ms**（冻结阈值 ≤2000 ms）；渲染回调 P95 29.69 / 27.99 / 25.51 ms。延迟口径为浏览器真实 `/api/v1/test/clock-sync` 校准后的跨机时差，不含相机曝光与物理显示扫描。
- **带宽（同窗口同口径）**：HD（T01/T02）**11.2961 / 11.2963 Mbps**，SD（T03）**4.6546 Mbps**，比值 **0.4121** ≤0.60，且 1961 s 内每秒均有流量。
- **证据与判定**：抽样 PNG 36 张（每端 6 段各 2 张，`capture_basis=identity_only`，JS 与 Python 双 OCR 一致）；封存 64 文件 / 25.48 MB，`input_manifest` sha256 `6b8ccd2fa7abc5dc…`；只读副本 65 文件。
- **watch_r4 判定**：`R4.input_manifest / browser_summary / gateway_sessions / terminal_probes / display_continuity / ocr_identity / tier_dimensions / render_evidence / latency_measurement / measurement_provenance / captures_identity / bandwidth_sd_hd / quality_b2 / terminal_end_state` —— **14/14 全部 PASS**，无 fatal、无 blocked；主判定与**独立复算**对只读副本结果一致（`diff_ok=true`，20 项差异表一致）；`software_preflight_ok=true`、`status=PASS`、**`preflight_exit_code=10`**、`formal_a2_status=BLOCKED`（契约规定：模拟场景软件全过为 exit 10，实机 A2 永不自动升级）。
- **收尾**：仅结束本轮 3 个 PID（`owned_pids_matched=3`），`leftover_after_stop=[]`，无残留；Jetson 正式目录 `~/EventCamera` 未改动。

### 7.2 第二次正式长测失败轮次与跨机时钟参考失稳（`runs/r4_long_official5/`，原样保留）

该轮候选同为 `86864f2`，**三端探针各 981 次连续覆盖 1960 s 无缺口**，浏览器无解码错误、无尺寸不符、无手动刷新，连续窗口达 **1961.0 s**（≥1800 s）、`R4.display_continuity` 通过，但整体仍判 **FAIL（exit 23）**：

| 失败项 | 观测 | 归因 |
|---|---|---|
| `R4.latency_measurement` | 每端 18–20 个样本被判 `e2e_consistency` / `e2e_field_consistency` | 客户端遥测缺陷（已修复，见下） |
| `R4.input_manifest` | `run_id` 不满足 `^run_[0-9a-f]{16}$`（用了 `run_r4longfinal02`） | 驱动脚本入参错误 |
| `R4.quality_b2` | `run_id_mismatch`（长测与 B2 质量证据 run_id 不同）+ `detail_frames` | 同上 + 验证器字段名缺陷（已修复） |
| `R4.captures_identity` | 4 张抽样 PNG 判 `capture_outside_overlap` | 连续窗口被切断的派生结果 |

**根因链（逐层排除）**

1. **客户端现象**：18–20 个样本的 `publish_to_draw_ms` 被写成 **0**，而验证器用同一批原始时间戳重算得到 **-1.7 ~ -109.2 ms**（物理上不可能为负：画布提交不可能早于帧发布）→ 记录值与原始时间戳自相矛盾。
2. **不是产品侧掉帧**：同一窗口内 Jetson 网关 `health.jsonl` 的 `frame_seq` 严格 25 帧/秒递增（10321 → 10446 → 10571），`source_fps=25.0`、`web_fps≈25.0`、`stream_state=online`、`active_clients=3` 全程不变；后端 `STATS` FPS 启动爬坡后全程 ≥23.6 无掉帧；客户端样本中源帧号持续 25/秒递增。
3. **不是网关时钟跳变**：网关 `ts_unix` 序列的 5 s 间隔偏离 5.000 s 不超过 20 ms；客户端观测到的发布时间戳间隔偏离 1.000 s 也不超过 20 ms。
4. **是跨机时钟参考本身失稳**：`T0x_clock.jsonl` 中校准偏移在 8.1 s 内先后跳变 **+127.07 ms / +74.72 ms / +28.69 ms**（偏移量全程由 -9436 ms 漂到 -9184 ms），跳变时同一轮 5 次采样的 RTT 由 4.99 ms 增至 30–63 ms（网络排队与事件循环延迟骤增）。两机相对时钟在 33 分钟内相对漂移约 250 ms，而被测量的延迟本身只有约 10–20 ms —— **参考精度不足以支撑被测量量**。
5. **客户端把"测不出来"报成了"测得非常好"**：`_attachCalibratedE2e` / `_attachStageLatency` 用 `Math.max(0, …)` 把不可能的负值钳成 0 ms 上报。这是**遥测诚实性缺陷**（测量不可信时应剔除，而不是报 0）。

**修复（提交 `20b18da`，产品代码）**：客户端不再钳制——publish→draw 为负时把该样本标记 `latency_usable=false`，遥测**剔除**该样本并计数上报（事件 `sample_unusable`）；若某次校准相对上一次跳变 >30 ms（远超该路径数毫秒的往返噪声），判定该校准 epoch 失稳，把用该 epoch 测得的样本一并从遥测中清除（事件 `clock_jump`）。两个计数写入 `browser_summary.json`，**证据里能直接看到剔除了多少样本、为什么**。冻结阈值与验证逻辑未改。正式轮（§7.1）中参考全程稳定，**被剔除样本 0 / 0 / 0**，全部 1961/1960/1960 个样本均为有效测量。

**同时修复的验证器缺陷（同一提交）**：B2 质量产物写的是 `detail.frames_raw`，两个验证器读的是 `detail.frames_hd`，导致 `R4.quality_b2` 恒判 FAIL（`detail_frames`）。现两种字段名都接受（同一被测量量的两个写法），**阈值未动**；用修复后的验证器对同一份既有证据重算，`R4.quality_b2` 立即由 FAIL 转 PASS（其余检查项不变），确认这是"读不到"而非"不合格"。

### 7.3 第一次正式长测失败轮次的根因分析（`runs/r4_long_official4/`，原样保留）

该轮计划时长同为 1960 s，候选同为 `86864f2`，**三端探针各 981 次（2 s 间隔）连续覆盖 1960 s 且无任何缺口**，浏览器侧无解码错误、无尺寸不符、无手动刷新。判定仍为 FAIL（exit 23），逐项如下：

| 失败项 | 观测 | 归因 |
|---|---|---|
| `R4.display_continuity` | 公共连续窗口仅 **1549 s**（<1800 s）；三端在 `gw_unix=1797680869.59` 同步记录 `stall` 事件，gap **1550.7 / 1550.8 / 1557.6 ms**；该秒三端分别绘制 49 / 48 / 49 帧 | 实验室 USB 链路抖动，见下 |
| `R4.input_manifest` | `run_id` 不满足 `^run_[0-9a-f]{16}$`（本轮用了 `run_r4longfinal02`） | 驱动脚本入参错误，已改正 |
| `R4.quality_b2` | `run_id_mismatch`：长测 run_id 与 B2 质量证据 run_id 不一致 | 同上，改为与质量证据一致的 `run_7c3d91e5a2b84f06` |
| `R4.captures_identity` | 4 张抽样 PNG 被判 `capture_outside_overlap` | 连续窗口被切断的派生结果 |

**根因定位（区分产品缺陷与实验台缺陷）**

- 客户端侧：三端在 1.55 s 内**没有任何新有效帧绘制**，随后一次性冲刷积压帧（49 帧/0.4 s）。三端冻结时刻相差 <5 ms，指向**共享传输**而非单浏览器负载。
- 传输侧：笔记本内核日志在 **19:47:57** 记录 `usb 1-4: USB disconnect, device number 32` → `rndis_host … unregister` → `usb 1-4: new high-speed USB device number 33` → `rndis_host 1-4:1.0 usb0: register`，即**笔记本到 Jetson 的 USB RNDIS 网卡整体重枚举**（该网卡 `carrier_changes=0`，接口由 USB 层重置），SSH 隧道随之停顿。Jetson 侧 `uptime` 连续（未重启）。
- **产品侧排除**：同一时间窗内 Jetson 网关 `health.jsonl` 的 `frame_seq` 严格 25 帧/秒递增（10321 → 10446 → 10571），`source_fps=25.0`、`web_fps≈25.0`、`stream_state=online`、`active_clients=3` 全程无变化；后端 `STATS` 的 FPS 在启动爬坡后全程 ≥23.6 无掉帧；客户端样本中源帧号持续 25/秒递增（10188 → 10213 → 10238）。即**产品侧（后端采集/编码 + 网关转发）在该 1.55 s 内没有丢帧或停顿**，冻结完全发生在浏览器 ⇄ Jetson 的传输路径上。

**结论与处置**：该轮失败是**实验台 USB RNDIS 链路缺陷**触发，不是产品代码缺陷；但按冻结判据（卡顿 0、连续窗口 ≥1800 s、单秒有效帧 ≤40）该轮**必须判 FAIL**，其 `summary.json` 与全部证据原样保留、不覆盖、不删除。

处置动作：

1. **修测量框架并发缺陷**：此前所有轮次共用固定的远端工作目录 `/tmp/r4work/<name>`，且 `stop()` 按共享构建目录匹配进程，导致被中断的旧轮次在收尾时**误杀正在运行的新轮次的 Jetson 栈**（`runs/r4_long_official3_invalidated_by_stale_cleanup/` 即由此作废）。已改为工作目录按 `run_id` 唯一、远端构建目录按驱动进程唯一、且杀进程前用 `/proc/<pid>/cmdline` 校验该 PID 仍引用**本栈独占端口**（提交 `95a1252`）。
2. **把传输链路从判据中解耦并可复现**：SSH 主机改为可配置（`R4_SSH_HOST`，默认 `jetson`），正式轮改用实测稳定的 Wi‑Fi 路径 `jetson-wifi`（实测吞吐 200 MB/6.0 s ≈ 267 Mbps，60 s 内 30 次采样间隔稳定在 2.038 s 无抖动），并在 `run_meta.json` 中记录所用链路（提交 `18c6d20`）。
3. **不改冻结阈值、不改判据**：阈值始终为 `evtest/watch_r4_spec.py` 的冻结值；正式轮改用与 B2 质量证据一致的 `run_id`，并以 `--source commit --sha` 部署冻结候选（最终为 `41ffc8a…`）。

### 7.4 其他保留轮次（均原样保留，不覆盖、不删除）

| 轮次 | 候选 | 结果 | 说明 |
|---|---|---|---|
| `runs/r4_long_official/` | `86864f2` | 中断 | 会话被中断，仅留浏览器目录 |
| `runs/r4_long_official2/` | `86864f2` | FAIL（exit 23） | 会话中断，Jetson 栈被中途终止，公共窗口仅 981 s，验证器按契约判 FAIL；其收尾逻辑随后误杀了下一轮（见 §7.3 处置 1） |
| `runs/r4_long_official3_invalidated_by_stale_cleanup/` | `86864f2` | 无效 | 被旧轮次的收尾逻辑误杀 Jetson 栈（§7.3 处置 1），已重命名为带说明后缀以免与正式轮混淆 |
| `runs/r4_long_official4/` | `86864f2` | FAIL（exit 23） | §7.3：USB RNDIS 重枚举导致三端同步冻结 1.55 s |
| `runs/r4_long_official5/` | `86864f2` | FAIL（exit 23） | §7.2：跨机时钟参考阶跃，客户端把不可测延迟钳成 0 |
| `runs/r4_long_official6/` | `41ffc8a` | **PASS（exit 10）** | §7.1 正式轮；实机 A2 按契约仍 BLOCKED |


## 8. G ｜ 测试、证据索引与 GitHub 交付

### 8.1 测试结果

| 入口 | 结果 | 说明 |
|---|---|---|
| `python3 -B -W always::ResourceWarning -m unittest discover -s tests -p 'test_net*.py'` | **184 通过，0 警告** | R3 基线 175，R4 新增 9 项（网关分档/鉴权/登出断流/日志脱敏/页面结构/不可测延迟样本被剔除而非钳制） |
| `python3 -B -m unittest discover -s tools/p50r2_evtest/tests -t tools/p50r2_evtest` | **418 通过** | R3 基线 392，新增 26 项 watch_r4 正例/反例（清单层+数据层+阈值+主/独立差异） |
| `.venv-r3/bin/python -B -m unittest tests.test_r4_browser` | **4 通过（真实 Chrome）** | 尺寸不符拒收、损坏 JPEG、live 左冻右动、合法静态 SD 新帧；CI 增加 Playwright+Chromium 安装并执行该步 |
| `.venv-r3/bin/python -B -m unittest discover -s tests` | **314 运行，OK，skipped=2** | 需带 numpy 的解释器（项目 `.venv-r3` 自带 numpy 2.5.5）；2 项跳过为既有需本地 OpenCV 的测试；系统 `python3` 因缺 numpy 有 2 个模块导入失败（`test_eval_metrics`/`test_p45_credibility`，与本轮改动无关，CI 已安装 `python3-numpy`）；新增测试无跳过 |
| `.venv-r3/bin/python -B -m unittest tests.test_r3_browser` | 通过（含既有 Chrome 冒烟） | R3 播放器回归保持 |
| R4 反例矩阵 `tools/r4_run.py negatives` | **26/26 PASS，正例差异表 20/20 一致** | 全部在合成夹具上运行，原始输出保留在 `report_assets/negatives_final/negative_matrix.json`（旧轮次 `report_assets/negatives/` 一并保留） |

### 8.2 证据路径索引（本机私有，未入库原始日志/PNG）

| 内容 | 路径 / 摘要 |
|---|---|
| R3 遗留复现与缺 browser 反例 | `EventCamera-R4-Evidence/baseline_r3/`（`baseline_r3.json`、`missing_browser_repro/`） |
| B2 质量/细节/隔离/带宽 | `quality/r4_quality_official4/`（`quality/b2_summary.json`、`b2_metrics.json`、`detail_*_crop.png`、`runtime_det_on/backend.log` 等；封存清单含 17 文件） |
| 短测与切换 | `runs/r4_short_official6/`（`summary.json`、`switch/switch_probe.json`、`evidence/`、`eval/preflight/`） |
| 资源对照 | `resources/r4_resources_official3/`（`summary.json`、`single_hd/`、`two_hd/`、`two_hd_sd/`） |
| 故障注入 | `faults/r4_faults_official3/`（`summary.json` + 各场景 `result.json`/日志） |
| 正式长测（PASS） | `runs/r4_long_official6/`（`summary.json`、`evidence/`（封存 64 文件/25.48 MB）、`readonly_reference/`（65 文件）、`eval/preflight/`、`eval/recheck_readonly/`（独立复算 PASS）、`runtime/`） |
| 截图与对比 | `report_assets/r4_screenshots_official4/`（11 张 PNG + `screenshots_manifest.json`）；11 张脱敏图片已复制到 `docs/figures/r4/` |
| 反例矩阵 | `report_assets/negatives_final/negative_matrix.json`（26/26）、`report_assets/negatives/negative_matrix.json`（旧轮次）、`report_assets/r4fix_positive_diff.json` |
| 脱敏索引（入库） | `docs/phase5-0-r4-evidence-index.json` |
| 保留的失败/无效轮次 | 长测：`runs/r4_long_official`（中断）、`r4_long_official2`（981 s 被打断）、`r4_long_official3_invalidated_by_stale_cleanup`（被旧轮次误杀作废）、`r4_long_official4`（USB 重枚举致 1.55 s 冻结）、`r4_long_official5`（跨机时钟阶跃致延迟样本不可信）；均原样保留，见 §7.4 |
| 保留的调参/失败记录 | `runs/r4_dev_short_01..05`、`runs/r4_official_short`/`r4_dev_short` 早期轮次、`runs/r4_short_official`（旧候选 0657a1c）及 `r4_short_official2`（切换探针脚本缺陷，产品正常）、`quality/r4_dev_quality_01`（细节指标/角点取样调参）、`quality/r4_quality_official`（旧候选 0657a1c）、`quality/r4_quality_official2`/`official3`（旧候选 4c087ed/86864f2）、`faults/r4_dev_faults_01`（本地测试嵌套 Playwright 与慢客户端观察窗口调参）、`faults/r4_dev_faults_02` 等均原样保留，未覆盖/删除 |

### 8.3 一键入口与复跑命令

`tools/r4_run.py`（帮助：`python3 tools/r4_run.py -h`）依赖：`ssh jetson`（临时目录构建/运行，不改 `~/EventCamera`）、Jetson OpenCV/TensorRT（仅质量隔离用 `~/EventCamera/models/yolov8n_fp16.engine` 只读复制到 `/tmp/r4build/models`）、笔记本 `.venv-r3`（Playwright 1.66.1 + Pillow + 系统 Chrome 159）、Python 3 标准库。预期退出码：0=本轮操作成功；非 0=失败/门槛拒绝（短测正式门预期 21）。

```bash
cd /home/cuizhekai/Projects/EventCamera
export R4_SSH_HOST=jetson-wifi        # 传输链路：jetson(USB RNDIS，重枚举风险) / jetson-wifi(Wi-Fi，正式轮使用)
SHA=41ffc8a692a7349ed4a31b67443f0fc7ba072c58
RUNID=run_c4e19a7b3f25d801
.venv-r3/bin/python tools/r4_run.py quality    --source commit --sha $SHA --run-id $RUNID --run-tag r4_quality_new
.venv-r3/bin/python tools/r4_run.py short      --source commit --sha $SHA --run-tag r4_short_new --duration 150
.venv-r3/bin/python tools/r4_run.py resources  --source commit --sha $SHA --run-tag r4_resources_new
.venv-r3/bin/python tools/r4_run.py faults     --source commit --sha $SHA --run-tag r4_faults_new
.venv-r3/bin/python tools/r4_run.py screenshots --source commit --sha $SHA --run-tag r4_shots_new --docs-dir docs/figures/r4
.venv-r3/bin/python tools/r4_run.py long       --source commit --sha $SHA --run-id $RUNID --quality-dir <quality_dir> --duration 1960 --run-tag r4_long_new
.venv-r3/bin/python tools/r4_run.py recompute  --evidence-root <evidence_or_readonly_copy> --out <out_outside_evidence>
.venv-r3/bin/python tools/r4_run.py negatives  --out <new_dir>
```

> 长测的 `run_id` 必须与 B2 质量证据的 `run_id` 一致（验证器逐项校验 `candidate_sha` + `run_id`），且须匹配 `^run_[0-9a-f]{16}$`；否则 `R4.input_manifest` 与 `R4.quality_b2` 直接 FAIL。

### 8.4 GitHub 与 CI

| 项 | 值 |
|---|---|
| 远端 | `git@github.com:lingchuan999/Event-Camera.git` |
| 分支 | `feat/network-camera-v1`（**未合并 `main`**；`main` 保持 `38dad8c`，本轮未动其内容） |
| 本轮推送 | `51734e4 → 8dd4911`（报告/证据索引/截图入库）`→ 89aa520`（补全交付记录）；此前还有 `95a1252`（并发隔离）、`18c6d20`（链路可选）、`20b18da`（产品修复）、`41ffc8a`（测试修复，冻结候选）、`88f51d5`/`4c087ed`/`86864f2`/`0657a1c` |
| 冻结候选 | `41ffc8a692a7349ed4a31b67443f0fc7ba072c58`（全部正式实验的部署点） |
| CI | GitHub Actions `EventCamera CI`：**运行 #20（`head_sha=8dd4911`）success**（https://github.com/lingchuan999/Event-Camera/actions/runs/50497036682，约 3.7 min）、**运行 #21（`head_sha=89aa520`）success**（https://github.com/lingchuan999/Event-Camera/actions/runs/50497539388）；报告最后落笔后的任何后续提交同样触发该工作流，结果以 GitHub Actions 页面为准（未使用跳过） |
| CI 覆盖 | 构建 CPU 目标与笔记本发送端 → `make test`（C++/Python 单测）→ 安装 Playwright + Chromium → 真实浏览器播放器冒烟 `tests.test_r4_browser` → 端到端集成测试 → 术语一致性检查 |
| 草稿 PR | **未创建**（本轮未获授权创建 PR；`main` 未合并） |

提交序列（R4 自 R3 基线 `51734e4` 之后的全部提交）：

| 提交 | 类型 | 内容 |
|---|---|---|
| `0657a1c` → `4c087ed` → `86864f2` | feat/fix | R4 首版、遥测桶几何修正、离线遮罩样式类修正（中间候选的官方轮次原样保留） |
| `88f51d5` | test | 切换探针记账修正（初始档位与解码高度校验） |
| `95a1252` | fix | 测量框架并发隔离：工作目录/构建目录按 run 唯一，杀进程前校验 `/proc/<pid>/cmdline` 归属 |
| `18c6d20` | feat | 传输链路可选（`R4_SSH_HOST`）并记录所用链路 |
| `20b18da` | fix | **产品**：时钟参考失稳时不再把不可测延迟钳成 0 ms，改为剔除并计数；同时修正 `frames_raw`/`frames_hd` 字段名不一致 |
| `41ffc8a` | test | 断言不可测样本被剔除而非被钳制（冻结候选） |
| `8dd4911` | docs | R4 报告、脱敏证据索引与 11 张脱敏截图入库 |

入库内容仅含**报告、脱敏证据索引（路径/哈希/计数/指标）与 11 张合成场景截图**；原始浏览器日志、PNG 抽样与逐帧样本**留在本机私有目录** `~/Projects/EventCamera-R4-Evidence/`，未入库。

## 9. 未解决 / 仍为 BLOCKED 的事项

1. **实机 A2（BLOCKED）**：真实户外 RTSP/H.264 相机（本轮全部为合成源）、两台实体电脑、关闭 Wi‑Fi 的实体手机走独立蜂窝网络、真实设备/网络核验；模拟场景按契约只能 `formal=BLOCKED`。
2. **真实物理显示与移动端**：浏览器为同一台笔记本上的三个无头 Chrome 上下文；证明了解码/Canvas 提交/像素内容/rAF 回调，不证明物理屏幕点亮、GPU/硬件解码或真实手机浏览器/屏幕；T03 的 `mobile/cellular` 仅为模拟标签（固定阈值同样按 2 s 验收线记录）。
3. **真实后台标签切换**：无桌面会话，真实最小化/切后台单项 BLOCKED；仅完成 JS `visibilitychange` 模拟（单列，不替代）。
4. **延迟口径**：实测为“网关发布→浏览器 Canvas 提交”软件环回口径（P95 中位 16.93 / 16.70 / 12.90 ms，上界 23.35 / 23.07 / 19.10 ms，见 §7.1），不含相机曝光/编码/RTSP 真实网络/物理显示扫描；真实采集端到端需带时间码相机与外部同屏设备，缺外部设备该项 BLOCKED。
4b. **跨机时钟参考**：延迟口径依赖浏览器与网关两机的墙钟相对稳定。本轮实测两机相对偏移在 33 分钟内漂移约 250 ms（笔记本 NTP 未启用、`System clock synchronized: no`；Jetson 侧 `systemd-timesyncd` 活跃并会阶跃），一次窗口内出现 +127/+75/+29 ms 的阶跃（§7.2）。本轮通过“参考失稳即剔除样本并计数”的诚实处理保证判定有效，但**跨机毫秒级延迟测量在两机各自独立授时的实验台上不具备长期稳定性**；真实部署需统一授时（同一 NTP 域或 PTP/硬件时间戳），或改用不依赖墙钟的时基（如网关单调钟 + 客户端单调钟的成对桥接）。该项未解决。
4c. **断流后的积压冲刷**：传输中断恢复后，浏览器会把积压帧一次性画完（实测曾出现单秒 49 帧），这会让画面短时"快进"。本轮只修复了"把不可测延迟报成 0 ms"的测量诚实性问题，**播放侧的积压丢帧策略尚未实现**（应丢弃过旧帧而不是逐帧补画）。该项未解决。
5. **正式部署与远程访问**：Jetson `~/EventCamera` 仍为 Phase 4.8 部署 `d7d3dfc`，`netcam` 服务未安装/未启用，无 Tailscale 或等价授权私网入口，未做开机自启/常驻；需另行授权部署。
6. **24 小时长测与真实网络抖动**：未执行（本轮按任务书不做 24 小时实机长测）；真实 Wi‑Fi/蜂窝/弱网、长期日志轮转与存储、真实网络切换待实机验证。
7. **GPU 指标**：资源对照中 `tegrastats` GPU 采样为 N/A（正式流为 CPU 事件管线）；TensorRT 仅在质量隔离项短暂启用并记录检测结果，未做 GPU 利用率对照。
8. `main` 未合并；Phase 4.8 性能债 L1–L5 保留；未创建草稿 PR。
