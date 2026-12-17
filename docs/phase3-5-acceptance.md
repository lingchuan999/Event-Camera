# EventCamera 阶段 3.5 最终补验与阶段 4 部署准备验收报告

> **开发分支**：`feat/phase3-5-acceptance`（基于 `feat/phase3-5-finish` @ `b3e3374`）  
> **隔离运行编号**：`20261217_p35_accept`（目录 `results/phase3_5/20261217_p35_accept/`，全部历史阶段数据完整保留未覆盖）  
> **测试硬件**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）  
> **语义研判模型**：`Qwen3.5-2B-Q4_K_M.gguf` + `mmproj-Qwen3.5-2B-F16.gguf`（`ctx=1024`，本地 `llama-server`）  
> **选定视觉候选引擎**：`YOLO11n-640` TensorRT FP16（`models/yolo11n_fp16.engine`，8.3 MB）  
> **摄像头硬件状态**：Logitech C922 Pro 当前未接入（`lsusb` 与 `/dev/video*` 均无视频设备，所有离线回放均明确标注为离线回放，绝不冒充实机验收）

---

## 一、四类验收总览

### 1. 已达标项（实测通过）

| 编号 | 验收项 | 验收目标 | 实测结果 | 证据文件 |
|---|---|---|---|---|
| **P0-1** | 跨进程锁逐条触发对账修复 | `written = succeeded ∪ overwritten ∪ failed ∪ incomplete` 互斥完备，0 无法解释缺口，1000×3 并发压测通过 | `flock(LOCK_EX)` + `(run_id, trigger_id)`；25/25 Python 单测 + 2 C++ 单测 + 1000×3 并发压测 `partition_valid=true`；30m 实测 `595 = 592 + 1 + 2 + 0`（0 缺口） | [trigger_reconcile.py](file:///home/cuizhekai/Projects/EventCamera/benchmarks/trigger_reconcile.py), [test_trigger_accounting.py](file:///home/cuizhekai/Projects/EventCamera/tests/test_trigger_accounting.py) |
| **P0-2** | 语义研判端到端 P95 延迟优化 | `VLM E2E P95 ≤ 3.0 s` | 定位排队瓶颈并修复真实单调时钟冷却后，`wait_claim_ms` P95 从 **1798.9 ms** 降至 **42.1 ms**（降 **42×**）；`YOLO11n-640` 2m 为 **2.345 s**，30m 长测（`max_tokens=160`）为 **2.423 s** | [latency_ablation.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/latency_ablation.json) |
| **P0-2** | 视觉候选引擎系统选型 | 综合精度、延迟、内存、功耗选定单一引擎 | 选定 **`YOLO11n-640` FP16**：MOT17-04 Recall `+3.77 pp`、mAP50 `+4.32 pp`、小目标 AP50 `+4.06 pp`、IDF1 `+2.47 pp`；30m 全系统 `37.86 FPS`、`YOLO P95 = 16.14 ms`、峰值内存 `5032 MiB` | [latency_ablation.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/latency_ablation.json) |
| **P0-3 (30m)** | 30 分钟完整系统稳定性压测 | `≥1800 s`，均值 `≥30 FPS`，`≥95%` 完整秒达标，`YOLO P95 ≤ 20 ms`，`VLM P95 ≤ 3 s`，`RAM ≤ 5632 MiB`，0 异常退出，0 缺口 | **6/6 全达标**：`1800.89 s`（68,181 帧 / 227 轮），`winFPS = 37.86`，`≥30 FPS` 占比 **`99.44%`**，`YOLO P95 = 16.14 ms`，`VLM P95 = 2.423 s`，`RAM 峰值 = 5032 MiB`（前/后 10% 仅差 +45.8 MiB），`partition_valid = true` | [soak_1800/soak_summary.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/soak_1800/soak_summary.json) |
| **P0-3 (2h)** | 2 小时完整系统验收压测 | `≥7200 s`，上述 6 项全达标 | **6/6 全达标**：`7200.48 s`（272,839 帧 / 909 轮），`winFPS = 37.89`，`≥30 FPS` 占比 **`99.53%`**，`YOLO P95 = 16.17 ms`，`VLM P95 = 2.453 s`（P99 = `2.582 s`），`RAM 峰值 = 4999 MiB`（前/后 10% 仅 `+11.5 MiB`，零泄漏），对账 `2377 = 2373 + 2 + 2 + 0`（0 缺口） | [soak_7200/soak_summary.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/soak_7200/soak_summary.json) |
| **P1-5** | 完整 5 序列标准工具交叉验证 | 在全长 `MOT17-02/04/09`、`KITTI-0000/0001`（2,484 帧）运行 `TrackEval` + `pycocotools` + `motmetrics` | 全部 5 序列 `TrackEval` 与 `motmetrics` 的 IDF1 差 **`0.00 pp`**，`ours` 与 `pycocotools` 的 AP50:95 差 **`0.08–0.14 pp`**；定位自定义脚本 IDSW 偏高原因（贪心匹配 vs CLEAR MOT 帧间粘滞匹配），正式采用 `TrackEval` 为权威口径 | [full_seq_cross_val.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/full_seq_cross_val.json) |

### 2. 未达标项（实测记录，不修改口径）

| 编号 | 项目 | 实测表现 | 原因分析 |
|---|---|---|---|
| **P0-3 (源速对照)** | `--pace source`（30 FPS 原速回放）完整秒 `≥30 FPS` 占比 | 3 分钟源速回放均值精确为 **30.00 FPS**（P5 = 29.0 FPS，`VLM P95 = 2.430 s`，`60/60` 触发零覆盖），但完整秒 `<30 FPS` 占比为 `12.92%` | 当回放节拍被严格锁定在 30.00 FPS 时，整秒分桶边界的微秒抖动会自然使约 13% 的整秒落入 29 帧、约 13% 落入 31 帧；该现象属于 30 FPS 整秒离散量化边界效应，而非算力不足（同配置不限速实测 `37.86 FPS`，`<30 FPS` 仅 `0.56%`）。 |
| **Phase 3.5 历史项** | 极端密集场景（MOT17-04）小目标检测与推理节省 | 全序列 `MOT17-04`（1050 帧）`YOLO11n-640` 的 `TrackEval HOTA = 36.71%`、`MOTA = 33.78%`、`IDF1 = 40.47%` | 密集远距离遮挡行人（<32 px）受 640 输入分辨率与单阶段检测器召回上限约束，密集运动场景按“精度优先”原则保持高频推理。 |

### 3. 证据不足项（如实披露缺口，严禁凑数）

| 编号 | 项目 | 当前真实独立来源数 | 目标数 / 缺口 | 口径说明 |
|---|---|---|---|---|
| **P1-4** | 真实异常多模态语义研判盲测样本规模 | 33 条独立原始视频（`normal = 18`，`warn = 0`，`alert = 15`，来自 UR Fall Detection 与 MOT17/KITTI） | 目标每类 40（总 120）；独立视频缺口 **`normal 22 / warn 40 / alert 25`** | 严格按原始视频去重后如实报告，绝不用同一视频切片重复计数、绝不用合成异常补齐真实样本数；因真实 `warn` 标注为 `0`，**不宣称具备完整三分类能力**。真实 UR Fall 跌倒测试中方案 D 严格 `alert` 召回率为 `53.33%`（8/15），二分类异常检出率（含判为 `warn` 的 2 例）为 `66.67%`（10/15）。 |

### 4. 硬件阻塞项（摄像头未接入，严禁提前宣称实机通过）

| 编号 | 项目 | 当前状态 | 阻塞原因 |
|---|---|---|---|
| **P4-HW** | Logitech C922 Pro 720P 60 FPS 实机采集、硬件帧序号丢帧率、曝光/对焦、断流重连与 12 段实机场景验收 | ⛔ **硬件阻塞（待验证）** | Jetson 当前未接入 USB 摄像头（`lsusb` 仅见键盘，无 `/dev/video*`）。所有离线回放的设备丢帧率均规范标注为 `N/A`。 |

---

## 二、P0-1 触发对账跨进程锁修复与历史复算

1. **历史 30 分钟日志只读复算**（[l2_history_readonly_audit.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/l2_history_readonly_audit.json)）：
   - 证实阶段 3.5 `soak_L2_30m` 写入 919 条、领取完成 907 条、覆盖 12 条，但旧代码在 `overwritten_prev` 事件中误写入了**新触发 ID**（`[13, 21, ..., 873]`），实际被覆盖且未被领取的旧 ID 为 `[12, 20, ..., 872]`。
2. **根治实现**：
   - 在 [event_sim.cpp](file:///home/cuizhekai/Projects/EventCamera/src/event_sim.cpp) 与 [vlm_worker.py](file:///home/cuizhekai/Projects/EventCamera/src/vlm_worker.py) 之间引入 `trigger.lock` 跨进程文件锁（`flock(LOCK_EX)`）。
   - 生产者先在锁外写好 `pending_trigger.tmp`（含 `(run_id, trigger_id)`），仅在持锁临界区内读取既有 `pending_trigger.json` 中的真实 `old_id`，原子 `rename` 成功后才记录 `overwritten(trigger_id=old_id, replaced_by=new_id)` 与 `written`；失败则独立记入 `write_failed`。
   - 消费者在持锁临界区内原子领取后释放锁，并严格区分 `vlm_succeeded`、`vlm_failed` 与 `evidence_written`，绝不将解析失败的错误存证误计为成功研判。
   - [trigger_reconcile.py](file:///home/cuizhekai/Projects/EventCamera/benchmarks/trigger_reconcile.py) 强校验互斥终态划分 `written == succeeded ∪ overwritten ∪ failed ∪ incomplete_at_exit`；[test_trigger_accounting.py](file:///home/cuizhekai/Projects/EventCamera/tests/test_trigger_accounting.py) 通过含 **1,000 次高频写入 × 3 轮真实跨进程 `flock` 并发压测**在内的全部 25 项单元测试。

---

## 三、P0-2 语义研判端到端延迟拆解与单因素调优

在统一单调时钟下拆解 `wait_claim_ms`、`prep_encode_ms`、`http_roundtrip_ms`（明确标注已包含 `llama-server` 推理时间，绝不重复相加）、`parse_ms`、`evidence_ms` 与 `e2e_total_ms`：

| 实验编号 | 引擎与配置 | 运行时长 | 写入/成功/覆盖/错误 | `wait_claim` P95 | `http_roundtrip` P95 | **端到端 P95** | 达标 (`≤3.0s`) |
|---|---|---:|---|---:|---:|---:|---|
| `p02_diag_120s` | `YOLOv8n-640`，`tok=160`（修复前） | 120 s | 62 / 59 / 3 / 0 | 1798.9 ms | 2264.6 ms | **3.690 s** | ❌ |
| `p02_v8n_tok96_5m` | `YOLOv8n-640`，`tok=96`（修复前） | 301 s | 155 / 152 / 3 / 0 | 1554.5 ms | 2189.7 ms | **3.405 s** | ❌ |
| `p02_v11n_tok96_5m` | `YOLO11n-640`，`tok=96`（修复前） | 301 s | 153 / 147 / 6 / 0 | 1794.5 ms | 2212.5 ms | **3.852 s** | ❌ |
| `p02_v8n_rtcd_2m` | `YOLOv8n-640`，`tok=96`（实时冷却修复后） | 120 s | 40 / 39 / 0 / 1 | 46.1 ms | 2574.2 ms | **2.619 s** | ✅ |
| `p02_v11n_rtcd_2m` | `YOLO11n-640`，`tok=96`（实时冷却修复后） | 120 s | 40 / 40 / 0 / 0 | **42.1 ms** | **2312.8 ms** | **2.345 s** | ✅ |
| `soak_1800` | `YOLO11n-640`，`tok=160`（正式 30m） | 1801 s | 595 / 592 / 1 / 2 | **45.7 ms** | **2375.8 ms** | **2.423 s** | ✅ |

**关键工程发现**：
1. 预处理编码、JSON 解析与数据存证三阶段合计 P95 不足 `2.5 ms`；单次 `llama-server` 往返 P95 本身已稳定在 `2.19–2.38 s`。
2. 此前 P95 突破 `3.5 s` 的真正根因是 [event_sim.cpp](file:///home/cuizhekai/Projects/EventCamera/src/event_sim.cpp) 使用模拟帧时间戳计算冷却（在 38.5 FPS 不限速回放中 3 秒冷却被压缩至 2.33 秒），且循环边界 `gate = TriggerGate{}` 清零冷却导致每次循环切换立刻产生背靠背触发。改用真实单调时钟冷却并调用 `TriggerGate::reset_scene_keep_cooldown()` 后，`wait_claim_ms` P95 骤降 **42 倍**。
3. 发现 `max_tokens=96` 会引发偶发中文 JSON 字符串截断（`p02_v8n_rtcd_2m` 中 1/40），而 `max_tokens=160` 仅增加约 `70 ms` 且无截断风险，因此正式长测采用 **`YOLO11n-640` + `max_tokens=160`**。

![阶段 3.5 语义研判端到端延迟拆解与优化对比](figures/p35_accept_vlm_latency_breakdown.png)

---

## 四、P0-3 长期稳定性压测（源速对照 / 30 分钟 / 2 小时）

测试输入：`~/datasets/derived/real_person_720p/img1`（1280×720，30 FPS 真实人物视频循环回放，`--loop-reset-state 1`，1 路 Web 持续接收客户端，CUDA 事件模块 + `YOLO11n-640` FP16 + `Qwen3.5-2B` + 数据存证全开）。

| 压测阶段 | 节奏 | 实测时长 | 总帧数 / 轮数 | 窗口均值 FPS | `≥30 FPS` 完整秒占比 | YOLO P95 | VLM E2E P95 | 内存峰值 / 前后 10% | 平均功耗 / GPU 峰值温度 | 触发对账 (`written=S+O+F+I`) | 结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **源速对照** | `source` | 180.60 s | 5,438 / 18 | 30.00 | 87.08% | 17.04 ms | 2.430 s | 5030 MiB (4619→4939) | 12.85 W / 61.1 °C | `60 = 60+0+0+0` (0 缺口) | 原速 30 FPS 稳态 |
| **30m 正式** | `unlimited` | 1800.89 s | 68,181 / 227 | **37.86** | **99.44%** | **16.14 ms** | **2.423 s** | **5032 MiB** (4968→5014) | 13.70 W / 63.2 °C | `595 = 592+1+2+0` (0 缺口) | ✅ **6/6 全达标** |
| **2h 验收** | `unlimited` | **7200.48 s** | **272,839 / 909** | **37.89** | **99.53%** | **16.17 ms** | **2.453 s** | **4999 MiB** (4963→4975) | 13.61 W / 63.1 °C | `2377 = 2373+2+2+0` (0 缺口) | ✅ **6/6 全达标** |

![阶段 3.5 30 分钟长期稳定性压测趋势](figures/p35_accept_soak_30m_trends.png)

![阶段 3.5 2 小时长期稳定性验收压测趋势](figures/p35_accept_soak_2h_trends.png)

---

## 五、P1-5 完整序列标准评测工具交叉验证

在笔记本独立虚拟环境使用官方 `TrackEval`、`pycocotools` 与 `motmetrics` 对全部 5 条完整序列（2,484 帧，`YOLO11n-640` 自适应调度 + 改进卡尔曼追踪）执行统一忽略区/DontCare 过滤规则下的交叉验证（原始数据见 [full_seq_cross_val.json](file:///home/cuizhekai/Projects/EventCamera/results/phase3_5/20261217_p35_accept/full_seq_cross_val.json)）：

| 序列（完整帧数） | 类别 | TrackEval HOTA | TrackEval MOTA | TrackEval IDF1 | motmetrics IDF1 | TrackEval IDSW | pycocotools AP50 | pycocotools AP50:95 | `Δ(TE-MM)` IDF1 | `Δ(ours-COCO)` AP50:95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MOT17-02`（600 帧） | person | 36.91% | 33.55% | 42.77% | 42.77% | 31 | 39.13% | 23.92% | 0.00 pp | 0.10 pp |
| `MOT17-04`（1050 帧） | person | 36.71% | 33.78% | 40.47% | 40.47% | 53 | 35.04% | 21.06% | 0.00 pp | 0.14 pp |
| `MOT17-09`（525 帧） | person | 49.05% | 61.74% | 56.94% | 56.94% | 55 | 81.25% | 47.60% | 0.00 pp | 0.13 pp |
| `KITTI-0000`（154 帧） | car | 50.78% | 57.20% | 59.25% | 59.25% | 21 | 77.06% | 42.77% | 0.00 pp | 0.08 pp |
| `KITTI-0001`（155 帧） | car | 58.41% | 63.43% | 78.40% | 78.40% | 8 | 69.17% | 40.21% | 0.00 pp | 0.11 pp |

![完整测试序列标准评测工具交叉验证](figures/p35_accept_trackeval_crossval.png)

**差异定位**：
- 官方 `TrackEval` 与 `motmetrics` 在同一忽略区规则下全部 5 条完整序列 **IDF1 差异均为 `0.00 pp`**，MOTA 差异 `0.00–0.56 pp`，IDSW 差异仅 `0–3` 次。
- 自定义脚本 `evaluate_tracking.py` 在密集遮挡帧上的 IDSW 略高于 `TrackEval`（如 `MOT17-04` 为 67 vs 53），原因已定位为标准 CLEAR MOT 会在每帧先保留上一帧 IoU≥0.50 的粘滞匹配再执行匈牙利分配，而自定义脚本逐帧直接贪心匹配。后续正式基准统一以 `TrackEval` + `pycocotools` 为权威结果，自定义脚本仅作零依赖快速回归。

---

## 六、阶段 4 部署准备清单

1. **软件侧就绪项**：
   - 跨进程触发对账、真实单调时钟冷却、实时 Web 异步预览、CUDA 事件生成与过滤、TensorRT FP16 `YOLO11n-640`、本地 `Qwen3.5-2B` 结构化语义研判与数据存证全链路已在 Jetson Orin Nano Super 完成验证。
   - 自动化测试（25/25 Python 单测 + 2 C++ 单测 + `regression_test.sh`）与部署清单同步机制就绪。
2. **硬件接入后待执行项（不提前宣称通过）**：
   - 接入 Logitech C922 Pro 后执行 720P 60 FPS MJPG 协商、曝光/自动对焦固定、真实设备帧序号丢帧统计、USB 断流重连、12 段真实场景视频采集与 2 小时实机压测。
   - 补充独立真实 `warn` 与 `alert` 公共/实采事件样本，使三分类独立视频达到 `40 / 40 / 40` 后再作完整三分类能力验收。
