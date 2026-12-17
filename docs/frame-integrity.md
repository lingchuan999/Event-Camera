# 循环回放、帧率完整性与触发全链路对账报告（T1 + T2）

> **核心代码**：[src/event_sim.cpp](../src/event_sim.cpp)、[src/vlm_worker.py](../src/vlm_worker.py)、[scripts/soak.py](../scripts/soak.py)、[benchmarks/frame_metrics.py](../benchmarks/frame_metrics.py)  
> **验收证据**：[soak_L0_120s/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L0_120s/soak_summary.json)、[soak_L1_5m/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L1_5m/soak_summary.json)

---

## 1. T1 循环回放改造与 L0 120 秒验收

在 `src/event_sim.cpp` 中新增显式循环与定时参数（默认保持单次回放不变）：
- `--loop`：启用图像目录无限循环回放；
- `--duration-sec <float>`：按真实单调时钟控制运行时长；
- `--loop-reset-state <1|0>`（默认 `1`）：循环边界自动重置事件历史（CPU/CUDA）、目标追踪器、触发门控与历史帧缓存，同时保持全局 `frame_idx` 与全局 `ts_ms` 严格单调递增，并在 `trace.csv` 中标记 `loop_idx` 与 `is_loop_boundary`。

### L0 验收实测（300 帧 `real_person_720p`，30 FPS 原速回放 120 秒）
复现命令：
```bash
python3 scripts/soak.py --seconds 120 \
  --img-dir ~/datasets/derived/real_person_720p/img1 \
  --source-fps 30 --pace source --loop --loop-reset-state 1 \
  --web-clients 1 --no-vlm --out-dir results/phase3_5/20261217_p35_finish/soak_L0_120s
```

| 验收项 | 要求 | L0 实测值 | 结论 |
|---|---|---|---|
| 实际运行时长 | ≥120 秒 | **120.45 s** | ✅ 通过 |
| 循环轮次 | ~12 轮 | **12 轮**（共 3,620 帧） | ✅ 通过 |
| 时间戳单调性 | 0 次回退 | **`timestamp_regressions = 0`** | ✅ 通过 |
| 循环边界虚假触发 | 0 次 | **`boundary_false_triggers = 0`** | ✅ 通过 |
| 核心子进程异常退出 | 0 次 | **0 次**（`status = PASS`） | ✅ 通过 |

---

## 2. T2 真实单调时钟遥测与丢帧口径修复

1. **消除累加重建时间轴**：`event_sim.cpp` 在每帧结束时写入真实单调时钟 `wall_ts_ms`（`steady_clock::now() - t_start`），`frame_metrics.py` 与 `evaluate_720p_stability.py` 直接基于 `wall_ts_ms` 划分完整 1 秒窗口统计唯一帧数、均值、P5、最差 3 秒区间及 `<30 FPS` 秒占比。
2. **消除硬编码 `0`**：在 `MjpegServer` 与主循环中实时记录 `preview_published`（编码发布帧数）、`preview_overwrites`（异步预览队列覆盖数）、`trigger_overwrites`（触发队列覆盖数）与 `decode_fails`（解码失败数）；无硬件帧序号来源时 `device_seq_gap_pct` 统一标为 `N/A`；YOLO 主动跳推理单独统计，绝不计入丢帧。
3. **单元测试验证**：[tests/test_frame_metrics.py](../tests/test_frame_metrics.py) 验证 5/100 已知缺号精确计为 `5.0%`，重复/乱序准确计数，50% YOLO 跳推理不增加丢帧率。

---

## 3. 触发请求全链路对账（彻底解开 Phase 2 “105 触发 / 99 完成”之谜）

在 `event_sim.cpp` 与 `vlm_worker.py` 中为每次触发赋予唯一 `trigger_id`，并向 `runtime/trigger_accounting.jsonl` 实时追加全生命周期事件（`written` → `overwritten_prev` → `claimed` → `http_sent` → `vlm_returned` → `parsed_ok`/`json_parse_error`/`http_error` → `evidence_done`）。

### L1 5 分钟满载实测对账表（`soak_L1_5m`）

| 链路阶段 | 实测计数 | 恒等式校验 |
|---|---:|---|
| 触发写入 (`written`) | **155** | 总生成并写入数 |
| 队列覆盖 (`overwritten_prev`) | **3** | 容量=1 Drop-Oldest 队列在 VLM 推理中覆盖旧包 |
| Worker 领取 (`claimed`) | **152** | `155 = 3 + 152` ✅ |
| HTTP 发送 (`http_sent`) | **152** | `152 == 152` ✅ |
| 模型返回 (`vlm_returned`) | **152** | `152 == 152` ✅ |
| JSON 解析成功 (`parsed_ok`) | **152** | 0 解析失败 ✅ |
| 存证完成 (`evidence_done`) | **152** | `152 == 152` ✅ |
| 退出时残余待处理 (`pending_left_at_exit`) | **0** (`false`) | **0 条无法解释的请求缺失** ✅ |

同步核对预览链路：`total_frames = 11,627`，`preview_published = 11,620`，`preview_overwrites = 0`，`client_rx_frames = 11,619`（99.99% 接收率）。
