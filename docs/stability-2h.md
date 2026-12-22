# 长时间稳定性压测报告（T6：L0 / L1 / L2 实测与 L3 方案）

> **压测脚本**：[scripts/soak.py](../scripts/soak.py)  
> **原始数据**：[frame_integrity.csv](../results/phase3_5/20261217_p35_finish/frame_integrity.csv)、[trigger_accounting.csv](../results/phase3_5/20261217_p35_finish/trigger_accounting.csv)、[soak_L0_120s/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L0_120s/soak_summary.json)、[soak_L1_5m/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L1_5m/soak_summary.json)、[soak_L2_30m/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L2_30m/soak_summary.json)  
> **测试环境**：Jetson Orin Nano Super（7.4 GiB 统一内存，`MAXN_SUPER`），720P 真实人物视频（`real_person_720p`，300 帧）循环回放 + 1 个持续接收 MJPEG Web 客户端 + CUDA 事件 + TensorRT FP16 YOLOv8n + 本地 Qwen3.5-2B-Q4_K_M + 存证模块。压测期间 Jetson 无其他 GPU 任务干扰。

---

## 1. 阶梯式压测完整实测结果（L0 → L1 → L2）

| 阶段 | 实际运行时间 (s) | 总帧数 / 循环轮次 | 时间戳回退 / 边界误触发 | 1s 窗口均值 FPS | 最低完整秒 FPS / P5 | `<30 FPS` 秒占比 | YOLO P95 (ms) | VLM 完成 / 覆盖 / 缺失 | VLM E2E P50 / P95 (s) | 峰值内存 (MiB) / 前后10%均值 | Swap 最大 (MiB) | 最高 CPU/GPU 温度 (°C) | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---|
| **L0** (120s, 原速, 无VLM) | 120.45 | 3,620 / 12 轮 | **0 / 0** | 29.93 | 29.0 / 29.0 | 43.59% (30FPS原速限速) | 11.8 | 0 / 0 / 0 | — | 2,065 | 0 | 55.2 / 56.0 | ✅ 循环验收通过 |
| **L1** (5m, 全系统满载) | 300.98 | 11,627 / 38 轮 | **0 / 0** | **38.63** | **34.0 / 35.0** | **0.0%** (298/298秒≥30) | **12.00** | **152 / 3 / 0** | 2.66 / 3.56 | 5,340 (4939→5307) | 7 | 64.8 / 66.0 | ✅ 5 分钟通过 |
| **L2** (30m, 全系统满载) | **1,800.85** | **68,968 / 229 轮** | **0 / 0** | **38.30** | **33.0 / 35.0** | **0.0%** (1797/1797秒≥30) | **11.94** | **907 / 12 / 0** | 2.67 / **3.54** | **5,204** (5130→5181) | 140 | 66.4 / 67.2 | ✅ **30 分钟通过** |
| **L3** (120m, 长期验收) | — | — | — | — | — | — | — | — | — | — | — | — | ⏳ 待 2 小时独立窗口执行 |

> [!NOTE]
> **短片循环重复声明**：L0/L1/L2 使用 300 帧 `real_person_720p` 分别循环 12 / 38 / 229 轮，仅用于验证系统吞吐、内存漂移、热稳定与异步触发对账，**绝不将循环产生的重复视频事件计为独立分类准确率样本**。

---

## 2. L2 30 分钟关键指标逐项核查

1. **零异常退出、零时间回退、零边界虚假触发**：持续 1,800.85 秒处理 68,968 帧（229 次首尾回绕），全部核心进程稳定运行，退出码为 0。
2. **完整 1 秒窗口 100% 达到 30 FPS**：1,797 个稳态 1 秒窗口均值 **38.30 FPS**，P5 为 **35.0 FPS**，最差单秒 **33.0 FPS**，`<30 FPS` 秒占比 **`0.0%`**（远超 ≥95% 验收线）。
3. **触发请求 100% 闭环对账（0 缺失）**：`written (919) = overwritten_prev (12) + claimed (907)`，全部 907 次领取均完整走完 `http_sent → vlm_returned → parsed_ok → evidence_done`，退出时 `pending_left_at_exit = false`。
4. **预览链路零覆盖、99.99% 接收**：`preview_published = 68,961`，`preview_overwrites = 0`，单 Web 客户端持续接收 **`68,960` 帧**。
5. **内存与散热极稳**：峰值统一内存 **5,204 MiB**（远低于 5,632 MiB 验收线），前 10% 均值 5,130.3 MiB → 后 10% 均值 5,181.2 MiB（30 分钟变化仅 +50.9 MiB，无持续泄漏），GPU 最高温度 67.2 °C，平均功耗 16.87 W。
6. **唯一未达建议线的分项（如实披露）**：在 `--trigger-pct 0.5` 高频触发压力下，端到端 `vlm_e2e_p95_s = 3.538 s`（中位数 P50 为 2.665 s，较 3.0 s 建议线高出 0.54 s），原因是连续触发时容量=1 队列存在约 0.8–1.0 s 排队等待时间（纯单次 VLM 服务 P95 为 1.69–1.79 s）。

---

## 3. L3 120 分钟无人值守复现命令（待长窗口或 C922 接入后执行）

```bash
nohup python3 scripts/soak.py \
  --seconds 7200 \
  --img-dir ~/datasets/derived/real_person_720p/img1 \
  --source-fps 30 --pace unlimited --loop --loop-reset-state 1 \
  --web-clients 1 \
  --out-dir results/phase3_5/20261217_p35_finish/soak_L3_120m \
  > /tmp/soak_L3_120m.out 2>&1 &
```
