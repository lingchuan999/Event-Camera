# EventCamera Phase 3.5 收官总结与四类最终验收报告（T1–T12）

> **分支**：`feat/phase3-5-finish`（基于 `feat/phase3-5-validation` @ `92daa60`）  
> **隔离结果目录**：`results/phase3_5/20261217_p35_finish/`（完整保留 Phase 1 / Phase 2 / Phase 3 / Phase 3.5 历史数据）  
> **硬件平台**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）  
> **声明**：鉴于 Logitech C922 Pro 物理摄像头尚未接入且 120 分钟压测/120 段全品类真实异常集尚未补齐，**本报告如实区分四类状态，不宣称生产就绪**。

---

## 一、完成且达标（有完整可复现原始证据）

| 任务 | 验收项 | 核心实测结果 | 证据路径 |
|---|---|---|---|
| **T1** | 循环回放（L0 120s） | 300 帧 30 FPS 原速回放 `120.45 s`、精确 `12` 轮、`0` 时间戳回退、`0` 循环边界虚假触发、`0` 异常退出 | [soak_L0_120s/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L0_120s/soak_summary.json) |
| **T2** | 真实单调时钟遥测与触发对账 | 彻底消除硬编码 `0`；L2 30m 触发恒等式 `written(919) = overwritten(12) + claimed(907) = evidence_done(907)`，**`0` 条未解释缺失**；预览发布 `68,961` / 覆盖 `0` / 接收 `68,960` | [frame-integrity.md](frame-integrity.md)、[trigger_accounting.csv](../results/phase3_5/20261217_p35_finish/trigger_accounting.csv) |
| **T3** | 100% 真实视频 7 组严格盲测 | 修复纯文字 Schema（7 组 `jsonFail = 0.0%`）；`text_only` 检出 `0.0%` 与 `shuffled_pair` `13.3%` 证实零泄露；**方案 D（场景+自动ROI+历史+事件）夺冠**（三级 `80.0%`、二分类异常检出 `66.7%`、P95 `1.69 s`） | [vlm-real-blind-test.md](vlm-real-blind-test.md)、[vlm_blind_results.json](../results/phase3_5/20261217_p35_finish/vlm_blind_results.json) |
| **T5** | 标准库全 5 序列交叉核对 | 笔记本隔离环境 `pycocotools` + `motmetrics` 同规则复核：`KITTI-0000` MOTA/IDF1/IDSW 差异全部 **`0.00 pp / 0`**；`MOT17-02` MOTA/IDSW 差异 **`0`**；`MOT17-04` MOTA 差异 `0.06 pp` 且精确定位 IDSW +7 规则来源 | [metric-cross-validation.md](metric-cross-validation.md)、[tracking_metrics.json](../results/phase3_5/20261217_p35_finish/tracking_metrics.json) |
| **T6** | L1 5 分钟 & L2 30 分钟满载压测 | L2 连续运行 **`1,800.85 s`**（68,968 帧 / 229 轮），`winFPS = 38.30`、**`100.0%` 完整秒 ≥30 FPS**（最低秒 33.0）、YOLO P95 `11.94 ms`、完成 **`907` 次真实 VLM 推理**、峰值内存 `5,204 MiB`（≤5,632 MiB）、无泄漏、0 异常退出 | [stability-2h.md](stability-2h.md)、[soak_L2_30m/soak_summary.json](../results/phase3_5/20261217_p35_finish/soak_L2_30m/soak_summary.json) |
| **T7** | 960 模型导出与 M1–M6 全量实测 | 笔记本导出 `yolov8n_960.onnx` & `yolo11n_960.onnx`，Jetson 编译 FP16；**`M4_adapt`（`YOLO11n-960` 自适应）** 达 `18.9 FPS` / `0.330 J/f`、Recall **`52.5%` (+18.4 pp)**、`<64px` 小目标 Recall **`12.8%`**、mAP50 `50.5%`、IDF1 `55.2%` | [model-960-comparison.md](model-960-comparison.md)、[model_comparison.csv](../results/phase3_5/20261217_p35_finish/model_comparison.csv) |
| **T8** | 连通域多 ROI 实测验证 | 彻底解决 0 触发，真实触发 **598 / 298 次**二次放大；实证在密集场景性价比低于原生 `YOLO11n-960`（P95 51.16 ms 仅增 +0.4 pp Recall），形成清晰工程取舍 | [roi-small-object.md](roi-small-object.md) |
| **P2** | 安全鉴权加固与全套回归 | `POST /api/config` + `Authorization: Bearer` 请求头、拒绝 URL 令牌（401）与 GET 写配置（405）、22 项 Python + 2 项 C++ 单元与集成测试全绿 | [regression_test.sh](../scripts/regression_test.sh) |

---

## 二、已测未达标（如实记录，绝不修改口径）

1. **L1/L2 满载高频触发下 VLM 端到端 P95**：L2 30 分钟中单次 VLM 服务 P95 为 `1.69–1.79 s`，但在 `--trigger-pct 0.5` 高频触发排队下端到端 P95 为 **`3.538 s`**（超出 `≤ 3.0 s` 建议线 0.54 s，中位数 P50 为 `2.665 s`）。
2. **CUDA 事件模块 P95 ≤ 5.0 ms 建议线（T10）**：Jetson 默认 306 MHz DVFS 档下，`OPT=2` 720P 均值 `4.262 ms`、**P95 = `5.224 ms`**，1080P P95 = `6.130 ms`（CPU/CUDA 一致率 100.0000%，5× 确定性 5/5 一致）。
3. **960 模型单次检测 P95 ≤ 20 ms 建议线**：`YOLO11n-960` 单次检测 P95 为 `33.48 ms`（适合高精度场景选配；严守 ≤ 20 ms 预算应选用 `YOLO11n-640` P95 `17.49 ms`）。

---

## 三、证据不足（待补充真实数据或长窗口）

1. **T4 真实异常事件数据集规模**：当前已获 45 段 100% 真实独立公开监控视频（15 段 UR Fall 真实跌倒 `alert` + 15 段 UR Fall 真实弯腰/坐下 `hard_negative` + 15 段 MOT17/KITTI `normal`），仍存在真实 `warn` 缺口 40 段、真实 `alert` 缺口 25 段（火灾/碰撞/聚集），且 UR Fall 标签尚待人工逐帧复核。
2. **T6 L3 120 分钟回放压测**：已完成 L0 (120s) → L1 (5m) → L2 (30m) 阶梯验收，L3 (120m) 无人值守命令已就绪待 2 小时独立窗口执行。
3. **T9 全新原速 vs 不限速 3 次重复 A–E 复跑**：已移除 `rep == 1` 限制，本次为保障 L2 30 分钟压测环境纯净未重复占用 GPU 重跑全部 105 次，待后续独立窗口按需复跑。

---

## 四、受硬件阻塞（T11：Logitech C922 Pro 未接入）

- 2026-12-17 09:43 实测 `lsusb` 仅见 Logitech K120 键盘，`/dev/video*` 与 `v4l2-ctl` 均无摄像头设备。
- 实机分辨率/MJPG 帧率协商、真实硬件帧序号缺口率、USB 断流自动重连、12 段实机采集与 2 小时 C922 实机验收均保持**待验证**。
