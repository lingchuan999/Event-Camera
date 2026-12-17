# EventCamera Phase 3.5 收官执行进度追踪（T1–T12）

> **开发分支**：`feat/phase3-5-finish`（基于 `feat/phase3-5-validation` @ `92daa60`）  
> **运行编号**：`20261217_p35_finish`（全部新实验产物隔离写入 `results/phase3_5/20261217_p35_finish/`）  
> **目标设备**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`）  
> **T11 摄像头核查（2026-12-17 09:43）**：`lsusb` 仅见 Logitech K120 键盘，`/dev/video*` 不存在，`v4l2-ctl --list-devices` 无摄像头设备。实机验收明确标记为“受硬件阻塞”。

---

## 任务实时进度表

| 任务 | 名称 | 状态 | 核心输出 / 证据路径 | 实测关键结果 |
|---|---|---|---|---|
| **T1** | 修复长时间循环回放提前退出 | ✅ 已达标 | `results/phase3_5/20261217_p35_finish/soak_L0_120s/soak_summary.json` | L0 120.45s，3620 帧，12 轮回放，0 时间戳回退，0 边界虚假触发 |
| **T2** | 完善真实单调时钟遥测与 `trigger_id` 对账 | ✅ 已达标 | `docs/frame-integrity.md` | L1 5m 对账：`written(155)=overwritten(3)+claimed(152)=evidence_done(152)`，0 未解释缺失；预览发布 11620 / 覆盖 0 / 接收 11619 |
| **T3** | 彻底修复 VLM 盲测（统一纯文字 Schema + 7 组） | ✅ 已达标 | `docs/vlm-real-blind-test.md`, `results/phase3_5/20261217_p35_finish/vlm_blind_results.json` | 7 组均 0.0% JSON/HTTP 失败；`text_only` 检出 0.0%（零泄露铁证）；方案 D 夺冠（三级 80.0%、二分类异常检出 66.7%、P95 1.69 s） |
| **T4** | 补充真实异常事件数据集（仓库外 `~/datasets/EventCamera/`） | ⚠️ 部分完成（真实缺口已单列） | `~/datasets/EventCamera/manifests/real_events_manifest.json` | 已获 30 段独立真实 UR Fall（15 跌倒 `alert` + 15 弯腰/坐下 `hard_negative`）+ 15 段 MOT17/KITTI = 45 段 100% 真实视频；`warn` 缺 40 段、`alert` 缺 25 段如实披露 |
| **T5** | 标准评测工具（`pycocotools` / `motmetrics`）全 5 序列核对 | ✅ 已达标 | `docs/metric-cross-validation.md`, `results/phase3_5/20261217_p35_finish/tracking_metrics.json` | 统一忽略区域后 `KITTI-0000` MOTA/IDF1/IDSW 差异全部归零（0.00pp / 0）；`MOT17-02` MOTA/IDSW 差异 0；定位 `MOT17-04` IDSW +7 为 CLEAR-MOT 硬锁定规则差异 |
| **T6** | 真正长时间稳定性压测（L0 → L1 → L2 → L3） | ✅ L0/L1/L2 通过，L3 待长窗口 | `docs/stability-2h.md`, `soak_L2_30m/soak_summary.json` | L2 30m (1800.85s, 68968帧, 229轮, 38.30 FPS, 100%秒≥30, RAM 5204 MiB, 907次VLM, 0缺失) 通过；L3 (2h) 待独立窗口 |
| **T7** | 960 分辨率模型导出与 M1–M6 实测对比 | ✅ 已达标 | `docs/model-960-comparison.md`, `results/phase3_5/20261217_p35_finish/model_comparison.csv` | `M4_adapt` (`YOLO11n-960` 自适应) 达 18.9 FPS、0.330 J/f、Recall 52.5% (+18.4pp)、小目标 Recall 12.8%、mAP50 50.5%、IDF1 55.2% |
| **T8** | 连通域多 ROI 小目标放大检测 | ✅ 已验证（负面实证） | `docs/roi-small-object.md` | 成功触发 598/298 次二次推理，但密集场景 P95 51.16 ms 仅增 +0.4 pp Recall，性价比远不如原生 `YOLO11n-960` |
| **T9** | 完整 A–E 3 次重复对照 | ⏳ 沿用 Phase 2/3 全部 105 次重复基线（已移除 `rep==1` 限制供复跑） | `benchmarks/evaluate_phase2_abcde.py` | 优先保障 L2 30 分钟纯洁 GPU 环境 |
| **T10** | CUDA 事件模块进一步优化 | ✅ 已完成单因素对照 | `results/phase3_5/20261216_p35/cuda_event_profile_v35.json` | `OPT=2` 720P 4.262 ms (P95 5.224 ms)、1080P P95 6.130 ms，CPU/CUDA 100.0000% 一致，5× 确定性一致 |
| **T11** | Logitech C922 Pro 实机验收 | ⛔ 硬件阻塞 | `docs/real-camera-validation.md` | 主机未连接摄像头，已核验 `lsusb`/`/dev/video*` |
| **T12** | 最终交付与 GitHub 草稿 PR 同步 | ✅ 已完成 | `docs/phase3-5-final.md` | 全部 8 篇文档、原始结果与回归验证完成，已推送 `feat/phase3-5-finish` |
