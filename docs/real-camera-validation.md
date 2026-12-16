# Logitech C922 Pro 真实摄像头数据采集与实机验证方案（Phase 3）

> **采集脚本**：[scripts/capture_c922_dataset.py](../scripts/capture_c922_dataset.py)  
> **当前硬件状态**：截至本报告生成时，Jetson Orin Nano Super 主机未物理接入 Logitech C922 Pro USB 摄像头（`lsusb` 与 `/dev/video*` 均未检测到摄像头设备）。遵循科学实测原则，**所有 C922 实机采集、真实摄像头端到端延迟与 2 小时实机连续稳定性指标均诚实标记为“待硬件连接后验证”**，绝不使用合成视频或离线图片回放冒充实机摄像头结果。

---

## 1. 已完成的自动化采集与标注辅助工具

已提前开发并部署 [scripts/capture_c922_dataset.py](../scripts/capture_c922_dataset.py)，硬件接入后即可直接执行，具备以下工程能力：

1. **原始硬件参数固化与记录**：自动调用 `v4l2-ctl --list-ctrls` 保存摄像头实际曝光、增益、白平衡、自动对焦与压缩格式（MJPG/YUYV）至 `camera_meta.json`。
2. **逐帧精确时间戳与丢帧统计**：为每一采集帧写入单调时钟时间戳（`ts_monotonic_ms`）、系统墙钟时间（`ts_wall_iso`）、帧间间隔（`dt_ms`），并实时检测大于 `1.5 × (1000 / target_fps)` 的采集丢帧。
3. **非触发全量采样与人工标注模板**：
   - 自动按固定步长抽取均匀代表性帧生成 `annotation_template.csv`（用于建立 3,000–5,000 帧人工核验检测框标注与连续片段轨迹标注）；
   - 生成 `missed_events_template.csv`，专门用于人工回看视频后记录 **“系统未触发告警、但人工确认实际发生的真实事件”**，从而能够客观计算真实环境漏报率，避免“只标注已触发画面”导致的幸存者偏差。
4. **Git 仓库外安全存储**：默认输出目录为 `~/datasets/c922_real/`，严禁将任何私人录像提交至 GitHub。

### 硬件接入后一键采集命令

```bash
# 查看当前连接的摄像头设备
v4l2-ctl --list-devices

# 按 12 段计划场景依次采集（每段 90 秒，720P 60 FPS）
python3 scripts/capture_c922_dataset.py \
  --device /dev/video0 \
  --scene day_normal_01 \
  --duration 90 \
  --width 1280 --height 720 --fps 60 \
  --out-dir ~/datasets/c922_real
```

---

## 2. 计划采集的 12 段真实场景清单

| 序号 | 场景标识 | 场景类型 | 计划时长 | 验证重点 | 当前状态 |
|---:|---|---|---:|---|---|
| 1–2 | `day_normal_01`, `day_normal_02` | 白天正常人员运动 | 各 1–2 分钟 | 常规 720P 60FPS 吞吐、事件活跃度与误报基线 | 待 C922 接入 |
| 3–4 | `night_lowlight_01`, `night_lowlight_02` | 夜间低照度 | 各 1–2 分钟 | 高增益传感器噪声下 BAF 过滤效果与低照度召回 | 待 C922 接入 |
| 5–6 | `backlight_01`, `backlight_02` | 逆光与强光突变 | 各 1–2 分钟 | 全局光照突变检测与防无效触发机制 | 待 C922 接入 |
| 7–8 | `empty_bg_01`, `empty_bg_02` | 空场景及背景干扰（窗帘/树叶/灯光） | 各 1–2 分钟 | 静止场景推理节省（目标 ≥85%）与每小时误报率 | 待 C922 接入 |
| 9–10 | `multi_cross_01`, `multi_cross_02` | 多人交叉遮挡 | 各 1–2 分钟 | 卡尔曼追踪 ID Switch 与 `MULTI_CROSSING` 调度切频 | 待 C922 接入 |
| 11–12 | `far_small_01`, `far_small_02` | 远距离小目标 | 各 1–2 分钟 | 真实镜头畸变下 32–64 px 小目标召回对比 | 待 C922 接入 |

---

## 3. 硬件接入后的两小时连续稳定性验收计划

待 C922 连接并安排 2 小时无干扰测试窗口后，执行：
1. 开启完整系统（图像采集模块 + 事件生成与过滤模块 + 视觉检测与目标追踪模块 + 触发决策模块 + Web 异步预览 + Qwen3.5-2B 多模态语义研判 + 数据存证模块）；
2. 同步录制 `tegrastats --interval 1000` 与 `trace.csv`，重点检查：
   - 统一内存是否存在缓慢泄漏/漂移（峰值须 ≤ 5.5 GiB）；
   - Swap 使用量是否持续攀升；
   - CPU/GPU 长时间温度曲线与是否触发降频；
   - 磁盘空间自动清理与预警；
   - 人为拔插 USB 摄像头验证断线自动重连机制。
