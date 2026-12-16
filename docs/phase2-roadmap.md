# EventCamera 第二阶段核心算法优化与工程化路线图

本文档记录 EventCamera 在第一阶段基线（提交 `7152df4`）基础上开展的第二阶段核心算法重构、性能优化与工程化实施方案。全部第一阶段原始结果已完整归档至 [`results/phase1/`](../results/phase1/)，第二阶段全部实验结果独立保存于 [`results/phase2/`](../results/phase2/)。

---

## 1. 第二阶段核心研究目标

在保证目标检测准确率和身份追踪稳定性的前提下，量化验证事件驱动自适应调度与每帧卡尔曼预测追踪在 **Jetson Orin Nano Super（7.4 GiB 统一内存）** 上能够减少多少 YOLO 推理次数、GPU/CPU 计算量与整机实际能耗。

---

## 2. 分优先级实施清单

| 优先级 | 任务模块 | 核心痛点（第一阶段遗留） | 第二阶段工程方案 | 对应交付文档 |
|---|---|---|---|---|
| **P0.1** | 事件生成与过滤模块一致性 | CUDA 原地并行读写 `d_last_ts` 导致竞态（MOT17-02 CPU 83.79% vs CUDA 16.90%）；`0.0` 初始化造成首帧虚假支持 | 双缓冲 `d_last_ts_prev`/`d_last_ts_curr` + 两阶段确定性 Kernel；`-1e9` 初始化；区分空间与时间邻域支持；5 种 BAF 模式 | [`baf-consistency.md`](baf-consistency.md) |
| **P0.2** | 统一自适应 BAF 时间窗口 | 仅在部分 CUDA 离线路径生效 | 统一覆盖 CPU/CUDA 离线、USB、TCP 与合成源，基于实际帧间隔 `dt` 自适应扩展（10–120 FPS 验证） | [`baf-consistency.md`](baf-consistency.md) |
| **P0.3** | 自适应视觉调度算法 | 优化后 MOT17-02/04 均为 300/300 全帧推理（0% 节省） | 9 维综合信号 + 7 种状态机 + 迟滞机制（`src/scheduler.h`），保留原有调度作为对照组 | [`adaptive-scheduling.md`](adaptive-scheduling.md) |
| **P0.4** | 目标追踪模块优化 | 跳过 YOLO 帧直接复用静态旧框；MOT17-04 IDSW 曾飙升至 365 | `Tracker::predict_only()` 每帧卡尔曼预测 + 区分 `is_predicted`（不虚增 `hits`）+ 丢失回馈调度器 + HOTA/MOTA/IDF1 评测 | [`tracking-optimization.md`](tracking-optimization.md) |
| **P1.1** | Web 预览异步化 | 同步 `imencode` 阻塞主循环；无客户端也编码 | 独立 `encode_thread_`（容量=1 Drop-Oldest）+ 零客户端零编码 + 唯一画面帧率独立统计 | [`cuda-optimization.md`](cuda-optimization.md) |
| **P1.2** | 在线参数调整与权限控制 | 在线可调参数有限、无审计与鉴权 | 支持 11 项事件/检测/预览参数在线修改、范围校验、`/api/config/reset`、审计日志、`/health` 与 `EVENT_API_TOKEN` 鉴权 | [`cuda-optimization.md`](cuda-optimization.md) |
| **P1.3** | CUDA YOLO 预处理 Kernel | CPU Letterbox + NCHW 转换占 ~3.1 ms | `src/yolo_preprocess.cu` GPU 双线性 Letterbox + BGR→RGB + NCHW 直写 `d_input` | [`cuda-optimization.md`](cuda-optimization.md) |
| **P1.4** | 多模态语义研判优化 | 缺少多种图像输入对比与人工标注语义准确率评测 | A（四格图）/ B（完整帧）/ C（高清 ROI）/ D（全图+ROI+历史+事件）四方案实测 + 720p 真实人物持续触发 | [`vlm-evaluation.md`](vlm-evaluation.md) |
| **P1.5** | A/B/C/D/E 五组完整对照 | 缺少新版调度与改进追踪的独立消融 | 完整 600 帧 MOT17-02、1050 帧 MOT17-04、独立验证集 MOT17-09、KITTI、720p 真实人物与合成场景五组对照 | [`phase2-performance-report.md`](phase2-performance-report.md) |
| **P2** | 模型升级实验与工程可靠性 | 仅测 YOLOv8n 640 FP16；缺少 CI 与断线重连 | 评估多模型/分辨率（如 YOLOv8n 960 / YOLOv8s / YOLO11n）、摄像头自动重连、GitHub Actions CI | [`phase2-conclusion.md`](phase2-conclusion.md) |
