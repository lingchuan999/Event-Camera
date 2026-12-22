# EventCamera Phase 3.5 评测可信度修复与最终验收报告

> **分支**：`feat/phase3-5-validation`（基于 `feat/phase3-validation-accuracy` @ `a5cc261` 建立）  
> **隔离结果目录**：`results/phase3_5/20261216_p35/`（历史 Phase 1/2/3 文件保持只读未覆盖）  
> **硬件环境**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0，`Qwen3.5-2B-Q4_K_M` `ctx=1024`）  
> **声明**：鉴于真实授权异常视频素材尚缺且 Logitech C922 Pro 物理摄像头尚未接入，**本阶段不宣称生产就绪**，仅就已完成盲测、标准库复核与实测数据给出客观结论。

---

## 1. P0 核心评测修复结果

### 1.1 语义研判严格盲测（v3）与旧版标签泄露证实
- **重构实现**：保留 [benchmarks/evaluate_vlm_v2.py](../benchmarks/evaluate_vlm_v2.py) 供追溯，新建三阶段物理隔离盲测脚本 [benchmarks/evaluate_vlm_v3.py](../benchmarks/evaluate_vlm_v3.py)（`prepare` → `infer` → `score`）与防泄露单测 [tests/test_vlm_blind.py](../tests/test_vlm_blind.py)。
- **防泄露校验**：
  - 推理阶段物理移出真值文件（`mv /tmp/p35_gt_sealed.json /tmp/p35_gt_hidden_away.json`），仅向模型输入去标识化文件名（`s_001_A.jpg` 等）与统一运行时模板（零类别描述、零文字提示、零人为绘制 `FIRE`/`FALL`/`CRASH` 标记）；
  - `detect_auto_roi_v3` 严格仅使用实时 YOLO 框或事件运动框，失败回退全图，80 例样本来源为 `yolo_det: 79`、`event_motion: 1`、`fallback_full_frame: 0`（**0 次回退真值框**）；
  - 标签打乱哈希不变性与零泄露单测全部通过。
- **7 组对照实测（560 次真实本地推理，[vlm_v3_score.json](../results/phase3_5/20261216_p35/vlm_v3_score.json)）**：

| 对照模式 | 真实正常样本准确率 (`n=40`, 20普通+20易误报) | 纯视觉合成异常准确率 (`n=40`, 零文字泄露) | `alert→warn` | `alert→normal` | 请求失败率 | 延迟 P95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| **A**（四格图） | 100.0% `[91.2%, 100.0%]` | **0.0%** | 0 | 20 | 0.0% | 1.62 |
| **B**（完整彩色帧） | 100.0% `[91.2%, 100.0%]` | **0.0%** | 0 | 20 | 0.0% | 1.53 |
| **C**（自动 ROI） | 100.0% `[91.2%, 100.0%]` | **0.0%** | 0 | 20 | 0.0% | 1.55 |
| **D**（场景+ROI+历史+事件） | 100.0% `[91.2%, 100.0%]` | **0.0%** | 0 | 20 | 0.0% | 1.58 |
| `image_only`（纯图像对照） | 100.0% | **0.0%** | 0 | 20 | 0.0% | 1.49 |
| `shuffled_pair`（打乱图文） | 100.0% | **0.0%** | 0 | 20 | 0.0% | 1.53 |
| `text_only`（纯文本无 Schema） | 0.0%（JSON 解析失败） | 0.0% | 0 | 0 | 100.0% | 0.40 |

![Phase 3.5 语义研判严格盲测审计](figures/p35_vlm_blind_audit.png)

> [!CAUTION]
> **重大科学结论**：一旦彻底清除 Prompt 类别描述泄露与图像文字标记，2B 视觉模型对纯视觉合成色块/雾斑的异常召回为 **0.0%**，铁证说明 Phase 3 旧版 89.2% 准确率系标签泄露驱动。由于当前 `~/datasets/` 中真实授权 `warn`/`alert` 事故视频数量为 `0`（真实样本缺口：`warn` 缺 40 段、`alert` 缺 40 段），语义研判模块异常检出能力严格归类为 **“证据不足 / 未通过盲测”**，且绝不从均衡分类集外推每小时误报数。

### 1.2 真实帧率与丢帧口径修复（P0-1B）
- 新建 [benchmarks/frame_metrics.py](../benchmarks/frame_metrics.py) 与 [tests/test_frame_metrics.py](../tests/test_frame_metrics.py)，彻底移除 `benchmarks/evaluate_720p_stability.py` 中的硬编码 `"drop_rate_pct": 0.0`。
- 明确区分：设备帧序号缺口率（无 V4L2 驱动序号时标为 `"N/A"`）、解码失败数、队列覆盖数、预览主动限帧、客户端接收帧率（无浏览器渲染测量时仅标 `client_rx_fps`）以及 YOLO 主动跳推理（不计入丢帧）。
- 单元测试验证：注入 5/100 已知缺号精准计为 `5.0%`，重复/乱序准确计数，50% YOLO 跳推理不增加丢帧率。

### 1.3 全重复导出与标准库（`pycocotools` + `motmetrics`）交叉核对（P0-1C）
- 已移除 [benchmarks/evaluate_phase2_abcde.py](../benchmarks/evaluate_phase2_abcde.py) 中的 `dump_eval=(rep == 1)` 限制，所有重复试验均导出检测与追踪精度。
- 在笔记本隔离环境（`/tmp/p35_eval_venv`）运行 [benchmarks/cross_validate_metrics.py](../benchmarks/cross_validate_metrics.py)，完整核对结果如下（[cross_validation_standard.json](../results/phase3_5/20261216_p35/cross_validation_standard.json)）：

| 测试集 | 指标 | 自研评测脚本 | `pycocotools` / `motmetrics` | 差异 | 差异根因定位 |
|---|---|---:|---:|---:|---|
| 手算小样例（3 帧） | AP50 / AP50:95 | 83.33% / 83.33% | 83.17% / 83.17% | 0.16 pp / 0.16 pp | 精确面积积分 (`5/6`) vs COCO 101 点网格 (`84/101`) |
| 手算小样例（3 帧） | MOTA / IDF1 / IDSW | 50.00% / 66.67% / 1 | 50.00% / 66.67% / 1 | **0.0 / 0.0 / 0** | 规则完全一致，零误差 |
| `MOT17-04`（300 帧） | AP50 / AP50:95 | 47.51% / 29.39% | 47.73% / 29.62% | 0.22 pp / 0.23 pp | `iscrowd=1` IoA 规则差异及 `maxDets=100` 上限 |
| `MOT17-04`（300 帧） | MOTA / IDF1 / IDSW | 43.91% / 60.24% / 20 | 43.17% / 60.60% / 13* | 分栏报告 | `*motmetrics` 未剥离 MOTChallenge 忽略区域 |
| `KITTI-0000`（154 帧） | AP50 / AP50:95 | 79.22% / 41.95% | 78.70% / 41.85% | 0.52 pp / **0.10 pp** | `DontCare` 忽略区域边界匹配细微差异 |
| `KITTI-0000`（154 帧） | MOTA / IDF1 / IDSW | 57.57% / 61.80% / **16** | 14.21% / 51.02% / **16*** | IDSW **0 差异** | `*motmetrics` 未剥离 `DontCare` 导致 FP 激增 |

---

## 2. P1 CUDA 单因素优化与 720P 6 工况 × 3 重复稳态实测

### 2.1 CUDA 事件模块单因素对比（[cuda_event_profile_v35.json](../results/phase3_5/20261216_p35/cuda_event_profile_v35.json)）
- 实测发现：若在核函数内直接对 `cudaHostAllocMapped` 内存做全局 `atomicAdd`/`atomicMin`，在 Jetson Orin (`sm_87`) 上会绕过 L2 Cache 原子单元导致耗时暴涨至 22.8 ms；因此修正 `OPT=2` 为 **保留 `d_meta_` 在高速 L2 缓存显存中做 Block 级归约，仅消除 3 次冗余 CPU `std::memcpy`**。
- 实测结果：`real_person_720p` 均值 **4.262 ms**（P95 **5.224 ms**，在 DVFS 306 MHz 档），`MOT17-04` 1080P 均值 **5.944 ms**（P95 **6.130 ms**，较 OPT0 下降 0.35 ms）；720P/1080P 下 `CPU == CUDA_OPT2` 逐像素一致率 **100.0000%**，5× 确定性 **5/5 完全一致**。

![Phase 3.5 CUDA 单因素对比](figures/p35_cuda_single_factor.png)

### 2.2 720P 6 工况 × 3 次重复（共 36 次试验，1 秒完整窗口口径）
原始数据见 [stability_720p_v3.json](../results/phase3_5/20261216_p35/stability_720p_v3.json)（注明：`real_person_720p` 与 `MOT17-09` 同属公开人物街景来源，不作为独立精度测试集，仅作 720P 性能压力回放）：

| 序列 | 工况（Web / VLM） | 1s 窗口均值 FPS（3 次均值±标准差） | P5 FPS | 最差 3 秒 FPS | `<30 FPS` 秒占比 (%) | 设备丢帧率 | 解码失败 | VLM 每次完成数 | 平均功耗 (W) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `synth_720p60` | 0 Web / VLM 关 | 35.7 ± 0.5 | 34.3 | 35.2 | **0.0%** | `N/A` | 0 | 0 | 6.13 |
| `synth_720p60` | 1 Web / VLM 关 | 32.7 ± 0.2 | 30.3 | 31.2 | 3.7% | `N/A` | 0 | 0 | 6.28 |
| `synth_720p60` | 3 Web / VLM 关 | 32.7 ± 0.1 | 31.0 | 31.7 | **0.0%** | `N/A` | 0 | 0 | 6.34 |
| `synth_720p60` | 0 Web / VLM 开 | 40.2 ± 1.2 | 30.3 | 32.6 | **0.0%** | `N/A` | 0 | 1 | 8.26 |
| `synth_720p60` | 1 Web / VLM 开 | 39.1 ± 0.2 | 29.0 | 31.4 | 9.5% | `N/A` | 0 | 1 | 8.05 |
| `synth_720p60` | 3 Web / VLM 开 | 39.7 ± 0.9 | 30.0 | 32.3 | 9.5% | `N/A` | 0 | 1 | 8.13 |
| `real_person_720p` | 0 Web / VLM 关 | 35.1 ± 0.4 | 28.7 | 31.7 | 12.5% | `N/A` | 0 | 0 | 5.94 |
| `real_person_720p` | 1 Web / VLM 关 | 31.3 ± 0.2 | 26.0 | 28.3 | 22.2% | `N/A` | 0 | 0 | 6.41 |
| `real_person_720p` | 3 Web / VLM 关 | 31.2 ± 0.2 | 26.3 | 28.1 | 22.2% | `N/A` | 0 | 0 | 6.47 |
| `real_person_720p` | 0 Web / VLM 开 | **39.1 ± 0.7** | **35.7** | **38.0** | **0.0%** | `N/A` | 0 | **4** | 14.59 |
| `real_person_720p` | 1 Web / VLM 开 | **38.9 ± 0.4** | **36.0** | **37.8** | **0.0%** | `N/A` | 0 | **4** | 14.75 |
| `real_person_720p` | 3 Web / VLM 开 | **38.8 ± 0.3** | **35.3** | **37.9** | **0.0%** | `N/A` | 0 | **4** | 14.83 |

![Phase 3.5 720P 6 工况 1 秒窗口稳态帧率](figures/p35_720p_window_fps.png)

---

## 3. P2 安全鉴权加固与回归验证

- 配置修改接口升级为受保护的 `POST /api/config` + `Authorization: Bearer <token>` 请求头（[src/event_sim.cpp](../src/event_sim.cpp)、[src/dashboard.html](../src/dashboard.html)），彻底拒绝 URL `?token=` 与 GET 写配置（分别返回 `401` / `405`），审计日志仅记录允许字段、绝不含明文令牌。
- Jetson 与本地一键回归（`make test` + `tests/integration.py` + `scripts/regression_test.sh`）：**22 项 Python 单元测试 + 2 项 C++ 单元测试 + 端到端集成测试 + 401/405/POST Bearer/审计安全验证 100% 通过**。
- 系统级 `systemd` 服务安装、清理历史录像与持久化安全配置按规范保持独立模板，未在主机自动启用。

---

## 4. Phase 3.5 最终四类验收状态总表

### A. 完成且达标
1. **历史报告勘误与结果隔离**：`README.md` 与旧报告顶部已补充更正说明，Phase 3.5 全部新数据严格隔离在 `results/phase3_5/20261216_p35/`。
2. **P0-1A 盲测防泄露机制与自动化单测**：三阶段物理隔离实现完成，[tests/test_vlm_blind.py](../tests/test_vlm_blind.py) 验证标签打乱哈希不变、隐藏真值可推理、自动 ROI 零回退真值。
3. **P0-1B 真实丢帧与 1 秒窗口帧率口径**：硬编码 `0.0` 已清除，[tests/test_frame_metrics.py](../tests/test_frame_metrics.py) 验证 5/100 缺号精准计为 5.0% 且 YOLO 跳推理不计入丢帧。
4. **P0-1C 全重复导出与标准库交叉核对**：移除 `rep == 1` 限制；`pycocotools` + `motmetrics` 完成手算小样例、`MOT17-04` 与 `KITTI-0000` 核对并分栏披露规则差异（[cross_validation_standard.json](../results/phase3_5/20261216_p35/cross_validation_standard.json)）。
5. **CPU/CUDA 逐像素一致率与 5× 确定性**：`OPT=2` 下 720P/1080P 均 **100.0000%** 一致，5/5 哈希完全一致。
6. **720P 开启 VLM 全工况稳态帧率**：`real_person_720p` 0/1/3 Web + VLM 开全部 9 次试验 **100% 完整秒窗口 ≥ 30 FPS**（均值 38.8–39.1 FPS，P5 35.3–36.0 FPS）。
7. **P2 鉴权加固与全套回归**：`POST /api/config` Bearer 鉴权、401/405 拦截、审计日志安全与 22 项单测全部通过。

### B. 已测未达标
1. **CUDA 事件模块 720P P95 ≤ 5.0 ms 建议线**：在 Jetson 默认 DVFS 306 MHz 节能档下，`OPT=2` 实测均值 4.262 ms、**P95 = 5.224 ms**（超出 0.22 ms；1080P P95 = 6.130 ms），如实保留未达标。
2. **720P 关闭 VLM（306 MHz 节能档）≥95% 完整秒达到 30 FPS**：`real_person_720p` 关闭 VLM 时平均帧率 31.2–35.1 FPS，但有 **12.5%–22.2%** 的完整秒窗口低于 30 FPS（需锁定 GPU 高频或进一步优化单帧解码/事件拷贝）。
3. **语义研判纯视觉合成异常召回**：清除答案泄露后，2B 模型对无文字合成异常样本召回为 **0.0%**，证实合成色块无法替代真实事故画面，也证实旧版 89.2% 分数无效。

### C. 证据不足（待补充真实数据或长时窗口）
1. **真实授权异常事件盲测集（120 段：normal/warn/alert 各 40 段）**：当前仅具备 40 例真实正常/易误报样本，真实 `warn`/`alert` 公开授权视频缺口各 40 段；需补充真实事故视频并完成人工复核后再做模型选型与准确率发布。
2. **单 Web + 持续真实 VLM 30 分钟 / 2 小时连续回放烤机**：`scripts/soak.py` 已扩展支持 `--img-dir` / `--source` 与 `soak_meta.json`，因受单次会话耗时窗口限制尚未在本次运行完 30 分钟/2 小时烤机，已具备一键复现命令。
3. **YOLOv8n-960 / YOLO11n-960 模型对照与稀疏场景局部 ROI 二次放大**：受当前环境无 PyTorch/Ultralytics 导出环境限制，960 ONNX 尚未导出，局部 ROI 仅在密集 MOT17-02 验证未触发，稀疏远距场景待实测。

### D. 受硬件阻塞（Logitech C922 Pro 未接入）
1. **C922 USB 格式协商、实测采集率与硬件帧序号缺口率**：主机无 `/dev/video*` 设备，待摄像头接入后执行 `scripts/check_camera.sh` 与 `scripts/capture_c922_dataset.py`。
2. **12 段 C922 真实场景采集、断流重连与 2 小时实机验收**：待硬件连接后执行，绝不以离线回放代替实机采集证据。
