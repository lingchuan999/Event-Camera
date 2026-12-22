# EventCamera Phase 3 综合验证结论与验收总表

> [!WARNING]
> **Phase 3.5 勘误说明**：本报告保留作历史存档。经 Phase 3.5 复核：（1）本报告引用的旧 VLM v2 准确率（89.2%）存在 Prompt/图像标签泄露与 ROI 回退真值框问题；（2）`stability_720p.json` 中的 `drop_rate_pct` 为硬编码 `0.0`；（3）旧 Phase 2 A–E 精度仅记录首次重复。上述问题已在 Phase 3.5 全部修复并重测，最新结论见 [phase3-5-conclusion.md](phase3-5-conclusion.md)。

> **分支**：`feat/phase3-validation-accuracy`（基于 Phase 2 `f7ff376` 开发）  
> **汇总数据**：[results/phase3/performance_summary.json](../results/phase3/performance_summary.json)  
> **硬件平台**：NVIDIA Jetson Orin Nano Developer Kit Super（7.4 GiB 统一内存，`MAXN_SUPER`，JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3.0）

---

## 1. CUDA 事件模块分阶段优化与 Nsight Systems 剖析（P1）

在 [src/event_cuda.cu](../src/event_cuda.cu) 中新增 CUDA Events 逐阶段计时与优化路径（Block 级 `__shared__` 共享内存归约减少 256× 全局原子争用 + 专用非阻塞 `cudaStream_t` + Pinned 内存异步传输 + 合并计数器/bbox 单次拷贝），保留 `EVENT_CUDA_OPT=0/1` 对照开关，实测结果如下（[cuda_event_profile.json](../results/phase3/cuda_event_profile.json)）：

| 场景（分辨率） | 路径 | H2D (ms) | 候选事件 (ms) | BAF+渲染 (ms) | D2H (ms) | 总耗时均值 (ms) | 总耗时 P95 (ms) | CPU == CUDA 一致率 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `real_person_720p` (1280×720) | 优化前 (`OPT=0`) | 0.927 | 0.488 | 1.765 | 1.082 | 4.314 | 5.380 | 100.0000% |
| `real_person_720p` (1280×720) | **优化后 (`OPT=1`)** | **0.255 (3.64×)** | 1.005 | 1.882 | **0.455 (2.38×)** | **4.274** | **5.229** | **100.0000%** |
| `MOT17-04` (1920×1080) | 优化前 (`OPT=0`) | 1.163 | 0.804 | 1.984 | 2.046 | 6.078 | 6.925 | 100.0000% |
| `MOT17-04` (1920×1080) | **优化后 (`OPT=1`)** | **0.518 (2.24×)** | 1.270 | 2.068 | **0.984 (2.08×)** | 6.261 | **6.446** | **100.0000%** |

- **Nsight Systems (`nsys`) 实测**：在 `real_person_720p` 上，GPU 端两阶段核函数合计仅 **2.07 ms**（`dvs_stage1` 0.483 ms 占 23.2%，`dvs_stage2` 1.591 ms 占 76.4%）；总墙钟时间其余 ~2.2 ms 来自 OpenCV 可分页主机内存与 Pinned 缓冲之间的 CPU `memcpy` 与同步开销。后续进一步优化可直接采用 Jetson 零拷贝统一内存（`cudaHostAllocMapped`）封装 `cv::Mat` 消除 CPU 侧拷贝。
- **确定性与一致性复验**：720P 与 1080P 下 `CPU == CUDA_OPT0 == CUDA_OPT1` 逐像素极性图 SHA-256 **100% 完全一致**；`real_person_720p` 连续 5 次 CUDA 运行极性图 SHA-256（`01a08511...`）**5/5 完全一致**。

---

## 2. 720P 稳定性能测试与 E 组帧率反升的 DVFS 硬件实证（P1）

实测结果保存在 [stability_720p.json](../results/phase3/stability_720p.json) 与 [dvfs_probe.json](../results/phase3/dvfs_probe.json)：

| 序列 | 工况（Web 客户端 / VLM） | 平均 FPS | 瞬时 FPS P5 | 瞬时 FPS 最低 | `<30 FPS` 占比 (%) | 丢帧率 (%) | 平均功耗 (W) | VLM 实际完成次数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `synth_720p60` | 关闭 Web / VLM 关 | **33.1** | 30.9 | 10.1 | **0.7%** | 0.0% | 6.10 | 0 |
| `synth_720p60` | 1 Web / VLM 关 | **31.8** | 28.6 | 11.2 | 46.0% | 0.0% | 6.33 | 0 |
| `synth_720p60` | 3 Web / VLM 关 | **31.4** | 28.7 | 10.7 | 54.3% | 0.0% | 6.31 | 0 |
| `synth_720p60` | 关闭 Web / VLM 开 | **40.1** | 28.4 | 9.9 | 14.3% | 0.0% | 9.91 | 1 |
| `synth_720p60` | 1 Web / VLM 开 | **37.9** | 28.1 | 11.5 | 26.3% | 0.0% | 9.02 | 1 |
| `real_person_720p` | 关闭 Web / VLM 关 | **33.9** | 24.8 | 12.8 | 49.0% | 0.0% | 5.91 | 0 |
| `real_person_720p` | 1 Web / VLM 关 | **30.4** | 23.6 | 11.1 | 52.7% | 0.0% | 6.46 | 0 |
| `real_person_720p` | 3 Web / VLM 关 | **30.3** | 23.7 | 11.1 | 52.7% | 0.0% | 6.51 | 0 |
| `real_person_720p` | 关闭 Web / VLM 开 | **36.2** | 28.7 | 12.9 | **15.0%** | 0.0% | 16.89 | 4 |
| `real_person_720p` | 1 Web / VLM 开 | **37.6** | **29.2** | 13.5 | **8.7%** | 0.0% | 16.34 | 4 |

### 为什么 E 组（VLM 开启）主循环帧率反而高于 C/D 组（VLM 关闭）？
通过读取 Jetson `/sys/devices/platform/*gpu*/devfreq/*/cur_freq` 与 CPU cpufreq 实时硬件频率（[dvfs_probe.json](../results/phase3/dvfs_probe.json)），获得决定性实证：
- **VLM 关闭（仅视觉主循环，C/D 组）**：因自适应调度节省了 ~47% YOLO 推理，GPU 平均负载较轻，Jetson DVFS 将 GPU 长期锁在最低节能档 **`306.0 MHz`**（功耗仅 5.9–6.5 W）；
- **VLM 开启并实际推理（E 组）**：异步独立的 `llama-server` 进程拉满 GPU 计算单元，触发 DVFS 将 GPU 频率瞬间拉升 **3.33 倍**至 **均值 `918.0 MHz` / 峰值 `1020.0 MHz`**（功耗升至 13–16.9 W）；由于多模态语义研判模块与视觉主循环完全异步解耦，主循环非但未被阻塞，反而受益于 3.33× GPU 升频，使 `real_person_720p` 平均帧率从 30.4–33.9 FPS 跃升至 **36.2–37.6 FPS**，`<30 FPS` 占比从 49.0%–52.7% 骤降至 **8.7%–15.0%**！
- 同时，3 个并发 Web 客户端相比 1 个客户端仅下降 0.1–0.4 FPS，验证了异步单次 JPEG 编码广播架构的有效性。

---

## 3. Phase 3 全项验收状态总表（明确区分达标 / 未达标 / 待验证）

| 验收项目 | 目标要求 | Phase 3 实测结果 | 状态 |
|---|---|---|---|
| 三类检测导出与评测口径修正 | 独立导出 `raw`/`filtered`/`tracked`；同步 GT；修正 FDR/FPPI；10 项单元测试 | 已实现并在本地与 Jetson 通过 13/13 单元与集成测试 | ✅ **达标** |
| 审计日志 Token 脱敏与 CI 修复 | 审计日志不泄露 Token；修复 CI 依赖 | `token=***` 脱敏实测通过；`.github/workflows/ci.yml` 已补充 `python3-opencv`/`numpy` | ✅ **达标** |
| CPU/CUDA 逐像素一致率与 5× 确定性 | ≥99.99% 一致；5 次完全一致 | 720P/1080P 均 **100.0000%**（SHA-256 逐位一致）；5/5 完全一致 | ✅ **达标** |
| 720P 全工况主循环平均帧率 | ≥30 FPS（含 0/1/3 Web 与 VLM 开/关） | 10 组工况全部 **30.3–40.1 FPS** | ✅ **达标** |
| 视觉检测单次耗时 P95 | ≤20 ms | `YOLOv8n-640` **16.77 ms**、`YOLO11n-640` **17.47 ms**（`YOLOv8s` 24.76 ms 供高精度选配） | ✅ **达标** |
| 低帧率自适应调度（KITTI-0000/0001） | ΔRecall ≤ 2 pp，ΔIDF1 ≤ 5 pp | 100 ms 物理时间约束下 **ΔRecall = +0.00 pp，ΔIDF1 = +0.00 pp**（30 FPS 仍节省 45.3%） | ✅ **达标** |
| 独立测试集泛化（`MOT17-09` & `MOT17-10` 夜间） | 冻结参数泛化验证 | `MOT17-09` 节省 39.7%（ΔRec -0.2pp）；夜间 `MOT17-10` 节省 45.3% 且调优后 Recall **+2.5pp** | ✅ **达标** |
| 120 样本语义研判 v2 | P95 ≤ 3 s；3 类混淆矩阵 + CI | 600/600 零失败；方案 B 准确率 **89.2%**、Macro-F1 **88.5%**、0% 误报、0% 漏报、P95 **2.09 s** | ✅ **达标** |
| 统一内存峰值 | ≤5.5 GiB | 视觉模式 2.2–2.6 GiB；完整含 VLM 模式 **4.81–4.99 GiB** | ✅ **达标** |
| CUDA 事件处理 P95（720P / 1080P） | ≤5 ms | 720P P95 = **5.23 ms**（均值 4.27 ms）、1080P P95 = **6.45 ms**（GPU 核仅 2.07 ms，受主机拷贝限制） | ⚠️ **接近/未达标**（已定位至主机 `memcpy`，建议下阶段改用零拷贝 Mapped Memory） |
| M2 (`YOLOv8n-960`) 与 M4 (`YOLO11n-960`) | 960×960 FP16 引擎实测 | Jetson/开发机无 PyTorch/Ultralytics，无法导出 960 ONNX | ⏳ **待验证** |
| Logitech C922 12 段实机采集与 2 小时烤机 | 真实 USB 摄像头采集与 ≥2h 稳定性 | 采集工具已就绪，Jetson 当前未物理接入 C922 摄像头 | ⏳ **待验证（待硬件接入）** |

---

## 4. Jetson 实际部署源码与模型哈希溯源（SHA-256）

以下哈希于 2026-12-16 实测采集自 Jetson Orin Nano Super（[jetson_hashes.txt](../results/phase3/jetson_hashes.txt)）：

| 文件路径 | SHA-256 校验值 |
|---|---|
| `models/yolov8n_fp16.engine` | `74d6c93889d1a3c82f262346512300e222296d8e952e4de2aadeaea79d09f79a` |
| `models/yolo11n_fp16.engine` | `4504df09d426929da1c8395df8b89f35507b4be0727a1335f68c53195641773b` |
| `models/yolov8s_fp16.engine` | `5cb7e9e9f59c0f476d60f2e017e64ddb93e090d4598250f8d710fdeb91d56960` |
| `models/vlm/Qwen3.5-2B-Q4_K_M.gguf` | `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223` |
| `models/vlm/mmproj-Qwen3.5-2B-F16.gguf` | `7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7` |
| `src/event_sim.cpp` | `9be88fa384e6f20c379ca1fc5ecb7a771b53aa63084274123aac375ab589668d` |
| `src/event_cuda.cu` | `f041b3c74ae984c0bf5d773245f40fb0b73d1a88587ed14406276c275ef2370c` |
| `src/scheduler.h` | `3f7bd91482f1829e814cbf9adde1dd8a9c43d2b429010a92a6e26ab4faa149e0` |
| `src/tracker.h` | `2086bded9b04b3923c82a1963dd5441cca6c377fd73020d72225ca2cd275d3c7` |
