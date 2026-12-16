# EventCamera — 本地部署 VLM 的端侧事件相机 (Jetson Orin Nano Super)

**最终目标**：在 **NVIDIA Jetson Orin Nano Developer Kit Super（JetPack 6.2.1 / CUDA 12.6 / TensorRT 10.3）** 上打造一台**本地部署了多模态视觉语言模型（VLM）的彩色+事件实时监测相机**（推荐硬件：**OV9782 彩色全局快门 100~120fps USB 摄像头**），采用事件驱动**快慢双系统架构**实现毫秒级实时监测与本地自然语言语义告警。

> 完整的技术路线、快慢双系统协作机制、VLM 选型方案、内存预算与分阶段验收清单请查看 [ROADMAP.md](ROADMAP.md)。

## 目录结构

- `src/event_sim.cpp`：C++17 + OpenCV 实时对数亮度帧差事件模拟器 + 背景活动滤波（BAF）+ 不应期抑制 + TCP 接收端 + 内置 HTTP MJPEG 实时推流服务
- `src/laptop_cam_sender.cpp`：零外部依赖的 Linux V4L2 笔记本摄像头 MJPG 采集与 TCP 推流端
- `Makefile`：Jetson 端编译（`make`）与笔记本端编译（`make laptop`）
- `scripts/setup_jetson.sh`：Jetson 端一键安装 JetPack 6（CUDA / cuDNN / TensorRT）、OpenCV Python、v4l-utils 等基础环境
- `scripts/deploy_to_jetson.sh`：从笔记本一键同步代码到 Jetson、编译并跑基准测试
- `scripts/start_laptop_cam_demo.sh`：一键拉起笔记本摄像头 → Jetson 实时事件流 → 浏览器预览联调

## 1. 安装 Jetson 基础环境（含 CUDA / TensorRT）

在 Jetson 终端执行：

```bash
~/EventCamera/scripts/setup_jetson.sh
source ~/.bashrc
```

首次部署时，在 Jetson 上运行 `bash ~/EventCamera/scripts/setup_vlm.sh`，安装 Qwen3.5-2B Q4_K_M 和配套的 F16 视觉投影文件，并构建 llama-server。

## 2. 摄像头到货前：一键启动完整“VLM 事件相机”（快慢双系统联调）

在笔记本终端执行（自动拉起 Jetson 本地 `Qwen3.5-2B` VLM + TensorRT 10 快系统 + 笔记本摄像头推流）：

```bash
bash scripts/start_vlm_event_camera.sh
```

然后在笔记本浏览器打开：`http://192.168.55.1:8080/` 即可看到：
- 左侧：彩色 RGB 原画 + TensorRT 10 目标检测框 + 运动 ROI
- 中间：CUDA 12.6 DVS 事件流 / Time Surface
- 右侧：**本地 `Qwen3.5-2B` 实时中文语义告警侧边栏与抓拍缩略图**

如只需运行快系统（不加载本地 VLM）：

```bash
bash scripts/start_laptop_cam_demo.sh
```

## 3. OV9782 彩色全局快门摄像头到货后：直接接入运行

将 OV9782 插到 Jetson 的蓝色 USB 3.2 接口后，一键启动整机 VLM 事件相机：

```bash
bash scripts/start_vlm_event_camera.sh ov9782
```
