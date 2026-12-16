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

## 2. 摄像头到货前：用笔记本摄像头实时联调

在笔记本终端执行：

```bash
bash scripts/start_laptop_cam_demo.sh
```

然后在笔记本浏览器打开：`http://192.168.55.1:8080/` 即可看到左侧原始灰度画面与右侧实时事件帧（蓝=ON，红=OFF）。

如需纯合成高速场景测试（不调用摄像头）：

```bash
bash scripts/deploy_to_jetson.sh
ssh jetson "~/EventCamera/build/event_sim --source synth --port 8080"
```

## 3. OV9281 USB 摄像头到货后：直接接入运行

将 OV9281 插到 Jetson 的蓝色 USB 3.2 接口后：

```bash
# 查看设备与支持的高帧率模式
ssh jetson "ls /dev/video* && v4l2-ctl --list-formats-ext"

# 启动 120fps 实时事件流 + 网页预览
ssh jetson "~/EventCamera/build/event_sim --source 0 --width 640 --height 400 --fps 120 --port 8080"
```
