# 模型权重目录说明

本目录用于存放视觉检测、多模态语义研判与音频事件分类模型。大体积权重文件（`.onnx`、`.engine`、`.gguf`、`.pt`、`.bin`）均已在 `.gitignore` 中排除，绝不提交至 GitHub。

## Jetson Orin Nano Super 实机模型清单

以下为当前 USB 连接 Jetson（L4T R36.4.4 / CUDA 12.6.68 / TensorRT 10.3.0）实机已部署的全部模型文件与用途：

| 模块 | 文件路径（Jetson） | 大小 | 说明 |
|---|---|---:|---|
| 视觉检测（默认） | `~/EventCamera/models/yolo11n_fp16.engine` | 8.23 MiB | TensorRT 10 FP16 640×640 默认推理引擎 |
| 视觉检测（默认 ONNX） | `~/EventCamera/models/yolo11n.onnx` | 10.22 MiB | `yolo11n_fp16.engine` 源 ONNX |
| 视觉检测（960 对照） | `~/EventCamera/models/yolo11n_960_fp16.engine` | 8.70 MiB | 960×960 对照实验引擎（源 `yolo11n_960.onnx`，10.41 MiB） |
| 视觉检测（历史基线 v8n） | `~/EventCamera/models/yolov8n_fp16.engine` | 8.99 MiB | Phase 1–3 基线引擎（源 `yolov8n.onnx`，12.24 MiB） |
| 视觉检测（历史 960 v8n） | `~/EventCamera/models/yolov8n_960_fp16.engine` | 8.71 MiB | 960×960 历史对照引擎（源 `yolov8n_960.onnx`，12.42 MiB） |
| 视觉检测（历史对照 v8s） | `~/EventCamera/models/yolov8s_fp16.engine` | 24.55 MiB | 较大模型对照引擎（源 `yolov8s.onnx`，42.76 MiB） |
| 多模态语义研判（VLM） | `~/EventCamera/models/vlm/Qwen3.5-2B-Q4_K_M.gguf` | 1.19 GiB | `llama.cpp`（`08c00f2`）本地量化语言权重 |
| 多模态视觉投影 | `~/EventCamera/models/vlm/mmproj-Qwen3.5-2B-F16.gguf` | 637.28 MiB | Qwen3.5-2B FP16 视觉投影权重 |
| 音频事件分类 | `~/.local/share/eventcamera/audio-v1/yamnet.tflite` | 15.32 MiB | YAMNet TFLite 模型及同目录 `classes.csv` |

## 准备与重建命令（在 Jetson 上执行）

```bash
# 1. 构建默认 TensorRT 视觉检测引擎（yolo11n_fp16.engine；需先准备好 yolo11n.onnx）
bash scripts/build_trt_engine.sh
# 如需构建历史基线 yolov8n：
# bash scripts/build_trt_engine.sh "$HOME/EventCamera/models" yolov8n

# 2. 下载并校验 Qwen3.5-2B GGUF 与视觉投影文件（含 SHA-256 校验）
bash scripts/setup_vlm.sh

# 3. 准备离线音频事件模型（可选）
python3 scripts/setup_audio.py
```
