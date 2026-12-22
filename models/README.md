# 模型权重目录说明

本目录用于存放视觉检测、多模态语义研判与音频事件分类模型。大体积权重文件（`.onnx`、`.engine`、`.gguf`、`.pt`、`.bin`）均已在 `.gitignore` 中排除，绝不提交至 GitHub。

## Jetson Orin Nano Super 实机模型清单

以下为当前 USB 连接 Jetson（L4T R36.4.4 / CUDA 12.6.68 / TensorRT 10.3.0）实机已部署的模型文件与用途：

| 模块 | 文件路径（Jetson） | 大小 | 说明 |
|---|---|---:|---|
| 视觉检测（默认） | `~/EventCamera/models/yolo11n_fp16.engine` | 8.3 MiB | TensorRT 10 FP16 640×640 默认推理引擎（源 `yolo11n.onnx` 11 MiB） |
| 视觉检测（高分辨率对照） | `~/EventCamera/models/yolo11n_960_fp16.engine` | 8.8 MiB | 960×960 对照实验引擎（源 `yolo11n_960.onnx` 11 MiB） |
| 视觉检测（历史基线） | `~/EventCamera/models/yolov8n_fp16.engine` / `yolov8s_fp16.engine` | 9.0 / 25 MiB | Phase 1–3 基线与模型对照用引擎 |
| 多模态语义研判（VLM） | `~/EventCamera/models/vlm/Qwen3.5-2B-Q4_K_M.gguf` | 1.2 GiB | `llama.cpp`（`08c00f2`）本地量化语言权重 |
| 多模态视觉投影 | `~/EventCamera/models/vlm/mmproj-Qwen3.5-2B-F16.gguf` | 638 MiB | Qwen3.5-2B FP16 视觉投影权重 |
| 音频事件分类 | `~/.local/share/eventcamera/audio-v1/yamnet.tflite` | 16 MiB | YAMNet TFLite 音频事件分类模型及 `classes.csv` |

## 准备与重建命令（在 Jetson 上执行）

```bash
# 1. 构建 TensorRT 检测引擎
bash scripts/build_trt_engine.sh

# 2. 下载并校验 Qwen3.5-2B GGUF 与视觉投影文件（含 SHA-256 校验）
bash scripts/setup_vlm.sh

# 3. 准备离线音频事件模型（可选）
python3 scripts/setup_audio.py
```
