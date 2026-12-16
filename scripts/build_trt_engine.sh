#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-$HOME/EventCamera/models}"
mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

if [ ! -f yolov8n.onnx ]; then
    echo "=== Downloading yolov8n.onnx ==="
    curl -fL --progress-bar "https://hf-mirror.com/Kalray/yolov8/resolve/main/yolov8n.onnx" -o yolov8n.onnx
fi

echo "=== Building TensorRT 10 FP16 Engine (yolov8n_fp16.engine) ==="
/usr/src/tensorrt/bin/trtexec \
    --onnx=yolov8n.onnx \
    --saveEngine=yolov8n_fp16.engine \
    --fp16 \
    --memPoolSize=workspace:1024MiB \
    --warmUp=200 \
    --iterations=30

ls -lh yolov8n.onnx yolov8n_fp16.engine
