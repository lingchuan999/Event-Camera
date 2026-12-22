#!/usr/bin/env bash
set -euo pipefail

# Build TensorRT 10 FP16 engine on Jetson.
# Usage:
#   bash scripts/build_trt_engine.sh [MODEL_DIR] [MODEL_NAME]
# Default MODEL_NAME is yolo11n (produces yolo11n_fp16.engine, matching scripts/runtime_config.py).
# Also supports: yolo11n_960, yolov8n, yolov8n_960, yolov8s.

MODEL_DIR="${1:-$HOME/EventCamera/models}"
MODEL_NAME="${2:-yolo11n}"
ONNX_FILE="${MODEL_NAME}.onnx"
ENGINE_FILE="${MODEL_NAME}_fp16.engine"

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

if [ ! -f "$ONNX_FILE" ]; then
    if [ "$MODEL_NAME" = "yolov8n" ]; then
        echo "=== Downloading yolov8n.onnx ==="
        curl -fL --progress-bar "https://hf-mirror.com/Kalray/yolov8/resolve/main/yolov8n.onnx" -o "$ONNX_FILE"
    else
        echo "ERROR: ${MODEL_DIR}/${ONNX_FILE} not found." >&2
        echo "Please export ${ONNX_FILE} first (e.g. 'yolo export model=${MODEL_NAME/_960/}.pt format=onnx imgsz=640 simplify=True') and place it in ${MODEL_DIR}." >&2
        exit 1
    fi
fi

echo "=== Building TensorRT 10 FP16 Engine (${ENGINE_FILE}) ==="
/usr/src/tensorrt/bin/trtexec \
    --onnx="$ONNX_FILE" \
    --saveEngine="$ENGINE_FILE" \
    --fp16 \
    --memPoolSize=workspace:1024MiB \
    --warmUp=200 \
    --iterations=30

ls -lh "$ONNX_FILE" "$ENGINE_FILE"
