#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
REMOTE_HOST="${1:-jetson}"
REMOTE_DIR="~/EventCamera"

echo "=== Syncing $ROOT_DIR -> ${REMOTE_HOST}:${REMOTE_DIR} ==="
ssh "$REMOTE_HOST" "mkdir -p ${REMOTE_DIR}/src ${REMOTE_DIR}/scripts ${REMOTE_DIR}/models"
scp -q "$ROOT_DIR/Makefile" "$ROOT_DIR/README.md" "$ROOT_DIR/ROADMAP.md" "${REMOTE_HOST}:${REMOTE_DIR}/"
scp -q "$ROOT_DIR/src/event_sim.cpp" "$ROOT_DIR/src/event_cuda.h" "$ROOT_DIR/src/event_cuda.cu" \
       "$ROOT_DIR/src/trt_detector.h" "$ROOT_DIR/src/trt_detector.cpp" "$ROOT_DIR/src/vlm_worker.py" "${REMOTE_HOST}:${REMOTE_DIR}/src/"
scp -q "$ROOT_DIR/scripts/setup_jetson.sh" "$ROOT_DIR/scripts/build_trt_engine.sh" "$ROOT_DIR/scripts/setup_vlm.sh" "${REMOTE_HOST}:${REMOTE_DIR}/scripts/"

echo "=== Building on ${REMOTE_HOST} (CUDA 12.6 + TensorRT 10) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && chmod +x scripts/*.sh && make clean && make -j\$(nproc)"

echo "=== Benchmark: CUDA 12.6 Event + TensorRT 10 FP16 YOLOv8n (100 frames, 640x400) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && ./build/event_sim --source synth --width 640 --height 400 --cuda --engine models/yolov8n_fp16.engine --benchmark 100"
