#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
REMOTE_HOST="${1:-jetson}"
REMOTE_DIR="~/EventCamera"

echo "=== Syncing $ROOT_DIR -> ${REMOTE_HOST}:${REMOTE_DIR} ==="
ssh "$REMOTE_HOST" "mkdir -p ${REMOTE_DIR}/src ${REMOTE_DIR}/scripts"
scp -q "$ROOT_DIR/Makefile" "$ROOT_DIR/README.md" "$ROOT_DIR/ROADMAP.md" "${REMOTE_HOST}:${REMOTE_DIR}/"
scp -q "$ROOT_DIR/src/event_sim.cpp" "$ROOT_DIR/src/event_cuda.h" "$ROOT_DIR/src/event_cuda.cu" "${REMOTE_HOST}:${REMOTE_DIR}/src/"
scp -q "$ROOT_DIR/scripts/setup_jetson.sh" "${REMOTE_HOST}:${REMOTE_DIR}/scripts/"

echo "=== Building on ${REMOTE_HOST} (with CUDA 12.6 if available) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && chmod +x scripts/setup_jetson.sh && make clean && make -j\$(nproc)"

echo "=== Benchmark 1: CPU Backend (300 frames, 640x400) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && ./build/event_sim --source synth --width 640 --height 400 --cpu --benchmark 300"

echo "=== Benchmark 2: CUDA 12.6 GPU Backend (300 frames, 640x400) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && ./build/event_sim --source synth --width 640 --height 400 --cuda --benchmark 300"
