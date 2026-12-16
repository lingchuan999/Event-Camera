#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
REMOTE_HOST="${1:-jetson}"
REMOTE_DIR="~/EventCamera"

echo "=== Syncing $ROOT_DIR -> ${REMOTE_HOST}:${REMOTE_DIR} ==="
ssh "$REMOTE_HOST" "mkdir -p ${REMOTE_DIR}/src ${REMOTE_DIR}/scripts"
scp -q "$ROOT_DIR/Makefile" "$ROOT_DIR/README.md" "${REMOTE_HOST}:${REMOTE_DIR}/"
scp -q "$ROOT_DIR/src/event_sim.cpp" "${REMOTE_HOST}:${REMOTE_DIR}/src/"
scp -q "$ROOT_DIR/scripts/setup_jetson.sh" "${REMOTE_HOST}:${REMOTE_DIR}/scripts/"

echo "=== Building on ${REMOTE_HOST} ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && chmod +x scripts/setup_jetson.sh && make -j\$(nproc)"

echo "=== Running headless benchmark (300 frames, 640x400) ==="
ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && ./build/event_sim --source synth --width 640 --height 400 --benchmark 300"
