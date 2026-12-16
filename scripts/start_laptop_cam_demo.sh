#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
DEVICE="${1:-/dev/video0}"

echo "=== Building laptop camera sender ==="
make -C "$ROOT_DIR" laptop

echo "=== Starting Jetson event_sim (--source tcp --cuda + TensorRT 10 FP16 --port 8080) ==="
ssh jetson "pkill -x event_sim 2>/dev/null || true; sleep 0.3"
ssh -f jetson "cd ~/EventCamera && nohup ./build/event_sim --source tcp --tcp-port 9000 --port 8080 --cuda --engine models/yolov8n_fp16.engine > /tmp/event_sim.log 2>&1 < /dev/null &"
sleep 1

echo ""
echo "=========================================================="
echo "  Open in browser: http://192.168.55.1:8080/"
echo "  Press Ctrl+C here to stop both laptop sender and Jetson."
echo "=========================================================="
echo ""

cleanup() {
    echo ""
    echo "=== Stopping Jetson event_sim ==="
    ssh jetson "pkill -x event_sim 2>/dev/null || true"
}
trap cleanup EXIT

"$ROOT_DIR/build/laptop_cam_sender" --device "$DEVICE" --host 192.168.55.1 --port 9000 --width 640 --height 480 --fps 30
