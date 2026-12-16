#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for the full VLM-Enabled Event Camera (Fast + Slow System)
# Usage:
#   bash scripts/start_vlm_event_camera.sh          # Uses laptop /dev/video0
#   bash scripts/start_vlm_event_camera.sh ov9782   # Uses Jetson local /dev/video0 (OV9782 120fps)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
MODE="${1:-laptop}"

echo "=== [1/4] Stopping any previous EventCamera / VLM processes on Jetson ==="
ssh jetson "pkill -x event_sim 2>/dev/null || true; pkill -f '[v]lm_worker.py' 2>/dev/null || true; pkill -x llama-server 2>/dev/null || true; sleep 0.5"

echo "=== [2/4] Starting Slow System: local llama-server (Qwen3.5-4B-Q4_K_M + mmproj-Q8_0 on CUDA 12.6) ==="
ssh -f jetson "nohup ~/llama.cpp/build/bin/llama-server \
  -m ~/EventCamera/models/vlm/Qwen3.5-4B-Q4_K_M.gguf \
  --mmproj ~/EventCamera/models/vlm/mmproj-Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -c 1024 --reasoning-budget 0 --port 8081 --host 127.0.0.1 \
  > /tmp/llama_server.log 2>&1 < /dev/null &"

echo "Waiting for llama-server (:8081) to finish loading weights..."
for i in $(seq 1 40); do
    if ssh jetson "curl -sf http://127.0.0.1:8081/health >/dev/null 2>&1"; then
        echo "llama-server is READY!"
        break
    fi
    sleep 1
done

echo "=== [3/4] Starting Slow-System VLM Worker (Drop-Oldest async queue) ==="
ssh -f jetson "nohup python3 ~/EventCamera/src/vlm_worker.py --vlm-url http://127.0.0.1:8081 > /tmp/vlm_worker.log 2>&1 < /dev/null &"

cleanup() {
    echo ""
    echo "=== Stopping Fast + Slow Systems on Jetson ==="
    ssh jetson "pkill -x event_sim 2>/dev/null || true; pkill -f '[v]lm_worker.py' 2>/dev/null || true; pkill -x llama-server 2>/dev/null || true"
}
trap cleanup EXIT

if [ "$MODE" = "ov9782" ]; then
    echo "=== [4/4] Starting Fast System with Jetson OV9782 (/dev/video0, 120fps) ==="
    echo "Open in browser: http://192.168.55.1:8080/  (Press Ctrl+C to stop)"
    ssh -t jetson "cd ~/EventCamera && ./build/event_sim --source 0 --width 640 --height 400 --fps 120 --cuda --engine models/yolov8n_fp16.engine --port 8080"
else
    echo "=== [4/4] Starting Fast System (TCP receiver) + Laptop Camera Sender ==="
    make -C "$ROOT_DIR" laptop
    ssh -f jetson "cd ~/EventCamera && nohup ./build/event_sim --source tcp --tcp-port 9000 --port 8080 --cuda --engine models/yolov8n_fp16.engine > /tmp/event_sim.log 2>&1 < /dev/null &"
    sleep 1
    echo ""
    echo "=================================================================="
    echo "  VLM-Enabled Event Camera is LIVE!"
    echo "  Open in browser: http://192.168.55.1:8080/"
    echo "  Wave at the camera to trigger Fast System -> Local VLM alerts!"
    echo "  Press Ctrl+C to stop all services cleanly."
    echo "=================================================================="
    echo ""
    "$ROOT_DIR/build/laptop_cam_sender" --device /dev/video0 --host 192.168.55.1 --port 9000 --width 640 --height 480 --fps 30
fi
