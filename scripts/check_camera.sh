#!/usr/bin/env bash
# Capture only: do not change exposure or gain, write images or send TCP data.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-/dev/video0}
if [[ ! -c "$device" ]]; then
    echo "No capture device: $device" >&2
    v4l2-ctl --list-devices || true
    exit 2
fi
v4l2-ctl -d "$device" --list-formats-ext --list-ctrls-menus
make laptop
./build/laptop_cam_sender --probe --device "$device" --width 640 --height 400 --fps "${2:-120}" --max-frames 1200
