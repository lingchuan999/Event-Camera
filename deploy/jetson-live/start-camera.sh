#!/bin/bash
set -eu
shopt -s nullglob
cams=(/dev/v4l/by-id/*C922*video-index0)
[[ ${#cams[@]} == 1 && -c "${cams[0]}" ]] || exit 1
exec /usr/bin/python3 -Bu scripts/run_jetson.py c922 \
  --device "$(readlink -f "${cams[0]}")" \
  --no-tune --no-evidence \
  --port 18080 --model-port 18081 --tcp-port 18090 \
  --object-tracking --object-config config/focused_objects.json \
  --scene-profile room \
  --pose-engine models/yolo11n-pose_fp16.engine --pose-every 2 \
  --prompt-variant hand-crop \
  --vlm-ctx 4096
