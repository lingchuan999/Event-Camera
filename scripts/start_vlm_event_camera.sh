#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode="${1:-laptop}"
case "$mode" in
    synth|c922|ov9782)
        echo "http://192.168.55.1:8080/  (Ctrl+C to stop)"
        exec ssh -tt jetson "cd ~/EventCamera && exec python3 scripts/run_jetson.py $mode"
        ;;
    laptop) command="python3 scripts/run_jetson.py tcp" ;;
    fast) command="python3 scripts/run_jetson.py tcp --fast-only" ;;
    *) echo "Usage: $0 [laptop|fast|synth|c922|ov9782]" >&2; exit 2 ;;
esac

device="${2:-/dev/video0}"
[[ -c "$device" ]] || { echo "Laptop $device unavailable. Use synth for the demo." >&2; exit 1; }
make laptop
if curl --noproxy '*' -sf --max-time 1 http://192.168.55.1:8080/api/stats >/dev/null; then
    echo "Jetson preview already running. Stop that session first." >&2
    exit 1
fi
# Only terminate this SSH session. Its remote PTY sends SIGHUP to the supervisor.
ssh -tt jetson "cd ~/EventCamera && exec $command" </dev/null &
session=$!
cleanup() {
    kill "$session" 2>/dev/null || true
    wait "$session" || true
}
trap cleanup EXIT
for ((i=0; i<70; ++i)); do
    kill -0 "$session" 2>/dev/null || { echo "Jetson session stopped" >&2; exit 1; }
    if curl --noproxy '*' -sf --max-time 1 http://192.168.55.1:8080/api/stats >/dev/null; then
        echo 'http://192.168.55.1:8080/  (Ctrl+C to stop)'
        ./build/laptop_cam_sender --device "$device" --host 192.168.55.1 --port 9000 --width 640 --height 480 --fps 30
        exit
    fi
    sleep 1
done
echo "Jetson startup timed out" >&2
exit 1
