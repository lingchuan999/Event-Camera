#!/usr/bin/env bash
# Lock Logitech C922 Pro focus/framerate/exposure via V4L2 to avoid false events.
# Usage:
#   bash scripts/tune_c922.sh [/dev/video0] [--exposure 156] [--focus 0] [--auto-exposure] [--status]
set -euo pipefail

device="/dev/video0"
if [[ $# -gt 0 && "$1" == /dev/* ]]; then
    device="$1"
    shift
fi

exposure=""
focus=""
auto_exp=0
status_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --exposure) exposure="$2"; shift 2 ;;
        --focus) focus="$2"; shift 2 ;;
        --auto-exposure) auto_exp=1; shift ;;
        --status) status_only=1; shift ;;
        -h|--help)
            echo "Usage: $0 [/dev/video0] [--exposure <val>] [--focus <val>] [--auto-exposure] [--status]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ ! -c "$device" ]]; then
    echo "Camera device not found: $device" >&2
    v4l2-ctl --list-devices || true
    exit 2
fi

ctrls="$(v4l2-ctl -d "$device" --list-ctrls)"
has_ctrl() { grep -qE "^\s*$1\b" <<<"$ctrls"; }
set_if_exists() {
    local name="$1" val="$2"
    if has_ctrl "$name"; then
        v4l2-ctl -d "$device" --set-ctrl="${name}=${val}"
        echo "[OK] ${name}=${val}"
    fi
}

if [[ "$status_only" -eq 1 ]]; then
    v4l2-ctl -d "$device" --list-ctrls
    exit 0
fi

# 1. Disable continuous autofocus so focus hunting does not create false events
set_if_exists focus_automatic_continuous 0
set_if_exists focus_auto 0
if [[ -n "$focus" ]]; then
    set_if_exists focus_absolute "$focus"
fi

# 2. Disable dynamic framerate (RightLight low-light FPS drop)
set_if_exists exposure_dynamic_framerate 0
set_if_exists exposure_auto_priority 0

# 3. Exposure mode: lock manual exposure when --exposure is given, or restore aperture priority
if [[ "$auto_exp" -eq 1 ]]; then
    set_if_exists auto_exposure 3
    set_if_exists exposure_auto 3
elif [[ -n "$exposure" ]]; then
    set_if_exists auto_exposure 1
    set_if_exists exposure_auto 1
    set_if_exists exposure_time_absolute "$exposure"
    set_if_exists exposure_absolute "$exposure"
fi

echo "--- Current V4L2 Controls ($device) ---"
v4l2-ctl -d "$device" --get-ctrl=auto_exposure,exposure_time_absolute,exposure_dynamic_framerate,focus_automatic_continuous,focus_absolute 2>/dev/null ||
    v4l2-ctl -d "$device" --list-ctrls | grep -E 'exposure|focus|gain' || true
