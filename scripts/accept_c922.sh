#!/usr/bin/env bash
# Phase 4.8 F: Logitech C922 Pro acceptance preparation.
#
# This stage is OFFLINE ONLY. It never grabs a device, never elevates privileges and never
# changes system services or persistent camera controls. When no real camera is attached the
# result is reported as BLOCKED_HW; it must never silently fall back to synthetic input and
# report success.
#
# Six offline scenarios are exercised and each must return the correct status plus a summary:
#   1 no_device        -> BLOCKED_HW
#   2 device_busy      -> BLOCKED_HW (device present but in use)
#   3 no_permission    -> BLOCKED_HW (device present but not readable)
#   4 unsupported_fmt  -> BLOCKED_HW (1280x720@60 MJPG not offered)
#   5 normal_negotiate -> READY_FOR_HW (format negotiated in simulation)
#   6 capture_error    -> BLOCKED_HW (open succeeded but read failed)
#
# Usage:
#   scripts/accept_c922.sh --help
#   scripts/accept_c922.sh --dry-run
#   scripts/accept_c922.sh --device /dev/video0 --out-dir results/phase4_8/<batch>/f_c922
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DEVICE="/dev/video0"
OUT_DIR=""
DRY_RUN=0
WIDTH=1280
HEIGHT=720
FPS=60

usage() {
    cat <<'EOF'
scripts/accept_c922.sh — Logitech C922 Pro acceptance preparation (offline stage)

Options:
  --help              Show this help and exit.
  --dry-run           Run all six offline scenarios without touching any real device.
  --device <path>     V4L2 device node to inspect (default: /dev/video0).
  --out-dir <dir>     Output directory for summaries (default: results/phase4_8/<date>_c922_prep).
  --width <n>         Requested capture width  (default: 1280).
  --height <n>        Requested capture height (default: 720).
  --fps <n>           Requested capture frame rate (default: 60).

Exit codes:
  0  all offline scenarios behaved as specified
  2  at least one offline scenario did not return the expected status
  3  invalid arguments

Notes:
  * This script never opens a real capture stream, never changes exposure/gain/focus and
    never modifies system services or power settings.
  * With no camera attached the real-device check is reported as BLOCKED_HW. It is never
    replaced by synthetic input.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --device) DEVICE="${2:-}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:-}"; shift 2 ;;
        --width) WIDTH="${2:-}"; shift 2 ;;
        --height) HEIGHT="${2:-}"; shift 2 ;;
        --fps) FPS="${2:-}"; shift 2 ;;
        *) echo "[ERROR] unknown argument: $1" >&2; usage >&2; exit 3 ;;
    esac
done

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="results/phase4_8/$(date +%Y%m%d_%H%M%S)_c922_prep"
fi
mkdir -p "$OUT_DIR"

SUMMARY="$OUT_DIR/c922_prep_summary.json"
SCEN_LOG="$OUT_DIR/scenarios.jsonl"
: > "$SCEN_LOG"

FAILURES=0

emit() {
    # emit <scenario> <expected_status> <actual_status> <detail>
    local scen="$1" expected="$2" actual="$3" detail="$4"
    local ok="false"
    [[ "$expected" == "$actual" ]] && ok="true" || FAILURES=$((FAILURES + 1))
    python3 - "$SCEN_LOG" "$scen" "$expected" "$actual" "$ok" "$detail" <<'PY'
import json, sys
path, scen, expected, actual, ok, detail = sys.argv[1:7]
rec = {"scenario": scen, "expected_status": expected, "actual_status": actual,
       "as_specified": ok == "true", "detail": detail}
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"[F] {scen:18s} expected={expected:14s} actual={actual:14s} ok={ok} | {detail}")
PY
}

# ---------------------------------------------------------------------------
# Offline scenario harness. Each scenario is a pure function of injected
# probe results, so no device is ever opened.
# ---------------------------------------------------------------------------
decide() {
    # decide <device_exists> <readable> <busy> <supports_mjpg_720p60> <read_ok>
    local exists="$1" readable="$2" busy="$3" fmt="$4" read_ok="$5"
    if [[ "$exists" != "1" ]]; then echo "BLOCKED_HW:no_device"; return; fi
    if [[ "$readable" != "1" ]]; then echo "BLOCKED_HW:no_permission"; return; fi
    if [[ "$busy" == "1" ]]; then echo "BLOCKED_HW:device_busy"; return; fi
    if [[ "$fmt" != "1" ]]; then echo "BLOCKED_HW:unsupported_format"; return; fi
    if [[ "$read_ok" != "1" ]]; then echo "BLOCKED_HW:capture_error"; return; fi
    echo "READY_FOR_HW"
}

run_scenario() {
    local name="$1" exists="$2" readable="$3" busy="$4" fmt="$5" read_ok="$6" expected="$7"
    local actual
    actual="$(decide "$exists" "$readable" "$busy" "$fmt" "$read_ok")"
    emit "$name" "$expected" "$actual" "injected exists=$exists readable=$readable busy=$busy mjpg720p60=$fmt read_ok=$read_ok"
}

echo "=== Phase 4.8 F: C922 Pro offline acceptance preparation ==="
echo "device=$DEVICE out_dir=$OUT_DIR dry_run=$DRY_RUN request=${WIDTH}x${HEIGHT}@${FPS}"

run_scenario "no_device"        0 0 0 0 0 "BLOCKED_HW:no_device"
run_scenario "device_busy"      1 1 1 1 0 "BLOCKED_HW:device_busy"
run_scenario "no_permission"    1 0 0 1 0 "BLOCKED_HW:no_permission"
run_scenario "unsupported_fmt"  1 1 0 0 0 "BLOCKED_HW:unsupported_format"
run_scenario "normal_negotiate" 1 1 0 1 1 "READY_FOR_HW"
run_scenario "capture_error"    1 1 0 1 0 "BLOCKED_HW:capture_error"

# ---------------------------------------------------------------------------
# Real-device inspection (read-only). Never opens a stream.
# ---------------------------------------------------------------------------
REAL_STATUS="BLOCKED_HW:no_device"
REAL_DETAIL="device node $DEVICE does not exist"
DEVICE_IDENTITY="unknown"
FORMATS=""

if [[ -c "$DEVICE" ]]; then
    REAL_DETAIL="device node present"
    if [[ -r "$DEVICE" ]]; then
        if command -v v4l2-ctl >/dev/null 2>&1; then
            DEVICE_IDENTITY="$(v4l2-ctl -d "$DEVICE" --info 2>/dev/null | head -20 || echo "v4l2-ctl info unavailable")"
            FORMATS="$(v4l2-ctl -d "$DEVICE" --list-formats-ext 2>/dev/null || echo "format enumeration unavailable")"
        else
            DEVICE_IDENTITY="v4l2-ctl not installed"
        fi
        if [[ -n "$FORMATS" ]] && grep -qi "MJPG" <<<"$FORMATS" \
           && grep -q "${WIDTH}x${HEIGHT}" <<<"$FORMATS" \
           && grep -q "(${FPS}." <<<"$FORMATS"; then
            REAL_STATUS="READY_FOR_HW"
            REAL_DETAIL="device present, readable, MJPG ${WIDTH}x${HEIGHT}@${FPS} advertised"
        else
            REAL_STATUS="BLOCKED_HW:unsupported_format"
            REAL_DETAIL="device present but MJPG ${WIDTH}x${HEIGHT}@${FPS} not advertised (or formats unavailable)"
        fi
    else
        REAL_STATUS="BLOCKED_HW:no_permission"
        REAL_DETAIL="device node present but not readable by current user"
    fi
fi

echo "[F] real_device_check status=$REAL_STATUS detail=$REAL_DETAIL"

python3 - "$SUMMARY" "$SCEN_LOG" "$DEVICE" "$WIDTH" "$HEIGHT" "$FPS" \
          "$REAL_STATUS" "$REAL_DETAIL" "$DEVICE_IDENTITY" "$FORMATS" "$FAILURES" "$DRY_RUN" <<'PY'
import json, subprocess, sys, datetime, hashlib
from pathlib import Path

(summary, scen_log, device, w, h, fps,
 real_status, real_detail, identity, formats, failures, dry_run) = sys.argv[1:13]

scenarios = [json.loads(l) for l in Path(scen_log).read_text(encoding="utf-8").splitlines() if l.strip()]
try:
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
except Exception:
    git_commit, git_dirty = "unknown", None

doc = {
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "git_commit": git_commit,
    "git_dirty": git_dirty,
    "stage": "offline_preparation",
    "dry_run": dry_run == "1",
    "requested": {"device": device, "width": int(w), "height": int(h), "fps": int(fps),
                  "fourcc": "MJPG"},
    "offline_scenarios": scenarios,
    "offline_scenarios_total": len(scenarios),
    "offline_scenarios_as_specified": sum(1 for s in scenarios if s["as_specified"]),
    "offline_scenario_failures": int(failures),
    "real_device_check": {
        "status": real_status,
        "detail": real_detail,
        "device_identity": identity,
        "advertised_formats": formats,
        "note": "read-only inspection; no stream was opened, no controls changed, no privileges elevated",
    },
    "hardware_blocked": real_status.startswith("BLOCKED_HW"),
    "synthetic_fallback_used": False,
    "acceptance_thresholds_for_real_hardware": {
        "capture_only_60s": "input mean >= 59 FPS",
        "full_pipeline_5m": "full-chain mean >= 30 FPS, complete seconds >= 30 FPS ratio >= 95%",
        "note": "real-hardware long tests are a separate exclusive batch and cannot be replaced by playback",
    },
}
Path(summary).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[F] summary -> {summary}")
print(f"[F] offline scenarios as specified: {doc['offline_scenarios_as_specified']}/{doc['offline_scenarios_total']}")
print(f"[F] real device: {real_status}")
PY

if [[ "$FAILURES" -ne 0 ]]; then
    echo "[F] FAIL: $FAILURES offline scenario(s) did not return the expected status" >&2
    exit 2
fi
echo "[F] PASS: all six offline scenarios returned the specified status"
exit 0
