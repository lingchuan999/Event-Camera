#!/usr/bin/env python3
"""Phase 5.1-A4-R3: 15 s C922 dual-channel signal check (consent-gated).

This script prepares and, only after explicit user consent, runs the 15 second
stereo capture check on the Jetson host where the C922 Pro is attached.

Safety / privacy rules:
  * ``--dry-run`` performs read-only device inspection and never opens a stream.
  * Real capture requires ``--consent-capture``. Without it the script exits 2.
  * PCM lives in memory only: it is analysed in-process and never written to
    disk, logs or the repository. Only aggregate statistics are saved.
  * No exposure/gain/focus controls are changed, no services are touched.

Usage (on the Jetson host):
  python3 tools/phase5_1_a4_r3_audio_signal_check.py --dry-run
  python3 tools/phase5_1_a4_r3_audio_signal_check.py --consent-capture \
      --out results/phase5_1_a4_r3/device/c922_audio_15s.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DEFAULT_DEVICE = "hw:Webcam,0"
DEFAULT_SECONDS = 15
DEFAULT_RATE = 32000
DEFAULT_CHANNELS = 2
DEFAULT_OUT = "results/phase5_1_a4_r3/device/c922_audio_15s.json"

# Verdict thresholds. They describe "signal present and usable", not audio
# classification accuracy. All are recorded in the output for transparency.
THRESHOLDS = {
    "duration_tolerance_s": 0.15,
    "max_lost_frame_ratio": 0.005,
    "min_channel_rms_dbfs": -50.0,
    "min_channel_peak_dbfs": -30.0,
    "max_clipping_ratio": 0.005,
    "silent_second_dbfs": -70.0,
    "max_silent_seconds": 3,
}


def _run(cmd: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"{cmd[0]} not installed"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def _dbfs(value: float) -> float:
    return round(20.0 * math.log10(max(value, 1e-6)), 2)


def inspect_devices() -> dict:
    """Read-only inspection of the C922 video/audio interfaces."""
    info: dict = {
        "device_node": "/dev/video0",
        "video0_exists": Path("/dev/video0").exists(),
        "video1_exists": Path("/dev/video1").exists(),
        "arecord": shutil.which("arecord") or "",
        "v4l2_ctl": shutil.which("v4l2-ctl") or "",
        "pactl": shutil.which("pactl") or "",
        "asound_cards": "",
        "pulse_sources": "",
        "v4l2_devices": "",
        "c922_audio_interface": False,
    }
    if info["arecord"]:
        _, out, _ = _run(["arecord", "-l"])
        info["asound_cards"] = out
    if info["pactl"]:
        _, out, _ = _run(["pactl", "list", "short", "sources"])
        info["pulse_sources"] = "\n".join(
            line for line in out.splitlines() if "C922" in line or line.startswith("alsa_input"))
    if info["v4l2_ctl"]:
        _, out, _ = _run(["v4l2-ctl", "--list-devices"])
        info["v4l2_devices"] = out
    stream0 = Path("/proc/asound/Webcam/stream0")
    if stream0.is_file():
        try:
            text = stream0.read_text(encoding="utf-8", errors="replace")
            info["asound_stream0_present"] = True
            info["c922_audio_interface"] = "C922 Pro Stream Webcam" in text
            info["asound_stream0_excerpt"] = "\n".join(
                line.strip() for line in text.splitlines()
                if any(k in line for k in ("C922", "Momentary", "Rates", "Channels",
                                           "Format", "Endpoint", "Interface")))
        except OSError as exc:
            info["asound_stream0_error"] = str(exc)
    else:
        info["asound_stream0_present"] = False
    return info


def capture_raw(device: str, rate: int, channels: int, seconds: float
                ) -> tuple[bytes, str, float, str]:
    """Run arecord to stdout as raw s16le. PCM stays in memory."""
    cmd = [
        "arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(rate),
        "-c", str(channels), "-t", "raw", "-d", str(int(seconds)),
    ]
    start = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, timeout=seconds + 15.0)
    elapsed = time.monotonic() - start
    err = res.stderr.decode("utf-8", errors="replace")
    return res.stdout, err, elapsed, " ".join(cmd)


def analyse(raw: bytes, rate: int, channels: int, seconds: float,
            stderr_text: str) -> dict:
    frame_bytes = 2 * channels
    n_frames = len(raw) // frame_bytes
    usable = raw[: n_frames * frame_bytes]
    samples = np.frombuffer(usable, dtype="<i2").astype(np.float64)
    if n_frames and channels > 1:
        samples = samples.reshape(-1, channels)
    else:
        samples = samples.reshape(-1, 1)
    expected_frames = int(round(rate * seconds))
    duration_s = n_frames / float(rate) if rate else 0.0
    per_channel = []
    for ch in range(channels):
        col = samples[:, ch] if ch < samples.shape[1] else np.zeros(n_frames)
        abs_col = np.abs(col)
        rms = float(np.sqrt(np.mean(col * col))) / 32768.0 if n_frames else 0.0
        peak = float(np.max(abs_col)) / 32768.0 if n_frames else 0.0
        clip_count = int(np.sum(abs_col >= 32767))
        per_channel.append({
            "channel": "left" if ch == 0 else "right" if ch == 1 else f"ch{ch}",
            "rms_linear": round(rms, 6),
            "rms_dbfs": _dbfs(rms),
            "energy_mean_square_dbfs": _dbfs(rms * rms),
            "peak_linear": round(peak, 6),
            "peak_dbfs": _dbfs(peak),
            "clipping_samples": clip_count,
            "clipping_ratio": round(clip_count / n_frames, 6) if n_frames else 0.0,
            "dc_offset": round(float(np.mean(col)) / 32768.0, 6) if n_frames else 0.0,
            "zero_samples": int(np.sum(col == 0)),
        })
    second_rms: list[float] = []
    if n_frames:
        for sec in range(int(math.ceil(duration_s))):
            seg = samples[sec * rate:(sec + 1) * rate]
            if seg.size == 0:
                second_rms.append(-120.0)
                continue
            energy = float(np.mean((seg / 32768.0) ** 2))
            second_rms.append(_dbfs(math.sqrt(energy)))
    silent_seconds = sum(1 for v in second_rms
                         if v < THRESHOLDS["silent_second_dbfs"])
    lost_frames = max(0, expected_frames - n_frames)
    overruns = stderr_text.lower().count("overrun")
    channels_identical = False
    if channels == 2 and n_frames:
        channels_identical = bool(np.array_equal(samples[:, 0], samples[:, 1]))
    return {
        "frames": n_frames,
        "expected_frames": expected_frames,
        "duration_s": round(duration_s, 3),
        "lost_frames": lost_frames,
        "lost_frame_ratio": round(lost_frames / expected_frames, 6) if expected_frames else 0.0,
        "arecord_overrun_count": overruns,
        "arecord_stderr_nonempty": bool(stderr_text.strip()),
        "arecord_stderr_excerpt": stderr_text.strip()[:400],
        "per_channel": per_channel,
        "second_rms_dbfs": second_rms,
        "silent_seconds": silent_seconds,
        "channels_identical": channels_identical,
        "stereo_distinct": (not channels_identical) if channels == 2 else None,
    }


def verdict(analysis: dict, rate: int, channels: int, seconds: float,
            rc: int) -> tuple[str, list[str], dict]:
    reasons: list[str] = []
    gates: dict = {}
    if rc != 0:
        reasons.append(f"arecord_exit={rc}")
    gates["device_opened"] = rc == 0
    gates["channels"] = channels == 2 and len(analysis["per_channel"]) == 2
    if not gates["channels"]:
        reasons.append("stereo_2ch_required")
    dur_ok = abs(analysis["duration_s"] - seconds) <= THRESHOLDS["duration_tolerance_s"]
    gates["duration"] = dur_ok
    if not dur_ok:
        reasons.append(
            f"duration {analysis['duration_s']}s vs {seconds}s")
    lost_ok = analysis["lost_frame_ratio"] <= THRESHOLDS["max_lost_frame_ratio"]
    gates["no_lost_frames"] = lost_ok
    if not lost_ok:
        reasons.append(f"lost_frames={analysis['lost_frames']}")
    xrun_ok = analysis["arecord_overrun_count"] == 0
    gates["no_overrun"] = xrun_ok
    if not xrun_ok:
        reasons.append(f"overruns={analysis['arecord_overrun_count']}")
    signal_ok = True
    clip_ok = True
    for ch in analysis["per_channel"]:
        if ch["rms_dbfs"] < THRESHOLDS["min_channel_rms_dbfs"]:
            signal_ok = False
            reasons.append(f"{ch['channel']}_rms_too_low={ch['rms_dbfs']}dBFS")
        if ch["peak_dbfs"] < THRESHOLDS["min_channel_peak_dbfs"]:
            signal_ok = False
            reasons.append(f"{ch['channel']}_peak_too_low={ch['peak_dbfs']}dBFS")
        if ch["clipping_ratio"] > THRESHOLDS["max_clipping_ratio"]:
            clip_ok = False
            reasons.append(f"{ch['channel']}_clipping_ratio={ch['clipping_ratio']}")
    gates["valid_signal_both_channels"] = signal_ok
    gates["no_sustained_clipping"] = clip_ok
    silence_ok = analysis["silent_seconds"] <= THRESHOLDS["max_silent_seconds"]
    gates["not_mostly_silent"] = silence_ok
    if not silence_ok:
        reasons.append(f"silent_seconds={analysis['silent_seconds']}")
    status = "PASS" if not reasons else "FAIL"
    return status, reasons, gates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="read-only inspection; no capture")
    ap.add_argument("--consent-capture", action="store_true",
                    help="explicit user consent to open the C922 audio interface")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    ap.add_argument("--sample-rate", type=int, default=DEFAULT_RATE)
    ap.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.dry_run and not args.consent_capture:
        print("REFUSED: real capture needs explicit user consent; pass "
              "--consent-capture (or use --dry-run).", file=sys.stderr)
        return 2

    info = inspect_devices()
    out_path = Path(args.out)
    if args.dry_run:
        ready = bool(info["video0_exists"] and info["arecord"]
                     and info["c922_audio_interface"])
        doc = {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "phase": "5.1-A4-R3",
            "check": "c922_audio_15s",
            "status": "DRY_RUN",
            "would_capture": not args.consent_capture,
            "ready_for_capture": ready,
            "requested": {"device": args.device, "seconds": args.seconds,
                          "sample_rate": args.sample_rate, "channels": args.channels},
            "device_inspection": info,
            "thresholds": THRESHOLDS,
            "note": "no stream was opened; raw PCM is never written to disk",
        }
        print(json.dumps({"status": "DRY_RUN", "ready_for_capture": ready,
                          "device": args.device, "seconds": args.seconds,
                          "sample_rate": args.sample_rate,
                          "channels": args.channels}, ensure_ascii=False))
        if args.out:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
        return 0 if ready else 3

    raw, err, elapsed, cmd = capture_raw(
        args.device, args.sample_rate, args.channels, args.seconds)
    analysis = analyse(raw, args.sample_rate, args.channels, args.seconds, err)
    status, reasons, gates = verdict(
        analysis, args.sample_rate, args.channels, args.seconds, 0 if raw else 1)
    doc = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "phase": "5.1-A4-R3",
        "check": "c922_audio_15s",
        "status": status,
        "reasons": reasons,
        "gates": gates,
        "requested": {"device": args.device, "seconds": args.seconds,
                      "sample_rate": args.sample_rate, "channels": args.channels},
        "command": cmd,
        "wall_elapsed_s": round(elapsed, 3),
        "analysis": analysis,
        "thresholds": THRESHOLDS,
        "device_inspection": {k: v for k, v in info.items()
                              if k in ("video0_exists", "c922_audio_interface",
                                       "asound_cards", "pulse_sources")},
        "raw_pcm_persisted": False,
        "note": ("Signal check only; acoustic classification is accepted separately "
                 "and is not scored here."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "status": status,
        "reasons": reasons,
        "samplerate": args.sample_rate,
        "frames": analysis["frames"],
        "duration_s": analysis["duration_s"],
        "channels": [{"ch": c["channel"], "rms_dbfs": c["rms_dbfs"],
                      "peak_dbfs": c["peak_dbfs"],
                      "clipping_samples": c["clipping_samples"]}
                     for c in analysis["per_channel"]],
        "lost_frames": analysis["lost_frames"],
        "overruns": analysis["arecord_overrun_count"],
        "out": str(out_path),
    }, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
