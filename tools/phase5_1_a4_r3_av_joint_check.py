#!/usr/bin/env python3
"""Phase 5.1-A4-R3: 120 s C922 audio+video joint capture check (consent-gated).

Measures the capture layer only (audio classification is accepted separately):

  * effective video frame rate, per-second fps, long frame gaps / drops
  * audio chunks, gap events, overruns, effective sample clock
  * audio/video synchronisation skew (same monotonic clock)
  * process RSS and system available memory
  * stream drop / recovery is only measured when a drop actually happens; a
    physical unplug is a separate, explicitly agreed step and otherwise stays
    BLOCKED.

Safety / privacy rules:
  * ``--dry-run`` inspects devices read-only and never opens a stream.
  * Real capture requires ``--consent-capture``.
  * No frames or audio are written to disk; only aggregate JSON metrics.
  * No camera controls, services or network settings are changed.

Usage (on the Jetson host):
  python3 tools/phase5_1_a4_r3_av_joint_check.py --dry-run
  python3 tools/phase5_1_a4_r3_av_joint_check.py --consent-capture \
      --out results/phase5_1_a4_r3/device/c922_av_joint_120s.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_DEVICE = "/dev/video0"
DEFAULT_AUDIO_DEVICE = "hw:Webcam,0"
DEFAULT_SECONDS = 120
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 60
DEFAULT_RATE = 32000
DEFAULT_CHANNELS = 2
DEFAULT_OUT = "results/phase5_1_a4_r3/device/c922_av_joint_120s.json"

THRESHOLDS = {
    "min_effective_fps_ratio": 0.95,
    "max_frame_gap_s": 0.20,
    "max_long_frame_gaps": 0,
    "max_audio_gap_ms_total": 50.0,
    "max_audio_shortfall_ratio": 0.005,
    "max_overruns": 0,
    "max_sync_skew_ms": 150.0,
    "duration_tolerance_s": 0.5,
}


def _run(cmd: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"{cmd[0]} not installed"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def _meminfo_mb() -> tuple[float | None, float | None]:
    rss = avail = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    return rss, avail


def inspect_devices() -> dict:
    info = {
        "video_device_exists": Path(DEFAULT_DEVICE).exists(),
        "video1_exists": Path("/dev/video1").exists(),
        "arecord": shutil.which("arecord") or "",
        "v4l2_ctl": shutil.which("v4l2-ctl") or "",
        "cv2": "",
        "formats_excerpt": "",
        "asound_cards": "",
        "c922_audio_interface": False,
        "mem_available_mb": _meminfo_mb()[1],
    }
    try:
        import cv2  # noqa: F401
        info["cv2"] = getattr(cv2, "__version__", "ok")
    except Exception as exc:  # noqa: BLE001
        info["cv2_error"] = f"{type(exc).__name__}: {exc}"
    if info["v4l2_ctl"]:
        _, out, _ = _run(["v4l2-ctl", "-d", DEFAULT_DEVICE, "--list-formats-ext"])
        lines = out.splitlines()
        keep: list[str] = []
        capture = False
        for line in lines:
            if "MJPG" in line:
                capture = True
            if capture:
                keep.append(line.strip())
            if capture and len(keep) > 18:
                break
        info["formats_excerpt"] = "\n".join(keep)
    if info["arecord"]:
        _, out, _ = _run(["arecord", "-l"])
        info["asound_cards"] = out
    stream0 = Path("/proc/asound/Webcam/stream0")
    if stream0.is_file():
        try:
            info["c922_audio_interface"] = (
                "C922 Pro Stream Webcam" in stream0.read_text(
                    encoding="utf-8", errors="replace"))
        except OSError:
            pass
    return info


class VideoReader(threading.Thread):
    def __init__(self, device: str, width: int, height: int, fps: int,
                 stop: threading.Event, t0: float):
        super().__init__(daemon=True)
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.stop, self.t0 = stop, t0
        self.frame_times: list[float] = []
        self.fail_times: list[float] = []
        self.recoveries: list[dict] = []
        self.negotiated: dict = {}
        self.open_error = ""
        self.released = False

    def run(self) -> None:
        try:
            import cv2
        except Exception as exc:  # noqa: BLE001
            self.open_error = f"cv2 import failed: {exc}"
            return
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.open_error = "VideoCapture open failed"
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.negotiated = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps_prop": round(float(cap.get(cv2.CAP_PROP_FPS)), 2),
            "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
        }
        pending_fail_start: float | None = None
        last_ok_ts: float | None = None
        try:
            while not self.stop.is_set():
                ok, frame = cap.read()
                now = time.monotonic() - self.t0
                if not ok or frame is None:
                    self.fail_times.append(now)
                    if pending_fail_start is None:
                        pending_fail_start = now
                    time.sleep(0.02)
                    continue
                ts = now
                if pending_fail_start is not None:
                    self.recoveries.append({
                        "fail_start_ms": round(pending_fail_start * 1000.0, 1),
                        "recovered_ms": round(ts * 1000.0, 1),
                        "recovery_ms": round((ts - pending_fail_start) * 1000.0, 1),
                    })
                    pending_fail_start = None
                self.frame_times.append(ts)
                last_ok_ts = ts
        finally:
            cap.release()
            self.released = True
            # expose whether frames stopped before stop request
            self.last_ok_ts = last_ok_ts


class AudioReader(threading.Thread):
    def __init__(self, device: str, rate: int, channels: int,
                 stop: threading.Event, t0: float):
        super().__init__(daemon=True)
        self.device, self.rate, self.channels = device, rate, channels
        self.stop, self.t0 = stop, t0
        self.chunk_times: list[float] = []
        self.chunk_bytes: list[int] = []
        self.total_bytes = 0
        self.stderr_text = ""
        self.exit_code: int | None = None
        self.error = ""
        self.chunk_duration_s = 0.2
        self._stderr_file = tempfile.TemporaryFile()

    def run(self) -> None:
        cmd = [
            "arecord", "-q", "-D", self.device, "-f", "S16_LE",
            "-r", str(self.rate), "-c", str(self.channels), "-t", "raw",
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=self._stderr_file)
        except Exception as exc:  # noqa: BLE001
            self.error = f"arecord start failed: {exc}"
            return
        frame_bytes = 2 * self.channels
        chunk = int(round(self.rate * self.chunk_duration_s)) * frame_bytes
        try:
            while not self.stop.is_set():
                data = proc.stdout.read(chunk)
                now = time.monotonic() - self.t0
                if not data:
                    break
                self.chunk_times.append(now)
                self.chunk_bytes.append(len(data))
                self.total_bytes += len(data)
        finally:
            proc.terminate()
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.exit_code = proc.returncode
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._stderr_file.seek(0)
                self.stderr_text = self._stderr_file.read().decode(
                    "utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
            self._stderr_file.close()


def _gap_stats(times: list[float], expected_step: float, gap_factor: float = 1.5
               ) -> tuple[list[float], list[float]]:
    if len(times) < 2:
        return [], []
    dts = [b - a for a, b in zip(times, times[1:])]
    gaps = [dt for dt in dts if dt > expected_step * gap_factor]
    return dts, gaps


def analyse_joint(video: VideoReader, audio: AudioReader, wall_s: float,
                  stop_ts: float, requested_fps: int, rate: int, channels: int,
                  seconds: float, mem_samples: list[dict]) -> dict:
    # ---------------- video
    vtimes = video.frame_times
    v_span = (vtimes[-1] - vtimes[0]) if len(vtimes) >= 2 else 0.0
    v_effective_fps = (len(vtimes) / v_span) if v_span > 0 else 0.0
    v_dts, v_gaps = _gap_stats(vtimes, 1.0 / max(1, requested_fps), 4.0)
    v_second_fps: list[int] = []
    if vtimes:
        buckets: dict[int, int] = {}
        for ts in vtimes:
            buckets[int(ts)] = buckets.get(int(ts), 0) + 1
        total_seconds = int(math.floor(vtimes[-1])) + 1
        for sec in range(total_seconds):
            v_second_fps.append(buckets.get(sec, 0))
    est_dropped = 0
    for dt in v_dts:
        if dt > 1.5 / max(1, requested_fps):
            est_dropped += max(0, int(round(dt * requested_fps)) - 1)
    video_metrics = {
        "opened": not video.open_error,
        "open_error": video.open_error,
        "negotiated": video.negotiated,
        "frames": len(vtimes),
        "span_s": round(v_span, 3),
        "effective_fps": round(v_effective_fps, 2),
        "requested_fps": requested_fps,
        "frame_interval_ms_median": round(statistics.median(v_dts) * 1000.0, 2) if v_dts else None,
        "frame_interval_ms_p95": (round(sorted(v_dts)[int(math.ceil(0.95 * len(v_dts))) - 1] * 1000.0, 2)
                                  if v_dts else None),
        "frame_interval_ms_max": round(max(v_dts) * 1000.0, 2) if v_dts else None,
        "long_gap_events": len(v_gaps),
        "long_gap_ms_total": round(sum(v_gaps) * 1000.0, 1),
        "estimated_dropped_frames": est_dropped,
        "read_failures": len(video.fail_times),
        "recovery_events": list(video.recoveries),
        "per_second_fps": v_second_fps,
        "min_per_second_fps": min(v_second_fps) if v_second_fps else 0,
    }
    # ---------------- audio
    frame_bytes = 2 * channels
    a_samples = audio.total_bytes // frame_bytes
    a_duration = a_samples / float(rate) if rate else 0.0
    a_span = (audio.chunk_times[-1] - audio.chunk_times[0]) if len(audio.chunk_times) >= 2 else 0.0
    a_dts, a_gaps = _gap_stats(audio.chunk_times, audio.chunk_duration_s, 1.0)
    # A gap is any inter-chunk arrival interval exceeding chunk duration + 250 ms.
    a_gap_events = []
    if len(audio.chunk_times) >= 2:
        prev = audio.chunk_times[0]
        for ts in audio.chunk_times[1:]:
            dt = ts - prev
            if dt > audio.chunk_duration_s + 0.25:
                a_gap_events.append(round((dt - audio.chunk_duration_s) * 1000.0, 1))
            prev = ts
    expected_samples = int(round(rate * wall_s))
    shortfall = max(0, expected_samples - a_samples)
    overruns = audio.stderr_text.lower().count("overrun")
    audio_metrics = {
        "error": audio.error,
        "exit_code": audio.exit_code,
        "sample_rate": rate,
        "channels": channels,
        "frames": a_samples,
        "duration_s": round(a_duration, 3),
        "expected_frames_wall": expected_samples,
        "shortfall_frames": shortfall,
        "shortfall_ratio": round(shortfall / expected_samples, 6) if expected_samples else 0.0,
        "effective_rate_hz": round(a_samples / wall_s, 2) if wall_s > 0 else 0.0,
        "chunks": len(audio.chunk_bytes),
        "chunk_duration_s": audio.chunk_duration_s,
        "gap_events": len(a_gap_events),
        "gap_ms_total": round(sum(a_gap_events), 1),
        "overrun_count": overruns,
        "stderr_excerpt": audio.stderr_text.strip()[:400],
        "pcm_persisted": False,
    }
    # ---------------- sync (same monotonic clock)
    audio_last = audio.chunk_times[-1] if audio.chunk_times else 0.0
    video_last = vtimes[-1] if vtimes else 0.0
    audio_first = audio.chunk_times[0] if audio.chunk_times else 0.0
    video_first = vtimes[0] if vtimes else 0.0
    sync = {
        "audio_first_ts_ms": round(audio_first * 1000.0, 1),
        "video_first_ts_ms": round(video_first * 1000.0, 1),
        "start_offset_ms": round((audio_first - video_first) * 1000.0, 1),
        "audio_last_ts_ms": round(audio_last * 1000.0, 1),
        "video_last_ts_ms": round(video_last * 1000.0, 1),
        "end_timestamp_skew_ms": round(abs(audio_last - video_last) * 1000.0, 1),
        "duration_skew_ms": round(abs(a_duration - v_span) * 1000.0, 1),
        "clock": "time.monotonic shared by both reader threads",
    }
    # ---------------- memory
    rss = [s["rss_mb"] for s in mem_samples if s.get("rss_mb") is not None]
    avail = [s["avail_mb"] for s in mem_samples if s.get("avail_mb") is not None]
    memory = {
        "samples": len(mem_samples),
        "rss_start_mb": rss[0] if rss else None,
        "rss_max_mb": max(rss) if rss else None,
        "rss_delta_mb": round(rss[-1] - rss[0], 2) if len(rss) >= 2 else None,
        "mem_available_min_mb": min(avail) if avail else None,
        "mem_available_end_mb": avail[-1] if avail else None,
        "series": mem_samples,
    }
    # ---------------- drop/recovery
    dropped = bool(video.fail_times or video.recoveries or v_gaps)
    if dropped:
        rec = {
            "status": "OBSERVED",
            "description": "video read failures or long gaps occurred during capture",
            "read_failures": len(video.fail_times),
            "long_gaps": len(v_gaps),
            "recovery_events": list(video.recoveries),
        }
    else:
        rec = {
            "status": "BLOCKED",
            "reason": ("no stream drop occurred and physical unplug/replug was not "
                       "exercised; requires a separately agreed physical step"),
            "physical_unplug_exercised": False,
        }
    return {"video": video_metrics, "audio": audio_metrics, "sync": sync,
            "memory": memory, "stream_drop_recovery": rec}


def build_gates(metrics: dict, wall_s: float, seconds: float,
                thresholds: dict) -> tuple[list[str], dict]:
    reasons: list[str] = []
    gates: dict = {}
    v, a, s = metrics["video"], metrics["audio"], metrics["sync"]
    gates["video_opened"] = bool(v["opened"])
    if not v["opened"]:
        reasons.append(f"video_open_failed:{v['open_error']}")
    fps_ratio = (v["effective_fps"] / v["requested_fps"]) if v["requested_fps"] else 0.0
    gates["effective_fps"] = fps_ratio >= thresholds["min_effective_fps_ratio"]
    if not gates["effective_fps"]:
        reasons.append(f"effective_fps={v['effective_fps']} ratio={round(fps_ratio, 3)}")
    dur_ok = abs(wall_s - seconds) <= thresholds["duration_tolerance_s"]
    gates["duration"] = dur_ok
    if not dur_ok:
        reasons.append(f"wall_duration={round(wall_s, 2)}s")
    gaps_ok = v["long_gap_events"] <= thresholds["max_long_frame_gaps"]
    gates["no_long_frame_gaps"] = gaps_ok
    if not gaps_ok:
        reasons.append(f"long_frame_gaps={v['long_gap_events']}")
    gates["audio_no_error"] = (not a["error"]) and a["exit_code"] in (0, -15, 143, None)
    if not gates["audio_no_error"]:
        reasons.append(f"audio_error exit={a['exit_code']} {a['error']}")
    stereo_ok = a["channels"] == 2
    gates["audio_stereo"] = stereo_ok
    if not stereo_ok:
        reasons.append("audio_not_stereo")
    audio_gap_ok = a["gap_ms_total"] <= thresholds["max_audio_gap_ms_total"]
    gates["audio_no_gaps"] = audio_gap_ok
    if not audio_gap_ok:
        reasons.append(f"audio_gap_ms={a['gap_ms_total']}")
    short_ok = a["shortfall_ratio"] <= thresholds["max_audio_shortfall_ratio"]
    gates["audio_frames_complete"] = short_ok
    if not short_ok:
        reasons.append(f"audio_shortfall_ratio={a['shortfall_ratio']}")
    xrun_ok = a["overrun_count"] <= thresholds["max_overruns"]
    gates["audio_no_overrun"] = xrun_ok
    if not xrun_ok:
        reasons.append(f"audio_overruns={a['overrun_count']}")
    sync_ok = (s["end_timestamp_skew_ms"] <= thresholds["max_sync_skew_ms"]
               and s["duration_skew_ms"] <= thresholds["max_sync_skew_ms"])
    gates["av_sync"] = sync_ok
    if not sync_ok:
        reasons.append(f"sync_skew_ms={s['end_timestamp_skew_ms']} "
                       f"duration_skew_ms={s['duration_skew_ms']}")
    return reasons, gates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--consent-capture", action="store_true")
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--audio-device", default=DEFAULT_AUDIO_DEVICE)
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)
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
        ready = bool(info["video_device_exists"] and info["arecord"]
                     and info["c922_audio_interface"] and info["cv2"])
        doc = {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "phase": "5.1-A4-R3",
            "check": "c922_av_joint_120s",
            "status": "DRY_RUN",
            "ready_for_capture": ready,
            "requested": {"device": args.device, "audio_device": args.audio_device,
                          "seconds": args.seconds, "width": args.width,
                          "height": args.height, "fps": args.fps,
                          "sample_rate": args.sample_rate, "channels": args.channels},
            "device_inspection": info,
            "thresholds": THRESHOLDS,
            "note": ("no stream was opened; frames/audio are never written to disk; "
                     "physical unplug is a separate consent step"),
        }
        if args.out:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
        print(json.dumps({"status": "DRY_RUN", "ready_for_capture": ready,
                          "cv2": info["cv2"], "video_device_exists": info["video_device_exists"],
                          "c922_audio_interface": info["c922_audio_interface"]},
                         ensure_ascii=False))
        return 0 if ready else 3

    if not info["video_device_exists"]:
        print(f"ERROR: video device missing: {args.device}", file=sys.stderr)
        return 3
    stop = threading.Event()
    t0 = time.monotonic()
    video = VideoReader(args.device, args.width, args.height, args.fps, stop, t0)
    audio = AudioReader(args.audio_device, args.sample_rate, args.channels, stop, t0)
    mem_samples: list[dict] = []

    def mem_sampler() -> None:
        while not stop.is_set():
            rss, avail = _meminfo_mb()
            mem_samples.append({
                "t_s": round(time.monotonic() - t0, 2),
                "rss_mb": round(rss, 2) if rss is not None else None,
                "avail_mb": round(avail, 2) if avail is not None else None,
            })
            stop.wait(1.0)

    video.start()
    audio.start()
    mem_thread = threading.Thread(target=mem_sampler, daemon=True)
    mem_thread.start()
    try:
        while time.monotonic() - t0 < args.seconds:
            time.sleep(0.1)
    finally:
        stop.set()
        stop_ts = time.monotonic() - t0
        video.join(timeout=5.0)
        audio.join(timeout=5.0)
        mem_thread.join(timeout=2.0)
    wall_s = stop_ts
    metrics = analyse_joint(video, audio, wall_s, stop_ts, args.fps,
                            args.sample_rate, args.channels, args.seconds,
                            mem_samples)
    reasons, gates = build_gates(metrics, wall_s, args.seconds, THRESHOLDS)
    status = "PASS" if not reasons else "FAIL"
    doc = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "phase": "5.1-A4-R3",
        "check": "c922_av_joint_120s",
        "status": status,
        "reasons": reasons,
        "gates": gates,
        "requested": {"device": args.device, "audio_device": args.audio_device,
                      "seconds": args.seconds, "width": args.width,
                      "height": args.height, "fps": args.fps,
                      "sample_rate": args.sample_rate, "channels": args.channels},
        "wall_elapsed_s": round(wall_s, 3),
        "metrics": metrics,
        "thresholds": THRESHOLDS,
        "media_persisted": False,
        "note": ("Capture-layer acceptance only. Audio classification is accepted "
                 "separately; physical unplug recovery is listed under "
                 "stream_drop_recovery and needs its own agreement."),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    summary = {
        "status": status, "reasons": reasons,
        "video": {k: metrics["video"][k] for k in
                  ("effective_fps", "frames", "long_gap_events", "read_failures",
                   "negotiated")},
        "audio": {k: metrics["audio"][k] for k in
                  ("frames", "duration_s", "gap_ms_total", "overrun_count",
                   "shortfall_ratio")},
        "sync": metrics["sync"],
        "memory": {k: metrics["memory"][k] for k in
                   ("rss_max_mb", "rss_delta_mb", "mem_available_min_mb")},
        "stream_drop_recovery": metrics["stream_drop_recovery"]["status"],
        "out": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
