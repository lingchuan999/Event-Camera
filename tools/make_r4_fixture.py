#!/usr/bin/env python3
"""Generate synthetic H.264 fixtures for Phase 5.0-R4.

Modes:
  main    numbered 1280x720@25 frames with: four distinct corner markers, centre
          target, left/right moving blocks, fixed high-frequency stripe patches
          (detail test ROI), frame number `Fdddddd` at (80,40) scale 12 and
          timecode `THH:MM:SS.mmm` at (80,160) scale 8. Loops after --frames.
  detail  fixed 720p detail test pattern: same stripe patches and info panel,
          no moving blocks (used for B2 detail retention metric).
  static  visually static scene (markers, target, stripes) plus a subtle
          deterministic per-frame noise field so real encoder output keeps
          changing bytes for a legally static camera scene.

The generator writes raw RGB frames to GStreamer x264enc (ultrafast, zerolatency,
no B-frames) and saves Annex-B H.264 for tools/mock_rtsp_source.py. Run on the
Jetson where GStreamer x264enc is installed.

Usage:
  python3 tools/make_r4_fixture.py --mode main --out /tmp/fixture.h264 --frames 750
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time

FONT = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
}

# Frozen geometry shared by generator, quality tool and verifier.
INFO_PANEL = (64, 24, 676, 220)       # x, y, w, h white panel
FRAME_TEXT = (80, 40, 12, "F%06d")     # x, y, scale, pattern
TIME_TEXT = (80, 160, 8)               # x, y, scale
CORNERS = {                            # name -> (x, y, rgb)
    "tl": (12, 12, (220, 40, 40)),
    "tr": (1232, 12, (40, 200, 60)),
    "bl": (12, 672, (40, 70, 220)),
    "br": (1232, 672, (235, 220, 40)),
}
CORNER_SIZE = 36
CENTER = (640, 360)
# Stripe patches: (x, y, w, h, period, phase_quarter)
STRIPE_PATCHES = (
    (270, 500, 190, 150, 6, 0),
    (500, 500, 190, 150, 8, 1),
    (730, 500, 190, 150, 12, 2),
    (960, 500, 190, 150, 16, 3),
)
STRIPE_MARGIN = 4

W_DEFAULT = 1280
H_DEFAULT = 720


def fill_rect(buf: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
              color: tuple[int, int, int]):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return
    row = bytes(color) * (x1 - x0)
    for yy in range(y0, y1):
        start = (yy * w + x0) * 3
        buf[start:start + len(row)] = row


def draw_text(buf: bytearray, w: int, h: int, x: int, y: int, text: str,
              scale: int, color: tuple[int, int, int]):
    for ci, ch in enumerate(text):
        glyph = FONT.get(ch)
        if glyph is None:
            continue
        gx = x + ci * 6 * scale
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit == "1":
                    fill_rect(buf, w, h, gx + col * scale, y + row * scale,
                              scale, scale, color)


def draw_circle(buf: bytearray, w: int, h: int, cx: int, cy: int, radius: int,
                color: tuple[int, int, int]):
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        yy = cy + dy
        if yy < 0 or yy >= h:
            continue
        dx = int(math.isqrt(max(0, r2 - dy * dy)))
        x0, x1 = max(0, cx - dx), min(w, cx + dx + 1)
        if x1 > x0:
            row = bytes(color) * (x1 - x0)
            start = (yy * w + x0) * 3
            buf[start:start + len(row)] = row


def expected_timecode(frame_idx: int, fps: int = 25) -> str:
    sec, ms = divmod(frame_idx * 1000 // fps, 1000)
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    return "T%02d:%02d:%02d.%03d" % (hh, mm, ss, ms)


def _background(buf: bytearray, w: int, h: int):
    # Static dark gradient background (cheap: build row by row)
    for yy in range(h):
        g = 26 + (yy * 18) // max(1, h)
        row = bytes((18, g, g + 18)) * w
        buf[yy * w * 3:(yy + 1) * w * 3] = row


def _draw_markers(buf: bytearray, w: int, h: int):
    for name, (x, y, rgb) in CORNERS.items():
        fill_rect(buf, w, h, x, y, CORNER_SIZE, CORNER_SIZE, rgb)
        inner = rgb if name in ("tl", "br") else (245, 245, 245)
        fill_rect(buf, w, h, x + 10, y + 10, CORNER_SIZE - 20, CORNER_SIZE - 20, inner)


def _draw_target(buf: bytearray, w: int, h: int):
    cx, cy = CENTER
    draw_circle(buf, w, h, cx, cy, 42, (245, 245, 245))
    draw_circle(buf, w, h, cx, cy, 32, (16, 16, 16))
    draw_circle(buf, w, h, cx, cy, 20, (245, 245, 245))
    draw_circle(buf, w, h, cx, cy, 8, (200, 30, 30))


def _draw_info(buf: bytearray, w: int, h: int, fi: int, fps: int):
    px, py, pw, ph = INFO_PANEL
    fill_rect(buf, w, h, px, py, pw, ph, (245, 245, 245))
    fx, fy, fscale, _ = FRAME_TEXT
    draw_text(buf, w, h, fx, fy, "F%06d" % (fi % 1000000), fscale, (10, 10, 10))
    tx, ty, tscale = TIME_TEXT
    draw_text(buf, w, h, tx, ty, expected_timecode(fi, fps), tscale, (10, 10, 10))


def _draw_stripes(buf: bytearray, w: int, h: int):
    """Fixed high-contrast stripes with four different phases (detail ROI)."""
    for (x, y, rw, rh, period, phase_q) in STRIPE_PATCHES:
        # white card background with thin dark border so ROI is unambiguous
        fill_rect(buf, w, h, x - STRIPE_MARGIN, y - STRIPE_MARGIN,
                  rw + 2 * STRIPE_MARGIN, rh + 2 * STRIPE_MARGIN, (250, 250, 250))
        half = period // 2
        phase = (period * phase_q) // 4
        for col in range(rw):
            c = (col + phase) % period
            v = 12 if c < half else 242
            row = bytes((v, v, v)) * rh
            for yy in range(rh):
                start = ((y + yy) * w + (x + col)) * 3
                buf[start:start + 3] = bytes((v, v, v))


def _draw_motion(buf: bytearray, w: int, h: int, fi: int):
    # Left magenta block moves vertically; right cyan block moves in both axes.
    lx, ly = 96, 290 + (fi * 7) % 240
    fill_rect(buf, w, h, lx, ly, 52, 52, (210, 40, 210))
    rx, ry = 1120 - (fi * 11) % 120, 300 + (fi * 5) % 200
    fill_rect(buf, w, h, rx, ry, 52, 52, (30, 200, 220))


def _add_static_noise(buf: bytearray, w: int, h: int, fi: int, amplitude: int = 9):
    """Subtle deterministic full-frame noise: static scene, changing bytes."""
    state = (0x9E3779B1 ^ (fi * 0x85EBCA6B)) & 0xFFFFFFFF
    stride = 3 * 97  # coarse pseudo-sample; keeps generation fast
    n = len(buf)
    pos = 0
    while pos < n:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        delta = ((state >> 16) % (2 * amplitude + 1)) - amplitude
        v = buf[pos] + delta
        buf[pos] = 0 if v < 0 else (255 if v > 255 else v)
        pos += stride


def make_frame(mode: str, w: int, h: int, fi: int, fps: int = 25) -> bytearray:
    buf = bytearray(w * h * 3)
    _background(buf, w, h)
    if w == W_DEFAULT and h == H_DEFAULT:
        _draw_markers(buf, w, h)
        if mode != "static":
            _draw_target(buf, w, h)
        _draw_stripes(buf, w, h)
        if mode == "main":
            _draw_motion(buf, w, h, fi)
        _draw_info(buf, w, h, fi, fps)
        if mode == "static":
            _add_static_noise(buf, w, h, fi, amplitude=10)
    else:
        _draw_info(buf, w, h, fi, fps)
    return buf


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate R4 H.264 fixture")
    ap.add_argument("--mode", choices=["main", "detail", "static"], default="main")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--width", type=int, default=W_DEFAULT)
    ap.add_argument("--height", type=int, default=H_DEFAULT)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--bitrate", type=int, default=2500)
    args = ap.parse_args()
    frames = args.frames
    if frames is None:
        frames = {"main": 750, "detail": 60, "static": 60}[args.mode]

    cmd = [
        "gst-launch-1.0", "-q", "-e",
        "fdsrc", "fd=0", "!",
        "rawvideoparse", f"width={args.width}", f"height={args.height}",
        "format=rgb", f"framerate={args.fps}/1", "!",
        "videoconvert", "!",
        "video/x-raw,format=I420", "!",
        "x264enc", "tune=zerolatency", "speed-preset=ultrafast",
        "key-int-max=%d" % args.fps, "bitrate=%d" % args.bitrate,
        "bframes=0", "!",
        "h264parse", "config-interval=-1", "!",
        "video/x-h264,stream-format=byte-stream,alignment=au", "!",
        "filesink", f"location={args.out}",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    n = 0
    for fi in range(frames):
        frame = make_frame(args.mode, args.width, args.height, fi, args.fps)
        try:
            proc.stdin.write(frame)
        except BrokenPipeError:
            break
        n += 1
        if (fi + 1) % 100 == 0:
            print(f"{args.mode}: generated {fi + 1}/{frames} frames "
                  f"({time.time() - t0:.1f}s)", flush=True)
    try:
        proc.stdin.close()
    except Exception:
        pass
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    print(f"mode={args.mode} frames_piped={n} rc={rc} elapsed={time.time() - t0:.1f}s out={args.out}")
    if rc != 0:
        print(err[-2000:], file=sys.stderr)
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
