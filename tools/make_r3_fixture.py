#!/usr/bin/env python3
"""Generate a synthetic H.264 RTSP fixture with a visible frame number and timecode.

Each frame (default 1280x720 @ 25 fps) carries a large human/machine-readable
`Fdddddd` frame index and a `THH:MM:SS.mmm` timecode derived from frame index / fps,
plus a moving marker bar so consecutive frames are visually distinct. The script pipes
raw RGB frames to GStreamer x264enc and writes an Annex-B .h264 stream for
tools/mock_rtsp_source.py. Run where GStreamer x264enc is available (e.g. Jetson).

Usage:
  python3 tools/make_r3_fixture.py --out /tmp/r3_fixture.h264 --frames 150
"""
from __future__ import annotations

import argparse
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


def fill_rect(buf: bytearray, w: int, x: int, y: int, rw: int, rh: int, color: bytes):
    row = color * rw
    for ry in range(rh):
        start = ((y + ry) * w + x) * 3
        buf[start:start + rw * 3] = row


def draw_text(buf: bytearray, w: int, x: int, y: int, text: str, scale: int,
              color: bytes):
    for ci, ch in enumerate(text):
        glyph = FONT.get(ch)
        if glyph is None:
            continue
        gx = x + ci * 6 * scale
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit == "1":
                    fill_rect(buf, w, gx + col * scale, y + row * scale,
                              scale, scale, color)


def make_frame(w: int, h: int, fi: int, fps: int) -> bytearray:
    # dark blue/grey background with a slow colour shift so frames differ in bytes
    r = 18 + (fi * 7) % 30
    g = 24 + (fi * 5) % 30
    b = 34 + (fi * 3) % 40
    buf = bytearray(bytes((r, g, b)) * (w * h))
    # moving marker bar (position unique per frame modulo width)
    bar_x = (fi * 37) % max(1, w - 24)
    fill_rect(buf, w, bar_x, 0, 16, h, bytes((210, 60, 60)))
    # white info panel. The vision backend halves the 1280x720 input into a
    # 640x360 preview (side-by-side with the event view), so positions/scales are
    # fixed at full resolution and remain readable after the exact 0.5 downsample:
    #   frame number: "Fdddddd" scale 12 at (48, 40)  -> preview scale 6 at (24,20)
    #   timecode:     "THH:MM:SS.mmm" scale 8 at (48,170) -> preview scale 4 at (24,85)
    panel_x, panel_y, panel_w, panel_h = 24, 24, min(900, w - 48), 360
    fill_rect(buf, w, panel_x, panel_y, panel_w, panel_h, bytes((245, 245, 245)))
    black = bytes((10, 10, 10))
    draw_text(buf, w, 48, 40, "F%06d" % (fi % 1000000), 12, black)
    sec, ms = divmod(fi * 1000 // fps, 1000)
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    tc = "T%02d:%02d:%02d.%03d" % (hh, mm, ss, ms)
    draw_text(buf, w, 48, 170, tc, 8, black)
    return buf


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate numbered synthetic H.264 fixture")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--bitrate", type=int, default=2000)
    args = ap.parse_args()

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
    for fi in range(args.frames):
        frame = make_frame(args.width, args.height, fi, args.fps)
        try:
            proc.stdin.write(frame)
        except BrokenPipeError:
            break
        n += 1
        if (fi + 1) % 50 == 0:
            print(f"generated {fi + 1}/{args.frames} frames", flush=True)
    try:
        proc.stdin.close()
    except Exception:
        pass
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    print(f"frames_piped={n} rc={rc} elapsed={time.time() - t0:.1f}s out={args.out}")
    if rc != 0:
        print(err[-2000:], file=sys.stderr)
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
