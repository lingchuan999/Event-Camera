#!/usr/bin/env python3
"""Encode a recorded pair (.csv and .mjpg) using the actual frame timestamps."""
import argparse
import csv
from pathlib import Path
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst


def export(index, dest):
    Gst.init(None)
    with index.open() as f:
        rows = list(csv.DictReader(f))
    times = [int(row['relative_ms']) for row in rows]
    if len(rows) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Invalid or non-monotonic recording")
    pipeline = Gst.parse_launch(
        'appsrc name=source format=time block=true caps="image/jpeg,framerate=0/1" '
        '! jpegdec ! videoconvert ! video/x-raw,format=I420 '
        '! vp8enc deadline=1 target-bitrate=2200000 threads=4 '
        '! webmmux ! filesink name=dest')
    pipeline.get_by_name("dest").set_property("location", str(dest))
    app = pipeline.get_by_name("source")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        with index.with_suffix(".mjpg").open('rb') as stream:
            for i, row in enumerate(rows):
                stream.seek(int(row["offset"]))
                size = int(row["size"])
                jpg = stream.read(size)
                if len(jpg) != size:
                    raise ValueError("Truncated frame")
                buf = Gst.Buffer.new_wrapped(jpg)
                buf.pts = (times[i]-times[0])*Gst.MSECOND
                dt = times[i+1]-times[i] if i+1<len(rows) else times[i]-times[i-1]
                buf.duration = dt*Gst.MSECOND
                if app.emit("push-buffer", buf) != Gst.FlowReturn.OK:
                    raise RuntimeError("Failed to enqueue frame")
        app.emit("end-of-stream")
        msg = pipeline.get_bus().timed_pop_filtered(
            60*Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if not msg or msg.type != Gst.MessageType.EOS:
            raise RuntimeError(msg.parse_error() if msg else "Encoder timed out")
    finally:
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != '.webm':
        parser.error("Choose a new .webm output file")
    export(args.index, args.output)
