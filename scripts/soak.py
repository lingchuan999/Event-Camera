#!/usr/bin/env python3
"""Run on Jetson from the project root. Uses independent ports, files and PIDs."""
from pathlib import Path
import argparse
import json
import os
import signal
import socket
import subprocess as sp
import tempfile
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=int, default=1800)
parser.add_argument("--source", default="synth", help="synth | /dev/video0 | tcp | video.mp4")
parser.add_argument("--img-dir", default="", help="Optional image directory playback source")
parser.add_argument("--source-fps", type=float, default=30.0)
parser.add_argument("--pace", default="source", choices=["unlimited", "source"])
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--engine", default="models/yolov8n_fp16.engine")
parser.add_argument("--out-dir", default="", help="Optional fixed output directory")
args = parser.parse_args()
if args.seconds < 1:
    parser.error("Duration must be positive")
for port in (18080, 18081):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', port))


def shutdown(*_):
    raise SystemExit(130)


signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGHUP, shutdown)
out = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="event-soak-"))
out.mkdir(parents=True, exist_ok=True)
print(out, flush=True)
input_type = "img_dir_playback" if args.img_dir else ("v4l2_camera" if args.source.startswith("/dev/video") else ("synthetic" if args.source == "synth" else "video_or_tcp"))
(out / "soak_meta.json").write_text(json.dumps({
    "input_type": input_type,
    "source": args.img_dir or args.source,
    "source_fps": args.source_fps,
    "pace": args.pace,
    "width": args.width,
    "height": args.height,
    "engine": args.engine,
    "target_seconds": args.seconds,
}, ensure_ascii=False, indent=2), encoding="utf-8")
os.environ.update(EVENT_RUNTIME=str(out/"run"), EVENT_LOGS=str(out/"logs"))
children = []


def start(name, cmd):
    with (out/name).open("w") as log:
        children.append(sp.Popen(cmd, stdout=log, stderr=sp.STDOUT))


def check():
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    if mem["MemAvailable"] < 460800 or mem["SwapFree"] < 850000:
        raise RuntimeError("Low memory cutoff")
    if any(p.poll() is not None for p in children):
        raise RuntimeError("Child process stopped")


def read(url):
    with urllib.request.urlopen("http://127.0.0.1:"+url, timeout=2) as response:
        return json.load(response)


try:
    start("stats", ["tegrastats", "--interval", "1000"])
    start("model", [Path.home()/"llama.cpp/build/bin/llama-server", "-m",
                    "models/vlm/Qwen3.5-2B-Q4_K_M.gguf", "--mmproj",
                    "models/vlm/mmproj-Qwen3.5-2B-F16.gguf", "-ngl", "99", "-c", "1024",
                    "--parallel", "1", "--cache-ram", "0", "--reasoning-budget", "0",
                    "--port", "18081", "--host", "127.0.0.1"])
    for _ in range(60):
        check()
        try:
            if read("18081/health")["status"] == "ok":
                break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("Model startup timeout")
    start("worker", ["python3", "src/vlm_worker.py", "--vlm-url", "http://127.0.0.1:18081",
                     "--stream-port", "18080", "--runtime-dir", out/"run", "--log-dir", out/"logs"])
    vision_cmd = ["build/event_sim", "--port", "18080", "--trigger-pct", "0.4",
                  "--cuda", "--engine", args.engine, "--width", str(args.width), "--height", str(args.height)]
    if args.img_dir:
        vision_cmd += ["--img-dir", args.img_dir, "--source-fps", str(args.source_fps), "--pace", args.pace]
    else:
        vision_cmd += ["--source", args.source, "--fps", str(int(args.source_fps))]
    start("vision", vision_cmd)
    time.sleep(3)
    begin = time.monotonic()
    with (out/"samples.jsonl").open("w") as f:
        while time.monotonic()-begin < args.seconds:
            check()
            stats = read("18080/api/stats")
            if not stats["trt_loaded"] or "CUDA" not in stats["backend"]:
                raise RuntimeError(stats)
            f.write(json.dumps(dict(elapsed=time.monotonic()-begin, **stats))+"\n")
            f.flush()
            time.sleep(1)
    check()
    print("Completed", time.monotonic()-begin, flush=True)
finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for child in reversed(children):
        child.terminate()
        try:
            child.wait(3)
        except sp.TimeoutExpired:
            child.kill()
            child.wait()
