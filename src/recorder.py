"""Bounded pre-roll of the local RGB + event preview. No second JPEG encoder."""
from collections import deque
from pathlib import Path
import os
import queue
import shutil
import threading
import time
import zlib
import urllib.request


class Recorder(threading.Thread):
    def __init__(self, port, folder):
        super().__init__(daemon=True)
        self.url = f"http://127.0.0.1:{port}/evidence"
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.frames = deque()
        self.size = 0
        self.requests = queue.SimpleQueue()
        self.pending = []

    def request(self, key, ms):
        self.requests.put((key, ms))

    def push(self, ms, on, off, data, width, height, seq, polarity):
        self.frames.append((ms, on, off, data, width, height, seq, polarity))
        self.size += len(data)+len(polarity)
        while self.frames and (ms - self.frames[0][0] > 12000 or self.size > 96*1024**2):
            frame = self.frames.popleft()
            self.size -= len(frame[3])+len(frame[-1])
        while not self.requests.empty():
            self.pending.append(self.requests.get())
        while self.pending and ms >= self.pending[0][1] + 5000:
            key, center = self.pending.pop(0)
            self.save(key, center)

    def save(self, key, center):
        if shutil.disk_usage(self.folder).free < 1024**3:
            raise OSError("Less than 1 GiB free for recordings")
        video = self.folder / (key + ".mjpg")
        index = self.folder / (key + ".csv")
        events = self.folder / (key + ".events")
        with (open(str(video)+".part", "wb") as v, open(str(index)+".part", "w") as f,
              open(str(events)+".part", "wb") as e):
            f.write("relative_ms,on,off,offset,size,width,height,seq,event_offset,event_size\n")
            for ms, on, off, data, width, height, seq, polarity in self.frames:
                if abs(ms-center) <= 5000:
                    f.write(f"{ms-center},{on},{off},{v.tell()},{len(data)},{width},{height},{seq},{e.tell()},{len(polarity)}\n")
                    v.write(data)
                    e.write(polarity)
            if not v.tell():
                raise OSError("No frames in recording window")
        os.replace(str(video)+".part", video)
        os.replace(str(events)+".part", events)
        os.replace(str(index)+".part", index)
        print(f"[CLIP] {video}", flush=True)

    def run(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            try:
                with opener.open(self.url, timeout=5) as stream:
                    while True:
                        line = stream.readline(256)
                        if not line:
                            raise OSError("preview disconnected")
                        if line.strip() != b"--frame":
                            continue
                        headers = {}
                        while True:
                            line = stream.readline(256).strip()
                            if not line:
                                break
                            name, value = line.split(b":", 1)
                            headers[name.lower()] = value.strip()
                        length = int(headers[b"content-length"])
                        data = stream.read(length)
                        if len(data) != length:
                            raise OSError("incomplete JPEG")
                        w, h, seq = map(int, headers[b"x-shape"].split(b","))
                        if not 0 < w*h < length:
                            raise ValueError("invalid polarity plane")
                        self.push(*map(int, headers[b"x-event"].split(b",")),
                                  data[:-w*h], w, h, seq, zlib.compress(data[-w*h:], 1))
            except TimeoutError:
                # TCP input may be idle for long periods.
                continue
            except (OSError, KeyError, ValueError) as exc:
                print(f"[CLIP] {exc}", flush=True)
                time.sleep(1)
