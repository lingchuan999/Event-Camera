#!/usr/bin/env python3
"""Phase 5.1-A2: fetch the **complete** UR Fall sequences.

Why
---
The local copy of the dataset only holds a three-frame summary per event
(``alert/fall-XX/f0..f2.png``). The task explicitly forbids using a
three-frame summary in place of the continuous video, so the real sequences
are downloaded from the official source:

    https://fenix.ur.edu.pl/~mkepski/ds/data/<event>-cam0-rgb.zip   (RGB frames)
    https://fenix.ur.edu.pl/~mkepski/ds/data/<event>-data.csv        (sync + accelerometer)

The accelerometer file is the official synchronisation data: it maps the
frame number to the time and to the accelerometer vector, so the fall instant
can be derived from the data instead of from a guess.

Nothing of the local dataset is modified; the sequences are written to a new
directory and the index records the SHA-256 of every download.

Run (from the repository root):
  python tools/phase5_1_a2_urfall_fetch.py --out /home/cuizhekai/datasets/EventCamera/urfall_sequences
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data"
USER_AGENT = "EventCamera-Phase5.1-A2/1.0 (academic dataset fetch for fall evaluation)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, timeout: float = 300.0) -> tuple[bool, str]:
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        tmp.replace(target)
        return True, ""
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, str(exc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--events", default="", help="comma separated; default = all fall/adl events")
    ap.add_argument("--skip-frames", action="store_true",
                    help="only download the archives, do not extract")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.events:
        events = [e.strip() for e in args.events.split(",") if e.strip()]
    else:
        events = [f"fall-{i:02d}" for i in range(1, 31)] + [f"adl-{i:02d}" for i in range(1, 41)]

    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    index.setdefault("source", BASE)
    index.setdefault("events", {})

    for event in events:
        entry = index["events"].get(event, {})
        if entry.get("frames_ok") and entry.get("zip_sha256"):
            print(f"[skip] {event} already fetched", flush=True)
            continue
        zip_path = args.out / f"{event}-cam0-rgb.zip"
        if not zip_path.exists():
            print(f"[get ] {event} rgb", flush=True)
            ok, err = download(f"{BASE}/{event}-cam0-rgb.zip", zip_path)
            if not ok:
                print(f"[fail] {event} rgb: {err}", flush=True)
                entry["zip_error"] = err
                index["events"][event] = entry
                index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
                continue
        entry["zip_bytes"] = zip_path.stat().st_size
        entry["zip_sha256"] = sha256_file(zip_path)

        csv_path = args.out / f"{event}-data.csv"
        if not csv_path.exists():
            ok, err = download(f"{BASE}/{event}-data.csv", csv_path, timeout=120.0)
            entry["sync_csv"] = str(csv_path) if ok else ""
            entry["sync_error"] = "" if ok else err
            if ok:
                entry["sync_sha256"] = sha256_file(csv_path)
        else:
            entry["sync_csv"] = str(csv_path)
            entry["sync_sha256"] = sha256_file(csv_path)

        target_dir = args.out / event
        if not args.skip_frames and not entry.get("frames_ok"):
            target_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["unzip", "-o", "-q", str(zip_path), "-d", str(target_dir)],
                           check=False)
            frames = sorted(target_dir.rglob("*.png"))
            entry["frames"] = len(frames)
            entry["frame_dir"] = str(target_dir)
            entry["frames_ok"] = bool(frames)
            print(f"[ok  ] {event}: {len(frames)} frames", flush=True)
        index["events"][event] = entry
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        time.sleep(0.3)

    done = sum(1 for e in index["events"].values() if e.get("frames_ok"))
    index["events_with_frames"] = done
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {done}/{len(events)} events have their continuous frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
