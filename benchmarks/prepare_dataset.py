#!/usr/bin/env python3
"""
Prepare public datasets (MOT17, KITTI Tracking) via HTTP Range extraction
and generate controlled synthetic test sequences outside the Git repository.

All datasets are stored in --out-root (default: ~/datasets) and MUST NOT be
committed to GitHub.
"""

import argparse
import hashlib
import io
import json
import math
import os
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP using Range requests (for partial ZIP extraction)."""

    def __init__(self, url: str, chunk_size: int = 256 * 1024):
        self.url = url
        self.chunk_size = chunk_size
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "EventCamera-Bench/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cl = resp.headers.get("Content-Length")
            if not cl:
                raise RuntimeError(f"Server did not return Content-Length for {url}")
            self.size = int(cl)
        self._cache_start = -1
        self._cache_data = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        end = min(end, self.size - 1)
        if start > end:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "EventCamera-Bench/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def read(self, size=-1):
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.pos
        end = min(self.pos + size, self.size)
        if self._cache_start >= 0 and self._cache_start <= self.pos and end <= self._cache_start + len(self._cache_data):
            off = self.pos - self._cache_start
            data = self._cache_data[off : off + (end - self.pos)]
            self.pos = end
            return data
        fetch_len = max(end - self.pos, self.chunk_size)
        fetch_end = min(self.pos + fetch_len - 1, self.size - 1)
        buf = self._fetch(self.pos, fetch_end)
        self._cache_start = self.pos
        self._cache_data = buf
        data = buf[: end - self.pos]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def extract_zip_prefixes(url: str, prefixes: list[str], dest_root: Path, max_frames: int = 0):
    """Extract only members matching prefixes from a remote ZIP using coalesced HTTP Range fetches."""
    print(f"[INFO] Opening remote ZIP: {url}", flush=True)
    rf = HttpRangeFile(url, chunk_size=256 * 1024)
    with zipfile.ZipFile(rf, "r") as zf:
        members = [
            info for info in zf.infolist()
            if not info.is_dir() and any(info.filename.startswith(p) for p in prefixes)
        ]
        members.sort(key=lambda x: x.filename)

        seq_img_counts = {}
        selected = []
        for info in members:
            lower = info.filename.lower()
            if max_frames > 0 and (lower.endswith(".jpg") or lower.endswith(".png")):
                parent = str(Path(info.filename).parent)
                seq_img_counts[parent] = seq_img_counts.get(parent, 0) + 1
                if seq_img_counts[parent] > max_frames:
                    continue
            selected.append(info)

        # Filter out already extracted files
        todo = []
        for info in selected:
            out_path = dest_root / info.filename
            if not (out_path.exists() and out_path.stat().st_size == info.file_size):
                todo.append(info)

        if not todo:
            print(f"[INFO] All {len(selected)} files already extracted.", flush=True)
            return

        # Sort by header_offset and coalesce nearby members into large contiguous HTTP Range chunks
        todo.sort(key=lambda x: x.header_offset)
        groups = []
        for info in todo:
            est_end = info.header_offset + 64 + len(info.filename) + info.compress_size + 1024
            if not groups or (info.header_offset - groups[-1]["end"] > 2 * 1024 * 1024) or (
                est_end - groups[-1]["start"] > 32 * 1024 * 1024
            ):
                groups.append({"start": info.header_offset, "end": est_end, "items": [info]})
            else:
                groups[-1]["end"] = max(groups[-1]["end"], est_end)
                groups[-1]["items"].append(info)

        total_mb = sum(g["end"] - g["start"] for g in groups) / (1024 * 1024)
        print(
            f"[INFO] Fetching {len(todo)} files in {len(groups)} coalesced Range requests (~{total_mb:.1f} MiB)...",
            flush=True,
        )
        done = 0
        for gi, g in enumerate(groups, 1):
            start = g["start"]
            end = min(g["end"], rf.size - 1)
            buf = rf._fetch(start, end)
            for info in g["items"]:
                rel = info.header_offset - start
                # Local file header: 30 bytes + fname_len + extra_len
                if rel + 30 > len(buf):
                    continue
                _, _, _, comp_method, _, _, _, _, _, fname_len, extra_len = struct.unpack_from("<IHHHHHIIIHH", buf, rel)
                data_start = rel + 30 + fname_len + extra_len
                comp_data = buf[data_start : data_start + info.compress_size]
                if comp_method == zipfile.ZIP_STORED:
                    raw = comp_data
                elif comp_method == zipfile.ZIP_DEFLATED:
                    import zlib
                    raw = zlib.decompress(comp_data, -15)
                else:
                    with zf.open(info, "r") as src:
                        raw = src.read()
                out_path = dest_root / info.filename
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw)
                done += 1
            print(f"  -> chunk {gi}/{len(groups)}: {done}/{len(todo)} files extracted", flush=True)


def download_small_zip(url: str, dest_root: Path, prefixes: list[str]):
    """Download a small ZIP into memory and extract matching prefixes."""
    print(f"[INFO] Downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "EventCamera-Bench/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not prefixes or any(info.filename.startswith(p) for p in prefixes):
                out_path = dest_root / info.filename
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                    dst.write(src.read())


def generate_controlled_synthetic(synth_root: Path):
    """Generate 6 controlled synthetic test sequences with deterministic ground truth."""
    rng = np.random.default_rng(42)

    def make_textured_bg(w: int, h: int) -> np.ndarray:
        bg = np.full((h, w, 3), (42, 46, 52), dtype=np.uint8)
        for x in range(0, w, 64):
            cv2.line(bg, (x, 0), (x, h), (52, 56, 62), 1)
        for y in range(0, h, 64):
            cv2.line(bg, (0, y), (w, y), (52, 56, 62), 1)
        return bg

    sequences = []

    # 1. Static scene (300 frames, 640x400 @ 30fps) - tests zero false triggers & cruise mode
    seq_dir = synth_root / "synth_static" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg = make_textured_bg(640, 400)
    cv2.rectangle(bg, (220, 120), (340, 290), (80, 110, 140), -1)
    for i in range(1, 301):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            cv2.imwrite(str(p), bg, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sequences.append({
        "name": "synth_static",
        "dataset": "synthetic_controlled",
        "scenario": "static",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 640, "height": 400, "fps": 30.0, "frames": 300,
    })

    # 2. Sudden global illumination change (200 frames, 640x400 @ 30fps)
    seq_dir = synth_root / "synth_light_flash" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg = make_textured_bg(640, 400)
    cv2.rectangle(bg, (100, 100), (260, 300), (95, 125, 155), -1)
    for i in range(1, 201):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            frame = bg.copy()
            if (50 <= i < 80) or (130 <= i < 160):
                frame = np.clip(frame.astype(np.int16) + 85, 0, 255).astype(np.uint8)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sequences.append({
        "name": "synth_light_flash",
        "dataset": "synthetic_controlled",
        "scenario": "light_change",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 640, "height": 400, "fps": 30.0, "frames": 200,
    })

    # 3. Slow local motion (200 frames, 640x400 @ 30fps)
    seq_dir = synth_root / "synth_slow_motion" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg = make_textured_bg(640, 400)
    for i in range(1, 201):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            frame = bg.copy()
            x = int(40 + i * 2.2)
            cv2.rectangle(frame, (x, 150), (x + 56, 260), (70, 210, 240), -1)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sequences.append({
        "name": "synth_slow_motion",
        "dataset": "synthetic_controlled",
        "scenario": "slow_motion",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 640, "height": 400, "fps": 30.0, "frames": 200,
    })

    # 4. Fast motion (200 frames, 640x400 @ 30fps)
    seq_dir = synth_root / "synth_fast_motion" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg = make_textured_bg(640, 400)
    for i in range(1, 201):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            frame = bg.copy()
            x = int((i * 18) % 540)
            y = int(140 + 80 * math.sin(i * 0.18))
            cv2.circle(frame, (x + 40, y), 36, (60, 220, 120), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (580 - x, 60), (630 - x, 170), (240, 170, 60), -1)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sequences.append({
        "name": "synth_fast_motion",
        "dataset": "synthetic_controlled",
        "scenario": "fast_motion",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 640, "height": 400, "fps": 30.0, "frames": 200,
    })

    # 5. Multi-object crossing motion (200 frames, 640x400 @ 30fps)
    seq_dir = synth_root / "synth_multi_motion" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg = make_textured_bg(640, 400)
    colors = [(70, 210, 250), (80, 230, 120), (240, 160, 70), (210, 90, 230), (90, 140, 255), (255, 220, 90)]
    for i in range(1, 201):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            frame = bg.copy()
            for k in range(6):
                vx = 4 + (k % 3) * 3
                direction = 1 if k % 2 == 0 else -1
                x = int((60 + direction * i * vx + k * 90) % 560)
                y = int(50 + k * 52 + 18 * math.sin(i * 0.1 + k))
                cv2.rectangle(frame, (x, y), (x + 42, y + 72), colors[k], -1)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sequences.append({
        "name": "synth_multi_motion",
        "dataset": "synthetic_controlled",
        "scenario": "multi_motion",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 640, "height": 400, "fps": 30.0, "frames": 200,
    })

    # 6. 720p 60fps stress sequence (300 frames, 1280x720 @ 60fps)
    seq_dir = synth_root / "synth_720p60" / "img1"
    seq_dir.mkdir(parents=True, exist_ok=True)
    bg720 = make_textured_bg(1280, 720)
    for i in range(1, 301):
        p = seq_dir / f"{i:06d}.jpg"
        if not p.exists():
            frame = bg720.copy()
            t = i * 0.04
            cx = int(640 + math.cos(t * 2.0) * 380)
            cy = int(360 + math.sin(t * 2.0) * 200)
            cv2.circle(frame, (cx, cy), 48, (70, 210, 250), -1, cv2.LINE_AA)
            rx = int((i * 10) % 1180)
            cv2.rectangle(frame, (rx, 80), (rx + 72, 220), (110, 230, 120), -1)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    sequences.append({
        "name": "synth_720p60",
        "dataset": "synthetic_controlled",
        "scenario": "720p60_stress",
        "img_dir": str(seq_dir),
        "gt_path": None,
        "width": 1280, "height": 720, "fps": 60.0, "frames": 300,
    })

    return sequences


def parse_mot_seqinfo(ini_path: Path) -> dict:
    info = {}
    for line in ini_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    return info


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Prepare EventCamera benchmark datasets")
    parser.add_argument("--out-root", default=os.path.expanduser("~/datasets"), help="External dataset directory")
    parser.add_argument("--manifest", default=os.path.expanduser("~/datasets/manifest.json"), help="Output manifest JSON")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading MOT17/KITTI if already present")
    parser.add_argument("--mot-max-frames", type=int, default=600, help="Max frames per MOT17 sequence (0=all)")
    parser.add_argument("--kitti-max-frames", type=int, default=450, help="Max frames per KITTI sequence (0=all)")
    args = parser.parse_args()

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    mot_url = "https://motchallenge.net/data/MOT17.zip"
    kitti_img_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip"
    kitti_lbl_url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_label_2.zip"

    if not args.skip_download:
        extract_zip_prefixes(
            mot_url,
            [
                "MOT17/train/MOT17-02-FRCNN/seqinfo.ini",
                "MOT17/train/MOT17-02-FRCNN/gt/gt.txt",
                "MOT17/train/MOT17-02-FRCNN/img1/",
                "MOT17/train/MOT17-04-FRCNN/seqinfo.ini",
                "MOT17/train/MOT17-04-FRCNN/gt/gt.txt",
                "MOT17/train/MOT17-04-FRCNN/img1/",
                "MOT17/train/MOT17-09-FRCNN/seqinfo.ini",
                "MOT17/train/MOT17-09-FRCNN/gt/gt.txt",
                "MOT17/train/MOT17-09-FRCNN/img1/",
            ],
            out_root,
            max_frames=args.mot_max_frames,
        )
        download_small_zip(
            kitti_lbl_url,
            out_root / "KITTI",
            [
                "training/label_02/0000.txt",
                "training/label_02/0001.txt",
            ],
        )
        extract_zip_prefixes(
            kitti_img_url,
            [
                "training/image_02/0000/",
                "training/image_02/0001/",
            ],
            out_root / "KITTI",
            max_frames=args.kitti_max_frames,
        )

    manifest = {"root": str(out_root), "sequences": []}

    # Register MOT17 sequences (including independent holdout validation MOT17-09-FRCNN)
    for seq_name, scenario in [
        ("MOT17-02-FRCNN", "plaza_pedestrians"),
        ("MOT17-04-FRCNN", "night_street_dense"),
        ("MOT17-09-FRCNN", "independent_validation_street"),
    ]:
        seq_dir = out_root / "MOT17" / "train" / seq_name
        ini_path = seq_dir / "seqinfo.ini"
        gt_path = seq_dir / "gt" / "gt.txt"
        img_dir = seq_dir / "img1"
        if img_dir.is_dir() and ini_path.is_file():
            info = parse_mot_seqinfo(ini_path)
            imgs = sorted(img_dir.glob("*.jpg"))
            manifest["sequences"].append({
                "name": seq_name,
                "dataset": "public_mot17",
                "scenario": scenario,
                "img_dir": str(img_dir),
                "gt_path": str(gt_path) if gt_path.is_file() else None,
                "gt_sha256": sha256_file(gt_path) if gt_path.is_file() else None,
                "width": int(info.get("imWidth", 1920)),
                "height": int(info.get("imHeight", 1080)),
                "fps": float(info.get("frameRate", 30.0)),
                "frames": len(imgs),
            })

    # Derive a 720p real-person sequence from MOT17-09-FRCNN for 720p real-person & VLM trigger evaluation
    mot09_img_dir = out_root / "MOT17" / "train" / "MOT17-09-FRCNN" / "img1"
    real720_dir = out_root / "derived" / "real_person_720p" / "img1"
    if mot09_img_dir.is_dir():
        real720_dir.mkdir(parents=True, exist_ok=True)
        src_imgs = sorted(mot09_img_dir.glob("*.jpg"))[:300]
        for idx, sp in enumerate(src_imgs, 1):
            dp = real720_dir / f"{idx:06d}.jpg"
            if not dp.exists():
                im = cv2.imread(str(sp))
                if im is not None:
                    cv2.imwrite(str(dp), cv2.resize(im, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest["sequences"].append({
            "name": "real_person_720p",
            "dataset": "public_mot17_720p",
            "scenario": "real_person_720p_vlm",
            "img_dir": str(real720_dir),
            "gt_path": None,
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frames": len(list(real720_dir.glob("*.jpg"))),
        })

    # Register KITTI Tracking sequences
    for seq_id, scenario in [("0000", "moving_cam_vehicles_peds"), ("0001", "moving_cam_highway_vehicles")]:
        img_dir = out_root / "KITTI" / "training" / "image_02" / seq_id
        gt_path = out_root / "KITTI" / "training" / "label_02" / f"{seq_id}.txt"
        if img_dir.is_dir():
            imgs = sorted(img_dir.glob("*.png"))
            w, h = 1242, 375
            if imgs:
                sample = cv2.imread(str(imgs[0]))
                if sample is not None:
                    h, w = sample.shape[:2]
            manifest["sequences"].append({
                "name": f"KITTI-{seq_id}",
                "dataset": "public_kitti",
                "scenario": scenario,
                "img_dir": str(img_dir),
                "gt_path": str(gt_path) if gt_path.is_file() else None,
                "gt_sha256": sha256_file(gt_path) if gt_path.is_file() else None,
                "width": w,
                "height": h,
                "fps": 10.0,
                "frames": len(imgs),
            })

    # Generate and register controlled synthetic sequences
    synth_seqs = generate_controlled_synthetic(out_root / "synthetic")
    manifest["sequences"].extend(synth_seqs)

    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Manifest written to {manifest_path} ({len(manifest['sequences'])} sequences)", flush=True)
    for s in manifest["sequences"]:
        print(f"  - {s['name']:18s} [{s['dataset']:20s}] {s['width']}x{s['height']} @ {s['fps']}fps, {s['frames']} frames")


if __name__ == "__main__":
    main()
