"""Segmented recorder with capacity and retention dual limits (INTERFACE.md section 3.4).

Design rules enforced here:

* A recording is written as immutable segments; each segment carries a SHA-256 so an
  authorised replay can be verified.
* Retention is limited by BOTH total bytes and age in days. Expiry only ever removes
  segments that are already older than the retention window, and deletion is disabled
  unless explicitly enabled, so a production deployment never discards evidence by
  accident.
* Low-space protection stops NEW recordings when free space drops below the reserve.
  It never deletes existing evidence to make room.
* Every start/stop/rotation/expiry decision is appended to logs/recording.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path

from netcam.auth import JsonlLog, mono_now, unix_now

SEGMENT_SUFFIX = ".mjpg"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SegmentStore:
    """On-disk segment inventory with dual retention limits."""

    def __init__(self, root: Path, log: JsonlLog, *, quota_bytes: int,
                 retention_days: int, reserve_bytes: int, allow_delete: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.quota_bytes = int(quota_bytes)
        self.retention_days = int(retention_days)
        self.reserve_bytes = int(reserve_bytes)
        self.allow_delete = bool(allow_delete)
        self._lock = threading.Lock()
        self._index_path = self.root / "index.jsonl"

    # -- inventory ---------------------------------------------------------
    def _read_index(self) -> list[dict]:
        if not self._index_path.is_file():
            return []
        out = []
        with open(self._index_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    def _append_index(self, entry: dict):
        with open(self._index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def segments(self) -> list[dict]:
        with self._lock:
            entries = self._read_index()
        # Drop index rows whose file disappeared (manual removal); never the reverse.
        return [e for e in entries if (self.root / e["file"]).is_file()]

    def used_bytes(self) -> int:
        return sum(int(e.get("bytes", 0)) for e in self.segments())

    def free_bytes(self) -> int:
        try:
            return shutil.disk_usage(self.root).free
        except OSError:
            return 0

    def low_space(self) -> bool:
        return self.free_bytes() < self.reserve_bytes

    # -- expiry ------------------------------------------------------------
    def expire(self) -> list[str]:
        """Remove segments past BOTH limits. Only runs when deletion is enabled.

        A segment is removed when it is older than the retention window AND the total
        size still exceeds the quota, so a quiet night never loses recent evidence just
        because the disk is large.
        """
        if not self.allow_delete:
            return []
        removed = []
        with self._lock:
            entries = [e for e in self._read_index() if (self.root / e["file"]).is_file()]
            cutoff = unix_now() - self.retention_days * 86400
            total = sum(int(e.get("bytes", 0)) for e in entries)
            # Oldest first, so the quota is reclaimed by age rather than by recency.
            for entry in sorted(entries, key=lambda e: e.get("start_unix", 0)):
                if total <= self.quota_bytes:
                    break
                if entry.get("start_unix", 0) >= cutoff:
                    break
                path = self.root / entry["file"]
                try:
                    path.unlink()
                except OSError:
                    continue
                total -= int(entry.get("bytes", 0))
                removed.append(entry["segment_id"])
                self.log.emit("segment_expired", segment_id=entry["segment_id"],
                              bytes=entry.get("bytes", 0),
                              start_unix=entry.get("start_unix", 0),
                              reason="retention_and_quota")
        return removed

    def register(self, segment_id: str, file_name: str, start_unix: float,
                 duration_mono: float, frames: int, width: int, height: int) -> dict:
        path = self.root / file_name
        entry = {
            "segment_id": segment_id,
            "file": file_name,
            "start_unix": round(start_unix, 6),
            "start_mono": round(mono_now(), 6),
            "duration_mono": round(duration_mono, 6),
            "bytes": path.stat().st_size if path.is_file() else 0,
            "codec": "mjpeg",
            "width": width,
            "height": height,
            "frames": frames,
            "sha256": sha256_file(path) if path.is_file() else "",
        }
        with self._lock:
            self._append_index(entry)
        self.log.emit("segment_written", segment_id=segment_id, bytes=entry["bytes"],
                      frames=frames, duration_mono=entry["duration_mono"])
        return entry

    def status(self) -> dict:
        segs = self.segments()
        return {
            "enabled": True,
            "state": "low_space" if self.low_space() else "recording",
            "segments": len(segs),
            "used_bytes": self.used_bytes(),
            "quota_bytes": self.quota_bytes,
            "retention_days": self.retention_days,
            "free_bytes": self.free_bytes(),
            "low_space": self.low_space(),
        }


class Recorder:
    """Writes MJPEG segments from a backend stream, one segment per interval."""

    def __init__(self, store: SegmentStore, *, segment_seconds: float = 60.0):
        self.store = store
        self.segment_seconds = float(segment_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = "idle"

    def status(self) -> dict:
        st = self.store.status()
        st["state"] = self._state if self._state != "idle" else st["state"]
        return st

    def start(self, frame_source):
        """frame_source() must yield (jpeg_bytes, frame_seq, width, height) or None."""
        self._thread = threading.Thread(target=self._run, args=(frame_source,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self, frame_source):
        self._state = "recording"
        while not self._stop.is_set():
            if self.store.low_space():
                # Stop writing new evidence; never delete existing evidence to make room.
                if self._state != "low_space":
                    self._state = "low_space"
                    self.store.log.emit("low_space", free_bytes=self.store.free_bytes(),
                                        reserve_bytes=self.store.reserve_bytes)
                if self._stop.wait(5):
                    break
                continue
            if self._state == "low_space":
                self._state = "recording"
                self.store.log.emit("space_recovered", free_bytes=self.store.free_bytes())
            self._write_segment(frame_source)
            self.store.expire()
        self._state = "idle"

    def _write_segment(self, frame_source):
        start_unix = unix_now()
        start_mono = mono_now()
        segment_id = time.strftime("seg_%Y%m%dT%H%M%SZ", time.gmtime(start_unix))
        file_name = segment_id + SEGMENT_SUFFIX
        tmp = self.store.root / (file_name + ".part")
        frames = 0
        width = height = 0
        # INTERFACE.md section 4.2: emit the segment boundary events with segment_id
        # and a reason, so a verifier can pair a start with its stop.
        self.store.log.emit("recording_started", segment_id=segment_id,
                            reason="segment_open")
        try:
            with open(tmp, "wb") as out:
                while not self._stop.is_set():
                    if mono_now() - start_mono >= self.segment_seconds:
                        break
                    if self.store.low_space():
                        break
                    item = frame_source()
                    if item is None:
                        if self._stop.wait(0.2):
                            break
                        continue
                    data, _seq, width, height = item
                    out.write(data)
                    frames += 1
        except OSError as exc:
            self.store.log.emit("segment_failed", segment_id=segment_id, error=str(exc))
            self.store.log.emit("recording_stopped", segment_id=segment_id, reason="write_failed")
            try:
                tmp.unlink()
            except OSError:
                pass
            return
        if frames == 0:
            self.store.log.emit("recording_stopped", segment_id=segment_id, reason="no_frames")
            try:
                tmp.unlink()
            except OSError:
                pass
            return
        final = self.store.root / file_name
        try:
            os.replace(tmp, final)
        except OSError as exc:
            self.store.log.emit("segment_failed", segment_id=segment_id, error=str(exc))
            self.store.log.emit("recording_stopped", segment_id=segment_id, reason="rename_failed")
            return
        self.store.register(segment_id, file_name, start_unix,
                            mono_now() - start_mono, frames, width, height)
        self.store.log.emit("recording_stopped", segment_id=segment_id, reason="segment_closed",
                            frames=frames)
