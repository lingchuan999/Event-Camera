"""Size-based JSON Lines log rotation (INTERFACE.md section 6.1).

Rotates a log file once it exceeds the size limit, keeps a bounded number of compressed
generations, and never touches a file that is currently being written by another process
beyond the atomic rename. Rotation only ever removes the oldest generations; it never
deletes the active log.
"""
from __future__ import annotations

import gzip
import os
import shutil
import threading
import time
from pathlib import Path

DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_KEEP = 7


def rotate_if_needed(path: Path, *, max_bytes: int = DEFAULT_MAX_BYTES,
                     keep: int = DEFAULT_KEEP) -> bool:
    """Rotate `path` when it exceeds `max_bytes`. Returns True if a rotation happened."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        if path.stat().st_size < max_bytes:
            return False
    except OSError:
        return False

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rotated = path.with_name(f"{path.name}.{stamp}")
    # Several rotations can happen inside one second (small limits, bursty traffic).
    # A second-resolution name would collide and silently overwrite an earlier
    # generation, so pick the first free suffix instead of clobbering evidence.
    suffix = 0
    while rotated.exists() or Path(str(rotated) + ".gz").exists():
        suffix += 1
        rotated = path.with_name(f"{path.name}.{stamp}.{suffix}")
    try:
        os.replace(path, rotated)
    except OSError:
        return False

    # Compress the rotated generation so a week of logs stays small.
    try:
        with open(rotated, "rb") as src, gzip.open(str(rotated) + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        rotated.unlink()
    except OSError:
        pass

    # Recreate the active log immediately so there is no window in which the path is
    # missing (a reader or a permission check would otherwise see it disappear).
    try:
        path.touch(exist_ok=True)
    except OSError:
        pass

    _prune(path, keep)
    return True


def _prune(path: Path, keep: int):
    """Remove generations beyond `keep`, oldest first.

    Names carry a second-resolution stamp plus an optional collision suffix, so sort by
    modification time rather than by name to get a reliable age order.
    """
    generations = []
    for p in path.parent.glob(path.name + ".*"):
        if p.name == path.name or not p.is_file():
            continue
        try:
            generations.append((p.stat().st_mtime, p))
        except OSError:
            continue
    generations.sort(key=lambda item: item[0], reverse=True)
    for _mtime, old in generations[keep:]:
        try:
            old.unlink()
        except OSError:
            continue


class RotatingJsonlLog:
    """JsonlLog wrapper that rotates on write when the file grows past the limit."""

    def __init__(self, path: Path, *, max_bytes: int = DEFAULT_MAX_BYTES,
                 keep: int = DEFAULT_KEEP, check_every: int = 200):
        from netcam.auth import JsonlLog
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.keep = keep
        self.check_every = max(1, check_every)
        self._inner = JsonlLog(self.path)
        self._lock = threading.Lock()
        self._writes = 0

    def emit(self, event: str, **fields):
        record = self._inner.emit(event, **fields)
        with self._lock:
            self._writes += 1
            due = self._writes % self.check_every == 0
        if due:
            rotate_if_needed(self.path, max_bytes=self.max_bytes, keep=self.keep)
        return record

    def emit_many(self, entries):
        """Forward batched writes so e2e-import logs keep the same rotating policy."""
        records = self._inner.emit_many(entries)
        with self._lock:
            self._writes += len(entries)
            due = self._writes >= self.check_every
            if due:
                self._writes = 0
        if due:
            rotate_if_needed(self.path, max_bytes=self.max_bytes, keep=self.keep)
        return records
