"""Phase 5.1-A2 / D1: continuous person-track stream consumer.

Root cause of the A1 timing conflict
------------------------------------
``src/event_sim.cpp`` only exported a semantic trigger when the trigger gate
fired, and that gate has a **3 s cooldown** by default. The A1 temporal judge
in ``src/fall_temporal.py`` expired a person after ``max_gap_s`` = 2 s, and
``src/vlm_worker.py`` only updated the state machine *after* the VLM had
answered. A person who fell therefore produced semantic samples 3 s apart, so
the judge never accumulated enough evidence to reach ``alert``: the state
machine was pinned in ``suspected``.

The fix is architectural, not a threshold change: the vision module now
exports a **continuous, camera-cadence person-track stream**
(``runtime_dir/person_tracks.jsonl``, one line per export tick, only confirmed
``person`` tracks). This module consumes that stream and judges falls at the
camera cadence, completely independent of

  * whether the semantic gate ever fires,
  * whether the VLM answers, times out or returns ``normal``,
  * whether a frame is dropped.

The task file explicitly forbids "only shortening the cooldown or widening the
allowed gap". Neither is done here: the cooldown is untouched, ``max_gap_s`` is
untouched, and the judge simply receives the evidence it was always supposed
to receive.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

try:
    from action_temporal import ActionPrediction, ActionTemporalClassifier
    from fall_temporal import Decision, FallTemporalTracker, Observation
except ImportError:  # imported as ``src.fall_tracker`` from the repository root
    from src.action_temporal import ActionPrediction, ActionTemporalClassifier
    from src.fall_temporal import Decision, FallTemporalTracker, Observation

TRACK_STREAM_NAME = "person_tracks.jsonl"


class PersonTrackReader:
    """Incremental, restart-safe reader for the person-track JSONL stream.

    The producer appends one JSON object per export tick and re-opens the file
    for every write, so the reader has to cope with

      * a partially written last line (only complete lines are consumed),
      * the producer restarting and recreating the file (new inode or a file
        that became shorter),
      * the file not existing yet (the vision module may start later).

    The reader never rewrites or truncates the producer's file.
    """

    def __init__(self, path: Path | str, *, offset: int | None = None) -> None:
        self.path = Path(path)
        if offset is None:
            # Default for a live worker: start at the current end of file, so
            # an old fall written before the restart is never re-published.
            try:
                offset = self.path.stat().st_size
            except OSError:
                offset = 0
        self.offset = int(offset)
        self._inode: int | None = None
        self._partial = ""
        self.rows_read = 0
        self.parse_errors = 0

    def poll(self) -> list[dict]:
        """Return the rows that appeared since the previous call."""
        try:
            st = os.stat(self.path)
        except OSError:
            return []
        if self._inode is not None and (st.st_ino != self._inode or st.st_size < self.offset):
            # The producer restarted and recreated the stream.
            self.offset = 0
            self._partial = ""
        self._inode = st.st_ino
        if st.st_size <= self.offset:
            return []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
        except OSError:
            return []
        if not data:
            return []
        self.offset += len(data)
        text = self._partial + data.decode("utf-8", "replace")
        lines = text.split("\n")
        self._partial = lines.pop()  # keep the possibly incomplete tail
        rows: list[dict] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                self.parse_errors += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
                self.rows_read += 1
        return rows


def observations_from_track_row(row: dict) -> list[Observation]:
    """Convert one exported track tick into per-person observations.

    ``mono_ms`` is the same steady-clock epoch the semantic trigger uses, so
    track observations and trigger observations share a single timeline. The
    frame size travels with the row so the aspect ratio is computed on real
    pixels instead of on normalised units.
    """
    t_ms = row.get("mono_ms")
    if t_ms is None:
        t_ms = row.get("ts_ms")
    if t_ms is None:
        return []
    frame_w = row.get("frame_w")
    frame_h = row.get("frame_h")
    out: list[Observation] = []
    for track in row.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        try:
            vx = float(track.get("vx") or 0.0)
            vy = float(track.get("vy") or 0.0)
            out.append(Observation(
                person_id=str(track.get("id")),
                t_ms=float(t_ms),
                cx=track.get("cx"),
                cy=track.get("cy"),
                w=track.get("w"),
                h=track.get("h"),
                vlm_level="normal",
                vlm_text="",
                motion_px_s=(vx * vx + vy * vy) ** 0.5,
                label=str(track.get("label") or "person"),
                frame_w=frame_w,
                frame_h=frame_h,
            ))
        except (TypeError, ValueError):
            continue
    return out


class ContinuousFallJudge:
    """Judge falls from the continuous person-track stream.

    The judge owns one :class:`FallTemporalTracker` and feeds it every
    confirmed person observation, so the per-person state machine sees the
    camera cadence rather than the semantic-trigger cadence.
    """

    def __init__(self, runtime_dir: Path | str, *, tracker: FallTemporalTracker | None = None,
                 reader: PersonTrackReader | None = None,
                 action_classifier: ActionTemporalClassifier | None = None) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.tracker = tracker or FallTemporalTracker()
        self.reader = reader or PersonTrackReader(self.runtime_dir / TRACK_STREAM_NAME)
        self.action_classifier = action_classifier or ActionTemporalClassifier()
        self.observations_seen = 0
        self.ticks_seen = 0
        self.session_id: str = ""
        self._last_ts: float | None = None
        self._pending: deque[Decision] = deque(maxlen=64)
        self._latest_actions: dict[str, tuple[float, ActionPrediction]] = {}

    def latest_action_hint(self, now_ms: float | None = None, max_age_ms: float = 2000.0) -> str:
        """Compact Chinese pose-action hint from recent COCO-17 tracks for VLM."""
        if not self._latest_actions:
            return ""
        ref_ms = self._last_ts if now_ms is None else float(now_ms)
        if ref_ms is None:
            return ""
        parts = []
        for pid, (ts, pred) in sorted(self._latest_actions.items()):
            if ref_ms - ts > max_age_ms:
                continue
            if pred.action == "unknown":
                continue
            parts.append(f"#{pid}:{pred.action_zh}")
            if len(parts) >= 2:
                break
        return ("骨架姿态参考:" + ",".join(parts) + "。") if parts else ""

    # -- introspection ---------------------------------------------------
    def stream_path(self) -> Path:
        return self.runtime_dir / TRACK_STREAM_NAME

    def age_ms(self, now_ms: float) -> float | None:
        if self._last_ts is None:
            return None
        return max(0.0, now_ms - self._last_ts)

    # -- main loop --------------------------------------------------------
    def poll(self) -> list[Decision]:
        """Consume new track ticks and return the decisions that emitted.

        The returned list is empty when nothing happened. A decision that
        ``emit`` is a fall that must become a visible alert even when the
        semantic path never fired.
        """
        emitted: list[Decision] = []
        for row in self.reader.poll():
            self.ticks_seen += 1
            session = str(row.get("session_id") or "")
            if session and self.session_id and session != self.session_id:
                # A new camera session means the old tracks are gone. Drop
                # their evidence and anything pending, so a stale fall cannot
                # be attributed to the new session.
                self.tracker.reset()
                self.action_classifier.reset()
                self._latest_actions.clear()
                self._pending.clear()
                emitted.clear()
            if session:
                self.session_id = session
            row_t = row.get("mono_ms")
            if row_t is None:
                row_t = row.get("ts_ms")
            fw = float(row.get("frame_w") or 1.0)
            fh = float(row.get("frame_h") or 1.0)
            if row_t is not None:
                for trk in row.get("tracks") or []:
                    if not isinstance(trk, dict):
                        continue
                    kps = trk.get("kps")
                    if isinstance(kps, list) and len(kps) == 17:
                        pid = str(trk.get("id"))
                        pred = self.action_classifier.observe_keypoints(
                            pid, kps, float(row_t), frame_w=fw, frame_h=fh
                        )
                        self._latest_actions[pid] = (float(row_t), pred)
            for obs in observations_from_track_row(row):
                self.observations_seen += 1
                self._last_ts = obs.t_ms
                decision = self.tracker.observe(obs)
                if decision.emit:
                    emitted.append(decision)
        self._pending.extend(emitted)
        return emitted

    def drain(self) -> list[Decision]:
        """Return and clear the pending emitted decisions."""
        pending = list(self._pending)
        self._pending.clear()
        return pending


def iter_stream_rows(path: Path | str) -> Iterator[dict]:
    """Offline helper: read a whole track stream file row by row."""
    reader = PersonTrackReader(path)
    while True:
        rows = reader.poll()
        if not rows:
            return
        for row in rows:
            yield row


def count_observations(rows: Iterable[dict]) -> int:
    return sum(len(observations_from_track_row(row)) for row in rows)
