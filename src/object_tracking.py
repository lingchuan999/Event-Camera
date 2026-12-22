#!/usr/bin/env python3
"""Phase 5.1-A4: continuous held-object tracking and identity lineage.

The object tracker is intentionally independent from the YOLO label whitelist:

* a candidate may come from a YOLO box, a hand/wrist motion blob, a newly
  appeared stationary region, or a user-selected region;
* a YOLO label (e.g. ``cell phone``) is only a *hint*; it is never treated as a
  confirmed class and a wrong hint cannot lock the object name;
* tracks are keyed by ``camera_id | session_id | track_id | generation``;
* persons are only used for attribution (nearest hand + relative motion), the
  first person in view is never assumed to be the holder;
* short occlusions (<= 1 s) recover the same track; a rebuild clears the old
  label and increments the generation so stale review results cannot apply.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Label vocabulary
# ---------------------------------------------------------------------------

CANONICAL_LABELS = ("U盘", "手机", "钥匙", "遥控器", "耳机盒", "其他", "未知")

_LABEL_ALIASES = {
    "u盘": "U盘", "u 盘": "U盘", "usb": "U盘", "usb盘": "U盘",
    "usb闪存盘": "U盘", "u-disk": "U盘", "udisk": "U盘", "u disk": "U盘",
    "flash drive": "U盘", "usb flash drive": "U盘", "usb drive": "U盘",
    "thumb drive": "U盘", "usb stick": "U盘", "闪存盘": "U盘", "优盘": "U盘",
    "手机": "手机", "cell phone": "手机", "cellphone": "手机",
    "smartphone": "手机", "smart phone": "手机", "phone": "手机",
    "mobile phone": "手机", "mobile": "手机",
    "钥匙": "钥匙", "key": "钥匙", "keys": "钥匙", "keychain": "钥匙",
    "遥控器": "遥控器", "remote": "遥控器", "remote control": "遥控器",
    "controller": "遥控器",
    "耳机盒": "耳机盒", "earbuds case": "耳机盒", "earbud case": "耳机盒",
    "earphone case": "耳机盒", "headphone case": "耳机盒",
    "charging case": "耳机盒", "耳机充电盒": "耳机盒", "耳机仓": "耳机盒",
    "其他": "其他", "other": "其他", "其它": "其他",
    "未知": "未知", "unknown": "未知", "uncertain": "未知",
    "cannot tell": "未知", "unidentified": "未知",
}


def normalize_label(value: Any) -> str:
    """Map a model / detector label onto the canonical vocabulary (or 未知)."""
    if not isinstance(value, str):
        return "未知"
    key = value.strip().lower().replace("_", " ")
    key = " ".join(key.split())
    return _LABEL_ALIASES.get(key, _LABEL_ALIASES.get(key.replace(" ", ""), "未知"))


def label_display_state(label: str) -> str:
    if label in CANONICAL_LABELS and label not in ("未知",):
        return "confirmed"
    return "uncertain"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def box_xywh(box: dict | list | tuple) -> tuple[float, float, float, float]:
    """Return (cx, cy, w, h) in normalized or pixel space (whichever given)."""
    if isinstance(box, dict):
        if "cx" in box:
            return float(box["cx"]), float(box["cy"]), float(box["w"]), float(box["h"])
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        return x + w / 2.0, y + h / 2.0, w, h
    x, y, w, h = box
    if len(box) == 4 and (x == 0 and y == 0 or True):
        pass
    # Accept [x, y, w, h] rect lists in pixel space for candidates; callers
    # normalize dict candidates before calling. Pixel rect is unambiguous here.
    return x + w / 2.0, y + h / 2.0, w, h


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two (cx, cy, w, h) boxes in the same coordinate space."""
    ax0, ay0 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax1, ay1 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx1, by1 = b[0] + b[2] / 2, b[1] + b[3] / 2
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)
    return inter / union


def appearance_hist(image: Any) -> np.ndarray | None:
    """Small colour histogram for re-identification during occlusion/crossing."""
    if image is None:
        return None
    try:
        arr = np.asarray(image)
    except Exception:
        return None
    if arr.size == 0 or arr.ndim < 2:
        return None
    if arr.ndim == 3:
        arr = arr[..., :3]
    else:
        arr = arr[..., None]
    hist, _ = np.histogramdd(
        arr.reshape(-1, arr.shape[-1]),
        bins=(6,) * arr.shape[-1],
        range=tuple((0, 256) for _ in range(arr.shape[-1])),
    )
    vec = hist.reshape(-1).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 0 or not math.isfinite(norm):
        return None
    return vec / norm


def hist_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Candidate filtering
# ---------------------------------------------------------------------------

@dataclass
class CandidateFilter:
    """Reject tiny, background, shadow-like and reflection candidates.

    The C++ extractor attaches the objective flags (``background``,
    ``reflection``) when it can; the saturation/sharpness rule is a conservative
    fallback for shadow-like blobs. Fixed background regions are never allowed
    to become a held-object track.
    """
    min_px: int = 12
    max_area_frac: float = 0.55
    shadow_saturation: float = 0.055
    shadow_sharpness: float = 22.0

    def reject_reason(self, cand: dict) -> str:
        box = cand.get("box") or {}
        frame_w = float(cand.get("frame_w") or 0)
        frame_h = float(cand.get("frame_h") or 0)
        if frame_w <= 0 or frame_h <= 0:
            return "invalid_frame_size"
        if not isinstance(box, dict):
            return "malformed_box"
        if "x" in box:
            x, y, w, h = (float(box.get(k, 0)) for k in ("x", "y", "w", "h"))
        elif "cx" in box:
            cx, cy, bw, bh = (float(box.get(k, 0)) for k in ("cx", "cy", "w", "h"))
            x, y, w, h = (cx - bw / 2) * frame_w, (cy - bh / 2) * frame_h, bw * frame_w, bh * frame_h
        else:
            return "malformed_box"
        if w < self.min_px or h < self.min_px:
            return "too_small"
        if w * h > self.max_area_frac * frame_w * frame_h:
            return "too_large"
        if cand.get("background") is True:
            return "background"
        if cand.get("occluded_reason") or cand.get("occluded") is True:
            return "occluded"
        if cand.get("reflection") is True:
            return "reflection"
        sat = cand.get("mean_saturation")
        sharp = cand.get("sharpness")
        if (sat is not None and sharp is not None
                and float(sat) < self.shadow_saturation
                and float(sharp) < self.shadow_sharpness):
            return "shadow_like"
        return ""


# ---------------------------------------------------------------------------
# Person attribution
# ---------------------------------------------------------------------------

@dataclass
class PersonInfo:
    person_id: str
    box: tuple[float, float, float, float]  # normalized cx, cy, w, h
    vx: float = 0.0
    vy: float = 0.0

    def hand_anchors(self) -> list[tuple[float, float]]:
        cx, cy, w, h = self.box
        # Hands sit around the torso / lower half on either side; use both side
        # anchors plus the lower-centre anchor. Relative motion still decides
        # when two people are equally close.
        return [
            (cx - 0.42 * w, cy + 0.12 * h),
            (cx + 0.42 * w, cy + 0.12 * h),
            (cx, cy + 0.05 * h),
        ]

    def contains(self, point: tuple[float, float], margin: float = 0.15) -> bool:
        cx, cy, w, h = self.box
        return (abs(point[0] - cx) <= (0.5 + margin) * w and
                abs(point[1] - cy) <= (0.5 + margin) * h)


def attribute_person(
    cand_box: tuple[float, float, float, float],
    cand_velocity: tuple[float, float],
    persons: Iterable[PersonInfo],
    prev_owner: str | None = None,
    *,
    ambiguous_margin: float = 0.18,
) -> tuple[str | None, str]:
    """Attribute a candidate to the nearest hand / matching motion person.

    Returns ``(person_id, reason)``. With several plausible people the
    attribution is explicitly ``ambiguous`` rather than blindly taking the first
    person. ``最近手部 + 相对运动`` is the rule.
    """
    persons = list(persons)
    if not persons:
        return None, "no_person"
    cx, cy, _, _ = cand_box
    scored: list[tuple[float, float, PersonInfo]] = []
    for p in persons:
        pcx, pcy, pw, ph = p.box
        hand_dist = min(
            math.hypot(cx - ax, cy - ay) / max(1e-6, math.hypot(pw, ph))
            for ax, ay in p.hand_anchors()
        )
        # Relative motion: candidate moving with the person is more plausible
        # than a candidate moving against them or while they stand still.
        rel = math.hypot(cand_velocity[0] - p.vx, cand_velocity[1] - p.vy)
        own = math.hypot(cand_velocity[0], cand_velocity[1])
        motion_penalty = 0.0 if own < 0.02 else min(0.25, rel / max(0.05, own + 0.05) * 0.12)
        inside_bonus = -0.08 if p.contains(((cx, cy))) else 0.0
        score = hand_dist + motion_penalty + inside_bonus
        scored.append((score, hand_dist, p))
    scored.sort(key=lambda x: x[0])
    best_score, best_hand, best = scored[0]
    # A candidate far from every hand is probably not hand-held.
    if best_hand > 0.85:
        return None, "far_from_hands"
    if len(scored) > 1:
        second_score, _, second = scored[1]
        if second_score - best_score < ambiguous_margin:
            if prev_owner in (best.person_id, second.person_id):
                return prev_owner, "previous_owner_tie"
            return None, "ambiguous"
    return best.person_id, "nearest_hand"


# ---------------------------------------------------------------------------
# Track model
# ---------------------------------------------------------------------------

@dataclass
class ReviewState:
    confirmed_label: str = "未知"       # last confirmed canonical label (or 未知)
    confirmed: bool = False
    pending_label: str = "未知"
    pending_votes: int = 0
    last_vote_label: str = "未知"
    conflicts: int = 0
    last_review_ms: float = -1e9
    last_review_generation: int = 0
    next_allowed_ms: float = 0.0
    in_flight: bool = False
    review_count: int = 0
    last_packet_frames: int = 0
    last_evidence_meta: dict = field(default_factory=dict)
    notified_label: str | None = None
    notified_generation: int | None = None
    uncertainty_reason: str = ""
    last_error: str = ""


@dataclass
class ObjectTrack:
    camera_id: str
    session_id: str
    track_id: int
    generation: int
    box: tuple[float, float, float, float]          # normalized cx,cy,w,h
    px_box: tuple[int, int, int, int]               # x,y,w,h in source pixels
    frame_w: int
    frame_h: int
    first_seen_ms: float
    last_seen_ms: float
    last_source_ms: float
    velocity: tuple[float, float] = (0.0, 0.0)      # normalized units / s
    appearance: np.ndarray | None = None
    owner_person_id: str | None = None
    owner_reason: str = ""
    missed_since_ms: float | None = None
    occluded: bool = False
    source: str = ""
    yolo_hint: str = ""
    sharpness: float = 0.0
    max_sharpness: float = 0.0
    last_reviewed_sharpness: float = 0.0
    age_frames: int = 0
    state: str = "tracking"           # tracking | identifying | uncertain | confirmed
    display_text: str = "跟踪中"
    review: ReviewState = field(default_factory=ReviewState)
    history_boxes: deque = field(default_factory=lambda: deque(maxlen=12))
    user_selected: bool = False
    replaced_track_id: int | None = None
    last_source_kind: str = ""

    @property
    def key(self) -> str:
        return f"{self.camera_id}|{self.session_id}|{self.track_id}|g{self.generation}"

    @property
    def age_s(self) -> float:
        return max(0.0, (self.last_seen_ms - self.first_seen_ms) / 1000.0)


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

@dataclass
class TrackerConfig:
    focused_objects: bool = False
    occlusion_recover_s: float = 1.0      # short occlusion keeps the same track
    retire_after_s: float = 1.0
    rebuild_link_s: float = 5.0           # re-appearance after timeout linked for generation
    min_iou: float = 0.08
    max_center_dist: float = 0.22         # normalized diagonal distance
    appearance_weight: float = 0.45
    appearance_min_sim: float = 0.42
    confirm_static_motion: float = 0.004  # normalized px/frame: still hold tracking


class ObjectTrackManager:
    """Associates per-frame candidates into tracks with generations."""

    def __init__(self, config: TrackerConfig | None = None,
                 candidate_filter: CandidateFilter | None = None):
        self.cfg = config or TrackerConfig()
        self.filter = candidate_filter or CandidateFilter()
        self.tracks: dict[str, ObjectTrack] = {}       # key -> track
        self._order: list[str] = []
        self._retired: list[dict] = []
        self._next_track_id: dict[tuple[str, str], int] = {}
        self._generation: dict[tuple[str, str], int] = {}
        self._active_scope: tuple[str, str] | None = None
        self.dropped_candidates: dict[str, int] = {}

    # -- scope/session -----------------------------------------------------
    def enter_session(self, camera_id: str, session_id: str) -> None:
        scope = (camera_id, session_id)
        if self._active_scope is not None and self._active_scope != scope:
            # Camera switch / new session: nothing from the old scope may
            # carry over to the new one.
            self.tracks.clear()
            self._order.clear()
        self._active_scope = scope

    def _note_drop(self, reason: str) -> None:
        self.dropped_candidates[reason] = self.dropped_candidates.get(reason, 0) + 1

    # -- ingestion ---------------------------------------------------------
    def ingest_row(self, row: dict, now_ms: float | None = None,
                   present_keys: set[str] | None = None) -> dict:
        """Ingest one candidate row (one frame) and advance tracking.

        ``present_keys`` lists tracks verified as still present in the frame by
        the local appearance/context check (no new crop evidence). They stay
        alive without updating the box/label; absence retires them after the
        normal 1 s tolerance.
        """
        present = present_keys or set()
        camera_id = str(row.get("camera_id") or "cam0")
        session_id = str(row.get("session_id") or "default")
        now = float(row.get("mono_ms", row.get("ts_ms", now_ms or time.monotonic() * 1000.0)))
        frame_w = int(row.get("frame_w") or 0)
        frame_h = int(row.get("frame_h") or 0)
        self.enter_session(camera_id, session_id)
        persons = self._parse_persons(row.get("persons"), row.get("tracks"))

        # 1. expire / predict tracks that were not seen in this frame
        frame_dt_ms = float(row.get("frame_dt_ms") or 0.0)
        for key in list(self._order):
            tr = self.tracks.get(key)
            if tr is None:
                continue
            if now < tr.last_source_ms:
                # Out-of-order frame: ignore for tracking.
                continue
            # Background colour alone must not keep motion fragments alive.
            if self.cfg.focused_objects and not (
                    (tr.user_selected or tr.review.confirmed_label in ("U盘", "手机"))
                    and now - tr.last_source_ms <= 800):
                present.discard(key)
            if key in present:
                # Seen by the presence re-check (context still matches): keep
                # the same identity/label, do not treat as occluded/lost.
                tr.last_seen_ms = now
                tr.occluded = False
                tr.missed_since_ms = None
                continue
            silent_ms = now - tr.last_seen_ms
            if silent_ms > self.cfg.occlusion_recover_s * 1000.0:
                self._retire(tr, now, "occlusion_timeout")
                continue
            # Predict position during brief occlusion so recovery can match.
            if silent_ms > 0 and tr.last_seen_ms < now:
                dt_s = min(self.cfg.occlusion_recover_s,
                           (now - tr.last_source_ms) / 1000.0)
                if tr.missed_since_ms is None:
                    tr.missed_since_ms = tr.last_seen_ms
                tr.occluded = True
                pred = (tr.box[0] + tr.velocity[0] * dt_s,
                        tr.box[1] + tr.velocity[1] * dt_s,
                        tr.box[2], tr.box[3])
                tr.box = self._clamp_box(pred)
                tr.state = tr.state  # keep label/review state across short occlusion

        # 2. parse and filter candidates
        parsed: list[dict] = []
        seen_user = False
        for raw in row.get("candidates") or []:
            if not isinstance(raw, dict):
                self._note_drop("malformed")
                continue
            if self.cfg.focused_objects:
                source = raw.get("source")
                if source != "user_roi" and not (persons and (
                        source == "hand_motion" or
                        (source == "detector" and raw.get("label_hint") == "cell phone"))):
                    self._note_drop("outside_focus")
                    continue
            cand = dict(raw)
            cand.setdefault("frame_w", frame_w)
            cand.setdefault("frame_h", frame_h)
            cand["box"] = self._normalize_candidate_box(cand, frame_w, frame_h)
            if cand["box"] is None:
                self._note_drop("malformed_box")
                continue
            if cand.get("source") == "user_roi":
                seen_user = True
            reason = self.filter.reject_reason(cand)
            if reason:
                self._note_drop(reason)
                continue
            cand["_raw"] = raw
            parsed.append(cand)

        # 3. associate candidates to existing tracks (IoU + appearance + proximity)
        candidates = list(enumerate(parsed))
        used_tracks: set[str] = set()
        pairs: list[tuple[float, int, str]] = []
        for idx, cand in candidates:
            cb = (cand["box"]["cx"], cand["box"]["cy"], cand["box"]["w"], cand["box"]["h"])
            hv = appearance_hist(cand.get("crop_pixels"))
            cand["_appearance"] = hv
            for key in self._order:
                tr = self.tracks.get(key)
                if tr is None or key in used_tracks:
                    continue
                score = self._match_score(tr, cb, hv, frame_w, frame_h)
                if score > 0:
                    pairs.append((score, idx, key))
        pairs.sort(key=lambda x: -x[0])
        matched_cands: dict[int, str] = {}
        for score, idx, key in pairs:
            if idx in matched_cands or key in used_tracks:
                continue
            matched_cands[idx] = key
            used_tracks.add(key)

        # 4. update matched tracks and create new ones
        for idx, cand in candidates:
            cb = (cand["box"]["cx"], cand["box"]["cy"], cand["box"]["w"], cand["box"]["h"])
            key = matched_cands.get(idx)
            if key and key in self.tracks:
                tr = self.tracks[key]
                self._update_track(tr, cand, cb, persons, now, frame_w, frame_h)
            else:
                if self.cfg.focused_objects and len(self.tracks) >= 3:
                    if cand.get("source") != "user_roi":
                        self._note_drop("focus_limit")
                        continue
                    victims = [t for t in self.tracks.values()
                               if not t.user_selected and t.key not in used_tracks]
                    if not victims:
                        self._note_drop("focus_limit")
                        continue
                    self._retire(min(victims, key=lambda t: (t.review.confirmed, t.last_seen_ms)),
                                 now, "manual_priority")
                tr = self._create_track(camera_id, session_id, cand, cb, persons, now,
                                        frame_w, frame_h,
                                        user_selected=cand.get("source") == "user_roi")
                key = tr.key
            raw_ref = cand.get("_raw")
            if isinstance(raw_ref, dict):
                raw_ref["_track_key"] = tr.key
                raw_ref["_track_generation"] = tr.generation
                raw_ref["_owner_person_id"] = tr.owner_person_id
                raw_ref["_owner_reason"] = tr.owner_reason

        # User ROI: mark explicitly selected tracks so a review is forced.
        if seen_user:
            for tr in self.tracks.values():
                if tr.last_seen_ms == now and tr.source == "user_roi":
                    tr.user_selected = True

        # 5. drop stale tracks (not seen this frame and past timeout)
        for key in list(self._order):
            tr = self.tracks.get(key)
            if tr is None:
                continue
            if key in present:
                continue
            if now - tr.last_seen_ms > self.cfg.retire_after_s * 1000.0:
                self._retire(tr, now, "lost")

        return self.snapshot(now)

    def retire_expired(self, now_ms: float, reason: str = "stream_timeout") -> int:
        """Independently retire tracks whose last observation is too old.

        Called on a timer by the worker so a stopped stream (no rows at all)
        cannot leave a stale box/label on the page forever. Short gaps (<= 1 s)
        keep the track and its label for occlusion recovery.
        """
        now = float(now_ms)
        expired = 0
        for key in list(self._order):
            tr = self.tracks.get(key)
            if tr is None:
                continue
            silent_ms = now - tr.last_seen_ms
            if silent_ms > self.cfg.retire_after_s * 1000.0:
                self._retire(tr, now, reason)
                expired += 1
            elif silent_ms > 0:
                # Within the tolerance window: mark as occluded (still visible
                # to the page as a short occlusion, never a restored old label).
                if tr.missed_since_ms is None:
                    tr.missed_since_ms = tr.last_seen_ms
                tr.occluded = True
        return expired

    def _parse_persons(self, persons: Any, tracks: Any) -> list[PersonInfo]:
        out: list[PersonInfo] = []
        source = persons if isinstance(persons, list) else []
        for p in source:
            if not isinstance(p, dict):
                continue
            label = str(p.get("label", "person")).lower()
            if label not in ("person", "人", "human", "pedestrian"):
                continue
            try:
                box = (float(p["cx"]), float(p["cy"]), float(p["w"]), float(p["h"]))
            except (KeyError, TypeError, ValueError):
                continue
            out.append(PersonInfo(str(p.get("id", len(out))), box,
                                  float(p.get("vx", 0.0) or 0.0),
                                  float(p.get("vy", 0.0) or 0.0)))
        if not out and isinstance(tracks, list):
            for p in tracks:
                if isinstance(p, dict) and str(p.get("label", "person")).lower() == "person":
                    try:
                        box = (float(p["cx"]), float(p["cy"]), float(p["w"]), float(p["h"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    out.append(PersonInfo(str(p.get("id", len(out))), box,
                                          float(p.get("vx", 0.0) or 0.0),
                                          float(p.get("vy", 0.0) or 0.0)))
        return out

    @staticmethod
    def _normalize_candidate_box(cand: dict, frame_w: int, frame_h: int) -> dict | None:
        box = cand.get("box")
        if not isinstance(box, (dict, list, tuple)):
            return None
        try:
            if isinstance(box, dict) and "cx" in box:
                cx, cy, w, h = (float(box[k]) for k in ("cx", "cy", "w", "h"))
                if max(abs(cx), abs(cy), abs(w), abs(h)) > 2.0:
                    if frame_w <= 0 or frame_h <= 0:
                        return None
                    cx, w = cx / frame_w, w / frame_w
                    cy, h = cy / frame_h, h / frame_h
                return {"cx": cx, "cy": cy, "w": w, "h": h}
            if isinstance(box, dict):
                x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
            else:
                x, y, w, h = (float(v) for v in box[:4])
            if frame_w > 0 and frame_h > 0 and (x > 1.5 or y > 1.5 or w > 1.5 or h > 1.5):
                x, w = x / frame_w, w / frame_w
                y, h = y / frame_h, h / frame_h
            if w <= 0 or h <= 0:
                return None
            return {"cx": x + w / 2.0, "cy": y + h / 2.0, "w": w, "h": h}
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _clamp_box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        cx, cy, w, h = box
        w, h = min(1.0, max(0.001, w)), min(1.0, max(0.001, h))
        cx = min(1.0 - w / 2, max(w / 2, cx))
        cy = min(1.0 - h / 2, max(h / 2, cy))
        return cx, cy, w, h

    def _match_score(self, tr: ObjectTrack, cb, hv, frame_w, frame_h) -> float:
        overlap = iou(tr.box, cb)
        dist = math.hypot(tr.box[0] - cb[0], tr.box[1] - cb[1])
        # Scale-normalised center distance.
        size = max(0.03, math.hypot(max(tr.box[2], cb[2]), max(tr.box[3], cb[3])))
        size_ratio = min(tr.box[2] * tr.box[3], cb[2] * cb[3]) / max(
            1e-9, max(tr.box[2] * cb[2], tr.box[3] * cb[3]))
        if overlap < self.cfg.min_iou and dist > self.cfg.max_center_dist:
            return 0.0
        if dist / size > 2.4 and overlap < 0.15:
            return 0.0
        sim = hist_similarity(tr.appearance, hv)
        if sim < self.cfg.appearance_min_sim and overlap < 0.12:
            return 0.0
        if size_ratio < 0.25:
            return 0.0
        # Prefer IoU, then proximity, then appearance; tracks that were briefly
        # occluded still match via predicted position/appearance.
        return (0.5 * overlap + 0.25 * max(0.0, 1.0 - dist / 0.35)
                + self.cfg.appearance_weight * sim
                + 0.15 * size_ratio)

    def _create_track(self, camera_id: str, session_id: str, cand: dict, cb,
                      persons, now: float, frame_w: int, frame_h: int,
                      user_selected: bool = False) -> ObjectTrack:
        scope = (camera_id, session_id)
        tid = self._next_track_id.get(scope, 0) + 1
        self._next_track_id[scope] = tid
        gen_default = 1
        replaced = None
        # If an object reappears after the recovery window at (almost) the same
        # place, link lineage and bump generation; the old label is NOT carried.
        for old in reversed(self._retired):
            if old["camera_id"] != camera_id or old["session_id"] != session_id:
                continue
            if now - old["retired_ms"] > self.cfg.rebuild_link_s * 1000.0:
                continue
            if (iou(old["box"], cb) >= 0.25 or
                    math.hypot(old["box"][0] - cb[0], old["box"][1] - cb[1]) <= 0.12):
                gen_default = old["generation"] + 1
                replaced = old["track_id"]
                break
        if replaced is None:
            gen_default = self._generation.get(scope, 0) + 1
        self._generation[scope] = max(self._generation.get(scope, 0), gen_default)
        velocity = (float(cand.get("vx", 0.0) or 0.0), float(cand.get("vy", 0.0) or 0.0))
        px_box = self._pixel_box(cb, int(cand.get("frame_w") or frame_w),
                                 int(cand.get("frame_h") or frame_h))
        tr = ObjectTrack(
            camera_id=camera_id, session_id=session_id, track_id=tid,
            generation=int(gen_default), box=cb, px_box=px_box,
            frame_w=int(cand.get("frame_w") or frame_w),
            frame_h=int(cand.get("frame_h") or frame_h),
            first_seen_ms=now, last_seen_ms=now, last_source_ms=now,
            velocity=velocity, appearance=cand.get("_appearance"),
            source=str(cand.get("source", "")),
            yolo_hint=str(cand.get("label_hint") or ""),
            sharpness=float(cand.get("sharpness", 0.0) or 0.0),
            max_sharpness=float(cand.get("sharpness", 0.0) or 0.0),
            user_selected=user_selected, replaced_track_id=replaced,
            last_source_kind=str(cand.get("source", "")),
        )
        tr.history_boxes.append(cb)
        person_id, reason = attribute_person(cb, velocity, persons)
        tr.owner_person_id, tr.owner_reason = person_id, reason
        self.tracks[tr.key] = tr
        self._order.append(tr.key)
        return tr

    @staticmethod
    def _pixel_box(cb, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        cx, cy, w, h = cb
        fw = max(1, frame_w)
        fh = max(1, frame_h)
        x = int(round((cx - w / 2) * fw))
        y = int(round((cy - h / 2) * fh))
        pw = max(1, int(round(w * fw)))
        ph = max(1, int(round(h * fh)))
        return x, y, pw, ph

    def _update_track(self, tr: ObjectTrack, cand: dict, cb, persons, now: float,
                      frame_w: int, frame_h: int) -> None:
        dt_s = max(1e-3, (now - tr.last_source_ms) / 1000.0)
        vx = (cb[0] - tr.box[0]) / dt_s
        vy = (cb[1] - tr.box[1]) / dt_s
        tr.velocity = (0.6 * vx + 0.4 * tr.velocity[0], 0.6 * vy + 0.4 * tr.velocity[1])
        was_occluded = tr.occluded or tr.missed_since_ms is not None
        tr.box = cb
        tr.px_box = self._pixel_box(cb, frame_w or int(cand.get("frame_w") or 0),
                                    frame_h or int(cand.get("frame_h") or 0))
        tr.frame_w = int(cand.get("frame_w") or frame_w or tr.frame_w)
        tr.frame_h = int(cand.get("frame_h") or frame_h or tr.frame_h)
        tr.last_seen_ms = now
        tr.last_source_ms = max(tr.last_source_ms, now)
        tr.occluded = False
        tr.missed_since_ms = None
        tr.age_frames += 1
        hv = cand.get("_appearance")
        if hv is not None:
            tr.appearance = hv if tr.appearance is None else 0.7 * hv + 0.3 * tr.appearance
        sharp = float(cand.get("sharpness", 0.0) or 0.0)
        tr.sharpness = sharp
        tr.max_sharpness = max(tr.max_sharpness, sharp)
        tr.source = str(cand.get("source", tr.source))
        tr.last_source_kind = tr.source
        if cand.get("label_hint"):
            tr.yolo_hint = str(cand.get("label_hint"))
        if cand.get("source") == "user_roi":
            tr.user_selected = True
        tr.history_boxes.append(cb)
        # Person attribution is refreshed per frame; a tie keeps the previous
        # holder rather than silently moving the object to another person.
        person_id, reason = attribute_person(cb, tr.velocity, persons, tr.owner_person_id)
        if reason != "no_person":
            if person_id is not None:
                tr.owner_person_id = person_id
                tr.owner_reason = reason
            elif reason == "ambiguous":
                tr.owner_reason = reason
        # Recovery of a short occlusion keeps the same track and label; a
        # generation change never happens here by design.
        _ = was_occluded

    def _retire(self, tr: ObjectTrack, now: float, reason: str) -> None:
        self.tracks.pop(tr.key, None)
        try:
            self._order.remove(tr.key)
        except ValueError:
            pass
        self._retired.append({
            "camera_id": tr.camera_id, "session_id": tr.session_id,
            "track_id": tr.track_id, "generation": tr.generation,
            "box": tr.box, "retired_ms": now, "reason": reason,
        })
        if len(self._retired) > 256:
            self._retired = self._retired[-256:]

    # -- review-facing helpers --------------------------------------------
    def find(self, key: str) -> ObjectTrack | None:
        return self.tracks.get(key)

    def set_review_state(self, key: str, state: str, display_text: str | None = None,
                         reason: str = "") -> None:
        tr = self.tracks.get(key)
        if tr is None:
            return
        tr.state = state
        tr.review.uncertainty_reason = reason
        if display_text:
            tr.display_text = display_text
        elif state == "tracking":
            tr.display_text = "跟踪中"
        elif state == "identifying":
            tr.display_text = "正在识别"
        elif state == "uncertain":
            tr.display_text = "未确定"
        elif state == "confirmed":
            tr.display_text = tr.review.confirmed_label

    def snapshot(self, now_ms: float, *, vlm_available: bool = True,
                 review_stats: dict | None = None) -> dict:
        tracks = []
        for key in self._order:
            tr = self.tracks.get(key)
            if tr is None:
                continue
            if self.cfg.focused_objects and not tr.user_selected:
                if (tr.occluded or tr.state != "confirmed" or not tr.review.confirmed
                        or tr.review.confirmed_label not in ("U盘", "手机")):
                    continue
            aged_s = round(tr.age_s, 3)
            tracks.append({
                "track_key": key,
                "camera_id": tr.camera_id,
                "session_id": tr.session_id,
                "track_id": tr.track_id,
                "generation": tr.generation,
                "lineage_replaced_track_id": tr.replaced_track_id,
                "box": {"cx": round(tr.box[0], 5), "cy": round(tr.box[1], 5),
                        "w": round(tr.box[2], 5), "h": round(tr.box[3], 5)},
                "box_px": list(tr.px_box),
                "frame_w": tr.frame_w,
                "frame_h": tr.frame_h,
                "state": tr.state,
                "label": tr.review.confirmed_label if tr.review.confirmed else "未知",
                "display_text": tr.display_text,
                "display_detail": ("手持物，类别不确定"
                                   if tr.state == "uncertain" and tr.review.uncertainty_reason
                                   else ""),
                "age_s": aged_s,
                "first_seen_ms": round(tr.first_seen_ms, 2),
                "last_seen_ms": round(tr.last_seen_ms, 2),
                "occluded": bool(tr.occluded),
                "owner_person_id": tr.owner_person_id,
                "owner_reason": tr.owner_reason,
                "source": tr.source,
                "yolo_hint": tr.yolo_hint,
                "sharpness": round(tr.sharpness, 2),
                "review_count": tr.review.review_count,
                "review_pending": bool(tr.review.in_flight),
                "last_review_ms": (None if tr.review.last_review_ms < -1e8
                                   else round(tr.review.last_review_ms, 1)),
                "notified_label": tr.review.notified_label,
                "uncertainty_reason": tr.review.uncertainty_reason,
            })
        if self.cfg.focused_objects:
            tracks.sort(key=lambda item: (not self.tracks[item["track_key"]].user_selected,
                                          -item["last_seen_ms"], -item["age_s"]))
            tracks = tracks[:2]
        payload = {
            "updated_mono_ms": round(float(now_ms), 2),
            "camera_id": self._active_scope[0] if self._active_scope else "",
            "session_id": self._active_scope[1] if self._active_scope else "",
            "vlm_available": bool(vlm_available),
            "tracks": tracks,
        }
        if review_stats is not None:
            payload["stats"] = dict(review_stats)
        return payload
