"""Per-person temporal fall judgement (Phase 5.1-A1).

Pure standard library so the same state machine can be exercised offline in
tests and imported by the Jetson VLM worker without extra dependencies.

The module is deliberately conservative:
  * a single ``normal`` reading never clears a confirmed alert;
  * a lost target is never treated as recovery;
  * static lying down without a preceding drop is only a candidate;
  * one geometric cue alone is not enough to fire an alert;
  * every decision carries the reason and the timestamps needed for
    one-to-one event matching.

This is a logic layer, not proof of real-world recall. Real recall needs a
frozen labelled set plus real detector/VLM predictions (see the report).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

LEVELS = ("normal", "warn", "alert")
FALL_WORDS = ("跌倒", "摔倒", "倒地", "倒下", "摔", "躺倒", "跌落")


@dataclass
class Observation:
    person_id: str
    t_ms: float
    cx: float | None = None
    cy: float | None = None
    w: float | None = None            # normalised box width
    h: float | None = None            # normalised box height
    vlm_level: str = "normal"
    vlm_text: str = ""
    motion_px_s: float = 0.0
    visible: bool = True


@dataclass
class Decision:
    person_id: str
    state: str
    level: str
    reason: str
    emit: bool = False
    event_id: str = ""
    landed_ms: float | None = None
    first_alert_ms: float | None = None
    latency_ms: float | None = None
    geometry_support: bool = False
    id_switch: bool = False
    trail: list[str] = field(default_factory=list)


@dataclass
class _Person:
    state: str = "idle"               # idle / candidate / suspected / alert / recovering
    events: deque = field(default_factory=lambda: deque(maxlen=8))
    baseline_cy: float | None = None
    upright_ms: float | None = None
    low_ms: float | None = None
    land_ms: float | None = None
    recover_ms: float | None = None
    alert_ms: float | None = None
    landed_ms: float | None = None
    event_id: str = ""
    last_seen_ms: float = -1e18
    last_cy: float | None = None
    last_h: float | None = None
    reason: str = ""
    trail: deque = field(default_factory=lambda: deque(maxlen=8))

    def note(self, text: str) -> None:
        self.trail.append(text)
        self.reason = text


class FallTemporalTracker:
    """Time-based, per-track fall state machine.

    All thresholds are in seconds / normalised image units, never frame
    counts, so low frame rate and dropped VLM slots do not inflate confidence.
    """

    def __init__(self, *, drop_cy: float = 0.12, low_cy: float = 0.60,
                 upright_aspect: float = 1.15, flat_aspect: float = 0.80,
                 still_px_s: float = 60.0, landed_s: float = 0.60,
                 recover_s: float = 1.00, max_gap_s: float = 2.00,
                 link_s: float = 0.40) -> None:
        self.drop_cy = drop_cy
        self.low_cy = low_cy
        self.upright_aspect = upright_aspect
        self.flat_aspect = flat_aspect
        self.still_px_s = still_px_s
        self.landed_s = landed_s
        self.recover_s = recover_s
        self.max_gap_s = max_gap_s
        self.link_s = link_s
        self._people: dict[str, _Person] = {}
        self._aliases: dict[str, str] = {}
        self._last_decision: dict[str, Decision] = {}

    def reset(self) -> None:
        self._people.clear()
        self._aliases.clear()
        self._last_decision.clear()

    def _resolve(self, person_id: str, obs: Observation) -> tuple[str, _Person, bool]:
        """Return canonical id, person state, and whether an ID switch was linked."""
        canonical = self._aliases.get(person_id, person_id)
        if canonical in self._people:
            return canonical, self._people[canonical], False
        # A new ID may be an ID switch: only link to a recently seen active
        # person with a similar vertical position/height. Never merge two
        # simultaneously visible people.
        for key, person in self._people.items():
            if person.state not in ("candidate", "suspected", "alert", "recovering"):
                continue
            if obs.t_ms - person.last_seen_ms > self.link_s * 1000.0:
                continue
            if person.last_cy is None or obs.cy is None:
                continue
            if abs(person.last_cy - obs.cy) > 0.10:
                continue
            if person.last_h is not None and obs.h is not None and abs(person.last_h - obs.h) > 0.20:
                continue
            self._aliases[person_id] = key
            person.note(f"id_switch:{person_id}->{key}")
            return key, person, True
        person = _Person()
        self._people[canonical] = person
        return canonical, person, False

    @staticmethod
    def _aspect(obs: Observation) -> float | None:
        if not obs.w or not obs.h:
            return None
        return obs.h / obs.w

    def observe(self, obs: Observation) -> Decision:
        canonical, person, switched = self._resolve(obs.person_id, obs)
        gap_s = (obs.t_ms - person.last_seen_ms) / 1000.0
        expired = gap_s > self.max_gap_s
        person.last_seen_ms = obs.t_ms
        if obs.visible and obs.cy is not None:
            person.last_cy = obs.cy
            person.last_h = obs.h

        aspect = self._aspect(obs)
        upright = aspect is not None and aspect >= self.upright_aspect
        flat = aspect is not None and aspect <= self.flat_aspect
        low = obs.cy is not None and obs.cy >= self.low_cy
        still = obs.motion_px_s <= self.still_px_s
        fall_word = any(word in obs.vlm_text for word in FALL_WORDS)
        explicit_fall = obs.vlm_level == "alert" and fall_word
        explicit_warn = obs.vlm_level == "warn" and fall_word

        # Baseline: the earliest upright observations, not a dropped frame.
        if obs.visible and upright and person.baseline_cy is None:
            person.baseline_cy = obs.cy
            person.upright_ms = obs.t_ms
            person.note("baseline_upright")
        drop = (person.baseline_cy is not None and obs.cy is not None and
                obs.cy - person.baseline_cy >= self.drop_cy)

        if expired and person.state in ("candidate", "suspected", "recovering"):
            person.note("gap_expired_recheck")
            person.state = "candidate"
            person.low_ms = None
        if not obs.visible:
            # Missing target is recorded but never interpreted as recovery.
            person.note("target_lost_hold")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=False)

        if upright and person.baseline_cy is not None:
            person.upright_ms = obs.t_ms
        if low and still:
            person.low_ms = obs.t_ms if person.low_ms is None else person.low_ms
        elif not low:
            person.low_ms = None

        if person.state == "alert":
            # Recovery needs sustained visible upright geometry, not one normal.
            if upright and not low and person.baseline_cy is not None and obs.cy <= person.baseline_cy + 0.04:
                person.recover_ms = obs.t_ms if person.recover_ms is None else person.recover_ms
                if (obs.t_ms - person.recover_ms) / 1000.0 >= self.recover_s:
                    person.state = "recovering"
                    person.note("recovered_after_sustained_upright")
            else:
                person.recover_ms = None
                if low and flat and still:
                    person.note("alert_held_grounded")
                else:
                    person.note("alert_held_no_recovery_evidence")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=bool(low or flat or drop))

        if person.state == "recovering":
            if upright and not low:
                person.state = "idle"
                person.baseline_cy = obs.cy
                person.note("recovery_confirmed_idle")
            elif low and flat and still and drop:
                person.state = "alert"
                person.note("re_fall_after_recovery")
                return self._decision(canonical, person, emit=True, switched=switched,
                                      geometry_support=True)
            else:
                person.note("recovery_pending")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=False)

        grounded_time = (obs.t_ms - person.low_ms) / 1000.0 if person.low_ms else 0.0
        candidate = drop or explicit_fall or explicit_warn or (low and flat)
        suspected = ((drop and (low or flat)) or (low and flat and still) or
                     (explicit_fall and (drop or low or flat)) or
                     (explicit_warn and drop))
        alert_now = (low and flat and still and grounded_time >= self.landed_s and
                     (drop or explicit_fall or person.state == "suspected")) or \
                    (explicit_fall and (drop or low or flat))

        if alert_now:
            person.state = "alert"
            person.landed_ms = person.low_ms
            person.alert_ms = obs.t_ms
            person.event_id = f"{canonical}:{int(person.alert_ms)}"
            person.note("alert_grounded_drop" if drop else "alert_semantic_with_geometry")
            return self._decision(canonical, person, emit=True, switched=switched,
                                  geometry_support=True)
        if suspected:
            person.state = "suspected"
            person.note("suspected_" + ("drop" if drop else "grounded" if low and flat else "semantic"))
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=bool(drop or low or flat))
        if candidate:
            if person.state != "candidate":
                person.note("candidate")
            person.state = "candidate"
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=bool(drop or low or flat))
        person.state = "idle"
        person.note("idle_normal_observation")
        return self._decision(canonical, person, emit=False, switched=switched,
                              geometry_support=False)

    def _decision(self, person_id: str, person: _Person, *, emit: bool,
                  switched: bool, geometry_support: bool) -> Decision:
        level = "alert" if person.state in ("alert", "recovering") else (
            "warn" if person.state in ("suspected", "candidate") else "normal")
        decision = Decision(
            person_id=person_id,
            state=person.state,
            level=level,
            reason=person.reason,
            emit=emit,
            event_id=person.event_id,
            landed_ms=person.landed_ms if emit else None,
            first_alert_ms=person.alert_ms if emit else None,
            latency_ms=(round(person.alert_ms - person.landed_ms, 2)
                        if emit and person.alert_ms is not None and person.landed_ms is not None
                        else None),
            geometry_support=geometry_support,
            id_switch=switched,
            trail=list(person.trail),
        )
        self._last_decision[person_id] = decision
        return decision


def parse_dets(dets: str) -> dict[int, dict[str, float]]:
    """Parse the C++ ``#id label dx=.. dy=..`` trigger summary, tolerantly."""
    out: dict[int, dict[str, float]] = {}
    for chunk in str(dets or "").split(";"):
        chunk = chunk.strip()
        if not chunk.startswith("#"):
            continue
        head = chunk[1:].split()
        if not head:
            continue
        try:
            track_id = int(head[0])
        except ValueError:
            continue
        values: dict[str, float] = {}
        for token in head[1:]:
            if "=" in token:
                key, value = token.split("=", 1)
                try:
                    values[key] = float(value)
                except ValueError:
                    pass
        out[track_id] = values
    return out


def observations_from_trigger(trig: dict, alert: dict, t_ms: float,
                              fallback_center: bool = True) -> list[Observation]:
    """Build per-person observations from an exported trigger.

    ``boxes`` is an optional C++ field with normalised geometry. When absent,
    only the primary ``center`` is available; missing geometry is recorded as
    None rather than guessed.
    """
    dets = parse_dets(trig.get("dets", ""))
    level = alert.get("level", "normal")
    text = alert.get("description", "")
    boxes = trig.get("boxes") or []
    if isinstance(boxes, dict):
        boxes = boxes.get("people") or boxes.get("boxes") or []
    observations: list[Observation] = []
    for box in boxes:
        try:
            person_id = str(box.get("id", box.get("track_id", "?")))
            motion = dets.get(int(person_id), {})
            dx, dy = motion.get("dx", 0.0), motion.get("dy", 0.0)
            observations.append(Observation(
                person_id=person_id,
                t_ms=t_ms,
                cx=box.get("cx"),
                cy=box.get("cy"),
                w=box.get("w"),
                h=box.get("h"),
                vlm_level=level,
                vlm_text=text,
                motion_px_s=float((dx * dx + dy * dy) ** 0.5),
            ))
        except (TypeError, ValueError):
            continue
    if not observations and fallback_center and trig.get("center"):
        try:
            cx, cy = (float(v) for v in trig["center"][:2])
        except (TypeError, ValueError):
            return []
        observations.append(Observation(person_id="primary", t_ms=t_ms, cx=cx, cy=cy,
                                        vlm_level=level, vlm_text=text))
    return observations
