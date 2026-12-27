"""Per-person temporal fall judgement (Phase 5.1-A1, revised in A2).

Pure standard library so the same state machine can be exercised offline in
tests and imported by the Jetson VLM worker without extra dependencies.

Phase 5.1-A2 corrections (all driven by Codex review findings):

  * **D1 timing conflict.** The A1 state machine only ever saw samples when
    the *semantic* trigger fired (3 s cooldown in ``src/event_sim.cpp``),
    while the tracker itself expired a person after ``max_gap_s`` = 2 s.
    A 3 s cadence therefore never reached ``alert``: the person was reset to
    ``candidate`` before the grounded evidence could accumulate. The state
    machine now keeps its evidence across gaps up to ``evidence_stale_s`` and
    the *visual* track stream feeds it independently of the semantic path
    (see ``src/fall_tracker.py``), so the cadence is the camera cadence.

  * **D2 non-person false alert.** ``low and flat and still`` alone used to
    be enough once ``grounded_time`` exceeded ``landed_s``, because the
    ``person.state == "suspected"`` branch re-armed the alert without any
    drop evidence. A1's own "static lying" test only passed because the
    stream started at exactly ``t = 0``, where ``if person.low_ms`` treated a
    0 ms timestamp as "no evidence yet". The alert now *requires* a drop
    from an upright baseline or explicit semantic fall evidence, and
    non-person targets (a "cell phone" box) never enter the state machine.

  * **Frame-correct aspect ratio.** ``w``/``h`` are normalised by different
    denominators (frame width vs frame height), so ``h / w`` is only an
    aspect ratio for a square frame. When the frame size is known the true
    pixel aspect ``(h*frame_h) / (w*frame_w)`` is used.

  * **Per-person isolation.** Evidence from one person never upgrades
    another person's record.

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
EXERCISE_WORDS = (
    "瑜伽", "俯卧撑", "拉伸", "健身", "平板支撑", "深蹲", "仰卧起坐",
    "锻炼", "主动躺下", "躺下休息", "睡觉",
)

#: Labels that may ever produce a fall decision. Anything else (a detected
#: "cell phone", a "laptop", ...) is a different physical object and must not
#: be judged as a falling body.
PERSON_LABELS = frozenset({"person", "human", "pedestrian", "人"})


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
    label: str = "person"
    frame_w: float | None = None      # source frame size, for a true aspect ratio
    frame_h: float | None = None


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
    grounded_ms: float | None = None
    recovery_ms: float | None = None
    trail: list[str] = field(default_factory=list)
    rapid_drop: bool = False
    controlled_descent: bool = False
    periodic_motion: bool = False
    edge_truncated: bool = False


@dataclass
class _Person:
    state: str = "idle"               # idle / candidate / suspected / alert / recovering
    events: deque = field(default_factory=lambda: deque(maxlen=8))
    history: deque = field(default_factory=lambda: deque(maxlen=50))
    baseline_cy: float | None = None
    baseline_h: float | None = None
    baseline_w: float | None = None
    upright_ms: float | None = None
    low_ms: float | None = None       # continuous grounded-and-still start time
    land_ms: float | None = None
    recover_ms: float | None = None
    alert_ms: float | None = None
    landed_ms: float | None = None
    exercise_seen_ms: float | None = None
    high_motion_streak: int = 0
    event_id: str = ""
    last_seen_ms: float = -1e18
    last_cx: float | None = None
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
                 evidence_stale_s: float = 10.0,
                 link_s: float = 0.40,
                 min_fall_vel_h_s: float = 0.22,
                 controlled_descent_s: float = 2.50,
                 edge_margin: float = 0.03,
                 periodic_amp: float = 0.06,
                 periodic_reversals: int = 4,
                 prune_idle_s: float = 60.0) -> None:
        self.drop_cy = drop_cy
        self.low_cy = low_cy
        self.upright_aspect = upright_aspect
        self.flat_aspect = flat_aspect
        self.still_px_s = still_px_s
        self.landed_s = landed_s
        self.recover_s = recover_s
        self.max_gap_s = max_gap_s
        self.evidence_stale_s = evidence_stale_s
        self.link_s = link_s
        self.min_fall_vel_h_s = min_fall_vel_h_s
        self.controlled_descent_s = controlled_descent_s
        self.edge_margin = edge_margin
        self.periodic_amp = periodic_amp
        self.periodic_reversals = periodic_reversals
        self.prune_idle_s = prune_idle_s
        self._people: dict[str, _Person] = {}
        self._aliases: dict[str, str] = {}
        self._last_decision: dict[str, Decision] = {}
        self._last_prune_ms: float = -1e18

    def reset(self) -> None:
        self._people.clear()
        self._aliases.clear()
        self._last_decision.clear()
        self._last_prune_ms = -1e18

    def prune_stale(self, now_ms: float, max_idle_s: float | None = None) -> int:
        """Evict inactive tracks and aliases so 24/7 operation stays bounded."""
        limit_ms = (self.prune_idle_s if max_idle_s is None else float(max_idle_s)) * 1000.0
        stale_keys = [
            key for key, person in self._people.items()
            if person.last_seen_ms > -1e17 and (now_ms - person.last_seen_ms) > limit_ms
        ]
        for key in stale_keys:
            self._people.pop(key, None)
            self._last_decision.pop(key, None)
        if stale_keys:
            stale_set = set(stale_keys)
            for alias in [a for a, target in self._aliases.items() if target in stale_set]:
                self._aliases.pop(alias, None)
        return len(stale_keys)

    def _resolve(self, person_id: str, obs: Observation) -> tuple[str, _Person, bool]:
        """Return canonical id, person state, and whether an ID switch was linked."""
        canonical = self._aliases.get(person_id, person_id)
        if canonical in self._people:
            return canonical, self._people[canonical], False
        # A new ID may be an ID switch: only link to a recently seen active
        # person with a similar vertical/horizontal position and height. Never
        # merge two simultaneously visible people on opposite sides.
        for key, person in self._people.items():
            if person.state not in ("candidate", "suspected", "alert", "recovering"):
                continue
            if obs.t_ms - person.last_seen_ms > self.link_s * 1000.0:
                continue
            if person.last_cy is None or obs.cy is None:
                continue
            if abs(person.last_cy - obs.cy) > 0.10:
                continue
            if person.last_cx is not None and obs.cx is not None and abs(person.last_cx - obs.cx) > 0.15:
                continue
            if person.last_h is not None and obs.h is not None and abs(person.last_h - obs.h) > 0.20:
                continue
            self._aliases[person_id] = key
            person.note(f"id_switch:{person_id}->{key}")
            return key, person, True
        person = _Person()
        self._people[canonical] = person
        return canonical, person, False

    def _is_edge_truncated(self, obs: Observation, person: _Person) -> bool:
        """Whether the bounding box is being clipped by exiting a frame boundary.

        A real fall onto the floor often touches the bottom of the frame while
        sprawling much wider than the standing width. Bottom-edge truncation
        therefore only fires when the box did NOT widen like a horizontal sprawl.
        """
        if obs.cx is None or obs.cy is None or obs.w is None or obs.h is None:
            return False
        m = self.edge_margin
        x1 = obs.cx - 0.5 * obs.w
        x2 = obs.cx + 0.5 * obs.w
        y2 = obs.cy + 0.5 * obs.h
        widened = (
            person.baseline_w is not None and person.baseline_w > 0.02 and
            obs.w >= person.baseline_w * 1.45
        )
        if (x1 <= m or x2 >= 1.0 - m) and not widened:
            return True
        if y2 >= 1.0 - m and not widened:
            return True
        return False

    def _analyze_dynamics(self, person: _Person, now_ms: float) -> tuple[float, int, float, bool]:
        """Analyze recent trajectory: (peak_drop_vel_h_s, descent_samples, descent_s, periodic)."""
        pts = [p for p in person.history if (now_ms - p[0]) <= 5000.0 and p[2] is not None]
        if len(pts) < 2:
            return 0.0, 0, 0.0, False

        ref_h = person.baseline_h if (person.baseline_h and person.baseline_h > 0.05) else 0.50
        peak_vel = 0.0
        descent_samples = 0
        descent_start_ms: float | None = None
        descent_end_ms: float | None = None

        for i in range(1, len(pts)):
            t0, _, cy0, _, _, _ = pts[i - 1]
            t1, _, cy1, _, _, _ = pts[i]
            dt = (t1 - t0) / 1000.0
            if dt <= 1e-4:
                continue
            dcy = cy1 - cy0
            if dcy > 0.002:
                vel = dcy / (ref_h * dt)
                if vel > peak_vel:
                    peak_vel = vel
                descent_samples += 1
                if descent_start_ms is None:
                    descent_start_ms = t0
                descent_end_ms = t1

        descent_s = ((descent_end_ms - descent_start_ms) / 1000.0
                     if descent_start_ms is not None and descent_end_ms is not None else 0.0)

        # Count significant vertical direction reversals in the lower/exercise
        # band to catch push-ups, squats, and rhythmic body oscillations
        # without being triggered by walking jitter or flat-on-floor mask noise.
        reversals = 0
        direction = 0  # +1 moving down, -1 moving up
        low_pts = [p for p in pts if p[2] >= self.low_cy - 0.05]
        if len(low_pts) >= 4:
            # Remove single-frame 10Hz mask/detector spikes before counting
            # rhythmic exercise reversals (preserves real >=250ms push-up cycles).
            filtered_cys = [p[2] for p in low_pts]
            for i in range(1, len(low_pts) - 1):
                dt_prev = low_pts[i][0] - low_pts[i - 1][0]
                dt_next = low_pts[i + 1][0] - low_pts[i][0]
                if dt_prev <= 150.0 and dt_next <= 150.0:
                    a, b, c = low_pts[i - 1][2], low_pts[i][2], low_pts[i + 1][2]
                    filtered_cys[i] = sorted((a, b, c))[1]
            # Flat-on-floor noise sits near the very bottom (min cy >= 0.75)
            # whereas push-ups/squats rise above that band.
            if min(filtered_cys) < 0.75:
                extreme_cy = filtered_cys[0]
                for cy in filtered_cys[1:]:
                    diff = cy - extreme_cy
                    if direction == 0:
                        if abs(diff) >= self.periodic_amp:
                            direction = 1 if diff > 0 else -1
                            extreme_cy = cy
                    elif direction == 1:
                        if cy > extreme_cy:
                            extreme_cy = cy
                        elif extreme_cy - cy >= self.periodic_amp:
                            reversals += 1
                            direction = -1
                            extreme_cy = cy
                    else:
                        if cy < extreme_cy:
                            extreme_cy = cy
                        elif cy - extreme_cy >= self.periodic_amp:
                            reversals += 1
                            direction = 1
                            extreme_cy = cy

        return peak_vel, descent_samples, descent_s, reversals >= self.periodic_reversals

    @staticmethod
    def _aspect(obs: Observation) -> float | None:
        """True pixel aspect ratio (height / width), or ``None`` if unknown.

        ``w`` and ``h`` are normalised by the frame width and the frame height
        respectively, so their ratio only equals a pixel aspect ratio for a
        square frame. When the frame size is known it is folded in.
        """
        if not obs.w or not obs.h:
            return None
        if obs.frame_w and obs.frame_h:
            return (obs.h * obs.frame_h) / (obs.w * obs.frame_w)
        return obs.h / obs.w

    @staticmethod
    def is_person(label: str | None) -> bool:
        """Only a person can fall; every other detection is a different object."""
        return str(label or "").strip().lower() in PERSON_LABELS

    def observe(self, obs: Observation) -> Decision:
        # A non-person detection never enters the fall state machine. A phone
        # box with the same geometry as a lying body must not alert.
        if not self.is_person(obs.label):
            return Decision(person_id=obs.person_id, state="idle",
                            level="normal", reason="non_person_target",
                            emit=False)

        canonical, person, switched = self._resolve(obs.person_id, obs)
        if obs.t_ms - self._last_prune_ms >= 10000.0:
            self._last_prune_ms = obs.t_ms
            self.prune_stale(obs.t_ms)

        first_seen = person.last_seen_ms <= -1e17
        fall_word = any(word in obs.vlm_text for word in FALL_WORDS)
        explicit_fall = obs.vlm_level == "alert" and fall_word
        explicit_warn = obs.vlm_level == "warn" and fall_word
        exercise_word = (obs.vlm_level == "normal" and
                         any(word in obs.vlm_text for word in EXERCISE_WORDS))
        if exercise_word:
            person.exercise_seen_ms = max(obs.t_ms, person.exercise_seen_ms or -1e18)

        # Guard against out-of-order VLM callbacks arriving with an older
        # trigger_ms than the continuous 10 Hz track stream: never rewind
        # last_seen_ms or corrupt the trajectory window.
        if not first_seen and obs.t_ms < person.last_seen_ms - 1.0:
            if explicit_fall and person.state in ("candidate", "suspected"):
                person.state = "alert"
                person.alert_ms = person.last_seen_ms
                person.event_id = f"{canonical}:{int(person.alert_ms)}"
                person.note("alert_semantic_late_arrival")
                return self._decision(canonical, person, emit=True, switched=switched,
                                      geometry_support=True)
            person.note("out_of_order_observation_ignored")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=person.state in ("suspected", "alert", "candidate"))

        gap_s = 0.0 if first_seen else (obs.t_ms - person.last_seen_ms) / 1000.0
        person.last_seen_ms = obs.t_ms

        # D1: a sampling gap must not destroy accumulated evidence. The
        # evidence only goes stale after a long absence, and then the person
        # needs a fresh baseline before a new fall can be raised.
        if not first_seen and gap_s > self.evidence_stale_s:
            person.note("evidence_stale_rebaseline")
            person.state = "idle"
            person.baseline_cy = None
            person.baseline_h = None
            person.baseline_w = None
            person.upright_ms = None
            person.low_ms = None
            person.landed_ms = None
            person.recover_ms = None
            person.alert_ms = None
            person.exercise_seen_ms = None
            person.history.clear()

        if obs.visible and obs.cy is not None:
            person.last_cx = obs.cx
            person.last_cy = obs.cy
            person.last_h = obs.h
            person.history.append((obs.t_ms, obs.cx, obs.cy, obs.w, obs.h, obs.motion_px_s))

        aspect = self._aspect(obs)
        upright = aspect is not None and aspect >= self.upright_aspect
        flat = aspect is not None and aspect <= self.flat_aspect
        low = obs.cy is not None and obs.cy >= self.low_cy
        still = obs.motion_px_s <= self.still_px_s
        edge_truncated = obs.visible and self._is_edge_truncated(obs, person)

        # Sliding upright baseline: initialize on first upright frame, and
        # gently adapt while idle/upright so walking closer/farther from the
        # camera does not leave a permanently stale baseline.
        if obs.visible and upright and not low:
            if person.baseline_cy is None:
                person.baseline_cy = obs.cy
                person.baseline_h = obs.h
                person.baseline_w = obs.w
                person.upright_ms = obs.t_ms
                person.note("baseline_upright")
            elif person.state == "idle":
                if obs.cy is not None:
                    person.baseline_cy = 0.75 * person.baseline_cy + 0.25 * obs.cy
                if obs.h is not None:
                    person.baseline_h = (obs.h if person.baseline_h is None
                                         else 0.75 * person.baseline_h + 0.25 * obs.h)
                if obs.w is not None:
                    person.baseline_w = (obs.w if person.baseline_w is None
                                         else 0.75 * person.baseline_w + 0.25 * obs.w)
                person.upright_ms = obs.t_ms

        drop = (person.baseline_cy is not None and obs.cy is not None and
                obs.cy - person.baseline_cy >= self.drop_cy)
        peak_vel, descent_samples, descent_s, periodic_motion = self._analyze_dynamics(person, obs.t_ms)
        controlled_descent = (
            drop and descent_samples >= 4 and
            descent_s >= self.controlled_descent_s and
            peak_vel < self.min_fall_vel_h_s
        )
        rapid_drop = drop and not controlled_descent
        recent_exercise = (
            person.exercise_seen_ms is not None and
            (obs.t_ms - person.exercise_seen_ms) <= 4000.0
        )

        if not obs.visible:
            # Missing target is recorded but never interpreted as recovery
            # or as a fall.
            person.note("target_lost_hold")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=False)

        if upright and person.baseline_cy is not None:
            person.upright_ms = obs.t_ms
        if low and still:
            # D2: ``low_ms`` is the grounded-and-still start time.
            # Use ``is not None`` so a landing at exactly t=0 is kept.
            person.high_motion_streak = 0
            if person.low_ms is None:
                person.low_ms = obs.t_ms
                if person.landed_ms is None:
                    person.landed_ms = obs.t_ms
        elif not low:
            person.high_motion_streak = 0
            person.low_ms = None
            person.landed_ms = None
        else:
            # Low but motion_px_s > still_px_s: tolerate jitter while flat on
            # the floor, but reset stillness on sustained high motion when not
            # flat on the floor (e.g. push-ups, rolling, crawling).
            if obs.motion_px_s > self.still_px_s * 2.0 and (not flat or (obs.cy is not None and obs.cy < 0.75)):
                person.high_motion_streak += 1
                if person.state != "alert" and person.high_motion_streak >= 2:
                    person.low_ms = None
            else:
                person.high_motion_streak = 0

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
                                  geometry_support=bool(low or flat or drop),
                                  rapid_drop=rapid_drop,
                                  controlled_descent=controlled_descent,
                                  periodic_motion=periodic_motion,
                                  edge_truncated=edge_truncated)

        if person.state == "recovering":
            if upright and not low:
                person.state = "idle"
                person.baseline_cy = obs.cy
                if obs.h is not None:
                    person.baseline_h = obs.h
                person.note("recovery_confirmed_idle")
            elif low and flat and still and rapid_drop and not edge_truncated and not periodic_motion:
                person.state = "alert"
                person.note("re_fall_after_recovery")
                return self._decision(canonical, person, emit=True, switched=switched,
                                      geometry_support=True, rapid_drop=rapid_drop)
            else:
                person.note("recovery_pending")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=False,
                                  rapid_drop=rapid_drop,
                                  controlled_descent=controlled_descent,
                                  periodic_motion=periodic_motion,
                                  edge_truncated=edge_truncated)

        grounded_s = ((obs.t_ms - person.low_ms) / 1000.0
                      if person.low_ms is not None else 0.0)

        # Edge-truncated exit, periodic exercise (push-ups/squats), controlled
        # slow descent (yoga/lying down), or explicit VLM exercise counter-evidence
        # suppress purely geometric fall alerts (explicit VLM fall can still
        # trigger if accompanied by geometry).
        geometric_blocked_reason = ""
        if edge_truncated:
            geometric_blocked_reason = "edge_truncated_hold"
        elif periodic_motion:
            geometric_blocked_reason = "suppressed_periodic_motion"
        elif controlled_descent:
            geometric_blocked_reason = "controlled_slow_descent"
        elif recent_exercise and not rapid_drop:
            geometric_blocked_reason = "suppressed_exercise_semantic"

        geometric_alert = (
            rapid_drop and not geometric_blocked_reason and
            low and flat and still and grounded_s >= self.landed_s
        )
        semantic_alert = explicit_fall and (drop or low or flat) and not edge_truncated
        alert_now = geometric_alert or semantic_alert

        suspected = ((drop and (low or flat)) or (low and flat and still) or
                     (explicit_fall and (drop or low or flat)) or
                     (explicit_warn and drop))

        if alert_now:
            person.state = "alert"
            person.landed_ms = person.low_ms if person.low_ms is not None else obs.t_ms
            person.alert_ms = obs.t_ms
            person.event_id = f"{canonical}:{int(person.alert_ms)}"
            person.note("alert_grounded_drop" if geometric_alert else "alert_semantic_with_geometry")
            return self._decision(canonical, person, emit=True, switched=switched,
                                  geometry_support=True,
                                  rapid_drop=rapid_drop,
                                  controlled_descent=controlled_descent,
                                  periodic_motion=periodic_motion,
                                  edge_truncated=edge_truncated)
        if suspected:
            person.state = "suspected"
            reason = geometric_blocked_reason or (
                "suspected_" + ("drop" if drop else "grounded" if low and flat else "semantic")
            )
            person.note(reason)
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=bool(drop or low or flat),
                                  rapid_drop=rapid_drop,
                                  controlled_descent=controlled_descent,
                                  periodic_motion=periodic_motion,
                                  edge_truncated=edge_truncated)
        if low and flat:
            person.state = "candidate"
            person.note(geometric_blocked_reason or "candidate_static_lying_no_drop")
            return self._decision(canonical, person, emit=False, switched=switched,
                                  geometry_support=True,
                                  rapid_drop=rapid_drop,
                                  controlled_descent=controlled_descent,
                                  periodic_motion=periodic_motion,
                                  edge_truncated=edge_truncated)
        person.state = "idle"
        person.note(geometric_blocked_reason or "idle_normal_observation")
        return self._decision(canonical, person, emit=False, switched=switched,
                              geometry_support=False,
                              rapid_drop=rapid_drop,
                              controlled_descent=controlled_descent,
                              periodic_motion=periodic_motion,
                              edge_truncated=edge_truncated)

    def _decision(self, person_id: str, person: _Person, *, emit: bool,
                  switched: bool, geometry_support: bool,
                  rapid_drop: bool = False, controlled_descent: bool = False,
                  periodic_motion: bool = False, edge_truncated: bool = False) -> Decision:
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
            grounded_ms=person.low_ms,
            recovery_ms=person.recover_ms,
            trail=list(person.trail),
            rapid_drop=rapid_drop,
            controlled_descent=controlled_descent,
            periodic_motion=periodic_motion,
            edge_truncated=edge_truncated,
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


def parse_dets_labels(dets: str) -> dict[int, str]:
    """Per-track label from the C++ ``#id label dx=..`` summary."""
    out: dict[int, str] = {}
    for chunk in str(dets or "").split(";"):
        chunk = chunk.strip()
        if not chunk.startswith("#"):
            continue
        head = chunk[1:].split()
        if len(head) < 2:
            continue
        try:
            track_id = int(head[0])
        except ValueError:
            continue
        out[track_id] = head[1]
    return out


def observations_from_trigger(trig: dict, alert: dict, t_ms: float,
                              fallback_center: bool = True) -> list[Observation]:
    """Build per-person observations from an exported trigger.

    ``boxes`` is an optional C++ field with normalised geometry. When absent,
    only the primary ``center`` is available; missing geometry is recorded as
    None rather than guessed. The per-box ``label`` decides whether the track
    may be judged as a person at all.
    """
    dets = parse_dets(trig.get("dets", ""))
    labels = parse_dets_labels(trig.get("dets", ""))
    level = alert.get("level", "normal")
    text = alert.get("description", "")
    boxes = trig.get("boxes") or []
    if isinstance(boxes, dict):
        boxes = boxes.get("people") or boxes.get("boxes") or []
    frame_w = trig.get("frame_w")
    frame_h = trig.get("frame_h")
    observations: list[Observation] = []
    for box in boxes:
        try:
            person_id = str(box.get("id", box.get("track_id", "?")))
            motion = dets.get(int(person_id), {})
            dx, dy = motion.get("dx", 0.0), motion.get("dy", 0.0)
            label = box.get("label") or labels.get(int(person_id), "")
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
                label=str(label),
                frame_w=frame_w,
                frame_h=frame_h,
            ))
        except (TypeError, ValueError):
            continue
    if not observations and fallback_center and trig.get("center"):
        try:
            cx, cy = (float(v) for v in trig["center"][:2])
        except (TypeError, ValueError):
            return []
        observations.append(Observation(person_id="primary", t_ms=t_ms, cx=cx, cy=cy,
                                        vlm_level=level, vlm_text=text,
                                        frame_w=frame_w, frame_h=frame_h))
    return observations
