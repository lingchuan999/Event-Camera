"""P1: Lightweight temporal multi-action classifier over COCO-17 pose sequences.

Designed for Jetson Orin Nano Super (7.4 GiB unified memory): runs in <0.1 ms
per person on a 3-second sliding window of aspect-correct PoseFeatures
(10-15 Hz) and separates 8 actions that 2D bounding boxes alone cannot
distinguish:

  - fall       (真摔倒: torso-normalised rapid hip/head drop + tilt/collapse + unrecovered)
  - pushup     (俯卧撑: horizontal torso + wrist support + >=2 cyclic elbow oscillations)
  - yoga       (瑜伽/平板支撑: controlled posture/hold or wrist-supported stretch)
  - lie_down   (主动躺下: slow controlled transition to horizontal)
  - squat      (深蹲: upright torso + deep cyclic knee flexion + hip recovery)
  - bend       (弯腰: forward torso tilt with elevated hips & straight legs)
  - sit        (坐下: upright torso + bent knees + stable low motion)
  - stand_walk (站立/行走: upright torso + straight legs)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

try:
    from pose_features import PoseFeatures, extract_pose_features
except ImportError:
    from src.pose_features import PoseFeatures, extract_pose_features

ACTION_LABELS_ZH = {
    "fall": "摔倒",
    "pushup": "俯卧撑",
    "yoga": "瑜伽",
    "lie_down": "主动躺下",
    "squat": "深蹲",
    "bend": "弯腰",
    "sit": "坐下",
    "stand_walk": "站立行走",
    "unknown": "未知",
}


@dataclass
class ActionPrediction:
    action: str
    action_zh: str
    confidence: float
    level: str                 # normal / warn / alert
    reason: str
    peak_hip_vel: float = 0.0
    torso_angle_deg: float | None = None
    elbow_range_deg: float = 0.0
    knee_min_deg: float | None = None


@dataclass
class _TrackState:
    window: deque
    ref_torso_len: float | None = None
    fall_candidate_ms: float | None = None
    fall_landed_ms: float | None = None
    fall_confirmed: bool = False


def _count_reversals(values: list[float], min_amp: float) -> int:
    reversals = 0
    direction = 0
    if len(values) < 3:
        return 0
    extreme = values[0]
    for v in values[1:]:
        diff = v - extreme
        if direction == 0:
            if abs(diff) >= min_amp:
                direction = 1 if diff > 0 else -1
                extreme = v
        elif direction == 1:
            if v > extreme:
                extreme = v
            elif extreme - v >= min_amp:
                reversals += 1
                direction = -1
                extreme = v
        else:
            if v < extreme:
                extreme = v
            elif v - extreme >= min_amp:
                reversals += 1
                direction = 1
                extreme = v
    return reversals


class ActionTemporalClassifier:
    """Per-person sliding-window multi-action classifier."""

    def __init__(self, *, window_s: float = 3.5, max_samples: int = 60,
                 rapid_hip_vel: float = 1.35,
                 rapid_head_vel: float = 1.80,
                 hip_drop_ratio: float = 0.65,
                 head_drop_ratio: float = 0.90,
                 tilt_change_deg: float = 38.0,
                 horizontal_deg: float = 55.0,
                 fall_confirm_s: float = 0.40,
                 candidate_hold_s: float = 1.50) -> None:
        self.window_s = float(window_s)
        self.max_samples = int(max_samples)
        self.rapid_hip_vel = float(rapid_hip_vel)
        self.rapid_head_vel = float(rapid_head_vel)
        self.hip_drop_ratio = float(hip_drop_ratio)
        self.head_drop_ratio = float(head_drop_ratio)
        self.tilt_change_deg = float(tilt_change_deg)
        self.horizontal_deg = float(horizontal_deg)
        self.fall_confirm_s = float(fall_confirm_s)
        self.candidate_hold_s = float(candidate_hold_s)
        self._states: dict[str, _TrackState] = {}

    def reset(self, person_id: str | None = None) -> None:
        if person_id is None:
            self._states.clear()
        else:
            self._states.pop(person_id, None)

    def observe_keypoints(self, person_id: str, kps: Sequence[Sequence[float]],
                          t_ms: float, *, frame_w: float = 1.0,
                          frame_h: float = 1.0) -> ActionPrediction:
        feat = extract_pose_features(kps, t_ms, frame_w=frame_w, frame_h=frame_h)
        return self.observe(person_id, feat)

    def observe(self, person_id: str, feat: PoseFeatures) -> ActionPrediction:
        st = self._states.get(person_id)
        if st is None:
            st = _TrackState(window=deque(maxlen=self.max_samples))
            self._states[person_id] = st
        st.window.append(feat)
        cutoff = feat.t_ms - self.window_s * 1000.0
        while len(st.window) > 1 and st.window[0].t_ms < cutoff:
            st.window.popleft()
        return self._classify(st, list(st.window))

    def _classify(self, st: _TrackState, pts: list[PoseFeatures]) -> ActionPrediction:
        cur = pts[-1]
        if cur.valid_ratio < 0.25 or cur.torso_angle_deg is None:
            # Brief occlusion during a fall candidate does not wipe the candidate.
            if st.fall_confirmed:
                return ActionPrediction("fall", ACTION_LABELS_ZH["fall"], 0.85, "alert", "fall_held_occlusion")
            return ActionPrediction("unknown", ACTION_LABELS_ZH["unknown"], 0.0, "normal", "low_keypoint_visibility")

        # Update standing reference torso length when upright.
        if cur.torso_angle_deg < 35.0 and cur.torso_length and cur.torso_length > 0.05:
            if st.ref_torso_len is None:
                st.ref_torso_len = cur.torso_length
            else:
                st.ref_torso_len = 0.8 * st.ref_torso_len + 0.2 * cur.torso_length

        torso_lens = [p.torso_length for p in pts if p.torso_length and p.torso_length > 0.05]
        ref_len = st.ref_torso_len or (max(torso_lens) if torso_lens else 0.22)

        # 1. Compute scale-normalised trajectory dynamics over 0.25-0.6s spans
        # (avoids single-frame 10Hz keypoint-swap spikes while staying sensitive
        # to real 0.3-0.8s falls).
        peak_hip_vel = 0.0
        peak_head_vel = 0.0
        peak_tilt_vel = 0.0
        n = len(pts)
        for i in range(1, n):
            # Pick a lookback point ~0.25-0.60s earlier when available.
            j = i - 1
            while j > 0 and (pts[i].t_ms - pts[j].t_ms) < 250.0:
                j -= 1
            dt = (pts[i].t_ms - pts[j].t_ms) / 1000.0
            if dt <= 1e-4 or dt > 1.5:
                continue
            if pts[i].hip_y is not None and pts[j].hip_y is not None:
                vel = (pts[i].hip_y - pts[j].hip_y) / (ref_len * dt)
                if vel > peak_hip_vel:
                    peak_hip_vel = vel
            if pts[i].head_y is not None and pts[j].head_y is not None:
                hvel = (pts[i].head_y - pts[j].head_y) / (ref_len * dt)
                if hvel > peak_head_vel:
                    peak_head_vel = hvel
            if pts[i].torso_angle_deg is not None and pts[j].torso_angle_deg is not None:
                tvel = (pts[i].torso_angle_deg - pts[j].torso_angle_deg) / dt
                if tvel > peak_tilt_vel:
                    peak_tilt_vel = tvel

        hips = [p.hip_y for p in pts if p.hip_y is not None]
        heads = [p.head_y for p in pts if p.head_y is not None]
        hip_drop = (hips[-1] - min(hips)) if len(hips) >= 2 else 0.0
        head_drop = (heads[-1] - min(heads)) if len(heads) >= 2 else 0.0
        hip_range = (max(hips) - min(hips)) if len(hips) >= 2 else 0.0

        angles = [p.torso_angle_deg for p in pts if p.torso_angle_deg is not None]
        min_angle = min(angles) if angles else cur.torso_angle_deg
        angle_delta = cur.torso_angle_deg - min_angle

        elbows = [p.elbow_angle_deg for p in pts if p.elbow_angle_deg is not None]
        elbow_range = (max(elbows) - min(elbows)) if len(elbows) >= 2 else 0.0
        elbow_reversals = _count_reversals(elbows, min_amp=25.0)

        knees = [p.knee_angle_deg for p in pts if p.knee_angle_deg is not None]
        knee_min = min(knees) if knees else None
        knee_range = (max(knees) - min(knees)) if len(knees) >= 2 else 0.0

        recent = pts[-min(len(pts), 6):]
        wrist_support_ratio = sum(1 for p in recent if p.wrist_support) / len(recent)
        is_horizontal = cur.torso_angle_deg >= self.horizontal_deg
        low_head = cur.head_above_hip is not None and cur.head_above_hip <= 0.45 * ref_len
        frontal_collapse = (
            hip_drop >= 1.15 * ref_len and
            head_drop >= 1.50 * ref_len and
            (cur.hip_y is not None and cur.hip_y >= 0.72)
        )
        collapsed_posture = is_horizontal or (cur.torso_angle_deg >= 42.0 and low_head) or frontal_collapse

        # Clear confirmed fall only after sustained upright recovery.
        if st.fall_confirmed:
            if cur.torso_angle_deg < 30.0 and not low_head and hip_drop < 0.25 * ref_len:
                st.fall_confirmed = False
                st.fall_candidate_ms = None
                st.fall_landed_ms = None
            else:
                return ActionPrediction(
                    "fall", ACTION_LABELS_ZH["fall"], 0.92, "alert",
                    "fall_confirmed_unrecovered",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )

        # 2. Fall priority check (handles lateral, frontal/rear, and sitting-to-fall).
        # A real fall must involve hip descent (bending the head forward without
        # hip drop is 'bend', not 'fall'), and must not be cyclic push-ups.
        is_cyclic_pushup = (
            is_horizontal and wrist_support_ratio >= 0.5 and
            elbow_range >= 35.0 and elbow_reversals >= 3
        )
        rapid_drop_event = (
            hip_drop >= self.hip_drop_ratio * ref_len and
            peak_hip_vel >= self.rapid_hip_vel and
            (peak_head_vel >= self.rapid_head_vel or angle_delta >= self.tilt_change_deg)
        )
        high_impact_collapse = (
            hip_drop >= 0.85 * ref_len and
            peak_hip_vel >= 3.20 and
            peak_head_vel >= 3.80
        )

        if (rapid_drop_event or high_impact_collapse) and not is_cyclic_pushup:
            if st.fall_candidate_ms is None:
                st.fall_candidate_ms = cur.t_ms

        candidate_active = (
            st.fall_candidate_ms is not None and
            (cur.t_ms - st.fall_candidate_ms) <= self.candidate_hold_s * 1000.0
        )
        if not candidate_active:
            st.fall_candidate_ms = None
            st.fall_landed_ms = None

        if candidate_active and collapsed_posture and not is_cyclic_pushup:
            if st.fall_landed_ms is None:
                st.fall_landed_ms = cur.t_ms
            landed_s = (cur.t_ms - st.fall_landed_ms) / 1000.0
            required_s = 0.20 if high_impact_collapse else self.fall_confirm_s
            # Require sustained unrecovered collapsed posture after landing so
            # fast bending/sitting does not trigger a false alert and real falls
            # fire right after landing rather than mid-air.
            if landed_s >= required_s:
                st.fall_confirmed = True
                return ActionPrediction(
                    "fall", ACTION_LABELS_ZH["fall"], 0.92, "alert",
                    "abrupt_hip_drop_and_torso_collapse",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )
        elif not collapsed_posture:
            st.fall_landed_ms = None

        # 3. Horizontal / near-ground non-fall postures: pushup vs yoga vs lie_down.
        if is_horizontal:
            if is_cyclic_pushup:
                return ActionPrediction(
                    "pushup", ACTION_LABELS_ZH["pushup"], 0.90, "normal",
                    "horizontal_wrist_support_cyclic_elbows",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )
            if wrist_support_ratio >= 0.5:
                return ActionPrediction(
                    "yoga", ACTION_LABELS_ZH["yoga"], 0.85, "normal",
                    "horizontal_controlled_wrist_support",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )
            return ActionPrediction(
                "lie_down", ACTION_LABELS_ZH["lie_down"], 0.78, "normal",
                "controlled_slow_horizontal_posture",
                peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                elbow_range_deg=elbow_range, knee_min_deg=knee_min,
            )

        # 4. Mid-tilt postures: yoga stretch / bend.
        if 35.0 <= cur.torso_angle_deg < self.horizontal_deg:
            if wrist_support_ratio >= 0.5:
                return ActionPrediction(
                    "yoga", ACTION_LABELS_ZH["yoga"], 0.82, "normal",
                    "tilted_wrist_supported_pose",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )
            if knee_min is None or cur.knee_angle_deg is None or cur.knee_angle_deg >= 125.0:
                return ActionPrediction(
                    "bend", ACTION_LABELS_ZH["bend"], 0.84, "normal",
                    "forward_torso_tilt_straight_legs",
                    peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                    elbow_range_deg=elbow_range, knee_min_deg=knee_min,
                )

        # 5. Upright postures: squat vs sit vs stand_walk.
        if knee_min is not None and knee_min < 115.0 and knee_range >= 30.0 and hip_range >= 0.25 * ref_len:
            return ActionPrediction(
                "squat", ACTION_LABELS_ZH["squat"], 0.86, "normal",
                "cyclic_deep_knee_flexion",
                peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                elbow_range_deg=elbow_range, knee_min_deg=knee_min,
            )

        if cur.knee_angle_deg is not None and cur.knee_angle_deg < 125.0:
            return ActionPrediction(
                "sit", ACTION_LABELS_ZH["sit"], 0.82, "normal",
                "upright_torso_bent_knees",
                peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
                elbow_range_deg=elbow_range, knee_min_deg=knee_min,
            )

        return ActionPrediction(
            "stand_walk", ACTION_LABELS_ZH["stand_walk"], 0.85, "normal",
            "upright_straight_legs",
            peak_hip_vel=peak_hip_vel, torso_angle_deg=cur.torso_angle_deg,
            elbow_range_deg=elbow_range, knee_min_deg=knee_min,
        )
