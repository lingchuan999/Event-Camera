"""P1: COCO 17-keypoint biomechanical feature extractor (YOLO11n-pose compatible).

Pure Python + math (zero extra memory overhead). Converts raw 17-keypoint
skeletons ``[(x, y, conf), ...]`` into scale-invariant posture features so
downstream temporal action classifiers can cleanly separate:
  - true falls vs yoga / plank / push-ups / controlled lying down
  - bending / squatting / sitting / standing & walking
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

# COCO-17 keypoint indices (standard YOLO11n-pose output order).
KP_NOSE = 0
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_ELBOW, KP_R_ELBOW = 7, 8
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_KNEE, KP_R_KNEE = 13, 14
KP_L_ANKLE, KP_R_ANKLE = 15, 16


@dataclass
class PoseFeatures:
    t_ms: float
    torso_angle_deg: float | None       # 0 = vertical upright, 90 = horizontal
    hip_y: float | None
    shoulder_y: float | None
    head_y: float | None
    ankle_y: float | None
    torso_length: float | None
    knee_angle_deg: float | None        # ~175 straight, <115 squat/sit
    elbow_angle_deg: float | None       # ~170 straight, <100 bent (push-up)
    wrist_support: bool                 # wrists near ground/supporting body
    head_above_hip: float | None        # positive when head is higher than hip
    valid_ratio: float
    bbox_h: float | None = None
    bbox_w: float | None = None


def _pt(kps: Sequence[Sequence[float]], idx: int, min_conf: float,
        sx: float = 1.0, sy: float = 1.0) -> tuple[float, float] | None:
    if idx >= len(kps):
        return None
    kp = kps[idx]
    if len(kp) < 2:
        return None
    conf = float(kp[2]) if len(kp) >= 3 else 1.0
    if conf < min_conf:
        return None
    return float(kp[0]) * sx, float(kp[1]) * sy


def _mid(a: tuple[float, float] | None, b: tuple[float, float] | None) -> tuple[float, float] | None:
    if a is not None and b is not None:
        return 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    return a or b


def _angle_deg(a: tuple[float, float] | None,
               b: tuple[float, float] | None,
               c: tuple[float, float] | None) -> float | None:
    """Interior angle ABC in degrees [0, 180]."""
    if a is None or b is None or c is None:
        return None
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_v = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def extract_pose_features(kps: Sequence[Sequence[float]], t_ms: float, *,
                          min_conf: float = 0.35,
                          frame_w: float = 1.0,
                          frame_h: float = 1.0) -> PoseFeatures:
    """Extract aspect-correct biomechanical features from COCO-17 keypoints.

    When ``frame_w`` and ``frame_h`` are supplied for normalised [0, 1]
    coordinates, angles and lengths are computed in true aspect-ratio space
    (scaled by ``frame_w / frame_h`` on x, keeping y in [0, 1]) so 4:3 and
    16:9 cameras do not distort joint or torso angles.
    """
    sx = (float(frame_w) / float(frame_h)) if (frame_w > 0 and frame_h > 0) else 1.0
    sy = 1.0
    nose = _pt(kps, KP_NOSE, min_conf, sx, sy)
    ls, rs = _pt(kps, KP_L_SHOULDER, min_conf, sx, sy), _pt(kps, KP_R_SHOULDER, min_conf, sx, sy)
    le, re = _pt(kps, KP_L_ELBOW, min_conf, sx, sy), _pt(kps, KP_R_ELBOW, min_conf, sx, sy)
    lw, rw = _pt(kps, KP_L_WRIST, min_conf, sx, sy), _pt(kps, KP_R_WRIST, min_conf, sx, sy)
    lh, rh = _pt(kps, KP_L_HIP, min_conf, sx, sy), _pt(kps, KP_R_HIP, min_conf, sx, sy)
    lk, rk = _pt(kps, KP_L_KNEE, min_conf, sx, sy), _pt(kps, KP_R_KNEE, min_conf, sx, sy)
    la, ra = _pt(kps, KP_L_ANKLE, min_conf, sx, sy), _pt(kps, KP_R_ANKLE, min_conf, sx, sy)

    core = (ls, rs, lh, rh, lk, rk, la, ra)
    valid_ratio = sum(1 for p in core if p is not None) / len(core)
    all_pts = [p for p in (nose, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra) if p is not None]
    bbox_w = (max(p[0] for p in all_pts) - min(p[0] for p in all_pts)) if len(all_pts) >= 2 else None
    bbox_h = (max(p[1] for p in all_pts) - min(p[1] for p in all_pts)) if len(all_pts) >= 2 else None

    shoulder = _mid(ls, rs)
    hip = _mid(lh, rh)
    ankle = _mid(la, ra)

    torso_angle = None
    torso_len = None
    if shoulder is not None and hip is not None:
        dx = shoulder[0] - hip[0]
        dy = hip[1] - shoulder[1]  # positive when shoulder is above hip (image y goes down)
        torso_len = math.hypot(dx, dy)
        if torso_len > 1e-6:
            # 0 deg = straight upright, 90 deg = horizontal, >90 = inverted
            torso_angle = math.degrees(math.atan2(abs(dx), dy))

    knees = [a for a in (_angle_deg(lh, lk, la), _angle_deg(rh, rk, ra)) if a is not None]
    knee_angle = sum(knees) / len(knees) if knees else None

    elbows = [a for a in (_angle_deg(ls, le, lw), _angle_deg(rs, re, rw)) if a is not None]
    elbow_angle = sum(elbows) / len(elbows) if elbows else None

    # Wrist support: wrists are placed below shoulders and near ground/ankle/hip
    # level while torso is tilted/horizontal (push-up, plank, cobra, yoga).
    wrists = [w for w in (lw, rw) if w is not None]
    wrist_support = False
    if wrists and shoulder is not None and hip is not None:
        wrist_y = max(w[1] for w in wrists)
        ref_ground = max(hip[1], ankle[1] if ankle is not None else hip[1])
        if wrist_y >= shoulder[1] + 0.04 and wrist_y >= ref_ground - 0.12:
            wrist_support = True

    head_y = nose[1] if nose is not None else (shoulder[1] - 0.05 if shoulder is not None else None)
    head_above_hip = (hip[1] - head_y) if (hip is not None and head_y is not None) else None

    return PoseFeatures(
        t_ms=float(t_ms),
        torso_angle_deg=torso_angle,
        hip_y=hip[1] if hip is not None else None,
        shoulder_y=shoulder[1] if shoulder is not None else None,
        head_y=head_y,
        ankle_y=ankle[1] if ankle is not None else None,
        torso_length=torso_len,
        knee_angle_deg=knee_angle,
        elbow_angle_deg=elbow_angle,
        wrist_support=wrist_support,
        head_above_hip=head_above_hip,
        valid_ratio=valid_ratio,
        bbox_h=bbox_h,
        bbox_w=bbox_w,
    )
