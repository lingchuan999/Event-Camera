"""Scene Profile & Post-VLM Plausibility Guard for EventCamera.

Pure standard library (zero extra RAM/VRAM overhead) so Jetson Orin Nano Super
(7.4 GiB unified memory) can constrain Qwen3.5-2B hallucinations with two
lightweight layers:

1. Pre-inference compact prompt injection (~30-60 tokens): tells the 2B VLM
   what environment the camera is deployed in, common actions, excluded
   out-of-scene actions, and (when relevant) fall-confusion reminders.
2. Post-inference soft plausibility guard: catches out-of-scene hallucinations
   (e.g. "滑雪" in an indoor room, "做饭" on a road) and preserves ``raw_vlm``
   while recording a ``scene_guard`` audit block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

DEFAULT_SCENES_DIR = Path(__file__).resolve().parents[1] / "config" / "scenes"

DEFAULT_EXERCISE_WORDS = (
    "瑜伽", "俯卧撑", "拉伸", "健身", "平板支撑", "深蹲", "仰卧起坐",
    "锻炼", "主动躺下", "躺下休息", "睡觉",
)


@dataclass
class SceneZone:
    name: str
    roi: tuple[float, float, float, float]  # (x1, y1, x2, y2) normalised [0, 1]
    expected_actions: tuple[str, ...] = ()

    def contains(self, cx: float | None, cy: float | None) -> bool:
        if cx is None or cy is None:
            return False
        x1, y1, x2, y2 = self.roi
        return x1 <= cx <= x2 and y1 <= cy <= y2


@dataclass
class SceneProfile:
    scene_id: str
    scene_name: str
    common_actions: tuple[str, ...] = ()
    unlikely_actions: tuple[str, ...] = ()
    exercise_actions: tuple[str, ...] = DEFAULT_EXERCISE_WORDS
    confusions: dict[str, tuple[str, ...]] = field(default_factory=dict)
    zones: tuple[SceneZone, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneProfile":
        scene_id = str(data.get("scene_id") or data.get("id") or "custom").strip()
        scene_name = str(data.get("scene_name") or data.get("scene") or scene_id).strip()
        common = tuple(str(x).strip() for x in (data.get("common_actions") or []) if str(x).strip())
        unlikely = tuple(str(x).strip() for x in (data.get("unlikely_actions") or []) if str(x).strip())
        raw_ex = data.get("exercise_actions")
        exercise = (
            tuple(str(x).strip() for x in raw_ex if str(x).strip())
            if isinstance(raw_ex, list)
            else DEFAULT_EXERCISE_WORDS
        )
        confusions: dict[str, tuple[str, ...]] = {}
        for k, v in (data.get("confusions") or {}).items():
            if isinstance(v, list):
                confusions[str(k).strip()] = tuple(str(x).strip() for x in v if str(x).strip())
        zones: list[SceneZone] = []
        for z in (data.get("zones") or []):
            if not isinstance(z, dict):
                continue
            roi = z.get("roi")
            if not isinstance(roi, (list, tuple)) or len(roi) != 4:
                continue
            try:
                x1, y1, x2, y2 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
            except (TypeError, ValueError):
                continue
            zones.append(SceneZone(
                name=str(z.get("name") or "zone").strip(),
                roi=(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                expected_actions=tuple(
                    str(x).strip() for x in (z.get("expected_actions") or []) if str(x).strip()
                ),
            ))
        return cls(
            scene_id=scene_id,
            scene_name=scene_name,
            common_actions=common,
            unlikely_actions=unlikely,
            exercise_actions=exercise,
            confusions=confusions,
            zones=tuple(zones),
        )


def resolve_scene_path(spec: str, scenes_dir: Path | None = None) -> Path:
    """Resolve a scene profile path or short preset name (e.g. ``room``)."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("empty scene profile spec")
    p = Path(raw)
    if p.is_file():
        return p
    base = scenes_dir or DEFAULT_SCENES_DIR
    candidate = base / (raw if raw.endswith(".json") else f"{raw}.json")
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"scene profile not found: {raw}")


def load_scene_profile(spec: str, scenes_dir: Path | None = None) -> SceneProfile:
    path = resolve_scene_path(spec, scenes_dir=scenes_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("scene profile must be a JSON object")
    return SceneProfile.from_dict(data)


def build_scene_prompt_hint(profile: SceneProfile | None, *,
                            fall_candidate: bool = False) -> str:
    """Build a compact Chinese scene hint (~30-60 tokens) for Qwen3.5-2B."""
    if profile is None:
        return ""
    parts = [f"场景:{profile.scene_name}"]
    if profile.common_actions:
        parts.append("常见:" + "/".join(profile.common_actions[:6]))
    if profile.unlikely_actions:
        parts.append("不会出现:" + "/".join(profile.unlikely_actions[:5]))
    hint = "（" + "；".join(parts[1:]) + "）。" if len(parts) > 1 else "。"
    text = parts[0] + hint
    if fall_candidate:
        confused = profile.confusions.get("跌倒") or ()
        if confused:
            text += "注意区分" + "/".join(confused[:4]) + "与真摔倒。"
    return text


def match_safe_zone(profile: SceneProfile | None,
                    cx: float | None, cy: float | None) -> SceneZone | None:
    if profile is None or not profile.zones:
        return None
    for zone in profile.zones:
        if zone.contains(cx, cy):
            return zone
    return None


def is_exercise_or_deliberate(text: str, profile: SceneProfile | None = None) -> bool:
    words = profile.exercise_actions if profile is not None else DEFAULT_EXERCISE_WORDS
    return any(w in text for w in words)


def apply_scene_guard(alert: dict[str, Any], profile: SceneProfile | None, *,
                      center: tuple[float, float] | list[float] | None = None,
                      fall_info: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate a VLM alert against the active SceneProfile (soft guard).

    Never mutates ``alert`` in place; returns ``(updated_alert, scene_guard)``.
    """
    if profile is None:
        return dict(alert), None

    updated = dict(alert)
    action = str(updated.get("action") or "").strip()
    desc = str(updated.get("description") or "").strip()
    level = str(updated.get("level") or "normal").strip()
    combined = f"{action} {desc}"

    guard: dict[str, Any] = {
        "scene_id": profile.scene_id,
        "scene_name": profile.scene_name,
        "conflict": False,
        "reason": "ok",
        "raw_action": action,
        "raw_level": level,
        "final_action": action,
        "final_level": level,
        "zone": None,
    }

    # 1. Check out-of-scene hallucination (e.g. 滑雪 in room, 做饭 on road).
    matched_unlikely = next((w for w in profile.unlikely_actions if w and w in combined), None)
    if matched_unlikely is not None:
        updated["action"] = "未知"
        updated["description"] = f"场景外误判已过滤({profile.scene_name})"
        if level in ("warn", "alert"):
            updated["level"] = "normal"
        guard["conflict"] = True
        guard["reason"] = f"unlikely_action:{matched_unlikely}"
        guard["final_action"] = updated["action"]
        guard["final_level"] = updated["level"]
        return updated, guard

    # 2. Check configured safe zones (soft constraint: rapid fall still alerts).
    cx = cy = None
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        try:
            cx, cy = float(center[0]), float(center[1])
        except (TypeError, ValueError):
            cx = cy = None
    zone = match_safe_zone(profile, cx, cy)
    if zone is not None:
        guard["zone"] = zone.name
        rapid_fall = bool(fall_info and fall_info.get("rapid_drop") and fall_info.get("level") == "alert")
        fall_claimed = any(w in combined for w in ("跌倒", "摔倒", "倒地", "倒下"))
        if fall_claimed and not rapid_fall and level == "alert":
            # Soft downgrade inside a resting/exercise zone when there is no
            # rapid uncontrolled drop evidence.
            updated["level"] = "warn"
            guard["conflict"] = True
            guard["reason"] = f"safe_zone_soft_downgrade:{zone.name}"
            guard["final_level"] = "warn"

    return updated, guard
