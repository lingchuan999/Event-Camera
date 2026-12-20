"""Alert publication policy: one-to-one events, no repeated announcements.

The deployed product has no text-to-speech component. The user-visible
"announcement" channel is the alert feed in src/dashboard.html and
netcam/web/watch.html, backed by runtime alerts.json and logs/alerts.jsonl.
This module therefore suppresses repeated *feed entries* while keeping every
raw judgement in the JSONL evidence log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

LEVEL_ORDER = {"normal": 0, "warn": 1, "alert": 2}
RECOVERY_WORDS = ("起身", "恢复", "站起", "扶起", "离开")
DANGER_WORDS = ("跌倒", "倒地", "摔倒", "倒下", "火情", "碰撞", "起火", "坠落")


@dataclass
class Publication:
    announce: bool
    reason: str
    key: str
    escalation: bool = False


def _clean(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def event_key(record: dict) -> str:
    """Stable key for the same target + the same ordinary action.

    Different targets never share a key. Ambiguous small hand-held objects are
    normalised to ``手持物`` so a corrected label does not create a second
    event for the same physical object.
    """
    target = _clean(record.get("target", ""))
    action = _clean(record.get("action", ""))
    if target in ("手机", "cellphone", "电话", "移动电话") or "phone" in target.lower():
        target = "手机"
    elif target in ("U盘", "u盘", "优盘", "USB", "闪存盘", "usbdrive"):
        target = "U盘"
    elif not target or target in ("未知", "待辨物体", "手持物", "物体"):
        target = "手持物"
    if not action or action in ("未知", "静止", "不动"):
        action = "静止"
    return f"{target}|{action}"


def is_recovery(record: dict) -> bool:
    description = _clean(record.get("description", "")) + _clean(record.get("action", ""))
    return any(word in description for word in RECOVERY_WORDS)


def is_danger(record: dict) -> bool:
    description = _clean(record.get("description", "")) + _clean(record.get("action", ""))
    level = str(record.get("level", ""))
    return level == "alert" or any(word in description for word in DANGER_WORDS)


class AlertDeduplicator:
    """Suppress the same target/action within ``window_s`` unless danger escalates."""

    def __init__(self, window_s: float = 10.0) -> None:
        self.window_s = float(window_s)
        self._last: dict[str, dict[str, Any]] = {}

    def decide(self, record: dict, now_ms: float) -> Publication:
        key = str(record.get("event_key_override") or event_key(record))
        level = str(record.get("level", "normal"))
        if level not in LEVEL_ORDER:
            level = "normal"
        prior = self._last.get(key)
        if is_recovery(record):
            target = key.split("|", 1)[0]
            for old_key in [k for k in self._last if k.split("|", 1)[0] == target]:
                self._last.pop(old_key, None)
            return Publication(True, "recovery_opens_new_event", key)
        if prior is None:
            self._last[key] = {"ms": now_ms, "level": level}
            return Publication(True, "first_event", key)
        elapsed = (now_ms - float(prior["ms"])) / 1000.0
        if elapsed < 0:
            elapsed = 0.0
        escalation = (LEVEL_ORDER.get(level, 0) > LEVEL_ORDER.get(prior["level"], 0)
                      and is_danger(record))
        if escalation:
            self._last[key] = {"ms": now_ms, "level": level}
            return Publication(True, "danger_escalation", key, escalation=True)
        if elapsed <= self.window_s and level != "alert":
            return Publication(False, f"duplicate_within_{self.window_s:g}s", key)
        if elapsed <= self.window_s and level == "alert" and not escalation:
            return Publication(False, "duplicate_alert_no_escalation", key)
        self._last[key] = {"ms": now_ms, "level": level}
        return Publication(True, "window_expired", key)

    def states(self) -> dict[str, dict[str, Any]]:
        return {key: dict(value) for key, value in self._last.items()}


def apply_alert_policy(record: dict, *, now_ms: float, dedup: AlertDeduplicator,
                       fall: dict | None = None) -> dict:
    """Attach audit fields to a record. Never mutate the raw VLM judgement."""
    raw = {
        "level": record.get("level"),
        "target": record.get("target"),
        "action": record.get("action"),
        "description": record.get("description"),
    }
    if fall and fall.get("event_id"):
        record["event_key_override"] = fall["event_id"]
    decision = dedup.decide(record, now_ms)
    record["raw_vlm"] = raw
    record["announce"] = decision.announce
    record["dedup_reason"] = decision.reason
    record["event_key"] = decision.key
    if fall is not None:
        record["fall"] = fall
    return record
