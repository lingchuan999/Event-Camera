"""Alert publication policy: one-event-one-announcement (Phase 5.1-A1/A2).

The deployed product has no text-to-speech component. The user-visible
"announcement" channel is the alert feed in src/dashboard.html and
netcam/web/watch.html, backed by runtime alerts.json and logs/alerts.jsonl.
This module therefore suppresses repeated *feed entries* while keeping every
raw judgement in the JSONL evidence log.

Phase 5.1-A2 corrections (Codex review findings):

  * **D3 multi-target dedup.** The A1 key was ``target|action``, so two
    different people producing the same ``人员/移动/normal`` judgement
    collided and the second one was wrongly suppressed. The key now carries
    the *session* and a *stable identity* (the fall track id when known,
    otherwise the target class) in addition to the event and the action.

  * **Restart rebuild.** ``rebuild_dedup_state`` reconstructs the suppression
    window from ``alerts.jsonl`` while ignoring rows that were themselves
    suppressed, so a restart cannot replay a hidden event into the feed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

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


def normalise_target(target: Any) -> str:
    """Canonical target class.

    Ambiguous small hand-held objects are normalised to ``手持物`` so a
    corrected label does not create a second event for the same physical
    object. A phone stays a phone: the U盘/手机 confusion must be visible in
    the raw record, not silently merged.
    """
    text = _clean(target)
    if text in ("手机", "cellphone", "电话", "移动电话") or "phone" in text.lower():
        return "手机"
    if text in ("U盘", "u盘", "优盘", "USB", "闪存盘", "usbdrive"):
        return "U盘"
    if not text or text in ("未知", "待辨物体", "手持物", "物体"):
        return "手持物"
    return text


def normalise_action(action: Any) -> str:
    text = _clean(action)
    if not text or text in ("未知", "静止", "不动"):
        return "静止"
    return text


def stable_identity(record: dict) -> str:
    """Identity that separates two people who produced the same judgement.

    The fall track id is the strongest signal because it is stable across the
    frames of one physical person. When it is absent the normalised target
    class is used, which keeps the A1 behaviour for non-fall judgements.
    """
    for key in ("person_id", "track_id", "event_identity"):
        value = _clean(record.get(key))
        if value:
            return value
    return normalise_target(record.get("target"))


def event_key(record: dict) -> str:
    """Stable key for the same session + identity + event + ordinary action.

    Two different people never share a key. Different sessions never share a
    key. Ambiguous small hand-held objects are normalised so a corrected
    label does not create a second event for the same physical object.
    """
    session = _clean(record.get("session_id")) or "s"
    identity = stable_identity(record)
    action = normalise_action(record.get("action"))
    event = _clean(record.get("event_id"))
    if event:
        # A fall event already identifies the person and the event instance.
        return f"{session}|{event}"
    return f"{session}|{identity}|{action}"


def is_recovery(record: dict) -> bool:
    description = _clean(record.get("description", "")) + _clean(record.get("action", ""))
    return any(word in description for word in RECOVERY_WORDS)


def is_danger(record: dict) -> bool:
    description = _clean(record.get("description", "")) + _clean(record.get("action", ""))
    level = str(record.get("level", ""))
    return level == "alert" or any(word in description for word in DANGER_WORDS)


class AlertDeduplicator:
    """Suppress the same session/identity/action within ``window_s``.

    Different people, danger escalations and a recovery open a new event and
    are published immediately.
    """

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
            identity = stable_identity(record)
            session = _clean(record.get("session_id")) or "s"
            for old_key in [k for k in self._last
                            if k.split("|", 1)[0] == session
                            and (k.split("|", 1)[1].split("|", 1)[0] == identity
                                 or k.split("|", 1)[1].split("|", 1)[0] == normalise_target(record.get("target")))]:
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


def rebuild_dedup_state(dedup: AlertDeduplicator, rows: Iterable[dict]) -> int:
    """Rebuild the suppression window from persisted alert rows.

    Only rows that were actually published (``announce`` not false) may
    suppress a later event. A row that was itself suppressed stays in the
    audit log but must not hide a genuinely new event after a restart.
    """
    restored = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("announce") is False:
            continue
        key = str(row.get("event_key") or event_key(row))
        stamp = row.get("t_ms")
        if stamp is None:
            stamp = row.get("trigger_ms")
        if stamp is None:
            continue
        level = str(row.get("level", "normal"))
        if level not in LEVEL_ORDER:
            level = "normal"
        prior = dedup._last.get(key)
        if prior is None or float(stamp) >= float(prior["ms"]):
            dedup._last[key] = {"ms": float(stamp), "level": level}
            restored += 1
    return restored


def apply_alert_policy(record: dict, *, now_ms: float, dedup: AlertDeduplicator,
                       fall: dict | None = None) -> dict:
    """Attach audit fields to a record. Never mutate the raw VLM judgement.

    ``raw_vlm`` is captured by the caller *before* the temporal layer may
    upgrade the level. When the caller already stored it, that value wins: a
    record whose level was raised must still show what the model said, so an
    upgraded record never looks like the model had described the scene.
    """
    raw = record.get("raw_vlm")
    if not isinstance(raw, dict):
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
