#!/usr/bin/env python3
"""Phase 5.1-A1: one-event-one-announcement policy tests."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alert_policy import AlertDeduplicator, apply_alert_policy, event_key  # noqa: E402


def record(level, target, action, description="", **extra):
    return {"level": level, "target": target, "action": action,
            "description": description, **extra}


class TestAlertDedup(unittest.TestCase):
    def test_same_target_action_suppressed_within_ten_seconds(self):
        dedup = AlertDeduplicator(10.0)
        first = record("warn", "U盘", "手持", "手持物类别不明")
        second = record("warn", "U盘", "手持", "同类物体再次出现")
        self.assertTrue(dedup.decide(first, 1000).announce)
        self.assertFalse(dedup.decide(second, 9000).announce)
        self.assertTrue(dedup.decide(second, 11001).announce)

    def test_different_target_and_recovery_open_new_event(self):
        dedup = AlertDeduplicator(10.0)
        self.assertTrue(dedup.decide(record("warn", "U盘", "手持"), 1000).announce)
        self.assertTrue(dedup.decide(record("warn", "手机", "手持"), 2000).announce)
        self.assertTrue(dedup.decide(record("normal", "U盘", "起身"), 3000).announce)
        self.assertTrue(dedup.decide(record("warn", "U盘", "手持"), 4000).announce)

    def test_danger_escalation_bypasses_window(self):
        dedup = AlertDeduplicator(10.0)
        self.assertTrue(dedup.decide(record("warn", "人", "倒地", "疑似倒地"), 1000).announce)
        escalation = dedup.decide(record("alert", "人", "倒地", "倒地"), 2000)
        self.assertTrue(escalation.announce)
        self.assertTrue(escalation.escalation)
        self.assertFalse(dedup.decide(record("alert", "人", "倒地"), 2500).announce)

    def test_ambiguous_labels_share_key(self):
        self.assertEqual(event_key(record("warn", "待辨物体", "手持")),
                         event_key(record("warn", "手持物", "手持")))
        self.assertNotEqual(event_key(record("warn", "U盘", "手持")),
                            event_key(record("warn", "手机", "手持")))

    def test_same_fall_event_id_overrides_action_change(self):
        dedup = AlertDeduplicator(10.0)
        first = record("alert", "人", "倒地", "倒地")
        apply_alert_policy(first, now_ms=1000, dedup=dedup,
                           fall={"event_id": "p1:1000"})
        second = record("alert", "人", "倒地后静止", "倒地")
        apply_alert_policy(second, now_ms=2000, dedup=dedup,
                           fall={"event_id": "p1:1000"})
        self.assertFalse(second["announce"])
        self.assertEqual(second["event_key"], "p1:1000")

    def test_raw_judgement_preserved_for_audit(self):
        dedup = AlertDeduplicator(10.0)
        item = record("warn", "U盘", "手持", "手持物")
        apply_alert_policy(record("warn", "U盘", "手持", "首次"), now_ms=1000, dedup=dedup)
        apply_alert_policy(item, now_ms=2000, dedup=dedup)
        self.assertFalse(item["announce"])
        self.assertEqual(item["raw_vlm"]["level"], "warn")
        self.assertEqual(item["raw_vlm"]["target"], "U盘")
        self.assertIn("duplicate", item["dedup_reason"])


if __name__ == "__main__":
    unittest.main()
