#!/usr/bin/env python3
"""Phase 5.1-A1: deterministic temporal-fall logic tests (no camera/VLM needed).

These tests verify the state machine only. They are NOT a recall estimate:
recall needs real labelled events and real detector/VLM predictions.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fall_temporal import FallTemporalTracker, Observation, observations_from_trigger  # noqa: E402
from vlm_worker import apply_fall_decision, original_prompt, visual_prompt  # noqa: E402


def obs(t, cy, h, w, *, level="normal", text="", motion=0.0, pid="p1", visible=True):
    return Observation(person_id=pid, t_ms=t, cx=0.5, cy=cy, h=h, w=w,
                       vlm_level=level, vlm_text=text, motion_px_s=motion,
                       visible=visible)


class TestFallTemporal(unittest.TestCase):
    def test_silent_slow_slide_fires_within_landing_window(self):
        tracker = FallTemporalTracker()
        sequence = [
            obs(0, 0.42, 0.60, 0.30),
            obs(1000, 0.43, 0.60, 0.30),
            obs(2000, 0.50, 0.50, 0.38),
            obs(3000, 0.68, 0.25, 0.50, motion=25),
            obs(3600, 0.69, 0.24, 0.50, motion=10),
            obs(4200, 0.69, 0.24, 0.50, motion=5),
        ]
        decisions = [tracker.observe(item) for item in sequence]
        alerts = [d for d in decisions if d.emit]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].level, "alert")
        self.assertTrue(alerts[0].geometry_support)
        self.assertLessEqual(alerts[0].latency_ms, 1000.0)
        self.assertEqual(alerts[0].state, "alert")

    def test_normal_sit_bend_crouch_and_shoelace_do_not_fire(self):
        tracker = FallTemporalTracker()
        for item in [
            obs(0, 0.44, 0.62, 0.30),
            obs(1000, 0.55, 0.50, 0.42, motion=30),   # sit
            obs(2000, 0.58, 0.46, 0.44, motion=25),   # bend
            obs(3000, 0.57, 0.44, 0.45, motion=15),   # crouch
            obs(4000, 0.56, 0.42, 0.48, motion=8),    # tie shoelace
        ]:
            self.assertNotEqual(tracker.observe(item).level, "alert")

    def test_static_lying_without_drop_is_not_confirmed(self):
        tracker = FallTemporalTracker()
        for t in (0, 1000, 2000, 4000):
            decision = tracker.observe(obs(t, 0.72, 0.22, 0.52, motion=0))
            self.assertNotEqual(decision.level, "alert")
        self.assertEqual(tracker.observe(obs(5000, 0.72, 0.22, 0.52)).state, "suspected")

    def test_single_normal_does_not_clear_and_target_loss_is_not_recovery(self):
        tracker = FallTemporalTracker()
        for item in [obs(0, 0.42, 0.60, 0.30), obs(1000, 0.43, 0.60, 0.30),
                     obs(2000, 0.68, 0.24, 0.50, motion=20),
                     obs(2600, 0.68, 0.24, 0.50, motion=5)]:
            tracker.observe(item)
        self.assertEqual(tracker.observe(obs(3200, 0.68, 0.24, 0.50, motion=5)).level, "alert")
        after = tracker.observe(obs(3800, 0.43, 0.60, 0.30, level="normal", text="正常站立"))
        self.assertEqual(after.state, "alert")
        lost = tracker.observe(obs(4400, 0.43, 0.60, 0.30, visible=False))
        self.assertEqual(lost.state, "alert")
        self.assertIn("target_lost", lost.reason)
        self.assertFalse(tracker.observe(obs(5000, 0.43, 0.60, 0.30)).emit)

    def test_sustained_upright_recovery_opens_new_event(self):
        tracker = FallTemporalTracker()
        for item in [obs(0, 0.42, 0.60, 0.30), obs(1000, 0.42, 0.60, 0.30),
                     obs(2000, 0.68, 0.24, 0.50, motion=20),
                     obs(2600, 0.68, 0.24, 0.50, motion=5),
                     obs(3200, 0.68, 0.24, 0.50, motion=5)]:
            tracker.observe(item)
        decisions = [tracker.observe(obs(4000 + i * 500, 0.42, 0.60, 0.30))
                     for i in range(4)]
        self.assertEqual(decisions[-1].state, "idle")
        self.assertEqual(tracker.observe(obs(6500, 0.68, 0.24, 0.50, motion=20)).state, "suspected")
        self.assertTrue(tracker.observe(obs(7100, 0.68, 0.24, 0.50, motion=5)).emit)

    def test_id_switch_keeps_alert_without_double_count(self):
        tracker = FallTemporalTracker()
        for item in [obs(0, 0.42, 0.60, 0.30), obs(1000, 0.42, 0.60, 0.30),
                     obs(2000, 0.68, 0.24, 0.50, motion=20),
                     obs(2600, 0.68, 0.24, 0.50, motion=5),
                     obs(3200, 0.68, 0.24, 0.50, motion=5)]:
            tracker.observe(item)
        switched = tracker.observe(obs(3500, 0.68, 0.24, 0.50, pid="p2"))
        self.assertTrue(switched.id_switch)
        self.assertEqual(switched.state, "alert")
        self.assertFalse(switched.emit)

    def test_low_frame_rate_is_time_based(self):
        tracker = FallTemporalTracker()
        sequence = [obs(0, 0.42, 0.60, 0.30), obs(4000, 0.43, 0.60, 0.30),
                    obs(8000, 0.68, 0.24, 0.50, motion=30),
                    obs(9000, 0.68, 0.24, 0.50, motion=0)]
        decisions = [tracker.observe(item) for item in sequence]
        self.assertTrue(any(d.emit for d in decisions))

    def test_observations_from_trigger_and_merge_never_downgrade(self):
        trig = {
            "center": [0.5, 0.7],
            "dets": "#7 person dx=10 dy=240 px/s; ",
            "boxes": [{"id": 7, "cx": 0.51, "cy": 0.68, "w": 0.50, "h": 0.24}],
        }
        observations = observations_from_trigger(trig, {"level": "normal", "description": ""}, 1000)
        self.assertEqual(len(observations), 1)
        self.assertAlmostEqual(observations[0].motion_px_s, (10 * 10 + 240 * 240) ** 0.5)
        raw = {"level": "alert", "target": "人", "action": "倒地", "description": "倒地"}
        merged, fall = apply_fall_decision(raw, [])
        self.assertEqual(merged["level"], "alert")
        self.assertIsNone(fall)
        fallback = observations_from_trigger({"center": [0.4, 0.8]}, {"level": "normal"}, 1000)
        self.assertEqual(fallback[0].person_id, "primary")
        self.assertIsNone(fallback[0].h)


class TestPromptVariants(unittest.TestCase):
    def test_a_b_c_prompt_difference(self):
        original = original_prompt(0, "#9 cell phone dx=2")
        # Phase 5.1-A2: the "crop exists" signal is now the descriptor the
        # vision module produced for the crop it really took, not a boolean.
        # The assertions below are unchanged; only the way a real crop is
        # expressed became stricter.
        b = visual_prompt(0, "#9 cell phone dx=2", hand_crop=None)
        c = visual_prompt(0, "#9 cell phone dx=2",
                          hand_crop={"valid": True, "source": "color_bgr"})
        self.assertIn("cell phone", original)  # only the offline A/B/C harness builds this
        self.assertNotIn("cell phone", b)
        self.assertIn("手部高清裁剪", c)
        self.assertIn("手持物", b)


if __name__ == "__main__":
    unittest.main()
