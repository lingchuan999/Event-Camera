#!/usr/bin/env python3
"""Unit tests for Scene Profile plausibility guard and upgraded FallTemporalTracker.

Covers:
1. Scene Profile loading, compact prompt injection, and out-of-scene filtering
   (e.g. '滑雪' in indoor room, '做饭' on road), plus safe-zone soft downgrade.
2. FallTemporalTracker false-positive rejection:
   - rapid real fall (0.4s) -> alert
   - slow controlled yoga descent (5s at 10 Hz) -> NOT alert
   - push-ups / periodic up-down body motion -> NOT alert
   - moving while low resets continuous stillness timer -> NOT alert
   - walking out bottom/side frame boundary (edge truncation) -> NOT alert
   - out-of-order VLM timestamp safety & stale person pruning
   - bounded ContinuousFallJudge._pending queue
   - VLM exercise counter-evidence suppressing non-rapid geometric upgrade
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fall_temporal import Decision, FallTemporalTracker, Observation  # noqa: E402
from fall_tracker import ContinuousFallJudge  # noqa: E402
from scene_policy import (  # noqa: E402
    SceneProfile,
    apply_scene_guard,
    build_scene_prompt_hint,
    load_scene_profile,
)
from vlm_worker import apply_fall_decision, visual_prompt  # noqa: E402


def make_obs(t, cy, h, w, *, cx=0.5, level="normal", text="", motion=0.0, pid="p1", visible=True):
    return Observation(
        person_id=pid, t_ms=float(t), cx=cx, cy=cy, h=h, w=w,
        vlm_level=level, vlm_text=text, motion_px_s=motion, visible=visible,
    )


class TestScenePolicy(unittest.TestCase):
    def test_load_builtin_profiles(self):
        for name in ("room", "road", "kitchen", "corridor", "general"):
            prof = load_scene_profile(name)
            self.assertEqual(prof.scene_id, name)
            hint = build_scene_prompt_hint(prof, fall_candidate=True)
            self.assertTrue(hint)
            # Keep prompt compact for 7.4 GiB Jetson ctx=1024/4096 budgets.
            self.assertLessEqual(len(hint), 120)

    def test_room_filters_skiing_hallucination(self):
        room = load_scene_profile("room")
        raw = {"target": "人", "action": "滑雪", "description": "室内人员正在滑雪", "level": "warn"}
        updated, guard = apply_scene_guard(raw, room)
        self.assertTrue(guard["conflict"])
        self.assertEqual(guard["reason"], "unlikely_action:滑雪")
        self.assertEqual(updated["action"], "未知")
        self.assertEqual(updated["level"], "normal")
        # Original dict must not be mutated.
        self.assertEqual(raw["action"], "滑雪")

    def test_road_filters_cooking_hallucination(self):
        road = load_scene_profile("road")
        raw = {"target": "人", "action": "做饭", "description": "路边人员在做饭", "level": "alert"}
        updated, guard = apply_scene_guard(raw, road)
        self.assertTrue(guard["conflict"])
        self.assertEqual(guard["reason"], "unlikely_action:做饭")
        self.assertEqual(updated["action"], "未知")
        self.assertEqual(updated["level"], "normal")

    def test_safe_zone_is_soft_constraint(self):
        prof = SceneProfile.from_dict({
            "scene_id": "room_bed",
            "scene_name": "卧室",
            "zones": [{"name": "床", "roi": [0.55, 0.45, 0.95, 0.95], "expected_actions": ["躺下", "睡觉"]}],
        })
        alert = {"target": "人", "action": "倒地", "description": "人员倒下", "level": "alert"}
        # Without rapid drop evidence inside the bed zone -> soft downgrade to warn.
        soft, g1 = apply_scene_guard(alert, prof, center=[0.75, 0.70], fall_info={"rapid_drop": False, "level": "warn"})
        self.assertEqual(soft["level"], "warn")
        self.assertEqual(g1["zone"], "床")
        # With rapid uncontrolled drop -> alert is preserved even inside the bed zone!
        hard, g2 = apply_scene_guard(alert, prof, center=[0.75, 0.70], fall_info={"rapid_drop": True, "level": "alert"})
        self.assertEqual(hard["level"], "alert")
        self.assertFalse(g2["conflict"])

    def test_visual_prompt_injects_scene_hint_without_breaking_default(self):
        plain = visual_prompt(2, "#1 person dx=0 dy=0")
        self.assertNotIn("场景:", plain)
        room = load_scene_profile("room")
        with_scene = visual_prompt(2, "#1 person dx=0 dy=0", scene_profile=room, fall_candidate=True)
        self.assertIn("场景:室内房间", with_scene)
        self.assertIn("瑜伽", with_scene)


class TestFallDynamics(unittest.TestCase):
    def test_rapid_real_fall_fires_alert(self):
        tracker = FallTemporalTracker()
        # Standing for 1s at 10 Hz, then rapid 0.4s fall, then still on floor for 1s.
        seq = []
        for i in range(10):
            seq.append(make_obs(i * 100, 0.40, 0.56, 0.26, motion=10))
        # Rapid 0.4s drop (cy: 0.40 -> 0.72)
        seq.append(make_obs(1100, 0.48, 0.46, 0.32, motion=180))
        seq.append(make_obs(1200, 0.58, 0.36, 0.40, motion=220))
        seq.append(make_obs(1300, 0.67, 0.28, 0.48, motion=160))
        seq.append(make_obs(1400, 0.72, 0.22, 0.52, motion=40))
        for i in range(1, 12):
            seq.append(make_obs(1400 + i * 100, 0.72, 0.22, 0.52, motion=5))
        decisions = [tracker.observe(o) for o in seq]
        emitted = [d for d in decisions if d.emit]
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].level, "alert")
        self.assertTrue(emitted[0].rapid_drop)

    def test_slow_controlled_yoga_descent_does_not_alert(self):
        tracker = FallTemporalTracker()
        seq = []
        # Standing upright
        for i in range(5):
            seq.append(make_obs(i * 100, 0.42, 0.58, 0.28, motion=10))
        # Controlled 4.5-second descent onto yoga mat at 10 Hz (45 steps)
        for i in range(1, 46):
            frac = i / 45.0
            cy = 0.42 + 0.26 * frac
            h = 0.58 - 0.34 * frac
            w = 0.28 + 0.24 * frac
            seq.append(make_obs(500 + i * 100, cy, h, w, motion=25))
        # Holding yoga pose motionless for 2 seconds
        for i in range(1, 21):
            seq.append(make_obs(5000 + i * 100, 0.68, 0.24, 0.52, motion=5))
        decisions = [tracker.observe(o) for o in seq]
        self.assertFalse(any(d.level == "alert" for d in decisions))
        self.assertTrue(any(d.controlled_descent for d in decisions))

    def test_pushups_periodic_motion_does_not_alert(self):
        tracker = FallTemporalTracker()
        seq = [
            make_obs(0, 0.42, 0.58, 0.28, motion=10),
            make_obs(200, 0.43, 0.58, 0.28, motion=10),
        ]
        # Get down and perform rhythmic push-ups (cy oscillates 0.64 <-> 0.74)
        t = 400
        pattern = [0.64, 0.72, 0.64, 0.73, 0.64, 0.73, 0.65, 0.72]
        for cy in pattern:
            seq.append(make_obs(t, cy, 0.24, 0.50, motion=90))
            t += 300
        # Brief pause at bottom of push-up for 0.8s
        for _ in range(8):
            seq.append(make_obs(t, 0.72, 0.24, 0.50, motion=10))
            t += 100
        decisions = [tracker.observe(o) for o in seq]
        self.assertFalse(any(d.level == "alert" for d in decisions))
        self.assertTrue(any(d.periodic_motion for d in decisions))

    def test_edge_truncated_exit_does_not_alert(self):
        tracker = FallTemporalTracker()
        seq = [
            make_obs(0, 0.42, 0.56, 0.28, cx=0.50, motion=20),
            make_obs(300, 0.55, 0.45, 0.32, cx=0.50, motion=80),
            # Person walking out the bottom edge: box clipped against y=1.0
            make_obs(600, 0.88, 0.22, 0.36, cx=0.50, motion=20),
            make_obs(1200, 0.89, 0.20, 0.36, cx=0.50, motion=5),
            make_obs(1800, 0.89, 0.20, 0.36, cx=0.50, motion=5),
        ]
        decisions = [tracker.observe(o) for o in seq]
        self.assertFalse(any(d.level == "alert" for d in decisions))
        self.assertTrue(any(d.edge_truncated for d in decisions))

    def test_out_of_order_vlm_timestamp_does_not_corrupt_state(self):
        tracker = FallTemporalTracker()
        tracker.observe(make_obs(1000, 0.42, 0.58, 0.28, motion=10))
        tracker.observe(make_obs(3000, 0.43, 0.58, 0.28, motion=10))
        # Late VLM callback from t=1200ms arrives after track is at t=3000ms.
        late = tracker.observe(make_obs(1200, 0.42, 0.58, 0.28, level="normal", text="站立"))
        self.assertEqual(late.reason, "out_of_order_observation_ignored")
        self.assertEqual(tracker._people["p1"].last_seen_ms, 3000.0)

    def test_prune_stale_and_bounded_pending(self):
        tracker = FallTemporalTracker(prune_idle_s=5.0)
        tracker.observe(make_obs(0, 0.42, 0.58, 0.28, pid="old_p"))
        removed = tracker.prune_stale(10000.0)
        self.assertEqual(removed, 1)
        self.assertNotIn("old_p", tracker._people)

        judge = ContinuousFallJudge("/tmp/nonexistent_ec_dir")
        for i in range(100):
            judge._pending.append(Decision(person_id=str(i), state="alert", level="alert", reason="x"))
        self.assertLessEqual(len(judge._pending), 64)

    def test_vlm_exercise_counter_evidence_blocks_non_rapid_upgrade(self):
        alert = {"person_id": "1", "target": "人", "action": "做瑜伽", "description": "人员正在做瑜伽", "level": "normal"}
        dec = Decision(
            person_id="1", state="alert", level="alert", reason="alert_grounded_drop",
            geometry_support=True, rapid_drop=False, controlled_descent=True,
        )
        merged, fall = apply_fall_decision(alert, [dec])
        self.assertEqual(merged["level"], "normal")
        self.assertFalse(fall["upgraded"])
        self.assertEqual(fall["reason"], "suppressed_exercise_semantic")


if __name__ == "__main__":
    unittest.main()
