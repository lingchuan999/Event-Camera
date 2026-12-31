#!/usr/bin/env python3
"""Unit tests for P1 pose feature extraction and 8-class temporal action classifier."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_temporal import ActionTemporalClassifier  # noqa: E402
from pose_features import extract_pose_features  # noqa: E402


def make_skeleton(*, nose=(0.50, 0.20), shoulder=(0.50, 0.30), elbow=(0.45, 0.42),
                  wrist=(0.45, 0.52), hip=(0.50, 0.55), knee=(0.50, 0.72), ankle=(0.50, 0.90)):
    """Build a synthetic COCO-17 skeleton with symmetric left/right joints."""
    kps = [(0.0, 0.0, 0.0)] * 17
    kps[0] = (nose[0], nose[1], 0.95)
    kps[5] = (shoulder[0] - 0.03, shoulder[1], 0.95)
    kps[6] = (shoulder[0] + 0.03, shoulder[1], 0.95)
    kps[7] = (elbow[0] - 0.02, elbow[1], 0.95)
    kps[8] = (elbow[0] + 0.02, elbow[1], 0.95)
    kps[9] = (wrist[0] - 0.02, wrist[1], 0.95)
    kps[10] = (wrist[0] + 0.02, wrist[1], 0.95)
    kps[11] = (hip[0] - 0.02, hip[1], 0.95)
    kps[12] = (hip[0] + 0.02, hip[1], 0.95)
    kps[13] = (knee[0] - 0.02, knee[1], 0.95)
    kps[14] = (knee[0] + 0.02, knee[1], 0.95)
    kps[15] = (ankle[0] - 0.02, ankle[1], 0.95)
    kps[16] = (ankle[0] + 0.02, ankle[1], 0.95)
    return kps


class TestPoseActionClassifier(unittest.TestCase):
    def test_stand_walk(self):
        clf = ActionTemporalClassifier()
        for i in range(6):
            pred = clf.observe_keypoints("p1", make_skeleton(), i * 100)
        self.assertEqual(pred.action, "stand_walk")
        self.assertEqual(pred.level, "normal")

    def test_sit(self):
        clf = ActionTemporalClassifier()
        sk = make_skeleton(
            nose=(0.50, 0.28), shoulder=(0.50, 0.36),
            hip=(0.50, 0.58), knee=(0.62, 0.58), ankle=(0.62, 0.80),
        )
        for i in range(6):
            pred = clf.observe_keypoints("p1", sk, i * 100)
        self.assertEqual(pred.action, "sit")
        self.assertEqual(pred.level, "normal")

    def test_bend_forward(self):
        clf = ActionTemporalClassifier()
        sk = make_skeleton(
            nose=(0.68, 0.42), shoulder=(0.64, 0.44),
            elbow=(0.64, 0.55), wrist=(0.64, 0.62),
            hip=(0.48, 0.56), knee=(0.48, 0.74), ankle=(0.48, 0.90),
        )
        for i in range(6):
            pred = clf.observe_keypoints("p1", sk, i * 100)
        self.assertEqual(pred.action, "bend")
        self.assertEqual(pred.level, "normal")

    def test_squat_cyclic(self):
        clf = ActionTemporalClassifier()
        # Standing -> deep squat -> rising
        frames = [
            (0, make_skeleton()),
            (300, make_skeleton(nose=(0.50, 0.32), shoulder=(0.50, 0.40), hip=(0.48, 0.62), knee=(0.58, 0.65), ankle=(0.50, 0.88))),
            (600, make_skeleton(nose=(0.50, 0.38), shoulder=(0.50, 0.46), hip=(0.46, 0.70), knee=(0.60, 0.68), ankle=(0.50, 0.88))),
            (900, make_skeleton(nose=(0.50, 0.30), shoulder=(0.50, 0.38), hip=(0.49, 0.60), knee=(0.56, 0.66), ankle=(0.50, 0.88))),
            (1200, make_skeleton()),
        ]
        for t, sk in frames:
            pred = clf.observe_keypoints("p1", sk, t)
        self.assertEqual(pred.action, "squat")
        self.assertEqual(pred.level, "normal")

    def test_pushup_not_confused_with_fall(self):
        clf = ActionTemporalClassifier()
        # Horizontal torso, wrists on floor, elbows alternating straight (~165) <-> bent (~75).
        t = 0
        for cycle in range(3):
            # Up phase (arms straight)
            up = make_skeleton(
                nose=(0.30, 0.64), shoulder=(0.34, 0.66), elbow=(0.34, 0.77), wrist=(0.34, 0.88),
                hip=(0.56, 0.74), knee=(0.72, 0.81), ankle=(0.86, 0.88),
            )
            pred = clf.observe_keypoints("p1", up, t)
            t += 300
            # Down phase (elbows bent)
            down = make_skeleton(
                nose=(0.30, 0.76), shoulder=(0.34, 0.78), elbow=(0.42, 0.78), wrist=(0.34, 0.88),
                hip=(0.56, 0.82), knee=(0.72, 0.85), ankle=(0.86, 0.88),
            )
            pred = clf.observe_keypoints("p1", down, t)
            t += 300
        self.assertEqual(pred.action, "pushup")
        self.assertEqual(pred.level, "normal")

    def test_yoga_plank_not_confused_with_fall(self):
        clf = ActionTemporalClassifier()
        plank = make_skeleton(
            nose=(0.28, 0.66), shoulder=(0.34, 0.68), elbow=(0.34, 0.78), wrist=(0.34, 0.88),
            hip=(0.56, 0.74), knee=(0.72, 0.81), ankle=(0.86, 0.88),
        )
        for i in range(10):
            pred = clf.observe_keypoints("p1", plank, i * 200)
        self.assertEqual(pred.action, "yoga")
        self.assertEqual(pred.level, "normal")

    def test_controlled_lie_down_not_confused_with_fall(self):
        clf = ActionTemporalClassifier()
        # Slow 3.0s controlled lie down without sudden hip impact
        for i in range(16):
            frac = i / 15.0
            sk = make_skeleton(
                nose=(0.50 - 0.22 * frac, 0.20 + 0.62 * frac),
                shoulder=(0.50 - 0.18 * frac, 0.30 + 0.52 * frac),
                elbow=(0.45 - 0.12 * frac, 0.42 + 0.40 * frac),
                wrist=(0.45 - 0.08 * frac, 0.52 + 0.30 * frac),
                hip=(0.50, 0.55 + 0.28 * frac),
                knee=(0.50 + 0.14 * frac, 0.72 + 0.12 * frac),
                ankle=(0.50 + 0.28 * frac, 0.90 - 0.06 * frac),
            )
            pred = clf.observe_keypoints("p1", sk, i * 200)
        self.assertEqual(pred.action, "lie_down")
        self.assertEqual(pred.level, "normal")

    def test_rapid_real_fall_fires_alert(self):
        clf = ActionTemporalClassifier()
        # Upright standing -> sudden 0.4s collapse onto floor (no wrist support) -> unrecovered 0.5s
        clf.observe_keypoints("p1", make_skeleton(), 0)
        clf.observe_keypoints("p1", make_skeleton(), 200)
        mid = make_skeleton(
            nose=(0.38, 0.50), shoulder=(0.42, 0.54), elbow=(0.38, 0.58), wrist=(0.36, 0.60),
            hip=(0.52, 0.68), knee=(0.62, 0.78), ankle=(0.72, 0.88),
        )
        clf.observe_keypoints("p1", mid, 400)
        fallen = make_skeleton(
            nose=(0.24, 0.82), shoulder=(0.30, 0.83), elbow=(0.28, 0.82), wrist=(0.25, 0.80),
            hip=(0.52, 0.84), knee=(0.68, 0.85), ankle=(0.82, 0.86),
        )
        clf.observe_keypoints("p1", fallen, 600)
        clf.observe_keypoints("p1", fallen, 800)
        pred = clf.observe_keypoints("p1", fallen, 1100)
        self.assertEqual(pred.action, "fall")
        self.assertEqual(pred.level, "alert")

    def test_fall_tracker_consumes_kps_and_builds_pose_hint(self):
        import json
        import tempfile
        from fall_tracker import ContinuousFallJudge, PersonTrackReader
        from vlm_worker import visual_prompt

        with tempfile.TemporaryDirectory() as td:
            stream = Path(td) / "person_tracks.jsonl"
            sk = make_skeleton(
                nose=(0.50, 0.28), shoulder=(0.50, 0.36),
                hip=(0.50, 0.58), knee=(0.62, 0.58), ankle=(0.62, 0.80),
            )
            row = {
                "mono_ms": 1000.0,
                "session_id": "s1",
                "frame_w": 1280,
                "frame_h": 720,
                "tracks": [{"id": 4, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.5,
                            "vx": 0.0, "vy": 0.0, "kps": [list(p) for p in sk]}],
            }
            stream.write_text(json.dumps(row) + "\n", encoding="utf-8")
            judge = ContinuousFallJudge(td, reader=PersonTrackReader(stream, offset=0))
            judge.poll()
            hint = judge.latest_action_hint()
            self.assertIn("#4:坐下", hint)
            prompt = visual_prompt(2, "#4 person dx=0 dy=0", pose_hint=hint)
            self.assertIn("骨架姿态参考:#4:坐下", prompt)


if __name__ == "__main__":
    unittest.main()
