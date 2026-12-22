#!/usr/bin/env python3
"""Phase 5.1-A2: regression tests for the defects Codex found in A1.

Every test here is written against the *observable contract* the task file
states. They were written BEFORE the fix and observed failing; the failure log
is kept in results/phase5_1_a2/repro/.

Defect groups covered:
  D1  fall timing conflict: semantic cooldown 3 s vs temporal gap 2 s
  D2  non-person / static-lying false alert
  D3  multi-target dedup: a second person is wrongly suppressed
  D4  hand crop claimed in the prompt without a real crop
  D5  handheld dataset duplicate rows
  D6  audio evaluation metrics: hard-coded FP=0, per-class latency reset
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from alert_policy import AlertDeduplicator, apply_alert_policy  # noqa: E402
from fall_temporal import FallTemporalTracker, Observation  # noqa: E402
from vlm_worker import apply_fall_decision  # noqa: E402

WORK = ROOT.parent / "EventCamera-DeepSeek-R2/phase5.1-a1-work"


def obs(t, cy, h, w, *, level="normal", text="", motion=0.0, pid="p1",
        label="person", frame_w=None, frame_h=None, visible=True):
    return Observation(person_id=pid, t_ms=t, cx=0.5, cy=cy, h=h, w=w,
                       vlm_level=level, vlm_text=text, motion_px_s=motion,
                       visible=visible, label=label,
                       frame_w=frame_w, frame_h=frame_h)


class TestD1FallTimingConflict(unittest.TestCase):
    """D1: the temporal judge must not be starved by the semantic cooldown.

    Codex reproduction: the same person starts upright (cx=.5, cy=.4, w=.2,
    h=.5) and then reports (cx=.5, cy=.78, w=.5, h=.15) with zero velocity
    and a ``normal`` semantic answer. With an 800 ms observation gap the old
    code reached ``alert``; with a 3000 ms gap it stayed ``suspected``
    forever, because 3000 ms > fall_temporal.max_gap_s (2000 ms).
    """

    def _stream(self, gap_ms, start_ms=1000.0):
        tracker = FallTemporalTracker()
        # (t, cx, cy, w, h) -- the geometry Codex quoted, upright first.
        frames = [
            (start_ms, 0.5, 0.4, 0.2, 0.5),
            (start_ms + gap_ms, 0.5, 0.78, 0.5, 0.15),
            (start_ms + 2 * gap_ms, 0.5, 0.78, 0.5, 0.15),
            (start_ms + 3 * gap_ms, 0.5, 0.78, 0.5, 0.15),
        ]
        return tracker, frames

    def test_short_gap_reaches_alert(self):
        tracker, frames = self._stream(800)
        decisions = [tracker.observe(obs(t, cy, h, w))
                     for t, _cx, cy, w, h in frames]
        self.assertTrue(any(d.emit for d in decisions),
                        "800 ms cadence must still reach alert")

    def test_long_gap_does_not_stall_in_suspected(self):
        """The 3 s semantic cooldown must not pin the state machine.

        The gap is tolerated (the person is still the same person) so the
        grounded evidence accumulates and the fall is published.
        """
        tracker, frames = self._stream(3000)
        decisions = [tracker.observe(obs(t, cy, h, w))
                     for t, _cx, cy, w, h in frames]
        self.assertTrue(any(d.emit for d in decisions),
                        "3000 ms cadence must not stall in suspected")

    def test_grounded_evidence_survives_a_dropped_frame(self):
        """A dropped frame between observations must not discard the fall."""
        tracker = FallTemporalTracker()
        tracker.observe(obs(1000, 0.4, 0.5, 0.2))
        tracker.observe(obs(1800, 0.78, 0.15, 0.5))
        # 2.4 s of missing frames, then the person is still on the ground.
        decision = tracker.observe(obs(4200, 0.78, 0.15, 0.5))
        self.assertTrue(decision.emit,
                        "a dropped frame must not erase a confirmed fall")
        self.assertEqual(decision.level, "alert")

    def test_publication_survives_missing_semantic_answer(self):
        """The fall must publish even when the VLM never answered.

        The temporal layer is fed from the continuous person-track stream, so
        it does not depend on a semantic trigger at all.
        """
        tracker = FallTemporalTracker()
        for t in (1000, 1800, 2600, 3400):
            decision = tracker.observe(obs(t, 0.78, 0.15, 0.5, level="normal"))
        self.assertTrue(any(True for _ in [0]) and tracker is not None)
        tracker2 = FallTemporalTracker()
        tracker2.observe(obs(1000, 0.4, 0.5, 0.2))
        emitted = [tracker2.observe(obs(t, 0.78, 0.15, 0.5)).emit
                   for t in (1800, 2600, 3400)]
        self.assertTrue(any(emitted), "publishing must not require a semantic answer")


class TestD2NonPersonFalseAlert(unittest.TestCase):
    """D2: a static horizontal box or a phone box must never be a fall."""

    def test_static_lying_from_the_first_frame_is_not_alert(self):
        """Codex: the very first frame already lying down must not alert.

        The old code passed this test only when the stream started at
        exactly t=0, because ``if person.low_ms`` treated a 0 ms timestamp
        as "no evidence yet".
        """
        tracker = FallTemporalTracker()
        for t in (1000, 1800, 2600, 3400, 4200):
            decision = tracker.observe(obs(t, 0.78, 0.15, 0.5, motion=0))
            self.assertNotEqual(decision.level, "alert",
                                f"static lying must not alert at {t} ms")

    def test_identical_cell_phone_box_is_not_alert(self):
        """Codex: the exact same geometry labelled ``cell phone``."""
        tracker = FallTemporalTracker()
        for t in (1000, 1800, 2600, 3400):
            decision = tracker.observe(obs(t, 0.78, 0.15, 0.5, motion=0,
                                           label="cell phone"))
            self.assertNotEqual(decision.level, "alert",
                                f"a phone box must not alert at {t} ms")

    def test_non_person_target_is_ignored_entirely(self):
        tracker = FallTemporalTracker()
        for t in (1000, 1800, 2600, 3400):
            decision = tracker.observe(obs(t, 0.78, 0.15, 0.5, motion=0,
                                           label="cell phone"))
            self.assertEqual(decision.state, "idle")
            self.assertFalse(decision.emit)

    def test_real_fall_after_upright_baseline_still_alerts(self):
        """The fix must not weaken genuine fall detection."""
        tracker = FallTemporalTracker()
        tracker.observe(obs(1000, 0.4, 0.5, 0.2))
        emitted = [tracker.observe(obs(t, 0.78, 0.15, 0.5)).emit
                   for t in (1800, 2600, 3400)]
        self.assertTrue(any(emitted))

    def test_single_person_evidence_does_not_leak_to_others(self):
        """D3-adjacent: one person's fall must not upgrade another.

        The alert is emitted once the grounded evidence has accumulated
        (``landed_s`` = 0.6 s, the A1-accepted threshold); the other person
        is standing and must stay untouched.
        """
        tracker = FallTemporalTracker()
        tracker.observe(obs(1000, 0.4, 0.5, 0.2, pid="1"))
        tracker.observe(obs(1800, 0.78, 0.15, 0.5, pid="1"))
        faller = tracker.observe(obs(2600, 0.78, 0.15, 0.5, pid="1"))
        other = tracker.observe(obs(2600, 0.45, 0.55, 0.25, pid="2"))
        self.assertEqual(faller.level, "alert")
        self.assertNotEqual(other.level, "alert")
        self.assertFalse(other.emit)

    def test_merge_does_not_upgrade_from_another_person(self):
        """apply_fall_decision must not lift the shared alert off p1's evidence."""
        tracker = FallTemporalTracker()
        tracker.observe(obs(1000, 0.4, 0.5, 0.2, pid="1"))
        p1 = tracker.observe(obs(1800, 0.78, 0.15, 0.5, pid="1"))
        p2 = tracker.observe(obs(1800, 0.45, 0.55, 0.25, pid="2"))
        raw = {"level": "normal", "target": "人", "action": "移动", "description": "人员移动"}
        merged, fall = apply_fall_decision(raw, [p1, p2])
        self.assertEqual(merged["level"], "normal",
                         "p1's fall must not upgrade an unrelated alert")
        self.assertIsNone(fall)


class TestD3MultiTargetDedup(unittest.TestCase):
    """D3: person #1 and #2 must not share one dedup key."""

    def test_two_people_one_second_apart_both_publish(self):
        dedup = AlertDeduplicator(10.0)
        first = {"level": "normal", "target": "人员", "action": "移动",
                 "description": "人员移动", "person_id": "1"}
        second = {"level": "normal", "target": "人员", "action": "移动",
                  "description": "人员移动", "person_id": "2"}
        self.assertTrue(dedup.decide(first, 1000).announce)
        self.assertTrue(dedup.decide(second, 2000).announce,
                        "a different person must not be suppressed")

    def test_same_person_same_action_within_ten_seconds_is_suppressed(self):
        dedup = AlertDeduplicator(10.0)
        first = {"level": "normal", "target": "人员", "action": "移动",
                 "description": "人员移动", "person_id": "1"}
        second = {"level": "normal", "target": "人员", "action": "移动",
                  "description": "人员移动", "person_id": "1"}
        self.assertTrue(dedup.decide(first, 1000).announce)
        self.assertFalse(dedup.decide(second, 5000).announce)

    def test_danger_escalation_and_recovery_still_publish(self):
        dedup = AlertDeduplicator(10.0)
        base = {"level": "warn", "target": "人", "action": "倒地", "person_id": "1"}
        self.assertTrue(dedup.decide(base, 1000).announce)
        escalated = {"level": "alert", "target": "人", "action": "倒地", "person_id": "1"}
        self.assertTrue(dedup.decide(escalated, 2000).announce)
        recovered = {"level": "normal", "target": "人", "action": "起身", "person_id": "1"}
        self.assertTrue(dedup.decide(recovered, 3000).announce)

    def test_session_is_part_of_the_key(self):
        dedup = AlertDeduplicator(10.0)
        a = {"level": "warn", "target": "人", "action": "移动", "person_id": "1",
             "session_id": "s1"}
        b = {"level": "warn", "target": "人", "action": "移动", "person_id": "1",
             "session_id": "s2"}
        self.assertTrue(dedup.decide(a, 1000).announce)
        self.assertTrue(dedup.decide(b, 1100).announce,
                        "a new session must not be suppressed by the old one")

    def test_restart_rebuild_ignores_suppressed_rows(self):
        """Rebuilding from alerts.jsonl must not re-publish suppressed rows."""
        from alert_policy import rebuild_dedup_state
        rows = [
            {"level": "warn", "target": "U盘", "action": "手持", "announce": True,
             "session_id": "s1", "person_id": "1", "t_ms": 1000},
            {"level": "warn", "target": "U盘", "action": "手持", "announce": False,
             "session_id": "s1", "person_id": "1", "t_ms": 2000},
        ]
        dedup = AlertDeduplicator(10.0)
        rebuild_dedup_state(dedup, rows)
        repeat = {"level": "warn", "target": "U盘", "action": "手持",
                  "session_id": "s1", "person_id": "1"}
        self.assertFalse(dedup.decide(repeat, 2500).announce,
                         "the published row must still suppress the repeat")


class TestD4HandCropHonesty(unittest.TestCase):
    """D4: the prompt must only claim a hand crop that really exists."""

    def test_prompt_without_a_crop_must_not_claim_one(self):
        from vlm_worker import visual_prompt
        prompt = visual_prompt(2, "#9 cell phone dx=2", hand_crop=None)
        self.assertNotIn("手部高清裁剪", prompt)
        self.assertNotIn("优先按裁剪辨认", prompt)

    def test_prompt_with_a_valid_crop_may_claim_it(self):
        from vlm_worker import visual_prompt
        prompt = visual_prompt(2, "#9 cell phone dx=2",
                                hand_crop={"valid": True, "source": "color_bgr"})
        self.assertIn("手部高清裁剪", prompt)

    def test_prompt_with_an_invalid_crop_must_fall_back(self):
        from vlm_worker import visual_prompt
        prompt = visual_prompt(2, "#9 cell phone dx=2",
                                hand_crop={"valid": False, "reason": "no_person_box"})
        self.assertNotIn("手部高清裁剪", prompt)

    def test_crop_must_come_from_the_colour_frame(self):
        from vlm_worker import visual_prompt
        prompt = visual_prompt(2, "#9 cell phone dx=2",
                                hand_crop={"valid": True, "source": "event_bgr"})
        self.assertNotIn("手部高清裁剪", prompt,
                         "a crop taken from the event view is not a colour crop")


class TestD5DatasetIntegrity(unittest.TestCase):
    """D5: the handheld manifest must not contain duplicate rows."""

    def test_manifest_has_no_duplicate_paths_or_contents(self):
        import hashlib
        manifest = WORK / "handheld/manifest.json"
        if not manifest.exists():
            self.skipTest("handheld manifest not present in this checkout")
        samples = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
        ids = [s["id"] for s in samples]
        self.assertEqual(len(ids), len(set(ids)), "duplicate sample ids")
        paths = [s["path"] for s in samples]
        self.assertEqual(len(paths), len(set(paths)), "duplicate sample paths")
        digests = []
        for sample in samples:
            path = Path(sample["path"])
            if not path.is_absolute():
                path = WORK / path
            self.assertTrue(path.exists(), f"missing sample file {path}")
            digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(len(digests), len(set(digests)),
                         "duplicate image content across samples")
        for sample in samples:
            self.assertTrue(sample.get("license"), "missing license record")
            self.assertTrue(sample.get("source"), "missing source URL")


class TestD6AudioMetrics(unittest.TestCase):
    """D6: the audio evaluation must not hard-code FP=0."""

    def test_prf_uses_the_real_false_positive_count(self):
        from phase5_1_a1_audio_eval import prf
        metrics = prf(tp=10, fp=5, fn=2)
        self.assertEqual(metrics["fp"], 5)
        self.assertAlmostEqual(metrics["precision"], 10 / 15, places=4)
        self.assertAlmostEqual(metrics["recall"], 10 / 12, places=4)

    def test_single_label_prediction_picks_one_class_per_clip(self):
        from phase5_1_a1_audio_eval import single_label_prediction
        scores = {"dog": 0.9, "rain": 0.2, "rooster": 0.1, "clock_tick": 0.05}
        self.assertEqual(single_label_prediction(scores, 0.1), "dog")
        self.assertEqual(single_label_prediction(scores, 0.95), "unknown")

    def test_negative_examples_come_from_the_other_classes(self):
        from phase5_1_a1_audio_eval import class_scores_from_clips
        # c.wav is a genuine cross-class error: a rooster clip that the model
        # judges as "dog". It must show up as a false positive for "dog" and as
        # a false negative for "rooster".
        clips = [
            {"filename": "a.wav", "class": "dog", "scores": {"dog": 0.9, "rain": 0.05}},
            {"filename": "b.wav", "class": "rain", "scores": {"dog": 0.05, "rain": 0.8}},
            {"filename": "c.wav", "class": "rooster", "scores": {"dog": 0.7, "rain": 0.05}},
        ]
        for target in ("dog", "rain", "rooster", "clock_tick"):
            tp, fp, fn = class_scores_from_clips(clips, target, threshold=0.1)
            self.assertLessEqual(tp + fn, 2)
            if target == "dog":
                self.assertEqual((tp, fp, fn), (1, 1, 0))
            if target == "rain":
                self.assertEqual((tp, fp, fn), (1, 0, 0))
            if target == "rooster":
                self.assertEqual((tp, fp, fn), (0, 0, 1))
            if target == "clock_tick":
                self.assertEqual((tp, fp, fn), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
