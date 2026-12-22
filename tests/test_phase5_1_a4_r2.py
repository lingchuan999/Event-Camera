#!/usr/bin/env python3
"""Phase 5.1-A4-R2: failing cases for native-detail preservation and honest review.

These tests are written before the R2 implementation. They use synthetic
images for deterministic logic; the real Qwen evidence is produced by
``tools/phase5_1_a4_r2_eval.py`` against the isolated Jetson server.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from object_evidence import (  # noqa: E402
    EvidenceConfig, ReviewEvidence, TrackEvidenceStore,
)
from object_review import (  # noqa: E402
    ObjectReviewService, ReviewConfig, build_review_prompt,
)
from object_tracking import ObjectTrack  # noqa: E402
from test_phase5_1_a4_objects import draw_usb, make_row, person  # noqa: E402


class ScriptedVlm:
    """Deterministic, labelled per-frame answers; never used for real accuracy."""

    def __init__(self, label_by_call=None, default="U盘"):
        self.label_by_call = list(label_by_call or [])
        self.default = default
        self.calls: list[dict] = []

    def __call__(self, image_bytes, prompt, system, timeout):
        i = len(self.calls)
        label = self.label_by_call[i] if i < len(self.label_by_call) else self.default
        self.calls.append({"prompt": prompt, "system": system, "bytes": image_bytes})
        return json.dumps({
            "track_id": 1,
            "label": label,
            "visible_evidence": ["可见细节"],
            "cannot_distinguish": False,
        }, ensure_ascii=False)


def _drive(svc: ObjectReviewService, now_ms: float, vlm: ScriptedVlm) -> None:
    req = svc.next_request(now_ms)
    if req is None:
        return
    raw = vlm(req["packet"], req["prompt"], "test", 1.0)
    svc.finish_request("ok", raw, now_ms=now_ms + 10.0)


def _track(hint: str = "cell phone") -> ObjectTrack:
    return ObjectTrack(
        camera_id="cam0", session_id="sess1", track_id=1, generation=1,
        box=(0.5, 0.5, 0.1, 0.1), px_box=(600, 340, 80, 70),
        frame_w=1280, frame_h=720, first_seen_ms=1000.0, last_seen_ms=1800.0,
        last_source_ms=1800.0, yolo_hint=hint,
    )


class TestR2EvidenceQuality(unittest.TestCase):
    def test_low_detail_crop_waits_without_guess(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|1|g1"
        small = draw_usb().resize((48, 36), Image.LANCZOS)
        for i in range(4):
            store.add_crop(key, 1000 + i * 200, small, (100, 100, 48, 36), 1280, 720)
        ev = store.select(key, 1800)
        self.assertEqual(ev.status, "wait")
        self.assertIn("too_small", ev.meta.get("reject_reasons", {}))
        self.assertFalse(ev.meta.get("upscaled", False))

    def test_mirror_and_duplicate_are_not_independent_frames(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|2|g1"
        base = draw_usb().resize((96, 72), Image.LANCZOS)
        mirrored = ImageOps.mirror(base)
        for i, img in enumerate((base, mirrored, base, mirrored)):
            store.add_crop(key, 1000 + i * 200, img, (100, 100, 96, 72), 1280, 720)
        ev = store.select(key, 1900)
        self.assertEqual(ev.status, "wait")
        self.assertIn("insufficient_independent_frames", ev.reason)
        self.assertEqual(ev.meta.get("independent_frames", 0), 1)

    def test_distinct_native_frames_are_selected_with_trace(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|3|g1"
        views = [draw_usb(i).resize((96, 72), Image.LANCZOS) for i in (0, 1, 2)]
        for i, img in enumerate(views):
            store.add_crop(key, 1000 + i * 200, img, (100, 100, 96, 72), 1280, 720)
        ev = store.select(key, 1700)
        self.assertEqual(ev.status, "ok")
        self.assertGreaterEqual(len(ev.crops), 2)
        self.assertEqual(len({c.view_hash for c in ev.crops}), len(ev.crops))
        self.assertGreaterEqual(ev.meta["independent_frames"], 2)
        self.assertTrue(ev.meta["native_pixels_only"])
        self.assertFalse(ev.meta["upscaled"])

    def test_reflected_crop_is_rejected(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|4|g1"
        for i in range(3):
            store.add_crop(key, 1000 + i * 200, draw_usb().resize((96, 72)),
                           (100, 100, 96, 72), 1280, 720, reflection=True)
        ev = store.select(key, 1700)
        self.assertEqual(ev.status, "wait")
        self.assertIn("reflection", ev.meta.get("reject_reasons", {}))

    def test_object_config_can_tune_native_pixel_budget(self):
        cfg = ReviewConfig.from_dict({"evidence": {"min_effective_pixels": 4096}})
        self.assertEqual(cfg.evidence.min_effective_pixels, 4096)
        self.assertEqual(cfg.cooldown_s, ReviewConfig().cooldown_s)

    def test_global_crop_cache_is_bounded(self):
        cfg = EvidenceConfig(max_crops_per_track=20, max_total_crops=25)
        store = TrackEvidenceStore(cfg)
        img = draw_usb().resize((96, 72), Image.LANCZOS)
        for track in range(4):
            for i in range(10):
                store.add_crop(f"cam0|s|{track}|g1", 1000 + i * 100, img,
                               (100, 100, 96, 72), 1280, 720)
        total = sum(store.crop_count(f"cam0|s|{track}|g1") for track in range(4))
        self.assertLessEqual(total, cfg.max_total_crops)


class TestR2Prompt(unittest.TestCase):
    def test_low_detail_evidence_never_uses_detector_hint(self):
        crops = []
        for i in range(2):
            img = draw_usb().resize((48, 36), Image.LANCZOS)
            crops.append(type("C", (), {
                "width": 48, "height": 36, "ts_ms": 1000 + i * 200,
                "rect_px": (100, 100, 48, 36), "sharpness": 100.0,
                "image": img, "occluded_reason": "", "angle_tag": "",
                "view_hash": "abc", "reflection": False,
            })())
        ev = ReviewEvidence(status="ok", crops=crops, meta={
            "frames": [{"px": [48, 36], "sharpness": 100.0}] * 2,
            "native_pixels_min": 1728, "detail_class": "low",
            "buffer_window_ms": 3000, "independent_frames": 1,
        })
        prompt = build_review_prompt(_track("cell phone"), ev, 1800)
        self.assertNotIn("检测器候选标签（可能错误，不是正确答案）：手机", prompt)
        self.assertIn("不要参考检测器标签", prompt)
        self.assertIn("证据不足", prompt)


class TestR2ReviewService(unittest.TestCase):
    def _service(self, vlm: ScriptedVlm, tmp: Path) -> ObjectReviewService:
        cfg = ReviewConfig(
            min_track_age_s=0.1, cooldown_s=0.1, wait_retry_s=0.1,
            stationary_recheck_s=30.0,
            evidence=EvidenceConfig(buffer_window_ms=3000),
        )
        return ObjectReviewService(config=cfg, vlm_call=vlm,
                                   runtime_dir=tmp, now_fn=lambda: 1.0)

    def test_tiny_usb_hint_as_phone_waits_and_never_publishes_a_label(self):
        vlm = ScriptedVlm(default="手机")
        with tempfile.TemporaryDirectory() as d:
            svc = self._service(vlm, Path(d))
            tiny = draw_usb().resize((48, 36), Image.LANCZOS)
            for i in range(6):
                svc.process_row(make_row(
                    1000 + i * 200,
                    [{"box_px": (100, 100, 48, 36), "image": tiny, "hint": "cell phone"}],
                    persons=[person("1")]))
                _drive(svc, 1000 + i * 200 + 50, vlm)
            snap = svc.publish(2400, force=True)
            self.assertEqual(len(vlm.calls), 0)
            self.assertEqual(svc.stats(2400)["notifications"], 0)
            self.assertEqual(snap["tracks"][0]["state"], "uncertain")
            self.assertNotEqual(snap["tracks"][0]["label"], "手机")

    def test_duplicate_frames_do_not_count_as_two_confirmations(self):
        vlm = ScriptedVlm(default="U盘")
        with tempfile.TemporaryDirectory() as d:
            svc = self._service(vlm, Path(d))
            same = draw_usb().resize((96, 72), Image.LANCZOS)
            for i in range(6):
                svc.process_row(make_row(
                    1000 + i * 200,
                    [{"box_px": (100, 100, 96, 72), "image": same, "hint": "cell phone"}],
                    persons=[person("1")]))
                _drive(svc, 1000 + i * 200 + 50, vlm)
            self.assertEqual(len(vlm.calls), 0)
            self.assertEqual(svc.stats(2400)["notifications"], 0)

    def test_distinct_frames_recover_to_usb_after_tiny_false_phone(self):
        vlm = ScriptedVlm(default="U盘")
        with tempfile.TemporaryDirectory() as d:
            svc = self._service(vlm, Path(d))
            tiny = draw_usb().resize((48, 36), Image.LANCZOS)
            for i in range(4):
                svc.process_row(make_row(
                    1000 + i * 200,
                    [{"box_px": (100, 100, 48, 36), "image": tiny, "hint": "cell phone"}],
                    persons=[person("1")]))
                _drive(svc, 1000 + i * 200 + 50, vlm)
            self.assertEqual(len(vlm.calls), 0)
            views = [draw_usb(i).resize((96, 72), Image.LANCZOS) for i in (0, 1, 2)]
            for i, img in enumerate(views):
                svc.process_row(make_row(
                    2000 + i * 200,
                    [{"box_px": (100, 100, 96, 72), "image": img, "hint": "cell phone"}],
                    persons=[person("1")]))
                _drive(svc, 2000 + i * 200 + 50, vlm)
            snap = svc.publish(2900, force=True)
            self.assertEqual(snap["tracks"][0]["label"], "U盘")
            self.assertEqual(svc.stats(2900)["notifications"], 1)


class TestR2PipelineTrace(unittest.TestCase):
    def test_no_box_rows_and_stage_trace_are_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            svc = ObjectReviewService(runtime_dir=Path(d), now_fn=lambda: 1.0)
            for i in range(3):
                svc.process_row(make_row(
                    1000 + i * 200, [], persons=[person("1")],
                    include_context="scene"))
            st = svc.stats(1700)
            self.assertGreaterEqual(st["no_box_rows"], 3)
            self.assertIn("stage_latency_ms", st)
            self.assertIn("crops_rejected", st["stage_latency_ms"])


class TestR2RealQwen(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EC_R2_VLM_URL"),
                         "set EC_R2_VLM_URL to the isolated real llama-server")
    def test_real_qwen_structured_response_and_native_pixel_gate(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "probe"
            cmd = [
                sys.executable, str(ROOT / "tools" / "phase5_1_a4_r2_eval.py"),
                "--vlm-url", os.environ["EC_R2_VLM_URL"],
                "--conditions", "packet,small", "--limit", "1",
                "--out-dir", str(out),
            ]
            subprocess.run(cmd, check=True, timeout=180,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            data = json.loads((out / "qwen_static_eval.json").read_text(encoding="utf-8"))
            by_cond = {r["condition"]: r for r in data["records"]}
            packet = by_cond["packet"]
            small = by_cond["small"]
            self.assertEqual(packet["stage"], "parse_ok")
            self.assertGreaterEqual(packet["model_requests"], 1)
            self.assertIn(packet["parsed"]["label"],
                          ("手机", "U盘", "钥匙", "遥控器", "耳机盒", "其他", "未知"))
            self.assertEqual(small["stage"], "quality_reject")
            self.assertEqual(small["model_requests"], 0)


if __name__ == "__main__":
    unittest.main()
