#!/usr/bin/env python3
"""Phase 5.1-A4-R3: failing cases for padded-crop filtering and frame selection.

The R2 pipeline computed area/sharpness/detail on the padded crop that
``event_sim.cpp`` emits (target box grown by ``max(6, side/4)`` on each side).
A small or blurry target therefore inherited the sharpness of its background
and was sent to the VLM. These tests are written before the R3 implementation:

* the six public USB samples thumbnailed to 48x36 and placed on a 72x54 grey
  canvas (the exact padding geometry) must produce 0 VLM requests and 0
  confirmed announcements; a clear close-up afterwards must recover;
* blurry target + sharp background, low-detail grey padding and reflective
  targets must be rejected;
* edge truncation must count only the visible part of the original box;
* same-source translation, mirror and mild compression are not independent
  views;
* any two selected frames must be >= 150 ms apart (quality order 1000, 1300,
  1040 ms regressed to selecting 1000 and 1040 ms);
* automatic tracking waits for distinct views while manual selection proceeds.

No real camera or private scene is used here.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from object_evidence import (  # noqa: E402
    EvidenceConfig, ReviewEvidence, TrackEvidenceStore, detail_score,
    image_sharpness,
)
from object_review import (  # noqa: E402
    ObjectReviewService, ReviewConfig,
)
from test_phase5_1_a4_objects import (  # noqa: E402
    context_img, draw_usb, make_row, person,
)

MANIFEST = Path(
    "/home/cuizhekai/Projects/EventCamera-DeepSeek-R2/phase5.1-a1-work/"
    "handheld/manifest.json")
SAMPLE_ROOT = MANIFEST.parent.parent
SCREEN_IDS = ("usb_002", "usb_003", "usb_006", "usb_009", "usb_017", "usb_027")


class ScriptedVlm:
    def __init__(self, default="U盘"):
        self.default = default
        self.calls: list[dict] = []

    def __call__(self, image_bytes, prompt, system, timeout):
        self.calls.append({"packet": image_bytes, "prompt": prompt})
        return json.dumps({
            "track_id": 1, "label": self.default,
            "visible_evidence": ["合成证据"],
            "cannot_distinguish": False,
        }, ensure_ascii=False)


def _jpeg(img: Image.Image, quality: int = 92) -> str:
    import base64
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def padded_row(ts_ms, img: Image.Image, *, crop_rect=(88, 91, 72, 54),
               box_px=(100, 100, 48, 36), hint="cell phone", session="sess1"):
    """One candidate row shaped like event_sim.cpp output (box + crop_rect)."""
    x, y, w, h = box_px
    cj = {"source": "hand_motion",
          "box": {"x": x, "y": y, "w": w, "h": h},
          "crop_rect": {"x": crop_rect[0], "y": crop_rect[1],
                        "w": crop_rect[2], "h": crop_rect[3]},
          "label_hint": hint, "occluded_reason": "", "occluded": False,
          "reflection": False, "context_b64": context_img("scene"),
          "crop_b64": _jpeg(img)}
    return {
        "ts_ms": ts_ms, "mono_ms": ts_ms,
        "camera_id": "cam0", "session_id": session,
        "frame_w": 1280, "frame_h": 720,
        "persons": [person("1")],
        "candidates": [cj],
    }


def padded_canvas(sample_id: str, shift_x: int = 0) -> Image.Image:
    """R2-padded-probe geometry: thumbnail(48,36) centered on grey 72x54."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    row = next(s for s in manifest["samples"] if s["id"] == sample_id)
    img = Image.open(SAMPLE_ROOT / row["path"]).convert("RGB")
    img.thumbnail((48, 36), Image.LANCZOS)
    canvas = Image.new("RGB", (72, 54), (128, 128, 128))
    canvas.paste(img, ((72 - img.width) // 2 + shift_x,
                       (54 - img.height) // 2))
    return canvas


def clear_view(sample_id: str, box=(96, 72), angle: float = 0.0) -> Image.Image:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    row = next(s for s in manifest["samples"] if s["id"] == sample_id)
    img = Image.open(SAMPLE_ROOT / row["path"]).convert("RGB")
    img.thumbnail(box, Image.LANCZOS)
    canvas = Image.new("RGB", box, (128, 128, 128))
    canvas.paste(img, ((box[0] - img.width) // 2, (box[1] - img.height) // 2))
    if angle:
        canvas = canvas.rotate(angle, resample=Image.BILINEAR,
                               expand=False, fillcolor=(128, 128, 128))
    return canvas


def _service(vlm: ScriptedVlm, tmp: Path, **cfg_kw) -> ObjectReviewService:
    cfg = ReviewConfig(
        min_track_age_s=0.1, cooldown_s=0.1, wait_retry_s=0.1,
        stationary_recheck_s=30.0,
        evidence=EvidenceConfig(buffer_window_ms=3000), **cfg_kw)
    return ObjectReviewService(config=cfg, vlm_call=vlm, runtime_dir=tmp,
                               now_fn=lambda: 1.0)


def _tmp(test: unittest.TestCase, name: str) -> Path:
    path = Path(tempfile.mkdtemp(prefix=f"ec_a4r3_{name}_"))
    test.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


HAS_AUDIT_DATASET = MANIFEST.is_file()


class TestR3PaddedCropRegression(unittest.TestCase):
    @unittest.skipUnless(HAS_AUDIT_DATASET,
                         "R1 public audit images not present on this host")
    def test_six_padded_usb_samples_never_call_model_or_announce(self):
        for sid in SCREEN_IDS:
            with self.subTest(sample=sid):
                vlm = ScriptedVlm(default="手机")
                svc = _service(vlm, _tmp(self, sid))
                f0 = padded_canvas(sid, 0)
                f1 = padded_canvas(sid, 2)
                svc.process_row(padded_row(1000.0, f0, session=sid))
                svc.process_row(padded_row(1250.0, f1, session=sid))
                req = svc.next_request(1300.0)
                snap = svc.publish(1300.0, force=True)
                self.assertIsNone(req, "padded 48x36 target must not be sent")
                self.assertEqual(len(vlm.calls), 0)
                self.assertEqual(svc.stats(1300.0)["notifications"], 0)
                tr = snap["tracks"][0]
                self.assertNotIn(tr["label"], ("手机", "U盘"))
                self.assertEqual(tr["state"], "uncertain")
                self.assertEqual(tr["display_text"], "未确定")

    @unittest.skipUnless(HAS_AUDIT_DATASET,
                         "R1 public audit images not present on this host")
    def test_clear_evidence_after_padded_wait_recovers_automatically(self):
        vlm = ScriptedVlm(default="U盘")
        svc = _service(vlm, _tmp(self, "recover"))
        f0 = padded_canvas("usb_002", 0)
        f1 = padded_canvas("usb_002", 2)
        svc.process_row(padded_row(1000.0, f0))
        svc.process_row(padded_row(1250.0, f1))
        self.assertIsNone(svc.next_request(1300.0))
        # Clear native views of the same object (two genuinely different views).
        for ts, angle in ((2000.0, 0.0), (2300.0, 20.0)):
            img = clear_view("usb_002", box=(96, 72), angle=angle)
            svc.process_row(padded_row(
                ts, img, crop_rect=(100, 100, 96, 72), box_px=(100, 100, 96, 72)))
        req = svc.next_request(2400.0)
        self.assertIsNotNone(req, "clear evidence must trigger automatic review")
        self.assertEqual(req["track_id"], 1)
        raw = vlm(req["packet"], req["prompt"], "test", 1.0)
        svc.finish_request("ok", raw, now_ms=2450.0)
        snap = svc.publish(2450.0, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        self.assertEqual(svc.stats(2450.0)["notifications"], 1)


class TestR3TargetOnlyQuality(unittest.TestCase):
    def _store_item(self, key, ts, img, *, rect=(100, 100, 96, 72),
                    crop_rect=(76, 82, 144, 108), **kw):
        store = TrackEvidenceStore(EvidenceConfig())
        # crop_rect = rect grown by max(6, side/4): 24 px horizontally, 18 px vertically
        item = store.add_crop(key, ts, img, rect, 1280, 720,
                              crop_rect_px=crop_rect, **kw)
        return store, item

    def test_blurry_target_with_sharp_background_is_rejected(self):
        # Target region is flat/blurred; the padded background is razor sharp.
        canvas = Image.new("RGB", (144, 108), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for x in range(0, 144, 4):
            for y in range(0, 108, 4):
                if (x // 4 + y // 4) % 2 == 0:
                    d.rectangle([x, y, x + 3, y + 3], fill=(0, 0, 0))
        target = Image.new("RGB", (96, 72), (120, 130, 140))
        # paste target (blurred) into the original-box part of padded crop
        canvas.paste(target, (24, 18))
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|blurbg|g1"
        item = store.add_crop(key, 1000.0, canvas, (100, 100, 96, 72),
                              1280, 720, crop_rect_px=(76, 82, 144, 108))
        self.assertIsNotNone(item)
        self.assertLess(item.detail_score, 0.02)
        ev = store.select(key, 1200.0)
        self.assertEqual(ev.status, "wait")
        self.assertIn(ev.reason, ("low_clarity", "low_detail"))
        self.assertTrue(ev.meta.get("target_pixels_only"))

    def test_grey_padding_does_not_inflate_area_or_detail(self):
        canvas = Image.new("RGB", (72, 54), (128, 128, 128))
        target = Image.new("RGB", (48, 36), (128, 128, 128))
        canvas.paste(target, (12, 9))
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|grey|g1"
        store.add_crop(key, 1000.0, canvas, (100, 100, 48, 36), 1280, 720,
                       crop_rect_px=(88, 91, 72, 54))
        store.add_crop(key, 1250.0, canvas, (100, 100, 48, 36), 1280, 720,
                       crop_rect_px=(88, 91, 72, 54))
        ev = store.select(key, 1300.0)
        self.assertEqual(ev.status, "wait")
        self.assertEqual(ev.meta.get("native_pixels_min", 0), 0)
        self.assertIn("too_small", ev.meta.get("reject_reasons", {}))

    def test_reflective_target_is_rejected_even_when_sharp(self):
        # Sharp patterned white target: high brightness, near-zero saturation.
        canvas = Image.new("RGB", (144, 108), (248, 248, 248))
        d = ImageDraw.Draw(canvas)
        for x in range(24, 120, 6):
            d.line([(x, 18), (x, 90)], fill=(214, 214, 214), width=2)
        for y in range(18, 90, 12):
            d.line([(24, y), (119, y)], fill=(222, 222, 222), width=2)
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|refl|g1"
        item = store.add_crop(key, 1000.0, canvas, (100, 100, 96, 72), 1280, 720,
                              crop_rect_px=(76, 82, 144, 108))
        self.assertTrue(item.reflection)
        ev = store.select(key, 1200.0)
        self.assertEqual(ev.status, "wait")
        self.assertEqual(ev.reason, "reflection")

    def test_edge_truncation_uses_only_visible_target_pixels(self):
        # Target box x=1230 w=80 crosses the right frame edge (1280):
        # only 50 px are visible. Padded crop is clipped at the edge.
        # box -> crop_rect clipped: (1218, 94, 62, 72), target visible 50x60.
        canvas = Image.new("RGB", (62, 72), (128, 128, 128))
        visible = draw_usb().resize((50, 60), Image.LANCZOS)
        canvas.paste(visible, (12, 6))
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|edge|g1"
        item = store.add_crop(key, 1000.0, canvas, (1230, 100, 80, 60),
                              1280, 720, crop_rect_px=(1218, 94, 62, 72))
        self.assertEqual(item.width, 50)
        self.assertEqual(item.height, 60)
        self.assertEqual(item.effective_rect_px, (1230, 100, 50, 60))

    def test_edge_truncation_too_narrow_is_rejected(self):
        # Only 30 px of the 60 px wide target remain visible (< min_crop_side).
        canvas = Image.new("RGB", (42, 72), (128, 128, 128))
        canvas.paste(draw_usb().resize((30, 60), Image.LANCZOS), (12, 6))
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|edge2|g1"
        item = store.add_crop(key, 1000.0, canvas, (1250, 100, 60, 60),
                              1280, 720, crop_rect_px=(1238, 94, 42, 72))
        self.assertEqual(item.width, 30)
        ev = store.select(key, 1200.0)
        self.assertEqual(ev.status, "wait")
        self.assertIn("too_small", ev.meta.get("reject_reasons", {}))


class TestR3ViewDistinctness(unittest.TestCase):
    def test_translation_mirror_compression_are_not_independent_views(self):
        base = draw_usb().resize((96, 72), Image.LANCZOS)
        buf = io.BytesIO()
        base.save(buf, format="JPEG", quality=35)
        compressed = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        variants = [
            base,
            ImageChops.offset(base, 2, 0),
            ImageOps.mirror(base),
            compressed,
        ]
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|dup|g1"
        for i, img in enumerate(variants):
            store.add_crop(key, 1000.0 + i * 200.0, img, (100, 100, 96, 72),
                           1280, 720)
        ev = store.select(key, 1700.0)
        self.assertEqual(ev.status, "wait")
        self.assertEqual(ev.meta.get("independent_frames", 0), 1)

    def test_quality_rank_1000_1300_1040_never_selects_40ms_pair(self):
        variations = [draw_usb(i).resize((96, 72), Image.LANCZOS)
                      for i in (0, 1, 2)]
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|gap|g1"
        # Quality order (detail/sharpness rank): 1000 > 1300 > 1040.
        items = {}
        for ts, img, q in ((1000.0, variations[0], 0.90),
                           (1300.0, variations[1], 0.70),
                           (1040.0, variations[2], 0.50)):
            item = store.add_crop(key, ts, img, (100, 100, 96, 72), 1280, 720)
            item.detail_score = q
            item.sharpness = 100.0 + q * 100.0
            items[ts] = item
        ev = store.select(key, 1400.0)
        self.assertEqual(ev.status, "ok")
        stamps = sorted(c.ts_ms for c in ev.crops)
        for i in range(len(stamps)):
            for j in range(i + 1, len(stamps)):
                self.assertGreaterEqual(stamps[j] - stamps[i], 150.0,
                                        f"pair {stamps[i]}..{stamps[j]} too close")

    def test_rotating_object_selects_spaced_views_without_endless_wait(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|rot|g1"
        for i in range(12):
            img = draw_usb().resize((96, 72), Image.LANCZOS).rotate(
                i * 22.0, resample=Image.BILINEAR, fillcolor=(52, 58, 70))
            store.add_crop(key, 1000.0 + i * 100.0, img, (100, 100, 96, 72),
                           1280, 720)
        ev = store.select(key, 2200.0)
        self.assertEqual(ev.status, "ok")
        self.assertGreaterEqual(len(ev.crops), 2)
        stamps = sorted(c.ts_ms for c in ev.crops)
        for i in range(len(stamps)):
            for j in range(i + 1, len(stamps)):
                self.assertGreaterEqual(stamps[j] - stamps[i], 150.0)

    def test_stationary_object_stays_uncertain_in_auto_but_user_select_works(self):
        vlm = ScriptedVlm(default="U盘")
        svc = _service(vlm, _tmp(self, "stationary"))
        base = draw_usb().resize((96, 72), Image.LANCZOS)
        for i in range(8):
            img = ImageChops.offset(base, i % 3, 0)
            svc.process_row(make_row(
                1000.0 + i * 100.0,
                [{"box_px": (100, 100, 96, 72), "image": img,
                  "hint": "cell phone"}],
                persons=[person("1")]))
        self.assertIsNone(svc.next_request(1900.0),
                          "stationary same-view frames must not auto-review")
        snap = svc.publish(1900.0, force=True)
        self.assertEqual(snap["tracks"][0]["state"], "uncertain")
        # Manual selection may review a single clear view (strong_needed=1).
        applied = svc.request_user_review(track_id=1)
        self.assertEqual(applied, 1)
        req = svc.next_request(1950.0)
        self.assertIsNotNone(req, "manual selection must not wait for a second view")
        self.assertEqual(req["reason"], "user_selected")
        self.assertEqual(len(req["evidence_meta"].get("frames", [])), 1)


if __name__ == "__main__":
    unittest.main()
