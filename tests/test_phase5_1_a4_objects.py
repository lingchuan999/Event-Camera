#!/usr/bin/env python3
"""Phase 5.1-A4: continuous held-object tracking, evidence selection and VLM review.

All imagery here is synthetic (drawn with PIL) so the suite runs offline with
no camera and no VLM; the VLM is a deterministic in-process fake. Nothing is
saved as an original image or recording.
"""
import base64
import io
import json
import math
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from object_tracking import (  # noqa: E402
    ObjectTrackManager, TrackerConfig, CandidateFilter, PersonInfo,
    attribute_person, normalize_label, iou,
)
from object_evidence import (  # noqa: E402
    EvidenceConfig, TrackEvidenceStore, build_review_packet,
    image_sharpness, decode_jpeg_b64,
)
from object_review import (  # noqa: E402
    ObjectReviewService, ReviewConfig, build_review_prompt,
    parse_review_response, OBJECT_LABEL_ENUM,
)


# ---------------------------------------------------------------------------
# Synthetic imagery
# ---------------------------------------------------------------------------

def draw_usb(angle_variant=0, sharp=True, size=(64, 44)):
    """Draw a USB-stick-like object with a visible metal connector."""
    img = Image.new("RGB", size, (52, 58, 70))
    d = ImageDraw.Draw(img)
    # body
    d.rounded_rectangle([8, 10, 43, 34], radius=5, fill=(30, 34, 48))
    # metal connector on the right with two slots
    d.rectangle([43, 14, 60, 30], fill=(185, 190, 198))
    d.rectangle([47, 18, 56, 20], fill=(60, 60, 64))
    d.rectangle([47, 24, 56, 26], fill=(60, 60, 64))
    if angle_variant == 1:
        # rotated view: connector lower-right, body diagonal highlight
        img = img.rotate(18, resample=Image.BILINEAR, expand=False,
                         fillcolor=(52, 58, 70))
    elif angle_variant == 2:
        img = img.rotate(-24, resample=Image.BILINEAR, expand=False,
                         fillcolor=(52, 58, 70))
        d = ImageDraw.Draw(img)
        d.rectangle([10, 14, 20, 28], fill=(120, 126, 140))
    if not sharp:
        img = img.filter(ImageFilter.GaussianBlur(3.2))
    return img


def draw_phone(angle_variant=0, sharp=True, size=(52, 84)):
    img = Image.new("RGB", size, (48, 52, 62))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, 46, 78], radius=7, fill=(22, 26, 36))
    d.rectangle([11, 14, 41, 62], fill=(70, 120, 190))
    d.ellipse([22, 68, 30, 76], fill=(90, 96, 110))
    if angle_variant:
        img = img.rotate(12 * angle_variant, resample=Image.BILINEAR,
                         fillcolor=(48, 52, 62))
    if not sharp:
        img = img.filter(ImageFilter.GaussianBlur(3.2))
    return img


def jpeg_b64(img: Image.Image, quality=92) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def context_img(label="scene") -> str:
    img = Image.new("RGB", (320, 180), (30, 34, 44))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 130, 175], fill=(70, 80, 100))
    d.text((6, 6), label, fill=(220, 220, 220))
    return jpeg_b64(img, quality=70)


def make_row(ts_ms, objects, *, persons=None, camera="cam0", session="sess1",
             frame_w=1280, frame_h=720, include_context="scene"):
    """objects: list of dicts {box_px:(x,y,w,h), image, source, hint, occluded,
    sharpness (optional override)}."""
    cands = []
    for obj in objects:
        x, y, w, h = obj["box_px"]
        img = obj.get("image")
        rec = {
            "source": obj.get("source", "hand_motion"),
            "box": {"x": x, "y": y, "w": w, "h": h},
            "label_hint": obj.get("hint", ""),
            "occluded_reason": obj.get("occluded", ""),
            "occluded": bool(obj.get("occluded")),
        }
        if img is not None:
            rec["crop_b64"] = jpeg_b64(img)
        if obj.get("sharpness") is not None:
            rec["sharpness"] = obj["sharpness"]
        if include_context:
            rec["context_b64"] = context_img(include_context)
        cands.append(rec)
    row = {
        "ts_ms": ts_ms, "mono_ms": ts_ms,
        "camera_id": camera, "session_id": session,
        "frame_w": frame_w, "frame_h": frame_h,
        "persons": persons or [],
        "candidates": cands,
    }
    return row


def person(pid, cx=0.5, cy=0.45, w=0.25, h=0.55, vx=0.0, vy=0.0):
    return {"id": pid, "label": "person", "cx": cx, "cy": cy, "w": w, "h": h,
            "vx": vx, "vy": vy}


class FakeVlm:
    """Deterministic stand-in for the local VLM; records every prompt."""

    def __init__(self):
        self.calls = []
        self.handler = None

    def __call__(self, image_bytes, prompt, system, timeout):
        self.calls.append({"bytes": image_bytes, "prompt": prompt, "system": system,
                           "timeout": timeout, "t": time.monotonic()})
        if self.handler is not None:
            return self.handler(image_bytes, prompt, system, timeout)
        return json.dumps({"track_id": self.current_track_id, "label": "U盘",
                           "visible_evidence": ["金属接头与长条外壳"],
                           "cannot_distinguish": False}, ensure_ascii=False)


def vlm_reply(track_id, label, cannot=False, evidence=None):
    return json.dumps({
        "track_id": track_id, "label": label,
        "visible_evidence": evidence if evidence is not None else ["可见外形"],
        "cannot_distinguish": bool(cannot),
    }, ensure_ascii=False)


class TestLabelVocabulary(unittest.TestCase):
    def test_alias_mapping_is_neutral_and_bounded(self):
        self.assertEqual(normalize_label("cell phone"), "手机")
        self.assertEqual(normalize_label("USB flash drive"), "U盘")
        self.assertEqual(normalize_label("earbuds case"), "耳机盒")
        self.assertEqual(normalize_label("remote control"), "遥控器")
        self.assertEqual(normalize_label("keys"), "钥匙")
        self.assertEqual(normalize_label("banana"), "未知")
        self.assertEqual(normalize_label(None), "未知")
        self.assertNotIn("手持物", OBJECT_LABEL_ENUM)


class TestCandidateFilter(unittest.TestCase):
    def test_rejects_background_reflection_shadow_and_tiny(self):
        flt = CandidateFilter()
        base = {"box": {"x": 100.0, "y": 100.0, "w": 40.0, "h": 30.0},
                "frame_w": 1280, "frame_h": 720,
                "mean_saturation": 0.4, "sharpness": 80.0}
        self.assertEqual(flt.reject_reason(dict(base)), "")
        self.assertEqual(flt.reject_reason(dict(base, background=True)), "background")
        self.assertEqual(flt.reject_reason(dict(base, reflection=True)), "reflection")
        self.assertEqual(flt.reject_reason(dict(base, mean_saturation=0.01, sharpness=5.0)),
                         "shadow_like")
        self.assertEqual(flt.reject_reason(dict(base, box={"x": 1.0, "y": 1.0, "w": 5.0, "h": 5.0})),
                         "too_small")

    def test_background_candidate_never_creates_a_track(self):
        mgr = ObjectTrackManager()
        row = make_row(1000.0, [{"box_px": (100, 100, 60, 40), "source": "stable_region",
                                 "image": draw_usb()}])
        row["candidates"][0]["background"] = True
        snap = mgr.ingest_row(row)
        self.assertEqual(snap["tracks"], [])
        self.assertEqual(mgr.dropped_candidates.get("background"), 1)


class TestPersonAttribution(unittest.TestCase):
    def test_nearest_hand_not_first_person(self):
        p1 = PersonInfo("1", (0.20, 0.45, 0.22, 0.55))
        p2 = PersonInfo("2", (0.78, 0.45, 0.22, 0.55))
        # Object held at person 2's left hand side.
        pid, reason = attribute_person((0.68, 0.42, 0.05, 0.06), (0.0, 0.0), [p1, p2])
        self.assertEqual(pid, "2")
        self.assertEqual(reason, "nearest_hand")

    def test_relative_motion_breaks_near_tie(self):
        p1 = PersonInfo("1", (0.40, 0.45, 0.20, 0.55), vx=0.30, vy=0.0)
        p2 = PersonInfo("2", (0.56, 0.45, 0.20, 0.55), vx=-0.30, vy=0.0)
        # Midway between the two people, moving with person 1 (+x).
        pid, _ = attribute_person((0.48, 0.42, 0.04, 0.05), (0.30, 0.0), [p1, p2])
        self.assertEqual(pid, "1")
        pid2, _ = attribute_person((0.48, 0.42, 0.04, 0.05), (-0.30, 0.0), [p1, p2])
        self.assertEqual(pid2, "2")

    def test_ambiguous_tie_without_history_is_not_guessed(self):
        p1 = PersonInfo("1", (0.40, 0.45, 0.20, 0.55))
        p2 = PersonInfo("2", (0.60, 0.45, 0.20, 0.55))
        pid, reason = attribute_person((0.50, 0.42, 0.04, 0.05), (0.0, 0.0), [p1, p2])
        self.assertIsNone(pid)
        self.assertEqual(reason, "ambiguous")

    def test_handover_updates_owner_by_motion_not_fixed_first(self):
        mgr = ObjectTrackManager()
        t = 0.0
        owners = []
        for i in range(40):
            t += 100.0
            # two people stand 0.35 apart; object moves from left hand area to right
            x = 0.38 + 0.008 * i
            p1 = person("1", cx=0.32, cy=0.45, w=0.18, h=0.5, vx=0.0, vy=0.0)
            p2 = person("2", cx=0.72, cy=0.45, w=0.18, h=0.5, vx=0.0, vy=0.0)
            row = make_row(t, [{"box_px": (int(x * 1280), 280, 40, 36),
                                "image": draw_usb(i % 3), "source": "hand_motion"}],
                           persons=[p1, p2])
            snap = mgr.ingest_row(row)
            owners.append(snap["tracks"][0]["owner_person_id"])
        self.assertEqual(owners[0], "1")
        self.assertEqual(owners[-1], "2")


class TestTrackingOcclusionAndGeneration(unittest.TestCase):
    def test_short_occlusion_recovers_same_track_generation(self):
        mgr = ObjectTrackManager()
        t = 1000.0
        rows = []
        for i in range(10):
            rows.append(make_row(t + i * 100, [{"box_px": (300 + i * 2, 200, 60, 44),
                                                "image": draw_usb(i % 3)}],
                                 persons=[person("1")]))
        for r in rows:
            snap = mgr.ingest_row(r)
        first = snap["tracks"][0]
        # Occluded for 600 ms (no candidate rows with the object).
        for j in range(3):
            t2 = 1000 + 900 + j * 100
            snap = mgr.ingest_row(make_row(t2, [{"box_px": (900, 500, 30, 30),
                                                 "image": draw_phone(), "occluded": "occluded"}]))
            # The occluded candidate is rejected, existing track is predicted.
        self.assertEqual(len(snap["tracks"]), 1)
        self.assertTrue(snap["tracks"][0]["occluded"])
        # Reappears 0.6 s later at predicted position.
        snap = mgr.ingest_row(make_row(t2 + 200, [{"box_px": (322, 202, 60, 44),
                                                   "image": draw_usb(1)}],
                                       persons=[person("1")]))
        self.assertEqual(len(snap["tracks"]), 1)
        tr = snap["tracks"][0]
        self.assertEqual(tr["track_id"], first["track_id"])
        self.assertEqual(tr["generation"], first["generation"])
        self.assertFalse(tr["occluded"])

    def test_timeout_rebuild_bumps_generation_and_clears_label(self):
        cfg = ReviewConfig()
        svc = ObjectReviewService(config=cfg)
        t = 1000.0
        for i in range(10):
            svc.process_row(make_row(t + i * 100, [{"box_px": (300, 200, 60, 44),
                                                    "image": draw_usb(i % 3)}],
                                     persons=[person("1")]))
        snap = svc.publish(t + 900, force=True)
        tr_before = snap["tracks"][0]
        # Confirm a label on the track.
        req = None
        for _ in range(20):
            req = svc.next_request(t + 2500)
            if req:
                break
            # feed more frames until eligible
            t += 100
            svc.process_row(make_row(t, [{"box_px": (300, 200, 60, 44),
                                          "image": draw_usb(_ % 3)}], persons=[person("1")]))
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 2500)
        snap = svc.publish(t + 2500, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        self.assertEqual(snap["tracks"][0]["state"], "confirmed")
        # Object disappears for >1.0 s; then reappears at the same place.
        gone = t + 2500 + 100
        for j in range(12):
            svc.process_row(make_row(gone + j * 100, [], persons=[person("1")]))
        self.assertEqual(svc.publish(gone + 1200, force=True)["tracks"], [])
        reappear = gone + 1500
        svc.process_row(make_row(reappear, [{"box_px": (302, 200, 60, 44),
                                             "image": draw_usb(1)}], persons=[person("1")]))
        snap = svc.publish(reappear, force=True)
        tr_after = snap["tracks"][0]
        self.assertNotEqual(tr_after["track_id"], tr_before["track_id"])
        self.assertEqual(tr_after["generation"], tr_before["generation"] + 1)
        self.assertEqual(tr_after["label"], "未知")
        self.assertEqual(tr_after["state"], "tracking")
        self.assertEqual(tr_after["lineage_replaced_track_id"], tr_before["track_id"])

    def test_crossing_tracks_keep_identity_by_appearance(self):
        mgr = ObjectTrackManager(TrackerConfig(appearance_min_sim=0.35))
        t = 0.0
        usb_kept = phone_kept = 0
        ids = None
        for i in range(24):
            t += 100.0
            ux = 100 + i * 24
            px = 652 - i * 24
            row = make_row(t, [
                {"box_px": (ux, 240, 60, 44), "image": draw_usb(i % 3), "source": "hand_motion"},
                {"box_px": (px, 240, 52, 84), "image": draw_phone(i % 2), "source": "yolo",
                 "hint": "cell phone"},
            ])
            snap = mgr.ingest_row(row)
            if ids is None and len(snap["tracks"]) == 2:
                # identify by source/yolo hint at the first frame
                for tr in snap["tracks"]:
                    if tr["source"] == "yolo":
                        ids = (tr["track_id"], None)
                    else:
                        ids = (ids[0] if ids else None, tr["track_id"])
                usb_id = next(tr["track_id"] for tr in snap["tracks"] if tr["source"] != "yolo")
                phone_id = next(tr["track_id"] for tr in snap["tracks"] if tr["source"] == "yolo")
            if len(snap["tracks"]) == 2 and ids is not None:
                # After the crossing, the USB-looking track must keep usb_id.
                for tr in snap["tracks"]:
                    pass
        # Verify the two tracks stayed distinct (no merge) and count stays 2.
        self.assertEqual(len(snap["tracks"]), 2)
        boxes = sorted(tr["box"]["cx"] for tr in snap["tracks"])
        self.assertGreater(boxes[1] - boxes[0], 0.2)
        # Track whose box width matches the narrow phone keeps the phone lineage.
        for tr in snap["tracks"]:
            if tr["box"]["w"] <= 0.045:
                self.assertEqual(tr["track_id"], phone_id)
            else:
                self.assertEqual(tr["track_id"], usb_id)


class TestEvidenceSelection(unittest.TestCase):
    def test_sharpness_ranking_blur_low(self):
        sharp = image_sharpness(draw_usb(sharp=True))
        blur = image_sharpness(draw_usb(sharp=False))
        self.assertGreater(sharp, 20.0)
        self.assertLess(blur, sharp * 0.5)

    def test_selects_native_sharp_diverse_frames_and_waits_when_blurry(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|1|g1"
        # 3 s of blurry frames -> wait
        for i in range(10):
            store.add_crop(key, 1000 + i * 100, draw_usb(sharp=False), (100, 100, 64, 44),
                           1280, 720)
        ev = store.select(key, 2000)
        self.assertEqual(ev.status, "wait")
        self.assertEqual(ev.reason, "low_clarity")
        # Sharp frames at different angles, plus old frames outside 3 s window
        for i in range(4):
            store.add_crop(key, 2000 + i * 150, draw_usb(i % 3), (100, 100, 64, 44), 1280, 720)
        store.add_context(key, 2500, Image.new("RGB", (320, 180), (20, 20, 20)))
        ev = store.select(key, 2800)
        self.assertEqual(ev.status, "ok")
        self.assertGreaterEqual(len(ev.crops), 2)
        self.assertLessEqual(len(ev.crops), 3)
        for c in ev.crops:
            self.assertEqual((c.width, c.height), (64, 44))
            self.assertGreaterEqual(c.sharpness, 10.0)
        # No upscaling recorded in meta
        self.assertFalse(ev.meta["upscaled"])
        self.assertTrue(ev.meta["native_pixels_only"])
        self.assertIsNotNone(ev.context)
        # 3 s window pruning: frames from 1000 ms are gone by 4500 ms
        ev2 = store.select(key, 5800)
        self.assertEqual(ev2.status, "wait")

    def test_small_crop_is_rejected_not_upscaled(self):
        store = TrackEvidenceStore(EvidenceConfig(min_crop_side=20))
        key = "cam0|s|2|g1"
        for i in range(4):
            store.add_crop(key, 1000 + i * 100, draw_usb().resize((16, 12)), (0, 0, 16, 12),
                           1280, 720)
        ev = store.select(key, 1400)
        self.assertEqual(ev.status, "wait")
        self.assertIn("too_small", ev.reason or ev.meta.get("reject_reasons", {}))

    def test_occluded_frames_are_not_selected(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|3|g1"
        for i in range(3):
            store.add_crop(key, 1000 + i * 100, draw_usb(), (0, 0, 64, 44), 1280, 720,
                           occluded_reason="occluded_partial")
        ev = store.select(key, 1300)
        self.assertEqual(ev.status, "wait")
        self.assertEqual(ev.reason, "occluded")

    def test_packet_is_never_upscaled(self):
        store = TrackEvidenceStore(EvidenceConfig())
        key = "cam0|s|4|g1"
        for i in range(3):
            store.add_crop(key, 1000 + i * 100, draw_usb(i % 3), (10, 10, 64, 44), 1280, 720)
        ev = store.select(key, 1300)
        packet, layout = build_review_packet(ev, max_width=200)
        self.assertLessEqual(layout["width"], 200)
        self.assertLessEqual(layout["scale"], 1.0)
        self.assertFalse(layout["upscaled"])
        img = Image.open(io.BytesIO(packet))
        self.assertEqual(img.size, (layout["width"], layout["height"]))


class TestReviewPrompts(unittest.TestCase):
    def test_prompt_has_track_association_neutral_candidates_and_no_usb_hardcode(self):
        svc = ObjectReviewService(config=ReviewConfig(),
                                  vlm_call=FakeVlm())
        t = 1000.0
        for i in range(20):
            svc.process_row(make_row(t + i * 100, [{"box_px": (300, 200, 64, 44),
                                                    "image": draw_usb(i % 3),
                                                    "hint": "cell phone"}],
                                     persons=[person("1")]))
        req = svc.next_request(t + 2000)
        self.assertIsNotNone(req)
        p = req["prompt"]
        self.assertIn("camera=cam0", p)
        self.assertIn("session=sess1", p)
        self.assertIn(f"track_id={req['track_id']}", p)
        self.assertIn("generation=1", p)
        self.assertIn("检测器候选标签（可能错误，不是正确答案）：手机", p)
        for lab in ("手机", "U盘", "钥匙", "遥控器", "耳机盒", "其他", "未知"):
            self.assertIn(lab, p)
        # The prompt must not tell the model the answer is a USB stick.
        self.assertNotIn("这是U盘", p)
        self.assertNotIn("一定是", p)
        # Images are a in-memory composite JPEG, never a thumbnail upscale.
        self.assertTrue(req["packet"].startswith(b"\xff\xd8"))
        self.assertGreater(len(req["packet"]), 1000)
        self.assertIn("CONTEXT", req["prompt"].upper())

    def test_parse_review_rejects_wrong_track_and_bad_fields(self):
        ok = parse_review_response(vlm_reply(7, "U盘"), expected_track_id=7)
        self.assertEqual(ok["label"], "U盘")
        with self.assertRaises(ValueError):
            parse_review_response(vlm_reply(8, "U盘"), expected_track_id=7)
        with self.assertRaises(ValueError):
            parse_review_response(json.dumps({"track_id": 7, "label": "U盘"}))
        with self.assertRaises(ValueError):
            parse_review_response("not json")
        unknown = parse_review_response(vlm_reply(7, "不明物品"), expected_track_id=7)
        self.assertEqual(unknown["label"], "未知")


class TestReviewServicePipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ec_a4_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _service(self, **cfg_kwargs):
        vlm = FakeVlm()
        cfg = ReviewConfig(**cfg_kwargs)
        svc = ObjectReviewService(config=cfg, vlm_call=vlm, runtime_dir=self.tmp)
        return svc, vlm

    def _advance(self, svc, t, objects, **kwargs):
        row = make_row(t, objects, **kwargs)
        svc.process_row(row)
        return t

    def _feed(self, svc, t, duration_ms, objects, step_ms=100, **kwargs):
        """Feed continuous frames so a track never times out artificially.

        R3 requires genuinely different observations for a strong review:
        same-source translation/mirror/compression is one view. Alternate a
        0°/18° rotation of the synthetic object so consecutive frames over
        the 150 ms spacing carry two real views; no mirroring or upscaling.
        """
        end = t + duration_ms
        idx = 0
        while t < end:
            t += step_ms
            varied = []
            for obj in objects:
                item = dict(obj)
                img = item.get("image")
                if img is not None:
                    # Start with the rotated view so the final frame of a
                    # long feed is the sharp native orientation (preserving
                    # the original "sharper evidence arrived" timing).
                    angle = 18.0 if idx % 2 == 0 else 0.0
                    if angle:
                        edge = img.getpixel((0, 0))
                        item["image"] = img.rotate(angle, resample=Image.BILINEAR,
                                                   fillcolor=edge)
                varied.append(item)
            svc.process_row(make_row(t, varied, **kwargs))
            idx += 1
        return t

    def _confirm(self, svc, vlm, t, label, *, track_id_expected=None, votes=1):
        """Drive review(s) until a label is confirmed."""
        for _ in range(votes):
            req = svc.next_request(t)
            self.assertIsNotNone(req, "expected a review request")
            if track_id_expected is not None:
                self.assertEqual(req["track_id"], track_id_expected)
            svc.finish_request("ok", vlm_reply(req["track_id"], label), now_ms=t)
            t += 5000
        return t

    def test_low_clarity_waits_and_shows_uncertain_not_guessed(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(sharp=False)}],
                              persons=[person("1")])
        snap = svc.publish(t, force=True)
        tr = snap["tracks"][0]
        self.assertGreaterEqual(tr["age_s"], 1.5)
        # Trigger one scheduler step: evidence is blurry -> wait, no VLM call.
        req = svc.next_request(t + 100)
        self.assertIsNone(req)
        self.assertEqual(vlm.calls, [])
        snap = svc.publish(t + 100, force=True)
        tr = snap["tracks"][0]
        self.assertEqual(tr["state"], "uncertain")
        self.assertEqual(tr["display_text"], "未确定")
        self.assertIn("类别不确定", tr["display_detail"])
        self.assertEqual(svc.stats(t)["wait_deferred"], 1)
        # Later the object becomes sharp -> review runs and confirms.
        for i in range(6):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req = svc.next_request(t + 100)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 100)
        snap = svc.publish(t + 100, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        self.assertEqual(snap["tracks"][0]["state"], "confirmed")

    def test_one_inflight_and_five_second_cooldown(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req1 = svc.next_request(t)
        self.assertIsNotNone(req1)
        # While in flight no second request for the same track.
        svc.process_row(make_row(t + 100, [{"box_px": (300, 200, 64, 44),
                                            "image": draw_usb(0)}], persons=[person("1")]))
        self.assertIsNone(svc.next_request(t + 100))
        svc.finish_request("ok", vlm_reply(req1["track_id"], "U盘"), now_ms=t + 100)
        # Confirmed + stable: no immediate repeat run.
        self.assertIsNone(svc.next_request(t + 1000))
        self.assertIsNone(svc.next_request(t + 4000))
        # Periodic recheck only after the long stationary interval (30 s).
        t = self._feed(svc, t, 31500, [{"box_px": (300, 200, 64, 44),
                                        "image": draw_usb(0)}], step_ms=250,
                       persons=[person("1")])
        req2 = svc.next_request(t + 10)
        self.assertIsNotNone(req2)
        self.assertEqual(req2["reason"], "periodic")

    def test_expensive_review_never_blocks_fall_alert(self):
        # Process-level version lives in test_phase5_1_a4_worker; here verify the
        # scheduler refuses to dispatch ordinary object reviews while a
        # dangerous trigger is active.
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        self.assertIsNone(svc.next_request(t, dangerous_busy=True))
        self.assertEqual(vlm.calls, [])
        # Once the dangerous path is idle the review can proceed.
        req = svc.next_request(t, dangerous_busy=False)
        self.assertIsNotNone(req)
        self.assertEqual(len(svc._queue), 0)

    def test_wrong_phone_label_is_corrected_by_stable_usb_evidence_and_notifies_once(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            blur = draw_usb(i % 3).filter(ImageFilter.GaussianBlur(1.1))
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": blur,
                                              "hint": "cell phone"}],
                              persons=[person("1")])
        # First review is wrong (mirrors YOLO bias / one bad VLM answer).
        req = svc.next_request(t)
        svc.finish_request("ok", vlm_reply(req["track_id"], "手机"), now_ms=t)
        snap = svc.publish(t, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "手机")
        self.assertEqual(len(svc.events()), 1)
        # Later, sharper connector views arrive; VLM says U盘. A single answer
        # is not enough to change a confirmed label (evidence must be stable).
        for k in range(2):
            if k == 0:
                t = self._feed(svc, t, 5200, [{"box_px": (300, 200, 64, 44),
                                               "image": draw_usb(0, sharp=True)}],
                               persons=[person("1")])
            else:
                t = self._feed(svc, t, 5200, [{"box_px": (300, 200, 64, 44),
                                               "image": draw_usb(1, sharp=True)}],
                               persons=[person("1")])
            req = svc.next_request(t + 10)
            self.assertIsNotNone(req)
            svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 10)
        snap = svc.publish(t + 20, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        labels = [e["label"] for e in svc.events()]
        self.assertEqual(labels, ["手机", "U盘"])
        # Further identical U盘 reviews must not notify again.
        t = self._feed(svc, t, 32000, [{"box_px": (300, 200, 64, 44),
                                        "image": draw_usb(2, sharp=True)}],
                       step_ms=250, persons=[person("1")])
        req = svc.next_request(t + 10)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 10)
        self.assertEqual([e["label"] for e in svc.events()], ["手机", "U盘"])
        self.assertEqual(svc.stats()["notifications"], 2)
        self.assertEqual(svc.stats()["label_changes"], 1)

    def test_cannot_distinguish_gives_uncertain_name(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req = svc.next_request(t)
        svc.finish_request("ok", vlm_reply(req["track_id"], "未知", cannot=True), now_ms=t)
        snap = svc.publish(t, force=True)
        tr = snap["tracks"][0]
        self.assertEqual(tr["state"], "uncertain")
        self.assertEqual(tr["display_text"], "未确定")
        self.assertIn("类别不确定", tr["display_detail"])
        self.assertEqual(svc.stats()["notifications"], 0)

    def test_stale_result_after_object_change_is_discarded(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req_old = svc.next_request(t)
        self.assertIsNotNone(req_old)
        # While the request is in flight the object disappears for > 1 s and is
        # replaced by a different object -> new track/generation.
        gone = t
        for j in range(13):
            svc.process_row(make_row(gone + j * 100, [], persons=[person("1")]))
        new_t = gone + 1400
        svc.process_row(make_row(new_t, [{"box_px": (300, 200, 52, 84),
                                          "image": draw_phone()}], persons=[person("1")]))
        # Old reply arrives late: must be discarded, new track stays unknown.
        svc.finish_request("ok", vlm_reply(req_old["track_id"], "U盘"), now_ms=new_t)
        snap = svc.publish(new_t, force=True)
        self.assertEqual(len(snap["tracks"]), 1)
        self.assertEqual(snap["tracks"][0]["label"], "未知")
        self.assertNotEqual(snap["tracks"][0]["generation"], req_old["generation"])
        self.assertGreaterEqual(svc.stats()["discarded_stale"], 1)

    def test_vlm_unavailable_marks_state_and_keeps_tracks_visible(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req = svc.next_request(t)
        svc.finish_request("error", error="unavailable: connection refused", now_ms=t)
        snap = svc.publish(t, force=True)
        self.assertFalse(snap["vlm_available"])
        tr = snap["tracks"][0]
        self.assertEqual(tr["state"], "uncertain")
        self.assertEqual(tr["display_text"], "未确定")
        self.assertIn("手持物，类别不确定", tr["display_detail"])
        self.assertEqual(svc.stats()["failed"], 1)

    def test_bounded_queue_drops_and_keeps_tracks_visible(self):
        svc, vlm = self._service(max_queue=2)
        t = 1000.0
        # 5 different tracks appear at once (far apart), all eligible after 1.5 s.
        objs = []
        for k in range(5):
            objs.append({"box_px": (80 + k * 200, 200, 64, 44),
                         "image": draw_usb(k % 3)})
        for i in range(20):
            t = self._advance(svc, t + 100, objs,
                              persons=[person(str(k + 1), cx=0.15 + k * 0.16) for k in range(5)])
        self.assertLessEqual(svc.pending_requests(), 2)
        self.assertGreaterEqual(svc.stats()["dropped_queue"], 3)
        # No track disappears from the page when its queue entry is dropped.
        snap = svc.publish(t, force=True)
        self.assertEqual(len(snap["tracks"]), 5)

    def test_acceptance_story_usb_shake_stop_occlude_then_phone(self):
        """Full required story: shake -> stop -> turn -> short occlusion ->
        reappear -> replace with a phone, including one wrong 'phone' label
        corrected by stable sharp evidence and no duplicate announcements."""
        svc, vlm = self._service()
        t = 1000.0
        # 1) U盘摇动 (moving box, several angles), then 停住/转动露接头.
        for i in range(20):
            t += 100
            x = 280 + i * 3
            svc.process_row(make_row(
                t, [{"box_px": (x, 200, 64, 44), "image": draw_usb(i % 3),
                     "hint": "cell phone"}], persons=[person("1")]))
        snap = svc.publish(t, force=True)
        tr = snap["tracks"][0]
        key0, tid0, gen0 = tr["track_key"], tr["track_id"], tr["generation"]
        self.assertEqual(tr["owner_person_id"], "1")
        # First review is wrong ('手机'), mirroring detector/VLM bias.
        req = svc.next_request(t + 10)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "手机"), now_ms=t + 10)
        snap = svc.publish(t + 10, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "手机")
        self.assertEqual(snap["tracks"][0]["display_text"], "手机")
        self.assertEqual(len(svc.events()), 1)
        # 2) Sharper connector views: two stable U盘 votes correct the label.
        t = self._feed(svc, t, 5200, [{"box_px": (330, 200, 64, 44),
                                       "image": draw_usb(0, sharp=True)}],
                       persons=[person("1")])
        req = svc.next_request(t + 10)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 10)
        self.assertEqual(svc.publish(t + 10, force=True)["tracks"][0]["label"], "手机")
        t = self._feed(svc, t, 5200, [{"box_px": (330, 200, 64, 44),
                                       "image": draw_usb(1, sharp=True)}],
                       persons=[person("1")])
        req = svc.next_request(t + 10)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t + 10)
        snap = svc.publish(t + 10, force=True)
        tr = snap["tracks"][0]
        self.assertEqual(tr["label"], "U盘")
        self.assertEqual(tr["state"], "confirmed")
        self.assertEqual(tr["track_key"], key0)
        self.assertEqual(tr["generation"], gen0)
        self.assertEqual([e["label"] for e in svc.events()], ["手机", "U盘"])
        # 3) 短时遮挡 (<1 s): identity and label survive, box remains visible.
        t = self._feed(svc, t, 600, [], persons=[person("1")])
        snap = svc.publish(t, force=True)
        self.assertEqual(len(snap["tracks"]), 1)
        self.assertEqual(snap["tracks"][0]["track_key"], key0)
        self.assertTrue(snap["tracks"][0]["occluded"])
        self.assertEqual(snap["tracks"][0]["label"], "U盘")
        # 4) 再次出现: same track/generation, no duplicate announcement.
        t = self._feed(svc, t, 400, [{"box_px": (330, 200, 64, 44),
                                      "image": draw_usb(2, sharp=True)}],
                       persons=[person("1")])
        snap = svc.publish(t, force=True)
        tr = snap["tracks"][0]
        self.assertEqual(tr["track_key"], key0)
        self.assertFalse(tr["occluded"])
        self.assertEqual(tr["label"], "U盘")
        self.assertEqual(len(svc.events()), 2)
        # 5) 换手机 while an old review is in flight: old result is discarded.
        svc.request_user_review(track_id=tid0)
        req_old = svc.next_request(t + 10)
        self.assertIsNotNone(req_old)
        t = self._feed(svc, t, 1300, [], persons=[person("1")])
        self.assertEqual(svc.publish(t, force=True)["tracks"], [])
        t = self._feed(svc, t, 1600, [{"box_px": (320, 210, 52, 84),
                                       "image": draw_phone(0), "hint": "cell phone"}],
                       persons=[person("1")])
        svc.finish_request("ok", vlm_reply(req_old["track_id"], "U盘"), now_ms=t + 10)
        snap = svc.publish(t + 10, force=True)
        self.assertEqual(len(snap["tracks"]), 1)
        tr = snap["tracks"][0]
        self.assertNotEqual(tr["track_key"], key0)
        self.assertEqual(tr["label"], "未知")
        self.assertNotEqual(tr["display_text"], "U盘")
        self.assertGreaterEqual(svc.stats(t)["discarded_stale"], 1)
        # New phone track is then confirmed as 手机 and announced once.
        req = svc.next_request(t + 20)
        self.assertIsNotNone(req)
        svc.finish_request("ok", vlm_reply(req["track_id"], "手机"), now_ms=t + 20)
        snap = svc.publish(t + 20, force=True)
        self.assertEqual(snap["tracks"][0]["label"], "手机")
        self.assertEqual([e["label"] for e in svc.events()], ["手机", "U盘", "手机"])
        stats = svc.stats(t + 20)
        self.assertEqual(stats["notifications"], 3)
        # One correction on the original track; the phone is a first confirmation.
        self.assertEqual(stats["label_changes"], 1)
        # No original frames/recordings were written by the service.
        for path in self.tmp.iterdir():
            self.assertFalse(path.name.endswith((".jpg", ".jpeg", ".png", ".mp4")))

    def test_memory_only_no_crop_files_written(self):
        svc, vlm = self._service()
        t = 1000.0
        for i in range(20):
            t = self._advance(svc, t + 100, [{"box_px": (300, 200, 64, 44),
                                              "image": draw_usb(i % 3)}],
                              persons=[person("1")])
        req = svc.next_request(t)
        svc.finish_request("ok", vlm_reply(req["track_id"], "U盘"), now_ms=t)
        files = [p.name for p in self.tmp.iterdir()]
        self.assertIn("object_tracks.json", files)
        self.assertNotIn("object_candidates.jsonl", files)
        # Only the small published JSON and optional event audit may exist.
        for name in files:
            self.assertFalse(name.endswith((".jpg", ".jpeg", ".png", ".mp4", ".mjpg")),
                             f"unexpected media file {name}")


if __name__ == "__main__":
    unittest.main()
