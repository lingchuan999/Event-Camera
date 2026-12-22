#!/usr/bin/env python3
"""Phase 5.1-A4: memory-only crop buffer and sharp multi-frame evidence selection.

Design rules from the handoff:

* keep only the last ~3 s of native-resolution colour crops per track, in
  memory; original frames and recordings are never stored;
* never upscale a 224x160 thumbnail to pretend it is a high-resolution crop;
  each selected crop records its actual pixel size and sharpness;
* pick up to 3 sharp, different-angle native crops plus one context view;
* a blurry / occluded / too-small track waits instead of guessing; the caller
  then shows "手持物，类别不确定".
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import io
import math
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    from object_tracking import appearance_hist, hist_similarity
except ImportError:  # imported as ``src.object_evidence`` from the repository root
    from src.object_tracking import appearance_hist, hist_similarity


def image_sharpness(image: Image.Image | np.ndarray | None) -> float:
    """Variance of the 3x3 Laplacian on the luma channel (higher = sharper)."""
    if image is None:
        return 0.0
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (4.0 * arr[1:-1, 1:-1]
           - arr[:-2, 1:-1] - arr[2:, 1:-1]
           - arr[1:-1, :-2] - arr[1:-1, 2:])
    return float(lap.var())


def mean_saturation(image: Image.Image | np.ndarray | None) -> float:
    if image is None:
        return 1.0
    arr = np.asarray(image)
    if arr.size == 0 or arr.ndim != 3 or arr.shape[2] < 3:
        return 1.0
    rgb = arr[..., :3].astype(np.float32) / 255.0
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return float(sat.mean())


def detail_score(image: Image.Image | np.ndarray | None) -> float:
    """Fraction of pixels carrying an observable edge in the native crop.

    This is not an accuracy claim. It is a cheap guard against a crop that is
    sharp only because it was resized: interpolation creates contrast without
    adding real connector/screen detail. Static high-contrast areas still pass.
    """
    if image is None:
        return 0.0
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2) / 255.0
        else:
            arr = arr / 255.0
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    gx = np.abs(np.diff(arr, axis=1))
    gy = np.abs(np.diff(arr, axis=0))
    return float(((gx > 0.06).mean() + (gy > 0.06).mean()) / 2.0)


def view_fingerprint(image: Image.Image | np.ndarray | None) -> str:
    """Mirror-invariant perceptual fingerprint of a native crop.

    A mirrored copy of the same frame is not a second observation, and an
    upscaled duplicate must not count as independent evidence either. The
    canonical (min) value collapses both cases while distinct viewpoints
    normally differ.
    """
    if image is None:
        return ""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L").resize((16, 16), Image.BILINEAR),
                         dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        arr = np.asarray(img.resize((16, 16), Image.BILINEAR), dtype=np.float32)
    centered = arr - float(arr.mean())
    bits = centered > 0.0

    def _pack(mask: np.ndarray) -> int:
        value = 0
        for flag in mask.reshape(-1):
            value = (value << 1) | (1 if flag else 0)
        return value

    return f"{min(_pack(bits), _pack(bits[:, ::-1])):032x}"


def view_feature(image: Image.Image | np.ndarray | None, size: int = 32) -> np.ndarray | None:
    """Small zero-mean luminance map used for same-view comparison."""
    if image is None:
        return None
    try:
        if isinstance(image, Image.Image):
            grey = image.convert("L")
        else:
            arr = np.asarray(image, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., :3].mean(axis=2)
            grey = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        arr = np.asarray(grey.resize((size, size), Image.BILINEAR), dtype=np.float32)
    except Exception:
        return None
    arr = arr - float(arr.mean())
    std = float(arr.std())
    if std > 1e-6:
        arr = arr / std
    return arr


def view_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Best normalized correlation allowing mirror and a small 2-cell shift.

    Same-source translation (1-3 px), mirror and slight JPEG compression stay
    above ~0.95 on the 32x32 map; genuinely different object angles/rotations
    drop well below 0.8. The threshold is a view-duplicate guard, not an
    accuracy claim.
    """
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    size = a.shape[0]
    best = -1.0
    for flipped in (b, b[:, ::-1]):
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                ys0 = max(0, dy)
                ys1 = min(size, size + dy)
                xs0 = max(0, dx)
                xs1 = min(size, size + dx)
                if ys1 - ys0 < 8 or xs1 - xs0 < 8:
                    continue
                aa = a[ys0:ys1, xs0:xs1]
                bb = flipped[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                aa = aa - float(aa.mean())
                bb = bb - float(bb.mean())
                denom = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
                if denom <= 1e-6:
                    continue
                score = float((aa * bb).sum() / denom)
                if score > best:
                    best = score
    return max(0.0, best)


def same_view(a: CropItem | Image.Image | np.ndarray | None,
              b: CropItem | Image.Image | np.ndarray | None,
              threshold: float = 0.93) -> bool:
    """True when two crops are the same observation (mirror/translation/JPEG)."""
    if a is None or b is None:
        return False
    fa = a.view_feature if isinstance(a, CropItem) else view_feature(a)
    fb = b.view_feature if isinstance(b, CropItem) else view_feature(b)
    if fa is None or fb is None:
        return False
    return view_similarity(fa, fb) >= threshold


def target_reflection_flag(image: Image.Image | np.ndarray | None) -> bool:
    """Reflection heuristic measured on the original target region only."""
    if image is None:
        return False
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[..., :3]
    if arr.size == 0:
        return False
    brightness = float(arr.mean())
    return brightness > 232.0 and mean_saturation(image) < 0.10


@dataclass
class EvidenceConfig:
    buffer_window_ms: float = 3000.0
    max_crops_per_track: int = 40
    max_total_crops: int = 120
    max_frames: int = 3
    min_frames_strong: int = 2
    # Native-pixel budget. The local Qwen vision projector normalises every
    # image onto a fixed token grid, so a very small ROI is interpolated up
    # before the model sees it. We wait for a larger native crop instead of
    # pretending interpolation recovered detail. This is an input-fidelity
    # constraint, not a threshold fitted to the R1 audit samples.
    min_crop_side: int = 32
    min_effective_pixels: int = 2048
    min_detail_score: float = 0.02
    min_sharpness: float = 10.0
    diversity_similarity: float = 0.975
    min_frame_gap_ms: float = 150.0
    context_size: tuple[int, int] = (320, 180)
    max_packet_width: int = 1600


@dataclass
class CropItem:
    ts_ms: float
    image: Image.Image
    rect_px: tuple[int, int, int, int]
    sharpness: float
    frame_w: int
    frame_h: int
    occluded_reason: str = ""
    angle_tag: str = ""
    reflection: bool = False
    view_hash: str = ""
    detail_score: float = 0.0
    crop_rect_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    effective_rect_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    geometry_error: str = ""
    view_feature: Any = field(default=None, repr=False, compare=False)

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height


def _rect4(value) -> tuple[int, int, int, int] | None:
    try:
        if isinstance(value, dict):
            x, y, w, h = (value["x"], value["y"], value["w"], value["h"])
        else:
            x, y, w, h = value[:4]
        return (int(round(float(x))), int(round(float(y))),
                int(round(float(w))), int(round(float(h))))
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def split_target_crop(image: Image.Image | None,
                      rect_px: tuple[int, int, int, int] | None,
                      crop_rect_px=None,
                      frame_w: int = 0, frame_h: int = 0
                      ) -> tuple[Image.Image | None, tuple[int, int, int, int],
                                 tuple[int, int, int, int], str]:
    """Extract the original target box out of a padded crop.

    ``event_sim.cpp`` expands the target box by ``max(6, side/4)`` on every
    side (and clips/caps the result). Quality metrics must be computed on the
    original target pixels only; the padded background is context, never
    evidence. Returns ``(target_image, effective_rect, crop_rect, error)``.
    Effective rect handles frame-edge truncation.
    """
    if image is None:
        return None, (0, 0, 0, 0), (0, 0, 0, 0), "no_image"
    target = _rect4(rect_px) if rect_px is not None else None
    if target is None or target[2] <= 0 or target[3] <= 0:
        return None, (0, 0, 0, 0), (0, 0, 0, 0), "invalid_target_rect"
    if crop_rect_px is None:
        # Legacy callers pass the exact target crop as the image. Keep that
        # contract; the production C++ path always supplies crop_rect.
        fw = int(frame_w) if frame_w and frame_w > 0 else image.width
        fh = int(frame_h) if frame_h and frame_h > 0 else image.height
        x0, y0 = max(0, target[0]), max(0, target[1])
        x1 = min(fw, target[0] + target[2])
        y1 = min(fh, target[1] + target[3])
        eff = (x0, y0, max(0, x1 - x0), max(0, y1 - y0))
        return image, eff, (target[0], target[1], image.width, image.height), ""
    crop = _rect4(crop_rect_px)
    if crop is None or crop[2] <= 0 or crop[3] <= 0:
        return None, (0, 0, 0, 0), crop or (0, 0, 0, 0), "invalid_crop_rect"
    if (crop[2], crop[3]) != (image.width, image.height):
        return (None, (0, 0, 0, 0), crop, "crop_rect_size_mismatch")
    fw = int(frame_w) if frame_w and frame_w > 0 else crop[0] + crop[2]
    fh = int(frame_h) if frame_h and frame_h > 0 else crop[1] + crop[3]
    # Intersect original box with the actual crop and the frame bounds.
    ix0 = max(target[0], crop[0], 0)
    iy0 = max(target[1], crop[1], 0)
    ix1 = min(target[0] + target[2], crop[0] + crop[2], fw)
    iy1 = min(target[1] + target[3], crop[1] + crop[3], fh)
    if ix1 <= ix0 or iy1 <= iy0:
        return None, (0, 0, 0, 0), crop, "target_outside_crop"
    rel = (ix0 - crop[0], iy0 - crop[1], ix1 - crop[0], iy1 - crop[1])
    target_img = image.crop(rel).convert("RGB")
    eff = (ix0, iy0, ix1 - ix0, iy1 - iy0)
    return target_img, eff, crop, ""


@dataclass
class ReviewEvidence:
    status: str                       # "ok" | "wait"
    reason: str = ""
    crops: list[CropItem] = field(default_factory=list)
    context: Image.Image | None = None
    meta: dict = field(default_factory=dict)


def decode_jpeg_b64(b64: str | None) -> Image.Image | None:
    if not b64 or not isinstance(b64, str):
        return None
    import base64
    try:
        raw = base64.b64decode(b64, validate=False)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


class TrackEvidenceStore:
    """Per-track ring buffer of native-resolution crops kept in RAM only."""

    def __init__(self, config: EvidenceConfig | None = None):
        self.cfg = config or EvidenceConfig()
        self._buffers: dict[str, deque[CropItem]] = {}
        self._contexts: dict[str, tuple[float, Image.Image]] = {}

    def add_crop(self, track_key: str, ts_ms: float, image: Image.Image | None,
                 rect_px: tuple[int, int, int, int], frame_w: int, frame_h: int,
                 *, sharpness: float | None = None, occluded_reason: str = "",
                 angle_tag: str = "", reflection: bool = False,
                 crop_rect_px=None) -> CropItem | None:
        if image is None:
            return None
        raw = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
        if raw.width <= 0 or raw.height <= 0:
            return None
        target_img, eff_rect, crop_rect, geom_err = split_target_crop(
            raw, rect_px, crop_rect_px, frame_w, frame_h)
        if target_img is None or geom_err:
            # Keep a placeholder so select() records the geometry reason while
            # tracking continues on the original box.
            blank = Image.new("RGB", (1, 1), (0, 0, 0))
            item = CropItem(
                ts_ms=float(ts_ms), image=blank, rect_px=tuple(int(v) for v in rect_px),
                sharpness=0.0, frame_w=int(frame_w), frame_h=int(frame_h),
                occluded_reason=occluded_reason, angle_tag=angle_tag,
                reflection=bool(reflection), view_hash="",
                detail_score=0.0, crop_rect_px=crop_rect, effective_rect_px=eff_rect,
                geometry_error=geom_err or "invalid_crop",
                view_feature=None)
        else:
            # A crop is kept at its native target size. Nothing is upscaled and
            # padded background never contributes area/sharpness/detail.
            img = target_img
            sharp = image_sharpness(img) if sharpness is None else float(sharpness)
            item = CropItem(
                ts_ms=float(ts_ms), image=img,
                rect_px=tuple(int(v) for v in rect_px),
                sharpness=sharp, frame_w=int(frame_w), frame_h=int(frame_h),
                occluded_reason=occluded_reason, angle_tag=angle_tag,
                reflection=bool(reflection) or target_reflection_flag(img),
                view_hash=view_fingerprint(img),
                detail_score=detail_score(img),
                crop_rect_px=crop_rect, effective_rect_px=eff_rect,
                geometry_error="", view_feature=view_feature(img))
        buf = self._buffers.setdefault(track_key, deque())
        buf.append(item)
        while len(buf) > self.cfg.max_crops_per_track:
            buf.popleft()
        self._prune(track_key, ts_ms)
        self._enforce_global_cap()
        return item

    def _enforce_global_cap(self) -> None:
        """Keep the whole in-memory crop cache bounded across all tracks."""
        total = sum(len(buf) for buf in self._buffers.values())
        excess = total - self.cfg.max_total_crops
        if excess <= 0:
            return
        oldest = sorted(
            (c.ts_ms, key) for key, buf in self._buffers.items() for c in buf
        )
        for _, key in oldest[:excess]:
            buf = self._buffers.get(key)
            if buf:
                buf.popleft()

    def add_context(self, track_key: str, ts_ms: float, image: Image.Image | None) -> None:
        if image is None:
            return
        img = image.convert("RGB")
        if img.size != self.cfg.context_size:
            img = img.resize(self.cfg.context_size, Image.BILINEAR)
        prev = self._contexts.get(track_key)
        if prev is None or ts_ms >= prev[0]:
            self._contexts[track_key] = (float(ts_ms), img)

    def _prune(self, track_key: str, now_ms: float) -> None:
        buf = self._buffers.get(track_key)
        if not buf:
            return
        cutoff = now_ms - self.cfg.buffer_window_ms
        while buf and buf[0].ts_ms < cutoff:
            buf.popleft()

    def clear_track(self, track_key: str) -> None:
        self._buffers.pop(track_key, None)
        self._contexts.pop(track_key, None)

    def clear_except(self, keep_keys: set[str]) -> None:
        for key in list(self._buffers):
            if key not in keep_keys:
                self._buffers.pop(key, None)
        for key in list(self._contexts):
            if key not in keep_keys:
                self._contexts.pop(key, None)

    def memory_bytes(self) -> int:
        total = 0
        for buf in self._buffers.values():
            for item in buf:
                total += item.width * item.height * 3
        for _, ctx in self._contexts.values():
            total += ctx.width * ctx.height * 3
        return total

    def crop_count(self, track_key: str) -> int:
        return len(self._buffers.get(track_key, ()))

    def select(self, track_key: str, now_ms: float, *,
               user_selected: bool = False) -> ReviewEvidence:
        self._prune(track_key, now_ms)
        buf = list(self._buffers.get(track_key, ()))
        window = [c for c in buf if now_ms - c.ts_ms <= self.cfg.buffer_window_ms + 1e-6]
        usable: list[CropItem] = []
        reasons: list[str] = []
        for c in window:
            if c.geometry_error:
                reasons.append("invalid_geometry")
                continue
            if c.reflection:
                reasons.append("reflection")
                continue
            if c.occluded_reason:
                reasons.append(c.occluded_reason)
                continue
            # Native-pixel budget on the original target only: never
            # interpolate a tiny ROI into a fake "high resolution" crop, and
            # never let padded background or a bright reflection vote.
            if min(c.width, c.height) < self.cfg.min_crop_side or \
                    c.width * c.height < self.cfg.min_effective_pixels:
                reasons.append("too_small")
                continue
            if not math.isfinite(c.sharpness) or c.sharpness < self.cfg.min_sharpness:
                reasons.append("low_clarity")
                continue
            if c.detail_score < self.cfg.min_detail_score:
                reasons.append("low_detail")
                continue
            usable.append(c)
        native_pixels_min = min((c.width * c.height for c in usable), default=0)
        detail_class = (
            "low" if native_pixels_min < self.cfg.min_effective_pixels else
            "medium" if native_pixels_min < self.cfg.min_effective_pixels * 4 else
            "high")
        base_meta = {
            "observed_frames": len(window),
            "usable_frames": len(usable),
            "reject_reasons": _count(reasons),
            "min_crop_side": self.cfg.min_crop_side,
            "min_effective_pixels": self.cfg.min_effective_pixels,
            "min_frame_gap_ms": self.cfg.min_frame_gap_ms,
            "native_pixels_min": native_pixels_min,
            "detail_class": detail_class,
            "independent_frames": 0,
            "buffer_window_ms": self.cfg.buffer_window_ms,
            "target_pixels_only": True,
        }
        if not usable:
            reason = reasons[0] if reasons else "no_frames"
            if "low_clarity" in reasons:
                reason = "low_clarity"
            elif "too_small" in reasons:
                reason = "too_small"
            elif "invalid_geometry" in reasons:
                reason = "invalid_geometry"
            elif "reflection" in reasons:
                reason = "reflection"
            elif "occluded" in reasons or "occluded_partial" in reasons:
                reason = "occluded"
            return ReviewEvidence(status="wait", reason=reason, meta=base_meta)

        # Select genuinely different observations: same-source translation,
        # mirror, JPEG recompression or repeated frames are one view; every
        # pair of selected timestamps must be >= min_frame_gap_ms apart.
        ranked = sorted(usable, key=lambda c: (-c.detail_score, -c.sharpness))
        selected: list[CropItem] = []
        dup_views = 0
        gap_rejected = 0
        for c in ranked:
            if len(selected) >= self.cfg.max_frames:
                break
            if any(same_view(c, s) for s in selected):
                dup_views += 1
                continue
            if any(abs(c.ts_ms - s.ts_ms) < self.cfg.min_frame_gap_ms
                   for s in selected):
                gap_rejected += 1
                continue
            selected.append(c)
        selected.sort(key=lambda c: c.ts_ms)
        strong_needed = 1 if user_selected else self.cfg.min_frames_strong
        independent_frames = len(selected)
        base_meta.update({
            "selected_frames": len(selected),
            "independent_frames": independent_frames,
            "view_hashes": [c.view_hash for c in selected],
            "duplicate_frames": dup_views,
            "gap_rejected_frames": gap_rejected,
            "detail_score_min": round(min(c.detail_score for c in selected), 3)
            if selected else 0.0,
        })
        if independent_frames < strong_needed:
            base_meta["reason"] = "insufficient_independent_frames"
            return ReviewEvidence(status="wait", reason="insufficient_independent_frames",
                                  crops=selected, meta=base_meta)

        ctx = self._contexts.get(track_key)
        context = None
        if ctx is not None and now_ms - ctx[0] <= self.cfg.buffer_window_ms * 2:
            context = ctx[1]
        base_meta.update({
            "frames": [{
                "ts_ms": round(c.ts_ms, 1),
                "px": [c.width, c.height],
                "rect_px": list(c.rect_px),
                "effective_rect_px": list(c.effective_rect_px),
                "crop_rect_px": list(c.crop_rect_px),
                "sharpness": round(c.sharpness, 2),
                "detail_score": round(c.detail_score, 3),
                "view_hash": c.view_hash,
                "occluded_reason": c.occluded_reason,
            } for c in selected],
            "sharpness_mean": round(sum(c.sharpness for c in selected) / len(selected), 2),
            "sharpness_min": round(min(c.sharpness for c in selected), 2),
            "native_pixels_only": True,
            "target_pixels_only": True,
            "upscaled": False,
            "context": "available" if context is not None else "missing",
        })
        return ReviewEvidence(status="ok", crops=selected, context=context, meta=base_meta)


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it] = out.get(it, 0) + 1
    return out


def build_review_packet(evidence: ReviewEvidence, *,
                        max_width: int = 1600,
                        jpeg_quality: int = 90) -> tuple[bytes, dict]:
    """Compose selected native crops (+ context tile) into one JPEG packet.

    Crops are pasted at native resolution; if the row exceeds ``max_width``
    the whole packet is scaled DOWN to fit (never upscaled). A thin divider
    separates each tile; the context view is placed in the bottom-right area
    with a small caption bar so the model knows which tile is context only.
    Returns ``(jpeg_bytes, layout_meta)``.
    """
    crops = list(evidence.crops)
    if not crops:
        raise ValueError("no crops supplied")
    pad = 8
    row_w = sum(c.width for c in crops) + pad * (len(crops) + 1)
    row_h = max(c.height for c in crops) + pad * 2
    ctx = evidence.context
    ctx_w = ctx.width if ctx is not None else 0
    ctx_h = ctx.height if ctx is not None else 0
    content_w = max(row_w, ctx_w + pad * 2 if ctx is not None else 0)
    content_h = row_h + ((ctx_h + pad * 2 + 18) if ctx is not None else 0)
    canvas = Image.new("RGB", (content_w, content_h), (238, 240, 243))
    draw = ImageDraw.Draw(canvas)
    x = pad
    tiles = []
    for i, c in enumerate(crops):
        canvas.paste(c.image, (x, pad))
        tiles.append({"kind": "crop", "index": i + 1, "x": x, "y": pad,
                      "w": c.width, "h": c.height, "sharpness": round(c.sharpness, 2)})
        x += c.width + pad
    if ctx is not None:
        cy = row_h + pad
        draw.text((pad, cy), "CONTEXT (scene only, not for object classification)", fill=(60, 65, 72))
        canvas.paste(ctx, (pad, cy + 18))
        tiles.append({"kind": "context", "x": pad, "y": cy + 18,
                      "w": ctx.width, "h": ctx.height})
    scale = 1.0
    if content_w > max_width:
        scale = max_width / float(content_w)
    final_w = max(1, int(round(content_w * scale)))
    final_h = max(1, int(round(content_h * scale)))
    if scale < 1.0:
        canvas = canvas.resize((final_w, final_h), Image.LANCZOS)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=jpeg_quality)
    meta = {
        "width": canvas.width,
        "height": canvas.height,
        "scale": round(scale, 4),
        "upscaled": False,
        "tiles": tiles,
        "context": ("context tile bottom-right" if ctx is not None else "none"),
        "bytes": len(buf.getvalue()),
    }
    return buf.getvalue(), meta
