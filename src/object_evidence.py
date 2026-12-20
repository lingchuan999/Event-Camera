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


@dataclass
class EvidenceConfig:
    buffer_window_ms: float = 3000.0
    max_crops_per_track: int = 40
    max_frames: int = 3
    min_frames_strong: int = 2
    min_crop_side: int = 20          # native pixels; never upscaled
    min_effective_pixels: int = 480  # e.g. 24x20 or 20x24
    min_sharpness: float = 10.0
    diversity_similarity: float = 0.975
    context_size: tuple[int, int] = (320, 180)
    max_packet_width: int = 1280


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

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height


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
                 angle_tag: str = "") -> CropItem | None:
        if image is None:
            return None
        img = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
        # A crop is kept at its native size. Nothing is upscaled here.
        if img.width <= 0 or img.height <= 0:
            return None
        sharp = image_sharpness(img) if sharpness is None else float(sharpness)
        item = CropItem(ts_ms=float(ts_ms), image=img, rect_px=tuple(int(v) for v in rect_px),
                        sharpness=sharp, frame_w=int(frame_w), frame_h=int(frame_h),
                        occluded_reason=occluded_reason, angle_tag=angle_tag)
        buf = self._buffers.setdefault(track_key, deque())
        buf.append(item)
        while len(buf) > self.cfg.max_crops_per_track:
            buf.popleft()
        self._prune(track_key, ts_ms)
        return item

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
            if c.occluded_reason:
                reasons.append(c.occluded_reason)
                continue
            if min(c.width, c.height) < self.cfg.min_crop_side or \
                    c.width * c.height < self.cfg.min_effective_pixels:
                reasons.append("too_small")
                continue
            if not math.isfinite(c.sharpness) or c.sharpness < self.cfg.min_sharpness:
                reasons.append("low_clarity")
                continue
            usable.append(c)
        if not usable:
            reason = reasons[0] if reasons else "no_frames"
            # If everything is blurry, report low_clarity explicitly.
            if "low_clarity" in reasons:
                reason = "low_clarity"
            elif "occluded" in reasons or "occluded_partial" in reasons:
                reason = "occluded"
            return ReviewEvidence(status="wait", reason=reason, meta={
                "observed_frames": len(window), "usable_frames": 0,
                "reject_reasons": _count(reasons),
                "min_crop_side": self.cfg.min_crop_side,
                "min_sharpness": self.cfg.min_sharpness,
            })
        # Greedy selection by sharpness with an appearance/angle diversity check.
        ranked = sorted(usable, key=lambda c: -c.sharpness)
        selected: list[CropItem] = []
        selected_hists: list[np.ndarray | None] = []
        for c in ranked:
            if len(selected) >= self.cfg.max_frames:
                break
            h = appearance_hist(np.asarray(c.image))
            if selected:
                diverse = False
                for sh in selected_hists:
                    sim = hist_similarity(h, sh)
                    if sim < self.cfg.diversity_similarity:
                        diverse = True
                        break
                if not diverse:
                    continue
            selected.append(c)
            selected_hists.append(h)
        # If the diversity filter left too few frames, fall back to the next
        # sharpest frames from a different time bucket (still native pixels).
        if len(selected) < min(self.cfg.max_frames, self.cfg.min_frames_strong):
            for c in ranked:
                if len(selected) >= min(self.cfg.max_frames, self.cfg.min_frames_strong):
                    break
                if any(c is s for s in selected):
                    continue
                if selected and abs(c.ts_ms - selected[-1].ts_ms) < 120.0:
                    continue
                selected.append(c)
        selected.sort(key=lambda c: c.ts_ms)
        strong_needed = 1 if user_selected else self.cfg.min_frames_strong
        if len(selected) < strong_needed:
            return ReviewEvidence(status="wait", reason="insufficient_frames",
                                  crops=selected, meta={
                                      "observed_frames": len(window),
                                      "usable_frames": len(usable),
                                      "selected_frames": len(selected),
                                      "reject_reasons": _count(reasons),
                                  })
        ctx = self._contexts.get(track_key)
        context = None
        if ctx is not None and now_ms - ctx[0] <= self.cfg.buffer_window_ms * 2:
            context = ctx[1]
        meta = {
            "observed_frames": len(window),
            "usable_frames": len(usable),
            "selected_frames": len(selected),
            "reject_reasons": _count(reasons),
            "frames": [{
                "ts_ms": round(c.ts_ms, 1),
                "px": [c.width, c.height],
                "rect_px": list(c.rect_px),
                "sharpness": round(c.sharpness, 2),
                "occluded_reason": c.occluded_reason,
            } for c in selected],
            "sharpness_mean": round(sum(c.sharpness for c in selected) / len(selected), 2),
            "sharpness_min": round(min(c.sharpness for c in selected), 2),
            "native_pixels_only": True,
            "upscaled": False,
            "context": "available" if context is not None else "missing",
            "buffer_window_ms": self.cfg.buffer_window_ms,
        }
        return ReviewEvidence(status="ok", crops=selected, context=context, meta=meta)


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it] = out.get(it, 0) + 1
    return out


def build_review_packet(evidence: ReviewEvidence, *,
                        max_width: int = 1280,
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
