#!/usr/bin/env python3
"""Phase 5.1-A4: VLM re-review scheduling, stable label update and publication.

Pipeline: discover -> track -> select sharp frames -> async review -> apply
result to the owning track -> publish for the page.

Scheduling invariants:

* at most one in-flight request per track; initial cooldown (default 5 s);
* a confirmed, stable track stops repeating inference (only a clearly changed
  object, sharper evidence, hint conflict or a long periodic check re-opens it);
* the queue is bounded; ordinary object reviews are never allowed to displace
  a dangerous event (the caller gates dispatch while a dangerous trigger runs,
  and the fall alert path is independent of this service);
* stale results (track gone, new generation, session/camera switch, too old)
  are discarded and counted;
* only memory crops are used; no original frame or review packet is written
  to disk by default.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import base64
import json
import math
import numpy as np
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

try:
    from object_tracking import (
        CANONICAL_LABELS,
        ObjectTrack,
        ObjectTrackManager,
        TrackerConfig,
        iou,
        normalize_label,
        appearance_hist,
        hist_similarity,
    )
    from object_evidence import (
        EvidenceConfig,
        ReviewEvidence,
        TrackEvidenceStore,
        build_review_packet,
        decode_jpeg_b64,
        image_sharpness,
        mean_saturation,
        split_target_crop,
        target_reflection_flag,
    )
except ImportError:  # imported as ``src.object_review`` from the repository root
    from src.object_tracking import (
        CANONICAL_LABELS,
        ObjectTrack,
        ObjectTrackManager,
        TrackerConfig,
        iou,
        normalize_label,
        appearance_hist,
        hist_similarity,
    )
    from src.object_evidence import (
        EvidenceConfig,
        ReviewEvidence,
        TrackEvidenceStore,
        build_review_packet,
        decode_jpeg_b64,
        image_sharpness,
        mean_saturation,
        split_target_crop,
        target_reflection_flag,
    )

# Qwen3.5 emits reasoning_content before the answer. A long system prompt made
# it spend the entire token budget on reasoning and return an empty content
# field on the real Jetson llama-server. Keep this short and directive; the
# detailed per-track instructions live in build_review_prompt().
OBJECT_REVIEW_SYSTEM = (
    "你是监控画面的手持物复核助手，只输出JSON。"
    "候选类别仅限：手机、U盘、钥匙、遥控器、耳机盒、其他、未知。"
    "看不清填未知。visible_evidence最多2项、每项不超过8字。"
    "不要推理，不要输出JSON以外的内容。"
)

OBJECT_LABEL_ENUM = ["手机", "U盘", "钥匙", "遥控器", "耳机盒", "其他", "未知"]

OBJECT_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "track_id": {"type": "integer"},
        "label": {"type": "string", "enum": OBJECT_LABEL_ENUM},
        # Qwen3.5 writes a chain-of-thought before the JSON. Bounded strings and
        # a small item count force the grammar to close the object instead of
        # looping until max_tokens (verified against the real Jetson llama-server).
        "visible_evidence": {"type": "array", "items": {"type": "string", "maxLength": 10},
                             "maxItems": 2},
        "cannot_distinguish": {"type": "boolean"},
    },
    "required": ["track_id", "label", "visible_evidence", "cannot_distinguish"],
    "additionalProperties": False,
}


@dataclass
class ReviewConfig:
    min_track_age_s: float = 1.5
    cooldown_s: float = 5.0
    stationary_recheck_s: float = 30.0
    max_result_age_s: float = 12.0
    max_queue: int = 8
    stable_votes_for_change: int = 2
    strong_frames: int = 2
    min_sharpness: float = 10.0
    review_timeout_s: float = 15.0
    wait_retry_s: float = 2.0
    sharper_factor: float = 1.5
    publish_interval_ms: float = 200.0
    max_retained_events: int = 200
    vlm_unavailable_cooldown_s: float = 3.0
    presence_min_sim: float = 0.55
    selection_max_age_s: float = 5.0
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    @classmethod
    def from_dict(cls, data: dict | None) -> "ReviewConfig":
        cfg = cls()
        for k, v in (data or {}).items():
            if k in ("evidence", "tracker") and isinstance(v, dict):
                target = getattr(cfg, k)
                for sub_key, sub_val in v.items():
                    if hasattr(target, sub_key):
                        setattr(target, sub_key, sub_val)
                continue
            if hasattr(cfg, k) and not isinstance(getattr(cfg, k), (EvidenceConfig, TrackerConfig)):
                setattr(cfg, k, v)
        return cfg


def build_review_prompt(track: ObjectTrack, evidence: ReviewEvidence,
                        now_ms: float) -> str:
    age = max(0.0, (now_ms - track.first_seen_ms) / 1000.0)
    frames = evidence.meta.get("frames", [])
    px_desc = "、".join(f"{f['px'][0]}x{f['px'][1]}" for f in frames)
    sharp_desc = "、".join(f"{f['sharpness']:.1f}" for f in frames)
    hint = normalize_label(track.yolo_hint) if track.yolo_hint else "无"
    if hint == "未知":
        hint = "无"
    detail_class = str(evidence.meta.get("detail_class") or "")
    native_pixels_min = int(evidence.meta.get("native_pixels_min") or 0)
    if detail_class == "low" or native_pixels_min and native_pixels_min < 2048:
        # A tiny ROI would have been interpolated by the vision encoder. Never
        # put a detector guess in front of the model in that situation; a wrong
        # "cell phone" hint is exactly how a small USB stick gets mislabelled.
        hint_line = "图像细节有限，不要参考检测器标签；证据不足时选未知。"
    else:
        hint_line = (
            f"检测器候选标签（可能错误，不是正确答案）：{hint if track.yolo_hint else '无'}。"
        )
    lines = [
        "任务：复核一条连续轨迹中的手持物类别（普通物品，不是危险告警）。",
        f"轨迹关联：camera={track.camera_id}，session={track.session_id}，"
        f"track_id={track.track_id}，generation={track.generation}，"
        f"已持续={age:.2f}秒，归属人员={track.owner_person_id or '未确定'}。",
        hint_line,
        f"证据帧：共{len(frames)}张原生裁剪，实际像素尺寸{px_desc}，"
        f"清晰度（拉普拉斯方差）{sharp_desc}，均为最近{evidence.meta.get('buffer_window_ms', 3000):.0f}毫秒内的不同时刻/角度。",
        "图片布局：上方从左到右是同一轨迹的高清局部裁剪；下方如有 CONTEXT 区块，仅用于环境参考，不要用它判断物品类别。",
        "镜像、放大或重复帧不视为独立证据；请重点比较外形轮廓、尺度比例、"
        "接口/接头（如有）与颜色等可见细节；若多帧证据互相冲突、证据不足或看不清，"
        "请选择未知并令 cannot_distinguish=true。不得仅凭检测器标签下结论。",
        "只输出JSON：",
        '{"track_id": %d, "label": "手机|U盘|钥匙|遥控器|耳机盒|其他|未知", '
        '"visible_evidence": ["可见依据1", "可见依据2"], "cannot_distinguish": false}' % track.track_id,
    ]
    return "\n".join(lines)


def parse_review_response(raw: str, expected_track_id: int | None = None) -> dict:
    text = (raw or "").strip()
    if text.startswith("```"):
        # Tolerate a fenced JSON block but still require strict fields below.
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("review response is not a JSON object")
    required = {"track_id", "label", "visible_evidence", "cannot_distinguish"}
    if set(obj) != required:
        raise ValueError(f"review fields mismatch: {sorted(obj)}")
    if not isinstance(obj["track_id"], int) or isinstance(obj["track_id"], bool):
        raise ValueError("track_id must be an integer")
    if expected_track_id is not None and obj["track_id"] != expected_track_id:
        # Track association mismatch: never apply a reply about another track.
        raise ValueError(f"track_id mismatch {obj['track_id']} != {expected_track_id}")
    if not isinstance(obj["label"], str):
        raise ValueError("label must be a string")
    label = normalize_label(obj["label"])
    raw_label = obj["label"].strip()
    if raw_label not in CANONICAL_LABELS and label == "未知" and raw_label not in (
            "unknown", "uncertain", "cannot tell", "未知"):
        # An out-of-vocabulary answer becomes explicitly unknown, never guessed.
        label = "未知"
    if not isinstance(obj["visible_evidence"], list) or not all(
            isinstance(x, str) for x in obj["visible_evidence"]):
        raise ValueError("visible_evidence must be a list of strings")
    if not isinstance(obj["cannot_distinguish"], bool):
        raise ValueError("cannot_distinguish must be a boolean")
    return {
        "track_id": obj["track_id"],
        "label": label,
        "visible_evidence": [x[:80] for x in obj["visible_evidence"][:4]],
        "cannot_distinguish": bool(obj["cannot_distinguish"]),
    }


def _post_vlm_once(payload: dict, vlm_url: str, timeout: float) -> tuple[str, dict, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    content = choice["message"]["content"].strip()
    return content, choice, data


def call_vlm_bytes(vlm_url: str, image_bytes: bytes | list[bytes], prompt: str,
                   system_prompt: str, *, timeout: float = 15.0,
                   max_tokens: int = 640, stats: dict | None = None) -> str:
    """Call the local llama-server compatible endpoint with an in-memory JPEG.

    640 tokens are required because Qwen3.5 emits reasoning_content before the
    constrained JSON; 180 tokens produced an empty content field and 384 tokens
    still failed on some public images on the real Jetson llama-server
    (see R1 real_model_schema_before.log and real_model_384_probe.log).

    ``image_bytes`` may be a list of crops; each is sent as a separate image_url
    so the real model actually receives multiple frames instead of one montage.

    A single bounded retry is used when the model returns empty or invalid JSON.
    Every attempt is a real HTTP request; ``stats['requests']`` counts them so
    the evaluation never under-reports model usage.
    """
    images = image_bytes if isinstance(image_bytes, list) else [image_bytes]
    content = [
        {"type": "image_url",
         "image_url": {"url": "data:image/jpeg;base64," +
                       base64.b64encode(img).decode("ascii")}}
        for img in images
    ] + [{"type": "text", "text": prompt}]
    payload = {
        "model": "local-vlm",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        # The deployed llama-server honours strict json_schema (maxLength enforced)
        # but silently ignores the schema under type=json_object, which produced
        # truncated strings on real Qwen3.5 responses. Verified on Jetson R36.4.4.
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "object_review", "strict": True, "schema": OBJECT_REVIEW_SCHEMA}},
    }
    last = ""
    for _ in range(2):
        last, choice, response = _post_vlm_once(payload, vlm_url, timeout)
        if stats is not None:
            stats["requests"] = int(stats.get("requests", 0)) + 1
            stats.setdefault("finish_reasons", []).append(choice.get("finish_reason"))
            stats.setdefault("reasoning_chars", []).append(
                len(str(choice.get("message", {}).get("reasoning_content") or "")))
            stats.setdefault("usage", []).append(response.get("usage"))
        if last:
            try:
                json.loads(last)
                return last
            except (ValueError, TypeError):
                pass
    return last


class VlmUnavailable(Exception):
    pass


class ObjectReviewService:
    """Turns candidate rows into tracked, reviewed and published objects."""

    def __init__(self, *, config: ReviewConfig | None = None,
                 vlm_call: Callable[..., str] | None = None,
                 vlm_url: str = "", runtime_dir: Path | str | None = None,
                 now_fn: Callable[[], float] = time.monotonic,
                 logger: Callable[[str], None] | None = None):
        self.cfg = config or ReviewConfig()
        self.manager = ObjectTrackManager(self.cfg.tracker)
        self.evidence = TrackEvidenceStore(self.cfg.evidence)
        self._vlm_stats: dict = {"requests": 0}
        self.vlm_call = vlm_call or (
            lambda image, prompt, system, timeout: call_vlm_bytes(
                vlm_url, image, prompt, system, timeout=timeout,
                stats=self._vlm_stats))
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
        self.now_fn = now_fn
        self.log = logger or (lambda _msg: None)
        self.lock = threading.RLock()
        self.vlm_available = True
        self._queue: deque[dict] = deque()
        self._inflight: dict | None = None
        self._events: deque[dict] = deque(maxlen=self.cfg.max_retained_events)
        self._stats = {
            "rows": 0, "candidates": 0, "requests": 0, "vlm_calls": 0,
            "queued": 0, "completed": 0, "failed": 0, "timeouts": 0,
            "dropped_queue": 0, "discarded_stale": 0, "wait_deferred": 0,
            "notifications": 0, "label_changes": 0,
            "ticks": 0, "expired_tracks": 0, "presence_keeps": 0,
            "selection_received": 0, "selection_applied": 0,
            "selection_rejected": 0, "selection_reject_reason": "",
            "no_box_rows": 0, "crops_decoded": 0, "crops_rejected": 0,
            "low_detail_deferred": 0, "published": 0,
        }
        self._stage_totals: dict[str, float] = {
            "ingest": 0.0, "crops_rejected": 0.0, "evidence_select": 0.0,
            "packet": 0.0, "prompt": 0.0, "model": 0.0, "publish": 0.0,
        }
        self._stage_samples: dict[str, int] = {k: 0 for k in self._stage_totals}
        self._latencies: deque[float] = deque(maxlen=64)
        self._last_publish_ms = -1e9
        self._row_times: deque[float] = deque(maxlen=32)
        self._last_error = ""
        self._user_selection: dict | None = None

    # ------------------------------------------------------------------ io
    def _atomic_write_json(self, path: Path, obj) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def _append_event(self, ev: dict) -> None:
        self._events.append(ev)
        if self.runtime_dir is None:
            return
        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            with (self.runtime_dir / "object_events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def events(self) -> list[dict]:
        return list(self._events)

    def _record_stage(self, name: str, started_s: float) -> None:
        """Accumulate mean wall time for one pipeline stage (observability only)."""
        if name not in self._stage_totals:
            self._stage_totals[name] = 0.0
            self._stage_samples[name] = 0
        self._stage_totals[name] += max(0.0, (time.monotonic() - started_s) * 1000.0)
        self._stage_samples[name] += 1

    # ------------------------------------------------------------ ingestion
    def process_row(self, row: dict, now_ms: float | None = None) -> None:
        if not isinstance(row, dict):
            return
        with self.lock:
            stage_start = time.monotonic()
            self._stats["rows"] += 1
            mono = float(row.get("mono_ms", row.get("ts_ms", 0.0)) or 0.0)
            if mono <= 0:
                mono = self.now_fn() * 1000.0
            if self._row_times and mono <= self._row_times[-1]:
                # Out-of-order row: ignore, never rewind a track's clock.
                return
            self._row_times.append(mono)
            candidates = row.get("candidates") or []
            self._stats["candidates"] += len(candidates)
            if not candidates and row.get("persons"):
                # YOLO found a person but no held-object box. This stage is
                # recorded explicitly so a no-box miss is not attributed to VLM.
                self._stats["no_box_rows"] += 1
            # Decode crops once; they stay in memory for this row only.
            row_ctx = decode_jpeg_b64(row.get("context_b64")) if row.get("context_b64") else None
            if row_ctx is not None:
                row["_decoded_context"] = row_ctx
            for raw in candidates:
                if not isinstance(raw, dict):
                    continue
                crop = decode_jpeg_b64(raw.get("crop_b64"))
                if crop is not None:
                    raw["crop_pixels"] = crop
                    self._stats["crops_decoded"] += 1
                    # Measure the original target region only. The padded crop
                    # background must never inflate area/sharpness/detail.
                    box = raw.get("box") or {}
                    rect = None
                    if isinstance(box, dict):
                        try:
                            rect = (int(round(float(box["x"]))),
                                    int(round(float(box["y"]))),
                                    int(round(float(box["w"]))),
                                    int(round(float(box["h"]))))
                        except (KeyError, TypeError, ValueError):
                            rect = None
                    fw = int(raw.get("frame_w") or row.get("frame_w") or 0)
                    fh = int(raw.get("frame_h") or row.get("frame_h") or 0)
                    target_img, eff_rect, crop_rect, geom_err = split_target_crop(
                        crop, rect, raw.get("crop_rect"), fw, fh)
                    raw["_target_image"] = target_img
                    raw["_target_effective_rect"] = eff_rect
                    raw["_target_geometry_error"] = geom_err
                    if target_img is not None and not geom_err:
                        raw["sharpness"] = image_sharpness(target_img)
                        raw["mean_saturation"] = mean_saturation(target_img)
                        raw["reflection"] = (
                            bool(raw.get("reflection"))
                            or target_reflection_flag(target_img))
                    else:
                        raw["sharpness"] = 0.0
                        raw["mean_saturation"] = 1.0
                if row_ctx is None and raw.get("context_b64"):
                    ctx = decode_jpeg_b64(raw.get("context_b64"))
                    if ctx is not None:
                        row["_decoded_context"] = ctx
                        row_ctx = ctx
            # Presence re-check: when the detector/motion source emits no box
            # but the context still shows the object at the tracked position,
            # keep the track alive; background/removed objects are not kept.
            present_keys = self._presence_keys(row, mono, bool(candidates))
            self.manager.ingest_row(row, present_keys=present_keys)
            if present_keys:
                kept = present_keys & set(self.manager.tracks.keys())
                self._stats["presence_keeps"] += len(kept)
            # Feed the per-track evidence buffers with this frame's crops.
            for raw in candidates:
                if not isinstance(raw, dict):
                    continue
                key = raw.get("_track_key")
                if not key:
                    continue
                tr = self.manager.find(key)
                if tr is None:
                    continue
                box = raw.get("box") or {}
                try:
                    rect = (int(round(box["x"])), int(round(box["y"])),
                            int(round(box["w"])), int(round(box["h"])))
                except (KeyError, TypeError, ValueError):
                    rect = tr.px_box
                occluded = str(raw.get("occluded_reason") or raw.get("occlusion") or "")
                reflected = bool(raw.get("reflection") or raw.get("reflected"))
                self.evidence.add_crop(
                    key, mono, raw.get("crop_pixels"), rect,
                    int(raw.get("frame_w") or tr.frame_w),
                    int(raw.get("frame_h") or tr.frame_h),
                    sharpness=raw.get("sharpness"),
                    occluded_reason=occluded,
                    angle_tag=str(raw.get("angle_tag") or ""),
                    reflection=reflected,
                    crop_rect_px=raw.get("crop_rect"))
                if row.get("_decoded_context") is not None:
                    self.evidence.add_context(key, mono, row["_decoded_context"])
            # Expire evidence buffers for tracks that no longer exist.
            alive = set(self.manager.tracks.keys())
            self.evidence.clear_except(alive)
            # Consume click/tap/box selections queued by the page.
            self._poll_user_selection(mono)
            # Refresh states and schedule eligible reviews.
            for tr in list(self.manager.tracks.values()):
                self._refresh_track_state(tr, mono)
                self._maybe_enqueue(tr, mono)
            self._record_stage("ingest", stage_start)
            self.publish(mono)

    def _presence_keys(self, row: dict, mono: float, has_candidates: bool) -> set[str]:
        """Tracks still visible in the context even when no box was emitted.

        Only applies to tracks that already exist (it never creates a track and
        never restores a retired label). The comparison uses the local colour
        histogram of the context crop at the track's normalized position.
        """
        ctx = row.get("_decoded_context")
        if ctx is None or row.get("context_confident") is False:
            return set()
        if row.get("stream_state") in ("offline", "reconnecting"):
            return set()
        try:
            arr = np.asarray(ctx)
            ch, cw = arr.shape[:2]
        except Exception:
            return set()
        if ch < 4 or cw < 4:
            return set()
        fw = int(row.get("frame_w") or 0)
        fh = int(row.get("frame_h") or 0)
        out: set[str] = set()
        for key, tr in list(self.manager.tracks.items()):
            if tr.appearance is None:
                continue
            cx, cy, w, h = tr.box
            if fw > 0 and fh > 0 and tr.frame_w and tr.frame_h:
                # Use normalized coordinates directly; context keeps aspect ratio.
                pass
            x0 = int(max(0, min(cw - 2, (cx - w / 2.0) * cw)))
            y0 = int(max(0, min(ch - 2, (cy - h / 2.0) * ch)))
            x1 = int(max(x0 + 2, min(cw, (cx + w / 2.0) * cw)))
            y1 = int(max(y0 + 2, min(ch, (cy + h / 2.0) * ch)))
            patch = arr[y0:y1, x0:x1]
            hv = appearance_hist(patch)
            sim = hist_similarity(tr.appearance, hv)
            if sim >= self.cfg.presence_min_sim:
                out.add(key)
        # If candidates exist for a track this row, the normal path updates it;
        # presence only matters for tracks that would otherwise be marked lost.
        return out

    def _poll_user_selection(self, now_ms: float) -> None:
        """Read a click/tap/box selection written by the backend.

        The file is validated, consumed once, and rejected when stale, for a
        different camera/session, or when it matches no live track. Page-submitted
        selections carry the source-frame rect (already un-rotated and mapped out
        of any letterbox/mosaic by the browser), so resolution/rotation never
        changes the meaning of the coordinates.
        """
        if self.runtime_dir is None:
            return
        path = self.runtime_dir / "object_select.json"
        if not path.exists():
            return
        try:
            age = time.time() - path.stat().st_mtime
            raw = path.read_text(encoding="utf-8")
            path.unlink(missing_ok=True)
        except OSError:
            return
        if age > self.cfg.selection_max_age_s:
            self._stats["selection_received"] += 1
            self._reject_selection("stale")
            return
        try:
            data = json.loads(raw)
        except ValueError:
            self._stats["selection_received"] += 1
            self._reject_selection("invalid_json")
            return
        if not isinstance(data, dict):
            self._stats["selection_received"] += 1
            self._reject_selection("invalid_json")
            return
        self._apply_selection(data, now_ms)

    def _reject_selection(self, reason: str) -> int:
        self._stats["selection_rejected"] += 1
        self._stats["selection_reject_reason"] = reason
        return 0

    def _apply_selection(self, data: dict, now_ms: float) -> int:
        with self.lock:
            self._stats["selection_received"] += 1
            active = self.manager._active_scope
            camera = str(data.get("camera_id") or "")
            session = str(data.get("session_id") or "")
            if active is not None:
                if (camera and camera != active[0]) or (session and session != active[1]):
                    return self._reject_selection("camera_session_mismatch")
            target = None
            key = data.get("track_key")
            if isinstance(key, str) and key:
                tr = self.manager.find(key)
                if tr is not None:
                    target = tr
            if target is None and data.get("track_id") is not None:
                # Legacy/direct selection by id: only within the active scope and
                # only if the generation (when supplied) still matches.
                for tr in self.manager.tracks.values():
                    if tr.track_id != int(data["track_id"]):
                        continue
                    if data.get("generation") is not None and tr.generation != int(data["generation"]):
                        continue
                    target = tr
                    break
            rect = data.get("rect")
            if target is None and isinstance(rect, list) and len(rect) == 4:
                try:
                    rx, ry, rw, rh = (float(v) for v in rect)
                except (TypeError, ValueError):
                    return self._reject_selection("invalid_rect")
                fw = float(data.get("frame_w") or 0)
                fh = float(data.get("frame_h") or 0)
                # Accept source-pixel rects (frame size supplied) or normalized.
                if fw > 1 and fh > 1:
                    nx, ny, nw, nh = rx / fw, ry / fh, rw / fw, rh / fh
                else:
                    nx, ny, nw, nh = rx, ry, rw, rh
                if nw <= 0 or nh <= 0:
                    return self._reject_selection("invalid_rect")
                rcx, rcy = nx + nw / 2.0, ny + nh / 2.0
                best = None
                for tr in self.manager.tracks.values():
                    tcx, tcy, tw, th = tr.box
                    inside = (abs(rcx - tcx) <= tw * 0.65 and abs(rcy - tcy) <= th * 0.65)
                    ov = iou(tr.box, (rcx, rcy, nw, nh))
                    score = ov + (0.5 if inside else 0.0)
                    if score <= 0.02:
                        continue
                    if best is None or score > best[0]:
                        best = (score, tr)
                if best is not None:
                    target = best[1]
            if target is None:
                return self._reject_selection("no_matching_track")
            target.user_selected = True
            target.review.next_allowed_ms = min(target.review.next_allowed_ms,
                                                target.last_seen_ms)
            self._maybe_enqueue(target, now_ms, force=True)
            self._stats["selection_applied"] += 1
            return 1

    def request_user_review(self, *, track_id: int | None = None,
                            track_key: str | None = None,
                            rect: list[float] | None = None) -> int:
        data: dict = {}
        if track_key:
            data["track_key"] = track_key
        if track_id is not None:
            data["track_id"] = int(track_id)
        if rect is not None:
            data["rect"] = list(rect)
        data["frame_w"] = 0
        data["frame_h"] = 0
        return self._apply_selection(data, (self._row_times[-1] if self._row_times
                                            else self.now_fn() * 1000.0))

    def tick(self, now_ms: float, *, force_publish: bool = False) -> dict:
        """Timer-driven housekeeping, independent of incoming candidate rows.

        Retires tracks whose last observation is older than the occlusion
        tolerance, refreshes states and publishes the snapshot so a stopped
        stream or removed object cannot keep an old box/label on the page.
        """
        with self.lock:
            self._stats["ticks"] += 1
            now_ms = float(now_ms)
            # Expire first: a selection for an object that has already left the
            # frame must be rejected, not applied to a track that is about to go.
            expired = self.manager.retire_expired(now_ms)
            if expired:
                self._stats["expired_tracks"] += expired
                self.evidence.clear_except(set(self.manager.tracks.keys()))
            self._poll_user_selection(now_ms)
            for tr in list(self.manager.tracks.values()):
                self._refresh_track_state(tr, now_ms)
                self._maybe_enqueue(tr, now_ms)
            return self.publish(now_ms, force=force_publish)

    # ------------------------------------------------------------- states
    def _refresh_track_state(self, tr: ObjectTrack, now_ms: float) -> None:
        age_s = max(0.0, (now_ms - tr.first_seen_ms) / 1000.0)
        r = tr.review
        if r.in_flight:
            tr.state = "identifying"
            tr.display_text = "正在识别"
        elif r.confirmed and r.confirmed_label not in ("未知",):
            tr.state = "confirmed"
            tr.display_text = r.confirmed_label
        elif r.uncertainty_reason in ("low_clarity", "low_detail", "too_small",
                                      "reflection", "cannot_distinguish",
                                      "insufficient_frames",
                                      "insufficient_independent_frames",
                                      "evidence_conflict", "vlm_unavailable"):
            tr.state = "uncertain"
            tr.display_text = "未确定"
        elif age_s >= self.cfg.min_track_age_s and self._eligible(tr, now_ms):
            tr.state = "identifying"
            tr.display_text = "正在识别"
        else:
            tr.state = "tracking"
            tr.display_text = "跟踪中"

    def _eligible(self, tr: ObjectTrack, now_ms: float) -> tuple[bool, str]:
        age_s = max(0.0, (now_ms - tr.first_seen_ms) / 1000.0)
        r = tr.review
        if age_s < self.cfg.min_track_age_s:
            return False, "too_young"
        if r.in_flight:
            return False, "in_flight"
        if tr.user_selected:
            return True, "user_selected"
        if (r.review_count == 0 and not r.confirmed
                and tr.sharpness >= self.cfg.min_sharpness
                and now_ms - r.last_review_ms >= self.cfg.cooldown_s * 1000.0 * 0.0):
            # Low-clarity wait was only a deferral: a sharp frame re-opens the
            # attempt immediately without waiting for the retry timer.
            if tr.sharpness >= self.cfg.min_sharpness:
                pass
        if now_ms < r.next_allowed_ms:
            if not (r.review_count == 0 and not r.confirmed
                    and tr.sharpness >= self.cfg.min_sharpness):
                return False, "cooldown"
        if not r.confirmed or r.confirmed_label == "未知":
            if r.review_count == 0:
                return True, "unknown"
            if tr.sharpness > max(tr.last_reviewed_sharpness * self.cfg.sharper_factor,
                                  self.cfg.min_sharpness):
                return True, "sharper"
            if now_ms - r.last_review_ms >= self.cfg.stationary_recheck_s * 1000.0:
                return True, "periodic"
            return False, "uncertain_wait"
        # Confirmed: normally stop repeating unless evidence clearly changes.
        if (r.pending_votes > 0 and r.pending_label not in ("未知", r.confirmed_label)
                and now_ms - r.last_review_ms >= self.cfg.cooldown_s * 1000.0):
            # A conflicting strong answer is waiting for a second confirmation
            # review; re-open after the cooldown instead of trusting one vote.
            return True, "confirm_change"
        if tr.sharpness > max(tr.last_reviewed_sharpness * self.cfg.sharper_factor,
                              self.cfg.min_sharpness * 1.5):
            return True, "sharper"
        hint = normalize_label(tr.yolo_hint) if tr.yolo_hint else "未知"
        if hint not in ("未知", r.confirmed_label) and \
                now_ms - r.last_review_ms >= self.cfg.cooldown_s * 2000.0:
            return True, "hint_conflict"
        if now_ms - r.last_review_ms >= self.cfg.stationary_recheck_s * 1000.0:
            return True, "periodic"
        return False, "stable"

    def _maybe_enqueue(self, tr: ObjectTrack, now_ms: float, force: bool = False) -> None:
        if tr.review.in_flight:
            return
        ok, reason = self._eligible(tr, now_ms)
        if not ok and not force:
            return
        if not ok and force:
            reason = "user_selected"
        if any(q["track_key"] == tr.key for q in self._queue):
            # Already queued: mark priority if selected by the user.
            if force:
                for q in self._queue:
                    if q["track_key"] == tr.key:
                        q["priority"] = 0
                        q["reason"] = "user_selected"
            return
        if len(self._queue) >= self.cfg.max_queue:
            # Bounded queue: drop the oldest low-priority item, never the
            # dangerous-event path (which is not in this queue at all).
            self._stats["dropped_queue"] += 1
            dropped = self._queue.popleft()
            self.manager.set_review_state(dropped["track_key"], "tracking", "跟踪中")
        priority = 0 if force else (1 if not tr.review.confirmed else 2)
        self._queue.append({
            "track_key": tr.key, "camera_id": tr.camera_id,
            "session_id": tr.session_id, "track_id": tr.track_id,
            "generation": tr.generation, "queued_ms": now_ms,
            "priority": priority, "reason": reason,
            "attempts": 0,
        })
        self._stats["queued"] += 1
        self.manager.set_review_state(tr.key, "identifying", "正在识别")

    # ----------------------------------------------------------- dispatch
    def pending_requests(self) -> int:
        return len(self._queue)

    def has_inflight(self) -> bool:
        return self._inflight is not None

    def next_request(self, now_ms: float, *, dangerous_busy: bool = False) -> dict | None:
        """Pop the next review request if the VLM may be used right now."""
        with self.lock:
            if dangerous_busy or self._inflight is not None:
                return None
            if not self._queue:
                return None
            if not self.vlm_available and now_ms < getattr(self, "_vlm_retry_ms", 0.0):
                return None
            # Highest priority first; within a priority, oldest first.
            ordered = sorted(self._queue, key=lambda q: (q["priority"], q["queued_ms"]))
            item = None
            for cand in ordered:
                tr = self.manager.find(cand["track_key"])
                if tr is None or tr.review.in_flight:
                    self._queue.remove(cand)
                    continue
                # Cooldown may have re-armed; enforce it for non-user items.
                if cand["reason"] != "user_selected":
                    ok, _ = self._eligible(tr, now_ms)
                    if not ok:
                        self._queue.remove(cand)
                        continue
                item = cand
                break
            if item is None:
                return None
            self._queue.remove(item)
            tr = self.manager.find(item["track_key"])
            assert tr is not None
            tr.review.in_flight = True
            tr.review.last_review_ms = now_ms
            self.manager.set_review_state(tr.key, "identifying", "正在识别")
            self._stats["requests"] += 1
            select_start = time.monotonic()
            ev = self.evidence.select(tr.key, now_ms, user_selected=tr.user_selected)
            self._record_stage("evidence_select", select_start)
            rejected = ev.meta.get("reject_reasons", {}) or {}
            self._stats["crops_rejected"] += int(sum(rejected.values()))
            if ev.status != "ok":
                # Low clarity / insufficient detail / duplicate frames: wait.
                tr.review.in_flight = False
                tr.last_reviewed_sharpness = max(tr.last_reviewed_sharpness, tr.sharpness)
                tr.review.next_allowed_ms = now_ms + self.cfg.wait_retry_s * 1000.0
                if ev.reason in ("low_clarity", "too_small", "low_detail", "occluded", "reflection"):
                    tr.review.uncertainty_reason = ev.reason
                else:
                    tr.review.uncertainty_reason = "insufficient_frames"
                if ev.reason in ("too_small", "low_detail", "reflection",
                                 "insufficient_independent_frames"):
                    self._stats["low_detail_deferred"] += 1
                tr.review.last_evidence_meta = ev.meta
                tr.user_selected = False
                self._stats["wait_deferred"] += 1
                self._refresh_track_state(tr, now_ms)
                self.publish(now_ms, force=True)
                return None
            tr.review.review_count += 1
            packet_start = time.monotonic()
            try:
                packet, layout = build_review_packet(
                    ev, max_width=self.cfg.evidence.max_packet_width)
            except Exception as exc:  # pragma: no cover - defensive
                tr.review.in_flight = False
                tr.review.last_error = f"packet_error: {exc}"
                self._stats["failed"] += 1
                return None
            self._record_stage("packet", packet_start)
            prompt_start = time.monotonic()
            prompt = build_review_prompt(tr, ev, now_ms)
            self._record_stage("prompt", prompt_start)
            tr.review.last_evidence_meta = dict(ev.meta, packet=layout)
            tr.review.last_packet_frames = len(ev.crops)
            self._inflight = {
                "track_key": tr.key, "camera_id": tr.camera_id,
                "session_id": tr.session_id, "track_id": tr.track_id,
                "generation": tr.generation, "packet": packet,
                "prompt": prompt, "request_ms": now_ms,
                "evidence_meta": dict(ev.meta, packet=layout),
                "reason": item["reason"],
                "frame_w": tr.frame_w, "frame_h": tr.frame_h,
            }
            return self._inflight

    def finish_request(self, outcome: str, raw: str = "", error: str = "",
                       now_ms: float | None = None) -> None:
        """Apply the outcome of the in-flight review (called by worker)."""
        with self.lock:
            req = self._inflight
            if req is None:
                return
            self._inflight = None
            self._stats["vlm_calls"] += 1
            tr = self.manager.find(req["track_key"])
            if now_ms is None:
                now_ms = self.now_fn() * 1000.0
            now_ms = max(float(now_ms), req["request_ms"])
            if tr is None:
                self._stats["discarded_stale"] += 1
                self.publish(now_ms, force=True)
                return
            tr.review.in_flight = False
            if tr.generation != req["generation"] or tr.camera_id != req["camera_id"] \
                    or tr.session_id != req["session_id"]:
                self._stats["discarded_stale"] += 1
                self.publish(now_ms, force=True)
                return
            if now_ms - req["request_ms"] > self.cfg.max_result_age_s * 1000.0:
                self._stats["discarded_stale"] += 1
                tr.review.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
                self.publish(now_ms, force=True)
                return
            if outcome == "timeout":
                self._stats["timeouts"] += 1
                self._stats["failed"] += 1
                tr.review.last_error = f"timeout: {error}"
                tr.review.uncertainty_reason = "vlm_unavailable"
                tr.review.next_allowed_ms = now_ms + self.cfg.vlm_unavailable_cooldown_s * 1000.0
                self.vlm_available = False
                self._vlm_retry_ms = now_ms + self.cfg.vlm_unavailable_cooldown_s * 1000.0
                self._refresh_track_state(tr, now_ms)
                self.publish(now_ms, force=True)
                return
            if outcome != "ok":
                self._stats["failed"] += 1
                tr.review.last_error = error[:200]
                if error.startswith("unavailable:"):
                    self.vlm_available = False
                    self._vlm_retry_ms = now_ms + self.cfg.vlm_unavailable_cooldown_s * 1000.0
                    tr.review.uncertainty_reason = "vlm_unavailable"
                tr.review.next_allowed_ms = now_ms + self.cfg.vlm_unavailable_cooldown_s * 1000.0
                self._refresh_track_state(tr, now_ms)
                self.publish(now_ms, force=True)
                return
            try:
                result = parse_review_response(raw, expected_track_id=req["track_id"])
            except Exception as exc:
                self._stats["failed"] += 1
                tr.review.last_error = f"parse: {exc}"
                tr.review.next_allowed_ms = now_ms + self.cfg.vlm_unavailable_cooldown_s * 1000.0
                self._refresh_track_state(tr, now_ms)
                self.publish(now_ms, force=True)
                return
            self.vlm_available = True
            self._stats["completed"] += 1
            latency = max(0.0, now_ms - req["request_ms"])
            self._latencies.append(latency)
            self._stage_totals["model"] += latency
            self._stage_samples["model"] += 1
            self._apply_result(tr, result, req, now_ms)
            self.publish(now_ms, force=True)

    def _apply_result(self, tr: ObjectTrack, result: dict, req: dict, now_ms: float) -> None:
        r = tr.review
        meta = req.get("evidence_meta") or {}
        tr.last_reviewed_sharpness = max(tr.last_reviewed_sharpness, tr.sharpness)
        r.last_evidence_meta = meta
        tr.user_selected = False
        raw_label = result["label"]
        if result["cannot_distinguish"] or raw_label == "未知":
            effective = "未知"
        else:
            effective = normalize_label(raw_label)
        strong = (int(meta.get("selected_frames", 0)) >= self.cfg.strong_frames and
                  float(meta.get("sharpness_min", 0.0)) >= self.cfg.min_sharpness)
        if effective == "未知":
            # Evidence is insufficient/conflicting: never force a label.
            r.conflicts += 1
            if not r.confirmed:
                r.confirmed_label = "未知"
                r.confirmed = False
                r.pending_label = "未知"
                r.pending_votes = 0
                r.uncertainty_reason = ("cannot_distinguish" if result["cannot_distinguish"]
                                        else "low_clarity")
            else:
                # One unclear review does not erase a stable label; two in a row
                # downgrade to uncertain rather than asserting a wrong name.
                if r.conflicts >= 2:
                    r.confirmed = False
                    r.confirmed_label = "未知"
                    r.pending_votes = 0
                    r.uncertainty_reason = "evidence_conflict"
                else:
                    r.uncertainty_reason = "cannot_distinguish"
                    tr.state = "confirmed"
                    tr.display_text = r.confirmed_label
                    r.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
                    return
            r.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
            self._refresh_track_state(tr, now_ms)
            return
        if r.pending_label == effective:
            r.pending_votes += 1
        else:
            r.pending_label = effective
            r.pending_votes = 1
        r.conflicts = 0
        if not r.confirmed or r.confirmed_label == "未知":
            accept = strong or r.pending_votes >= max(2, self.cfg.stable_votes_for_change)
            if accept:
                r.confirmed = True
                r.confirmed_label = effective
                r.pending_votes = 0
                r.uncertainty_reason = ""
                tr.last_reviewed_sharpness = max(tr.last_reviewed_sharpness, tr.sharpness)
                self._emit_notification(tr, effective, "confirmed", req, now_ms)
            else:
                r.uncertainty_reason = "insufficient_frames"
            r.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
        elif r.confirmed_label == effective:
            # Same conclusion: keep showing it, never notify again.
            r.uncertainty_reason = ""
            r.pending_votes = 0
            tr.last_reviewed_sharpness = max(tr.last_reviewed_sharpness, tr.sharpness)
            r.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
        else:
            # Confirmed label differs: require stable, strong evidence before
            # correcting the name (e.g. an earlier wrong '手机' becomes 'U盘').
            if r.pending_votes >= self.cfg.stable_votes_for_change and strong:
                previous = r.confirmed_label
                r.confirmed_label = effective
                r.confirmed = True
                r.pending_votes = 0
                r.uncertainty_reason = ""
                tr.last_reviewed_sharpness = max(tr.last_reviewed_sharpness, tr.sharpness)
                self._stats["label_changes"] += 1
                self._emit_notification(tr, effective, "changed", req, now_ms,
                                        previous=previous)
            else:
                r.uncertainty_reason = "evidence_conflict"
            r.next_allowed_ms = now_ms + self.cfg.cooldown_s * 1000.0
        self._refresh_track_state(tr, now_ms)

    def _emit_notification(self, tr: ObjectTrack, label: str, kind: str, req: dict,
                           now_ms: float, previous: str | None = None) -> None:
        r = tr.review
        if r.notified_label == label and r.notified_generation == tr.generation:
            return
        r.notified_label = label
        r.notified_generation = tr.generation
        self._stats["notifications"] += 1
        ev = {
            "event": kind,
            "camera_id": tr.camera_id, "session_id": tr.session_id,
            "track_id": tr.track_id, "generation": tr.generation,
            "track_key": tr.key, "label": label, "previous_label": previous,
            "owner_person_id": tr.owner_person_id,
            "notified_ms": round(now_ms, 2),
            "evidence": req.get("evidence_meta") or {},
        }
        self._append_event(ev)

    # ----------------------------------------------------------- publish
    def stats(self, now_ms: float | None = None) -> dict:
        total = max(0, len(self._latencies))
        lat = sorted(self._latencies)
        row_fps = 0.0
        if len(self._row_times) >= 2:
            span = (self._row_times[-1] - self._row_times[0]) / 1000.0
            if span > 0:
                row_fps = round((len(self._row_times) - 1) / span, 2)
        out = dict(self._stats)
        out.update({
            "queue_pending": len(self._queue),
            "in_flight": 1 if self._inflight is not None else 0,
            "model_http_requests": int(self._vlm_stats.get("requests", 0)),
            "latency_ms_mean": round(sum(lat) / total, 1) if total else None,
            "latency_ms_p95": (round(lat[min(total - 1, int(math.ceil(total * 0.95)) - 1)], 1)
                               if total else None),
            "stage_latency_ms": {
                k: round(self._stage_totals[k] / self._stage_samples[k], 3)
                if self._stage_samples[k] else 0.0
                for k in self._stage_totals
            },
            "stage_samples": dict(self._stage_samples),
            "crop_buffer_bytes": self.evidence.memory_bytes(),
            "evidence_rows_fps": row_fps,
            "vlm_available": self.vlm_available,
            "last_error": self._last_error,
        })
        return out

    def publish(self, now_ms: float | None = None, *, force: bool = False) -> dict:
        stage_start = time.monotonic()
        if now_ms is None:
            now_ms = (self._row_times[-1] if self._row_times else self.now_fn() * 1000.0)
        if not force and now_ms - self._last_publish_ms < self.cfg.publish_interval_ms:
            payload = self.manager.snapshot(now_ms, vlm_available=self.vlm_available,
                                            review_stats=self.stats(now_ms))
            self._record_stage("publish", stage_start)
            self._stats["published"] += 1
            return payload
        self._last_publish_ms = now_ms
        payload = self.manager.snapshot(now_ms, vlm_available=self.vlm_available,
                                        review_stats=self.stats(now_ms))
        if self.runtime_dir is not None:
            try:
                self.runtime_dir.mkdir(parents=True, exist_ok=True)
                self._atomic_write_json(self.runtime_dir / "object_tracks.json", payload)
            except OSError as exc:
                self._last_error = f"publish: {exc}"
        self._record_stage("publish", stage_start)
        self._stats["published"] += 1
        return payload
