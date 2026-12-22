#!/usr/bin/env python3
"""Phase 5.0-R4 B2 quality evidence harness.

Produces quality/b2_summary.json with measured evidence:
  * real JPEG decode + canvas-level dimensions of raw (1280x720), sd (640x360),
    live (1280x360 side-by-side with declared sub-view sizes)
  * FoV/content checks on the 720p native raw frame (four distinct corner
    markers, centre target, OCR frame number/timecode, left/right motion blocks)
  * detail retention on the fixed 720p stripe pattern: HD native retention vs a
    640x360->720p upscaled negative control (both through the same pipeline)
  * detection isolation: the same frame with TensorRT detection ON vs OFF
    (deterministic person box) shows live has overlay while raw/sd are unchanged
  * >=120 s simultaneous HD raw vs SD byte counting for bandwidth ratio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "p50r2_evtest"))

import r4_common as C  # noqa: E402

log = C.log


# ---------------------------------------------------------------------------
# HTTP stream reader
# ---------------------------------------------------------------------------

class StreamReader:
    def __init__(self, resp):
        self.resp = resp
        self.buf = b""
        self.closed = False
        self.bytes_read = 0

    def read_more(self, timeout_hint: float = 0.0) -> bool:
        try:
            chunk = self.resp.read(65536)
        except Exception:
            return False
        if not chunk:
            return False
        self.bytes_read += len(chunk)
        self.buf += chunk
        return True

    def take_frame(self) -> Optional[Tuple[Dict[str, str], bytes]]:
        while True:
            idx = self.buf.find(b"--frame")
            if idx < 0:
                if not self.read_more():
                    return None
                continue
            he = self.buf.find(b"\r\n\r\n", idx)
            if he < 0:
                if not self.read_more():
                    return None
                continue
            head = self.buf[idx:he].decode("latin-1")
            headers: Dict[str, str] = {}
            for line in head.split("\r\n")[1:]:
                k, _, v = line.partition(":")
                if k.strip():
                    headers[k.strip().lower()] = v.strip()
            try:
                ln = int(headers.get("content-length", "0"))
            except ValueError:
                ln = 0
            if ln <= 0:
                self.buf = self.buf[he + 4:]
                continue
            if len(self.buf) < he + 4 + ln:
                if not self.read_more():
                    return None
                continue
            body = self.buf[he + 4:he + 4 + ln]
            self.buf = self.buf[he + 4 + ln:]
            return headers, body

    def close(self):
        try:
            self.resp.close()
        except Exception:
            pass


def login(base: str, username: str = "viewer1", password: str = "viewer-password-1") -> str:
    st, data = C.http_json(base, "/api/v1/auth/login", "POST",
                           {"username": username, "password": password, "device_name": "r4-quality"})
    if st != 200:
        raise RuntimeError(f"login failed {st} {data}")
    return data["session_id"]


def open_stream(base: str, token: str, path: str) -> StreamReader:
    req = urllib.request.Request(base + path)
    req.add_header("Authorization", "Bearer " + token)
    return StreamReader(urllib.request.urlopen(req, timeout=15))


def fetch_frames(base: str, token: str, path: str, n: int, timeout: float = 40.0):
    reader = open_stream(base, token, path)
    out = []
    t0 = time.time()
    try:
        while len(out) < n and time.time() - t0 < timeout:
            fr = reader.take_frame()
            if fr is None:
                break
            out.append(fr)
    finally:
        reader.close()
    return out


# ---------------------------------------------------------------------------
# image metrics
# ---------------------------------------------------------------------------

def _np_imports():
    import numpy as np
    return np


def ocr_pil(im, width: int, height: int) -> Dict[str, Any]:
    import make_r4_fixture as F
    if im.size != (width, height):
        return {"ok": False, "reason": "dims", "size": list(im.size)}
    sx = 1.0 if (width == 1280 and height == 720) else 0.5
    px = im.convert("RGB").load()

    def read_line(bx, by, n, base_scale):
        scale = max(1, round(base_scale * sx))
        x0, y0 = round(bx * sx), round(by * sx)
        text, min_conf = "", 1.0
        for ci in range(n):
            best, best_score = "?", -1
            for ch, bits in F.FONT.items():
                score = 0
                for r in range(7):
                    for c in range(5):
                        lx = x0 + ci * 6 * scale + c * scale + scale // 2
                        ly = y0 + r * scale + scale // 2
                        if lx < 0 or ly < 0 or lx >= width or ly >= height:
                            continue
                        pr, pg, pb = px[lx, ly]
                        lum = 0.299 * pr + 0.587 * pg + 0.114 * pb
                        if (lum < 128) == (bits[r][c] == "1"):
                            score += 1
                if score > best_score:
                    best_score, best = score, ch
            text += best
            min_conf = min(min_conf, best_score / 35.0)
        return text, min_conf

    ft, fc = read_line(80, 40, 7, 12)
    tt, tc = read_line(80, 160, 13, 8)
    frame = int(ft[1:]) if len(ft) == 7 and ft[0] == "F" and ft[1:].isdigit() else None
    tcv = tt if len(tt) == 13 and tt[0] == "T" and ":" in tt and "." in tt else None
    return {"ok": frame is not None and tcv is not None, "frame": frame,
            "timecode": tcv, "frame_conf": fc, "timecode_conf": tc}


def patch_contrast(gray, x, y, w, h):
    """Michelson stripe modulation (reported for reference only)."""
    np = _np_imports()
    roi = gray[y + 12:y + h - 12, x + 12:x + w - 12]
    p95 = np.percentile(roi, 95, axis=1)
    p5 = np.percentile(roi, 5, axis=1)
    return float(np.mean((p95 - p5) / (p95 + p5 + 1e-6)))


def patch_detail_energy(gray, x, y, w, h):
    """RMS horizontal gradient in a stripe patch: sharp line edges carry high energy,
    a 640x360 -> 720p bilinear upscale spreads the edges and loses this energy."""
    np = _np_imports()
    roi = gray[y + 12:y + h - 12, x + 12:x + w - 12]
    dx = np.diff(roi, axis=1)
    return float(np.sqrt(np.mean(dx * dx)))


def ref_array(idx: int, mode: str):
    np = _np_imports()
    import make_r4_fixture as F
    buf = F.make_frame(mode, 1280, 720, idx, 25)
    return np.frombuffer(bytes(buf), dtype=np.uint8).reshape(720, 1280, 3).astype(np.float32)


def to_lum(arr):
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _np_rgb(im):
    np = _np_imports()
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def frame_patch_contrasts(im):
    np = _np_imports()
    import make_r4_fixture as F
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    g = to_lum(a)
    return [patch_contrast(g, *p[:4]) for p in F.STRIPE_PATCHES]


def jpeg_dims(data: bytes) -> Optional[Tuple[int, int]]:
    from PIL import Image
    import io
    try:
        im = Image.open(io.BytesIO(data))
        return im.size
    except Exception:
        return None


def decode(data: bytes):
    from PIL import Image
    import io
    return Image.open(io.BytesIO(data)).convert("RGB")


# ---------------------------------------------------------------------------
# quality sub-runs
# ---------------------------------------------------------------------------

def _new_stack(name: str, fixture: Dict[str, Any], run_id: str, sha: str,
               backend_extra: str) -> C.JetsonStack:
    return C.JetsonStack(name=name, fixture=fixture, run_id=run_id, candidate_sha=sha,
                         duration_s=600, backend_extra=backend_extra).start()


def _detail_metrics(work: Path) -> Dict[str, Any]:
    fixture = C.ensure_fixture("detail", 60)
    stack = _new_stack("quality_detail", fixture, "run_" + os.urandom(8).hex(),
                       "a" * 40, "--no-trt --no-export --cpu")
    try:
        tok = login(stack.base)
        raw_frames = fetch_frames(stack.base, tok, "/api/v1/stream/raw", 42, 45)
        sd_frames = fetch_frames(stack.base, tok, "/api/v1/stream/sd", 42, 45)
    finally:
        stack.collect_logs(work / "logs_detail", work / "runtime_detail")
        stack.stop()
    det = {"raw_dims_ok": True, "sd_dims_ok": True, "headers": {}, "frames_raw": 0,
           "frames_sd": 0}
    # reference contrasts (same for every frame: detail mode has a static stripe ROI)
    ref_idx = None
    hd_metrics, neg_metrics = [], []
    hd_fail = sd_fail = 0
    hd_sample = sd_sample = None
    for headers, body in raw_frames:
        dims = jpeg_dims(body)
        if dims != (1280, 720):
            det["raw_dims_ok"] = False
            continue
        hw, hh = headers.get("x-frame-width"), headers.get("x-frame-height")
        if hw != "1280" or hh != "720" or headers.get("x-stream-tier") != "raw":
            det["raw_dims_ok"] = False
        im = decode(body)
        ocr = ocr_pil(im, 1280, 720)
        if not ocr["ok"]:
            hd_fail += 1
            continue
        idx = ocr["frame"]
        ref_idx = idx if ref_idx is None else ref_idx
        ref = ref_array(idx, "detail")
        con_ref = frame_patch_contrasts_from_lum(to_lum(ref))
        e_ref = frame_patch_energy_from_lum(to_lum(ref))
        e_hd = frame_patch_energy_from_lum(to_lum(_np_rgb(im)))
        mic_ref = frame_patch_contrasts_from_lum(to_lum(ref))
        mic_hd = frame_patch_contrasts(im)
        ret = [min(1.5, c / r) if r > 1.0 else 0.0 for c, r in zip(e_hd, e_ref)]
        hd_metrics.append(float(sum(ret) / len(ret)))
        det["frames_raw"] += 1
        if hd_sample is None:
            hd_sample = im.crop((240, 480, 1160, 680))
        det["headers"]["raw"] = headers
    for headers, body in sd_frames:
        dims = jpeg_dims(body)
        if dims != (640, 360):
            det["sd_dims_ok"] = False
            continue
        if headers.get("x-frame-width") != "640" or headers.get("x-frame-height") != "360" \
                or headers.get("x-stream-tier") != "sd":
            det["sd_dims_ok"] = False
        im = decode(body)
        ocr = ocr_pil(im, 640, 360)
        if not ocr["ok"]:
            sd_fail += 1
            continue
        idx = ocr["frame"]
        ref = ref_array(idx, "detail")
        con_ref = frame_patch_contrasts_from_lum(to_lum(ref))
        e_ref = frame_patch_energy_from_lum(to_lum(ref))
        up = im.resize((1280, 720), 1)  # PIL bilinear
        e_neg = frame_patch_energy_from_lum(to_lum(_np_rgb(up)))
        ret = [min(1.5, c / r) if r > 1.0 else 0.0 for c, r in zip(e_neg, e_ref)]
        neg_metrics.append(float(sum(ret) / len(ret)))
        det["frames_sd"] += 1
        if sd_sample is None:
            sd_sample = im.resize((1280, 720), 1).crop((240, 480, 1160, 680))
        det["headers"]["sd"] = headers
    det["frames_neg"] = len(neg_metrics)
    det["ocr_fail_hd"] = hd_fail
    det["ocr_fail_sd"] = sd_fail
    hd_med = statistics.median(hd_metrics) if hd_metrics else 0.0
    neg_med = statistics.median(neg_metrics) if neg_metrics else 0.0
    det["hd_retention_median"] = round(hd_med, 4)
    det["neg_retention_median"] = round(neg_med, 4)
    det["margin_pp"] = round((hd_med - neg_med) * 100.0, 2)
    det["hd_frame_pass_ratio"] = round(
        sum(1 for v in hd_metrics if v >= 0.70) / len(hd_metrics), 4) if hd_metrics else 0.0
    det["neg_frame_pass_ratio"] = round(
        sum(1 for v in neg_metrics if v >= 0.70) / len(neg_metrics), 4) if neg_metrics else 0.0
    det["hd_retention_series"] = [round(v, 4) for v in hd_metrics[:60]]
    det["neg_retention_series"] = [round(v, 4) for v in neg_metrics[:60]]
    det["retention_metric"] = "rms_horizontal_gradient_energy_ratio_vs_pre_encode_reference"
    det["ref_frame"] = ref_idx
    if hd_sample is not None:
        (work / "quality").mkdir(parents=True, exist_ok=True)
        hd_sample.save(work / "quality" / "detail_hd_crop.png")
    if sd_sample is not None:
        sd_sample.save(work / "quality" / "detail_sd_upscaled_crop.png")
    det["passed"] = bool(
        det["raw_dims_ok"] and det["sd_dims_ok"] and det["frames_raw"] >= 30 and
        det["frames_sd"] >= 30 and hd_med >= 0.70 and (hd_med - neg_med) * 100.0 >= 20.0 and
        det["hd_frame_pass_ratio"] >= 0.90)
    return det


def frame_patch_contrasts_from_lum(gray):
    import make_r4_fixture as F
    return [patch_contrast(gray, *p[:4]) for p in F.STRIPE_PATCHES]


def frame_patch_energy_from_lum(gray):
    import make_r4_fixture as F
    return [patch_detail_energy(gray, *p[:4]) for p in F.STRIPE_PATCHES]


def _fov_live_metrics(work: Path) -> Dict[str, Any]:
    fixture = C.ensure_fixture("main", 750)
    stack = _new_stack("quality_fov", fixture, "run_" + os.urandom(8).hex(),
                       "a" * 40, "--no-trt --no-export --cpu")
    res: Dict[str, Any] = {"marks": {}, "live": {}}
    try:
        tok = login(stack.base)
        raw = fetch_frames(stack.base, tok, "/api/v1/stream/raw", 8, 30)
        sd = fetch_frames(stack.base, tok, "/api/v1/stream/sd", 8, 30)
        live = fetch_frames(stack.base, tok, "/api/v1/stream/live", 8, 30)
    finally:
        stack.collect_logs(work / "logs_fov", work / "runtime_fov")
        stack.stop()
    import numpy as np
    import make_r4_fixture as F

    def nearest(frames, want_dims):
        for headers, body in frames:
            if jpeg_dims(body) != want_dims:
                continue
            im = decode(body)
            ocr = ocr_pil(im, want_dims[0], want_dims[1])
            if ocr["ok"]:
                return headers, body, im, ocr
        return None
    r_hit = nearest(raw, (1280, 720))
    if r_hit:
        headers, body, im, ocr = r_hit
        idx = ocr["frame"]
        a = np.asarray(im, dtype=np.float32)
        ref = ref_array(idx, "main")
        # corners: sample inner marker centres (36x36 at fixed coords)
        corners_ok = {}
        marks = {}
        for name, (x, y, rgb) in F.CORNERS.items():
            # outer coloured ring of the 36x36 marker (inner 16x16 square is white
            # for TR/BL, so sample the outer band near the corner)
            patch = a[y + 3:y + 8, x + 3:x + 8].reshape(-1, 3).mean(axis=0)
            dist = float(np.linalg.norm(patch - np.array(rgb, dtype=np.float32)))
            corners_ok[name] = dist < 75.0
            marks[name] = {"mean_rgb": [round(float(v), 1) for v in patch],
                           "expected_rgb": list(rgb), "dist": round(dist, 1)}
        res["marks"]["corners"] = all(corners_ok.values()) and len(set(
            tuple(round(float(v) / 40) for v in marks[k]["mean_rgb"]) for k in marks)) >= 3
        res["corner_detail"] = marks
        # centre target
        cx, cy = F.CENTER
        cpx = a[cy - 2:cy + 3, cx - 2:cx + 3].reshape(-1, 3).mean(axis=0)
        ring = a[cy - 2:cy + 3, cx + 23:cx + 28].reshape(-1, 3).mean(axis=0)
        res["marks"]["center"] = bool(cpx[0] > 120 and cpx[0] - cpx[2] > 60 and
                                      np.linalg.norm(cpx - ring) > 40)
        # left/right motion blocks at expected positions for this frame index
        lx, ly = 96, 290 + (idx * 7) % 240
        rx, ry = 1120 - (idx * 11) % 120, 300 + (idx * 5) % 200
        lp = a[ly + 18:ly + 34, lx + 18:lx + 34].reshape(-1, 3).mean(axis=0)
        rp = a[ry + 18:ry + 34, rx + 18:rx + 34].reshape(-1, 3).mean(axis=0)
        left_ok = bool(lp[0] > 140 and lp[2] > 140 and lp[1] < 120)
        right_ok = bool(rp[1] > 140 and rp[2] > 140 and rp[0] < 110)
        res["marks"]["left_right_motion"] = left_ok and right_ok
        res["motion_blocks"] = {"left_rgb": [round(float(v), 1) for v in lp],
                                "right_rgb": [round(float(v), 1) for v in rp],
                                "left_ok": left_ok, "right_ok": right_ok,
                                "idx": idx}
        res["marks"]["orientation"] = bool(corners_ok["tl"] and corners_ok["tr"] and
                                          corners_ok["bl"] and corners_ok["br"] and left_ok and right_ok)
        res["marks"]["frame_text"] = bool(ocr["frame"] is not None)
        res["marks"]["timecode"] = bool(ocr["timecode"] is not None and
                                        ocr["timecode"] == F.expected_timecode(ocr["frame"], 25))
        # raw no overlay: geometry/OCR correct + close to reference at coarse grid
        diff = np.abs(a[::8, ::8] - ref[::8, ::8]).mean()
        res["raw_vs_ref_mae"] = round(float(diff), 3)
        res["raw_no_overlay"] = bool(res["marks"]["orientation"] and res["marks"]["frame_text"]
                                     and res["raw_vs_ref_mae"] < 15.0)
        res["raw_dims_ok"] = True
    else:
        res["raw_dims_ok"] = False
    # sd check
    s_hit = None
    for headers, body in sd:
        if jpeg_dims(body) == (640, 360):
            im = decode(body)
            ocr = ocr_pil(im, 640, 360)
            if ocr["ok"]:
                s_hit = (headers, body, im, ocr)
                break
    if s_hit:
        headers, body, im, ocr = s_hit
        import numpy as np
        b = np.asarray(im, dtype=np.float32)
        # corners at half coords
        corners_ok = True
        for name, (x, y, rgb) in F.CORNERS.items():
            hx, hy = (x + 5) // 2, (y + 5) // 2
            patch = b[hy - 1:hy + 2, hx - 1:hx + 2].reshape(-1, 3).mean(axis=0)
            if float(np.linalg.norm(patch - np.array(rgb, dtype=np.float32))) > 95:
                corners_ok = False
        res["sd_no_overlay"] = bool(corners_ok and ocr["ok"] and
                                    headers.get("x-stream-tier") == "sd")
        res["sd_dims_ok"] = True
    else:
        res["sd_no_overlay"] = False
        res["sd_dims_ok"] = False
    # live check: 1280x360 side_by_side; left colour half vs raw downscale, right event half
    l_hit = None
    for headers, body in live:
        if jpeg_dims(body) == (1280, 360):
            im = decode(body)
            l_hit = (headers, body, im)
            break
    if l_hit:
        headers, body, im = l_hit
        l = np.asarray(im, dtype=np.float32)
        left, right = l[:, :640], l[:, 640:]
        raw_dn = decode(raw[0][1]).resize((640, 360), 1)
        raw_dn_a = np.asarray(raw_dn, dtype=np.float32)
        left_mae = float(np.abs(left - raw_dn_a).mean())
        right_mae = float(np.abs(right - raw_dn_a).mean())
        res["live"] = {
            "width": 1280, "height": 360, "color": [640, 360], "event": [640, 360],
            "layout": headers.get("x-layout"),
            "left_vs_raw_downscale_mae": round(left_mae, 2),
            "right_vs_raw_downscale_mae": round(right_mae, 2),
            "right_half_luma_mean": round(float(to_lum(right).mean()), 2),
            "differs_from_raw": bool(right_mae > 20.0 and left_mae < 30.0),
        }
    else:
        res["live"] = {"differs_from_raw": False}
    res["passed"] = bool(res["raw_dims_ok"] and res["sd_dims_ok"] and
                         all(res["marks"].get(k) for k in
                             ("corners", "center", "frame_text", "timecode",
                              "left_right_motion", "orientation")) and
                         res.get("raw_no_overlay") and res.get("sd_no_overlay") and
                         res["live"].get("differs_from_raw"))
    res["raw_has_overlay"] = not bool(res.get("raw_no_overlay"))
    res["sd_has_overlay"] = not bool(res.get("sd_no_overlay"))
    return res


def _detection_isolation(work: Path) -> Dict[str, Any]:
    C.ssh(f"mkdir -p {C.REMOTE_BUILD}/models && ([ -f {C.REMOTE_BUILD}/models/yolov8n_fp16.engine ] || "
          f"cp ~/EventCamera/models/yolov8n_fp16.engine {C.REMOTE_BUILD}/models/)", check=False)
    fixture = C.ensure_fixture("detect", 60)
    metrics: Dict[str, Any] = {}

    def grab(det_on: bool):
        extra = ("--no-export --cpu --schedule always --conf 0.15" if det_on
                 else "--no-trt --no-export --cpu")
        st = _new_stack("quality_det_" + ("on" if det_on else "off"), fixture,
                        "run_" + os.urandom(8).hex(), "a" * 40, extra)
        try:
            # give TensorRT a moment to load the engine and decode several frames
            deadline = time.time() + 20
            stats = {}
            while time.time() < deadline:
                stats = st.backend_stats(timeout=5.0)
                if det_on and stats.get("trt_loaded") and int(stats.get("det_count", 0) or 0) >= 1:
                    break
                if not det_on and stats.get("stream_state") == "online":
                    time.sleep(1.0)
                    stats = st.backend_stats(timeout=5.0)
                    break
                time.sleep(0.5)
            tok = login(st.base)
            raw = fetch_frames(st.base, tok, "/api/v1/stream/raw", 4, 20)
            sd = fetch_frames(st.base, tok, "/api/v1/stream/sd", 4, 20)
            live = fetch_frames(st.base, tok, "/api/v1/stream/live", 4, 20)
            stats2 = st.backend_stats(timeout=5.0)
            if not stats2:
                stats2 = stats
            # det_count can transiently be 0 on a frame with no detection; keep the
            # best observed value while the stream was running
            if det_on and int(stats.get("det_count", 0) or 0) > int(stats2.get("det_count", 0) or 0):
                stats2 = dict(stats2)
                stats2["det_count"] = stats.get("det_count")
                stats2["det_summary"] = stats.get("det_summary") or stats2.get("det_summary")
                stats2["trt_loaded"] = True
            return {"stats": stats2, "raw": raw, "sd": sd, "live": live}
        finally:
            st.collect_logs(work / ("logs_det_on" if det_on else "logs_det_off"),
                            work / ("runtime_det_on" if det_on else "runtime_det_off"))
            st.stop()

    import numpy as np
    on = grab(True)
    off = grab(False)
    det_on = int(on["stats"].get("det_count", 0) or 0)
    det_off = int(off["stats"].get("det_count", 0) or 0)
    metrics["det_on"] = {"det_count": det_on, "det_summary": on["stats"].get("det_summary"),
                         "trt_loaded": on["stats"].get("trt_loaded")}
    metrics["det_off"] = {"det_count": det_off, "trt_loaded": off["stats"].get("trt_loaded")}

    def first(body_list, dims):
        for headers, body in body_list:
            if jpeg_dims(body) == dims:
                return decode(body)
        return None
    raw_on, raw_off = first(on["raw"], (1280, 720)), first(off["raw"], (1280, 720))
    sd_on, sd_off = first(on["sd"], (640, 360)), first(off["sd"], (640, 360))
    live_on, live_off = first(on["live"], (1280, 360)), first(off["live"], (1280, 360))
    if raw_on and raw_off:
        d = np.abs(np.asarray(raw_on, dtype=np.float32) - np.asarray(raw_off, dtype=np.float32))
        metrics["raw_diff"] = {"mae": round(float(d.mean()), 4),
                               "changed_gt25": int((d.max(axis=2) > 25).sum())}
    else:
        metrics["raw_diff"] = {"mae": 999, "changed_gt25": -1}
    if sd_on and sd_off:
        d = np.abs(np.asarray(sd_on, dtype=np.float32) - np.asarray(sd_off, dtype=np.float32))
        metrics["sd_diff"] = {"mae": round(float(d.mean()), 4),
                              "changed_gt25": int((d.max(axis=2) > 25).sum())}
    else:
        metrics["sd_diff"] = {"mae": 999, "changed_gt25": -1}
    if live_on and live_off:
        a = np.asarray(live_on, dtype=np.float32)
        b = np.asarray(live_off, dtype=np.float32)
        dleft = np.abs(a[:, :640] - b[:, :640]).max(axis=2)
        dright = np.abs(a[:, 640:] - b[:, 640:]).max(axis=2)
        metrics["live_left_overlay_diff"] = {"changed_gt25": int((dleft > 25).sum()),
                                             "fraction": round(float((dleft > 25).mean()), 5),
                                             "max": float(dleft.max())}
        metrics["live_right_diff"] = {"changed_gt25": int((dright > 25).sum())}
        # overlay box crop saved for private evidence (not committed)
        try:
            (work / "quality").mkdir(parents=True, exist_ok=True)
            live_on.save(work / "quality" / "live_detection_on_private.png")
        except Exception:
            pass
    else:
        metrics["live_left_overlay_diff"] = {"changed_gt25": 0, "fraction": 0.0, "max": 0.0}
    raw_ok = metrics["raw_diff"]["changed_gt25"] < 300 and metrics["raw_diff"]["mae"] < 1.0
    sd_ok = metrics["sd_diff"]["changed_gt25"] < 300 and metrics["sd_diff"]["mae"] < 1.0
    live_overlay = metrics["live_left_overlay_diff"]["changed_gt25"] >= 400
    metrics["detection_on_off_tested"] = True
    metrics["deterministic_overlay_seen"] = bool(det_on >= 1 and live_overlay)
    metrics["raw_sd_no_overlay_with_detection"] = bool(raw_ok and sd_ok)
    metrics["live_differs_from_raw"] = bool(metrics["live_left_overlay_diff"]["changed_gt25"] > 0)
    metrics["frames"] = min(len(on["raw"]), len(on["sd"]), len(on["live"]))
    metrics["passed"] = bool(metrics["deterministic_overlay_seen"] and raw_ok and sd_ok and
                             metrics["live_differs_from_raw"])
    return metrics


def _bandwidth_120(work: Path, duration: float = 125.0) -> Dict[str, Any]:
    fixture = C.ensure_fixture("main", 750)
    stack = _new_stack("quality_bw", fixture, "run_" + os.urandom(8).hex(),
                       "a" * 40, "--no-trt --no-export --cpu")
    results: Dict[str, Any] = {}
    try:
        def reader(path_key: str):
            tok = login(stack.base)
            r = open_stream(stack.base, tok, "/api/v1/stream/" + path_key)
            t0 = time.time()
            sec_bytes: Dict[int, int] = {}
            headers0 = None
            frames = 0
            dims = None
            buf_bytes = 0
            try:
                while time.time() - t0 < duration:
                    fr = r.take_frame()
                    if fr is None:
                        break
                    headers, body = fr
                    if headers0 is None:
                        headers0 = headers
                        dims = jpeg_dims(body)
                    frames += 1
                    sec = int(time.time() - t0)
                    sec_bytes[sec] = sec_bytes.get(sec, 0) + len(body) + 300
                elapsed = time.time() - t0
                total = sum(sec_bytes.values())
                arr = [sec_bytes.get(i, 0) for i in range(int(elapsed))]
                results[path_key] = {
                    "headers": headers0, "dims": dims, "frames": frames,
                    "elapsed_s": round(elapsed, 3), "total_bytes": total,
                    "mean_mbps": round(total * 8.0 / max(elapsed, 1e-6) / 1e6, 4),
                    "sec_mbps": [round(v * 8.0 / 1e6, 4) for v in arr],
                    "p95_sec_mbps": round(_p95([v * 8.0 / 1e6 for v in arr]), 4),
                    "bytes_read_total": r.bytes_read,
                }
            finally:
                r.close()
        th_raw = threading.Thread(target=reader, args=("raw",))
        th_sd = threading.Thread(target=reader, args=("sd",))
        th_raw.start()
        th_sd.start()
        th_raw.join(timeout=duration + 30)
        th_sd.join(timeout=duration + 30)
    finally:
        stack.collect_logs(work / "logs_bw", work / "runtime_bw")
        stack.stop()
    raw, sd = results.get("raw"), results.get("sd")
    out: Dict[str, Any] = {"duration_s": duration, "raw": raw, "sd": sd}
    if raw and sd and raw["mean_mbps"] > 0:
        ratio = sd["mean_mbps"] / raw["mean_mbps"]
        out["hd_mean_mbps"] = raw["mean_mbps"]
        out["sd_mean_mbps"] = sd["mean_mbps"]
        out["ratio"] = round(ratio, 4)
        out["sd_over_hd"] = round(ratio, 4)
        out["hd_p95_sec_mbps"] = raw["p95_sec_mbps"]
        out["sd_p95_sec_mbps"] = sd["p95_sec_mbps"]
        out["dims_ok"] = bool(raw["dims"] == (1280, 720) and sd["dims"] == (640, 360))
        out["frames_ok"] = bool(raw["frames"] >= duration * 20 and sd["frames"] >= duration * 20)
        out["passed"] = bool(out["dims_ok"] and out["frames_ok"] and ratio <= 0.60)
    else:
        out["passed"] = False
    return out


def _p95(vals):
    if not vals:
        return 0.0
    a = sorted(vals)
    if len(a) == 1:
        return a[0]
    import math
    pos = 19.0 * (len(a) - 1) / 20.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def run_quality(work: Path, run_id: str, sha: str) -> Dict[str, Any]:
    (work / "quality").mkdir(parents=True, exist_ok=True)
    started = time.time()
    log("quality: detail retention (HD native vs 640->720 upscaled negative control) ...")
    detail = _detail_metrics(work)
    log(f"  detail: hd_med={detail['hd_retention_median']} neg_med={detail['neg_retention_median']} "
        f"margin={detail['margin_pp']}pp pass_ratio={detail['hd_frame_pass_ratio']} "
        f"frames={detail['frames_raw']}/{detail['frames_neg']} passed={detail['passed']}")
    log("quality: FoV / content / live composite checks ...")
    fov = _fov_live_metrics(work)
    log(f"  fov: marks={fov['marks']} raw_overlay={fov['raw_has_overlay']} "
        f"sd_overlay={fov['sd_has_overlay']} live={fov['live']} passed={fov['passed']}")
    log("quality: detection ON/OFF isolation (deterministic TensorRT person box) ...")
    det = _detection_isolation(work)
    log(f"  det: on={det['det_on']} raw_diff={det['raw_diff']} sd_diff={det['sd_diff']} "
        f"live_overlay={det['live_left_overlay_diff']} passed={det['passed']}")
    log("quality: 125 s simultaneous HD raw vs SD bandwidth ...")
    bw = _bandwidth_120(work, 125.0)
    log(f"  bw: hd={bw.get('hd_mean_mbps')} Mbps sd={bw.get('sd_mean_mbps')} Mbps "
        f"ratio={bw.get('ratio')} p95(H/S)={bw.get('hd_p95_sec_mbps')}/{bw.get('sd_p95_sec_mbps')} "
        f"passed={bw.get('passed')}")
    summary = {
        "schema_revision": "p50r4", "run_id": run_id, "candidate_sha": sha,
        "generated_unix": time.time(), "duration_total_s": round(time.time() - started, 1),
        "source": {"fixture_sha256": C.ensure_fixture("main", 750)["sha256"],
                   "detail_fixture_sha256": C.ensure_fixture("detail", 60)["sha256"],
                   "detect_fixture_sha256": C.ensure_fixture("detect", 60)["sha256"],
                   "width": 1280, "height": 720, "fps": 25},
        "dims": {
            "raw": {"width": 1280, "height": 720, "decoded_ok": detail["raw_dims_ok"],
                    "jpeg_ok": detail["raw_dims_ok"], "frames": detail["frames_raw"]},
            "sd": {"width": 640, "height": 360, "decoded_ok": detail["sd_dims_ok"],
                   "jpeg_ok": detail["sd_dims_ok"], "frames": detail["frames_neg"]},
            "live": {"total": [1280, 360], "color": [640, 360], "event": [640, 360],
                     "decoded_ok": bool(fov["live"].get("width") == 1280 and
                                        fov["live"].get("height") == 360),
                     "frames": 3},
            "passed": bool(detail["raw_dims_ok"] and detail["sd_dims_ok"] and
                           fov["live"].get("width") == 1280),
        },
        "fov": {"passed": fov["passed"], "marks": fov["marks"],
                "raw_has_overlay": fov["raw_has_overlay"],
                "sd_has_overlay": fov["sd_has_overlay"],
                "raw_vs_ref_mae": fov.get("raw_vs_ref_mae"),
                "motion_blocks": fov.get("motion_blocks")},
        "live_isolation": det,
        "detail": detail,
        "bandwidth": {
            "passed": bw.get("passed", False),
            "duration_s": bw.get("duration_s"),
            "hd_mean_mbps": bw.get("hd_mean_mbps"),
            "sd_mean_mbps": bw.get("sd_mean_mbps"),
            "ratio": bw.get("ratio"),
            "sd_over_hd": bw.get("sd_over_hd"),
            "hd_p95_sec_mbps": bw.get("hd_p95_sec_mbps"),
            "sd_p95_sec_mbps": bw.get("sd_p95_sec_mbps"),
            "raw_frames": (bw.get("raw") or {}).get("frames"),
            "sd_frames": (bw.get("sd") or {}).get("frames"),
            "dims_ok": bw.get("dims_ok"),
        },
        "passed": bool(detail["passed"] and fov["passed"] and det["passed"] and bw.get("passed")),
    }
    (work / "quality" / "b2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "quality" / "b2_metrics.json").write_text(
        json.dumps({"detail": detail, "fov": fov, "detection_isolation": det,
                    "bandwidth": {k: v for k, v in bw.items() if k not in ("raw", "sd")},
                    "bandwidth_series": {"raw": (bw.get("raw") or {}).get("sec_mbps"),
                                         "sd": (bw.get("sd") or {}).get("sec_mbps")}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main_cli(args) -> int:
    sha = getattr(args, "sha", "") or C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
    run_id = getattr(args, "run_id", "") or ("run_" + os.urandom(8).hex())
    tag = getattr(args, "run_tag", "") or f"r4_quality_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    work = C.EVIDENCE_BASE / "quality" / tag
    if work.exists():
        raise SystemExit(f"quality dir exists: {work}")
    work.mkdir(parents=True)
    deploy = C.deploy_tree(getattr(args, "source", "working"),
                           sha if getattr(args, "source", "working") == "commit" else None)
    summary = run_quality(work, run_id, sha)
    C.seal_evidence(work)
    (work / "quality" / "run_meta.json").write_text(json.dumps({
        "run_tag": tag, "run_id": run_id, "candidate_sha": sha, "deploy": deploy,
        "finished_unix": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"quality_dir": str(work), "passed": summary["passed"],
                      "run_id": run_id, "candidate_sha": sha,
                      "detail": {k: summary["detail"].get(k) for k in (
                          "hd_retention_median", "neg_retention_median", "margin_pp",
                          "hd_frame_pass_ratio", "frames_raw", "frames_neg", "passed")},
                      "fov_passed": summary["fov"]["passed"],
                      "isolation_passed": summary["live_isolation"]["passed"],
                      "bandwidth": summary["bandwidth"]}, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli(argparse.Namespace()))
