"""Synthetic valid R4 watch evidence builder for verifier tests.

This is test-only synthetic data (never a measured result). It produces the
same file layout as the real R4 harness so the main and independent verifiers
and every negative counterexample can be exercised deterministically.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import struct
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evtest import watch_r4_spec as S

RUN_ID = "run_0123456789abcdef"
SHA = "8f714843ad08079a04529a499a04288464d3fb7a"
CLOCK_ID = "gwc_0123456789abcdef"
BASE_UNIX = 1797600000
FIXTURE_FRAMES = 750
FPS = 25
OFFSET_MS = -9000.0
CONNS = {
    "T01": "con_aaaaaaaaaaaaaaaa",
    "T02": "con_bbbbbbbbbbbbbbbb",
    "T03": "con_cccccccccccccccc",
}


def solid_png(width: int, height: int, rgb=(30, 60, 90)) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack("!I", len(data)) + tag + data +
                struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def seal_dir(root: Path):
    entries = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.name == "input_manifest.json":
            continue
        rel = fp.relative_to(root).as_posix()
        entries.append({"path": rel, "sha256": file_sha256(fp), "bytes": fp.stat().st_size})
    (root / "input_manifest.json").write_text(json.dumps({
        "schema_revision": "p50r4-inputs", "files": entries}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def reseal(root: Path):
    seal_dir(Path(root))


def write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def rewrite_jsonl(path: Path, fn: Callable[[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]):
    rows = read_jsonl(path)
    out = fn(rows)
    if out is not None:
        rows = out
    write_jsonl(path, rows)


def _gws(t: float) -> float:
    return BASE_UNIX + t


def build_r4_fixture(root: str, *, duration_s: float = 1805.0,
                     scenario: str = "simulated",
                     hd_bytes_per_sec: int = 625000,
                     sd_bytes_per_sec: int = 300000,
                     latency_ms: float = 10.5,
                     latency_error_ms: float = 4.1,
                     write_quality: bool = True) -> Path:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    dur = int(duration_s)
    terms = {p["terminal_id"]: p for p in S.TERMINAL_PLAN}

    # ----- run manifest -----
    manifest = {
        "schema_revision": S.R4_SCHEMA, "mode": S.R4_MODE, "run_id": RUN_ID,
        "candidate_sha": SHA, "scenario": scenario, "gateway_clock_id": CLOCK_ID,
        "started_unix": BASE_UNIX - 10.0, "planned_duration_s": duration_s,
        "input": {"source_kind": "rtsp_mock_h264", "width": 1280, "height": 720,
                  "fps": FPS, "fixture_sha256": "f" * 64,
                  "fixture_frames": FIXTURE_FRAMES, "simulated": scenario != "real"},
        "terminals": [dict(t) for t in S.TERMINAL_PLAN],
        "plan": {"version": S.PLAN_VERSION, "probe_interval_s": 2.0,
                 "capture_per_segment_min": 1, "segments": 6},
        "thresholds": copy.deepcopy(S.THRESHOLDS),
    }
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ----- gateway logs -----
    access = [
        {"ts_unix": BASE_UNIX - 5.0, "event": "access", "method": "POST",
         "path": "/api/v1/auth/login", "status": 200, "role": "viewer"},
        {"ts_unix": BASE_UNIX - 4.9, "event": "access", "method": "GET",
         "path": "/", "status": 200, "role": "viewer"},
        {"ts_unix": BASE_UNIX - 4.8, "event": "access", "method": "GET",
         "path": "/static/player.js", "status": 200, "role": "viewer"},
    ]
    cs_rows = []
    for tid, pl in terms.items():
        access.append({"ts_unix": BASE_UNIX - 4.5, "event": "access", "method": "GET",
                       "path": "/api/v1/stream/" + pl["tier"], "status": 200, "role": "viewer"})
        cs_rows.append({
            "event": "stream_open", "schema_revision": "p50r2", "run_id": RUN_ID,
            "candidate_sha": SHA, "scenario": scenario, "gateway_clock_id": CLOCK_ID,
            "terminal_id": "", "connection_id": CONNS[tid], "device_id": "dev_" + tid.lower() * 8,
            "username": "viewer1", "role": "viewer", "client_kind": pl["client_kind"],
            "tier": pl["tier"], "path": "/api/v1/stream/" + pl["tier"],
            "connect_mono": 100.0,
        })
        cs_rows.append({"event": "proxy_stream_closed", "connection_id": CONNS[tid],
                        "tier": pl["tier"], "reason": "closed"})
    write_jsonl(root / "logs" / "access.jsonl", access)
    write_jsonl(root / "logs" / "client_sessions.jsonl", cs_rows)
    write_jsonl(root / "logs" / "health.jsonl", [{"event": "health", "stream_state": "online"}])

    # ----- per terminal browser files -----
    caps_index: List[Dict[str, Any]] = []
    for tid, pl in terms.items():
        tier = pl["tier"]
        w, h = pl["expected_width"], pl["expected_height"]
        layout = S.TIER_LAYOUT_PREFIX[tier] + (
            "source=1280x720" if tier == "raw" else "source=1280x720;out=640x360")
        bytes_per_sec = hd_bytes_per_sec if tier == "raw" else sd_bytes_per_sec

        def frame_of(seq: int) -> int:
            return (seq - 1) % FIXTURE_FRAMES

        # buckets: every second, 25 valid draws each
        buckets = []
        for k in range(dur):
            gw = BASE_UNIX + k
            seq0 = 1 + 25 * k
            first_seq, last_seq = seq0, seq0 + 24
            buckets.append({
                "event": "watch_bucket", "run_id": RUN_ID, "candidate_sha": SHA,
                "terminal_id": tid, "gw_unix": gw, "connection_id": CONNS[tid],
                "tier": tier, "expected_tier": tier, "visible": True,
                "received_frames": 25, "decoded_frames": 25, "valid_frames": 25,
                "distinct_frames": 25, "rendered_callbacks": 25,
                "recv_bytes": bytes_per_sec,
                "decode_errors": 0, "dimension_mismatches": 0, "header_mismatches": 0,
                "first_seq": first_seq, "last_seq": last_seq,
                "max_draw_gap_ms": 55.0,
                "first_draw_gw_unix": gw + 0.01, "last_draw_gw_unix": gw + 0.985,
                "decoded_width": w, "decoded_height": h, "header_width": w,
                "header_height": h, "canvas_width": w, "canvas_height": h,
                "layout": layout, "stream_tier": tier,
            })
        write_jsonl(root / "browser" / "raw" / f"{tid}_buckets.jsonl", buckets)

        # probes every 2 s
        probes = []
        t = 0.5
        pi = 0
        while t < dur:
            gw = _gws(t)
            seq = 1 + int(FPS * t)
            frame = frame_of(seq)
            probes.append({
                "event": "watch_probe", "schema_revision": S.R4_SCHEMA,
                "run_id": RUN_ID, "candidate_sha": SHA, "terminal_id": tid,
                "probe_index": pi, "wall_unix": gw - OFFSET_MS / 1000.0,
                "gw_unix": gw, "url_path": "/", "page": "watch.html",
                "visibility": "visible", "ok": True, "error": None,
                "tier_selected": tier, "tier_active": tier, "expected_tier": tier,
                "connection_id": CONNS[tid],
                "decoded_width": w, "decoded_height": h,
                "canvas_width": w, "canvas_height": h,
                "header_width": w, "header_height": h,
                "layout": layout, "stream_tier_header": tier,
                "received_frames": seq, "decoded_frames": seq,
                "displayed_frames": seq, "render_callbacks": seq,
                "decode_errors": 0, "dimension_mismatches": 0, "header_mismatches": 0,
                "last_source_seq": seq, "frame_fresh": True,
                "stall_count": 0, "stall_ms": 0,
                "overlay_visible": False, "loading_visible": False,
                "live_badge": "实时", "first_display_latency_ms": 45.0,
                "clock": {"ok": True, "offset_ms": OFFSET_MS, "error_ms": 4.0,
                          "rtt_ms": 2.0, "updated_unix": gw - OFFSET_MS / 1000.0 - 5.0,
                          "drift_rate_ms_per_s": 0.1},
                "ocr": {"ok": True, "w": w, "h": h, "frame": frame,
                        "frame_text": "F%06d" % frame,
                        "timecode": S.expected_timecode(frame, FPS),
                        "timecode_text": S.expected_timecode(frame, FPS),
                        "frame_conf": 0.99, "timecode_conf": 0.99},
            })
            pi += 1
            t += 2.0
        write_jsonl(root / "browser" / "raw" / f"{tid}_probes.jsonl", probes)

        # heartbeats every 1 s
        hbs = []
        for k in range(dur):
            gw = _gws(k + 0.5)
            hbs.append({
                "event": "watch_heartbeat", "run_id": RUN_ID, "candidate_sha": SHA,
                "terminal_id": tid, "gw_unix": gw, "visible": True,
                "frame_fresh": True, "connection_id": CONNS[tid], "tier": tier,
                "displayed_frames": 25 * (k + 1), "render_callbacks": 25 * (k + 1),
                "stall_count": 0, "stall_ms": 0,
            })
        write_jsonl(root / "browser" / "raw" / f"{tid}_heartbeats.jsonl", hbs)

        # samples every 20 s: calibrated publish->draw latency
        samples = []
        t0 = 10.0
        idx = 0
        p2d = lat_ms = None
        while t0 + 1.0 < dur:
            gw = _gws(t0)
            client_draw = gw - OFFSET_MS / 1000.0
            seq = 1 + int(FPS * t0)
            lat = latency_ms + (idx % 5) * 0.2
            err = latency_error_ms
            pub = gw - lat / 1000.0
            rec = {
                "event": "watch_latency_sample", "client_seq": idx + 1,
                "sample_index": idx + 1, "run_id": RUN_ID, "candidate_sha": SHA,
                "terminal_id": tid, "expected_tier": tier, "tier_selected": tier,
                "connection_id": CONNS[tid], "source_frame_seq": seq,
                "source_publish_unix": pub, "source_gateway_draw_unix": gw,
                "source_gateway_recv_unix": gw - 0.003,
                "source_gateway_raf_unix": gw + 0.002,
                "recv_mono_ms": 1000.0 + idx * 10, "decode_done_mono_ms": 1001.0 + idx * 10,
                "draw_mono_ms": 1003.0 + idx * 10, "raf_mono_ms": 1005.0 + idx * 10,
                "recv_unix": client_draw - 0.003, "decode_done_unix": client_draw - 0.001,
                "draw_unix": client_draw, "raf_unix": client_draw + 0.002,
                "publish_to_recv_ms": lat - 3.0, "publish_to_decode_ms": lat - 1.0,
                "publish_to_draw_ms": lat, "publish_to_raf_ms": lat + 2.0,
                "draw_to_raf_ms": 2.0, "e2e_latency_ms": lat,
                "e2e_basis": "calibrated_clock", "e2e_error_ms": err,
                "clock_offset_ms": OFFSET_MS, "clock_error_ms": err,
                "clock_rtt_ms": 2.0,
                "clock_updated_unix": client_draw - 1.0,
                "clock_drift_ms_per_s": 0.1, "clock_age_ms": 1000.0,
                "decoded_width": w, "decoded_height": h, "header_width": w,
                "header_height": h, "canvas_width": w, "canvas_height": h,
                "stream_tier": tier, "layout": layout, "visible": True,
                "frame_fresh": True, "measurement_basis": "calibrated_clock",
                "capture_kind": "automatic_browser",
            }
            samples.append(rec)
            idx += 1
            t0 += 20.0
        write_jsonl(root / "browser" / "raw" / f"{tid}_samples.jsonl", samples)
        write_jsonl(root / "browser" / "raw" / f"{tid}_clock.jsonl", [
            {"event": "watch_clock", "run_id": RUN_ID, "candidate_sha": SHA,
             "terminal_id": tid, "t_unix": BASE_UNIX - 5.0, "offset_ms": OFFSET_MS,
             "rtt_ms": 2.0, "error_ms": 4.0, "drift_rate_ms_per_s": 0.1}])

        # captures: 1 PNG per segment
        png_bytes = solid_png(w, h)
        for seg in range(6):
            gt = BASE_UNIX + (seg + 0.5) * dur / 6.0
            seq = 1 + int(FPS * (gt - BASE_UNIX))
            frame = frame_of(seq)
            rel = f"browser/captures/{tid}/seg{seg}_{seq}.png"
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(png_bytes)
            caps_index.append({
                "terminal_id": tid, "segment": seg, "gw_unix": gt,
                "source_frame_seq": seq, "png": rel,
                "sha256": hashlib.sha256(png_bytes).hexdigest(),
                "width": w, "height": h, "ocr_frame": frame,
                "timecode": S.expected_timecode(frame, FPS),
                "capture_basis": "identity_only", "ocr_agree": True, "ocr_py_frame": frame, "tier": tier, "layout": layout,
                "captured_unix": gt - OFFSET_MS / 1000.0,
            })
    (root / "browser" / "captures").mkdir(parents=True, exist_ok=True)
    (root / "browser" / "captures" / "captures_index.json").write_text(json.dumps({
        "schema_revision": S.R4_SCHEMA, "run_id": RUN_ID, "candidate_sha": SHA,
        "captures": caps_index}, ensure_ascii=False, indent=1), encoding="utf-8")

    # ----- browser summary -----
    sterms = {}
    for tid, pl in terms.items():
        sterms[tid] = {
            "role": pl["role"], "client_kind": pl["client_kind"],
            "network_kind": pl["network_kind"], "tier": pl["tier"],
            "expected_width": pl["expected_width"], "expected_height": pl["expected_height"],
            "viewport": {"T01": {"width": 1366, "height": 768},
                         "T02": {"width": 1440, "height": 900},
                         "T03": {"width": 390, "height": 844}}[tid],
            "user_agent": "desktop Chrome" if tid != "T03" else "iPhone Safari",
            "connection_id": CONNS[tid], "connection_ids": [CONNS[tid]],
            "tier_switches": 0, "final_url_path": "/", "after_login_url_path": "/",
            "page_marker": "watch.html",
            "first_display": {"source_frame_seq": 1, "latency_ms": 45.0},
            "final_state": {"displayed_frames": 25 * dur, "received_frames": 25 * dur,
                            "decoded_frames": 25 * dur, "render_callbacks": 25 * dur,
                            "overlay_visible": False, "url_path": "/"},
            "end_state": {"reason": "harness_stop", "logged_out": True,
                          "ended_unix": BASE_UNIX + dur + 5.0},
            "page_errors": [], "console_errors": [],
        }
    summary = {
        "schema_revision": S.R4_SCHEMA, "run_id": RUN_ID, "candidate_sha": SHA,
        "scenario": scenario, "page": "watch.html", "entry_path": "/",
        "login_path": "/login.html", "used_accept_page": False,
        "used_debug_player": False, "telemetry_enabled": True,
        "probe_interval_s": 2.0, "started_unix": BASE_UNIX - 10.0,
        "ended_unix": BASE_UNIX + dur + 5.0,
        "browser": {"engine": "chromium", "version": "159.0.8154.58",
                    "executable": "/usr/bin/google-chrome", "headless": True,
                    "automation": "Playwright 1.66.1"},
        "terminals": sterms, "interrupted": False,
    }
    (root / "browser" / "browser_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ----- quality evidence -----
    if write_quality:
        (root / "quality").mkdir(parents=True, exist_ok=True)
        q = {
            "schema_revision": S.R4_SCHEMA, "run_id": RUN_ID, "candidate_sha": SHA,
            "generated_unix": BASE_UNIX - 15.0,
            "source": {"fixture_sha256": "f" * 64, "width": 1280, "height": 720, "fps": FPS},
            "dims": {
                "raw": {"width": 1280, "height": 720, "decoded_ok": True, "jpeg_ok": True, "frames": 40},
                "sd": {"width": 640, "height": 360, "decoded_ok": True, "jpeg_ok": True, "frames": 40},
                "live": {"total": [1280, 360], "color": [640, 360], "event": [640, 360],
                         "decoded_ok": True, "frames": 40},
                "passed": True,
            },
            "fov": {"passed": True, "raw_has_overlay": False, "sd_has_overlay": False,
                    "marks": {"corners": True, "center": True, "frame_text": True,
                              "timecode": True, "left_right_motion": True, "orientation": True}},
            "live_isolation": {"passed": True, "detection_on_off_tested": True,
                               "deterministic_overlay_seen": True, "live_differs_from_raw": True,
                               "raw_sd_no_overlay_with_detection": True, "frames": 40},
            "detail": {"passed": True, "frames_hd": 40, "frames_neg": 40,
                       "hd_retention_median": 0.82, "neg_retention_median": 0.41,
                       "margin_pp": 41.0, "hd_frame_pass_ratio": 0.975},
            "bandwidth": {"passed": True, "duration_s": 130.0, "hd_mean_mbps": 5.0,
                          "sd_mean_mbps": 2.4, "ratio": 0.48},
            "passed": True,
        }
        (root / "quality" / "b2_summary.json").write_text(
            json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    seal_dir(root)
    return root
