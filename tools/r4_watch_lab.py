#!/usr/bin/env python3
"""Phase 5.0-R4 formal watch-page browser acceptance harness.

Drives three isolated headless Google Chrome contexts through the real formal
monitoring page: login.html -> viewer login -> / (watch.html) -> normal playback
of the tier chosen by the page itself (desktop: HD raw; mobile viewport: SD).
No accept.html, no debug player, no intercepted video. Telemetry is enabled only
through a test-context init flag; the same player code path is used.

Writes raw browser evidence under <work>/browser/ for the watch_r4 verifier.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "p50r2_evtest"))

def log(msg: str):
    print(f"[R4LAB] {msg}", flush=True)


TERMINALS = [
    {"terminal_id": "T01", "role": "desktop", "client_kind": "desktop",
     "network_kind": "lan", "tier": "raw", "expected_width": 1280, "expected_height": 720,
     "viewport": {"width": 1366, "height": 768}, "ua": None, "is_mobile": False},
    {"terminal_id": "T02", "role": "desktop", "client_kind": "desktop",
     "network_kind": "wifi", "tier": "raw", "expected_width": 1280, "expected_height": 720,
     "viewport": {"width": 1440, "height": 900}, "ua": None, "is_mobile": False},
    {"terminal_id": "T03", "role": "mobile", "client_kind": "mobile",
     "network_kind": "cellular", "tier": "sd", "expected_width": 640, "expected_height": 360,
     "viewport": {"width": 390, "height": 844},
     "ua": ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
            "Mobile/15E148 Safari/604.1"),
     "is_mobile": True},
]

PROBE_JS = r"""() => {
  const w = window.__netcamWatch;
  if (!w) return {error: 'no_netcamWatch'};
  const st = w.getState();
  const ocr = w.readCanvas();
  const cal = st.clock && st.clock.ok ? st.clock : null;
  return {state: st, ocr: ocr, page_now_unix: Date.now() / 1000,
          gw_unix: Date.now() / 1000 + (cal ? cal.offset_ms / 1000 : 0)};
}"""

CAPTURE_JS = r"""() => {
  const w = window.__netcamWatch;
  const st = w.getState();
  const ocr = w.readCanvas();
  const c = document.getElementById('stage');
  const cal = st.clock && st.clock.ok ? st.clock : null;
  return {state: st, ocr: ocr, dataUrl: c ? c.toDataURL('image/png') : null,
          gw_unix: Date.now() / 1000 + (cal ? cal.offset_ms / 1000 : 0)};
}"""

DRAIN_JS = "() => window.__netcamWatch.drainTelemetry()"
FINALIZE_JS = "() => window.__netcamWatch.finalizeTelemetry()"


def png_ocr(path: Path, width: int, height: int) -> Dict[str, Any]:
    """Independent Pillow OCR of the saved PNG (same geometry rules as the page)."""
    from PIL import Image
    import make_r4_fixture as F
    im = Image.open(path).convert("RGB")
    if im.size != (width, height):
        return {"ok": False, "reason": "dimensions", "size": list(im.size)}
    sx = 1.0 if (width == 1280 and height == 720) else 0.5
    px = im.load()

    def read_line(bx: int, by: int, n: int, base_scale: int):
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
    tcv = (tt if (len(tt) == 13 and tt.startswith("T") and tt[3] == ":" and tt[6] == ":"
                  and tt[9] == "." and tt[1:3].isdigit() and tt[4:6].isdigit()
                  and tt[7:9].isdigit() and tt[10:13].isdigit()) else None)
    return {"ok": frame is not None and tcv is not None, "frame": frame,
            "frame_text": ft, "frame_conf": fc, "timecode": tcv,
            "timecode_text": tt, "timecode_conf": tc}


class FormalWatchLab:
    def __init__(self, args):
        self.args = args
        self.base = args.base_url.rstrip("/")
        self.work = Path(args.work_dir)
        self.evidence_root = self.work
        self.raw_dir = self.work / "browser" / "raw"
        self.cap_dir = self.work / "browser" / "captures"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cap_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = args.run_id
        self.sha = args.candidate_sha
        self.duration = float(args.duration)
        self.interval = float(args.probe_interval)
        self.caps_per_seg = int(args.captures_per_segment)
        self.chrome = args.chrome or "/usr/bin/google-chrome"
        self.handles: Dict[str, Dict[str, Any]] = {}
        self.terminals = [dict(t) for t in TERMINALS]
        self.pages: Dict[str, Any] = {}
        self.ctxs: Dict[str, Any] = {}
        self.final_states: Dict[str, Any] = {}
        self.first_displays: Dict[str, Any] = {}
        self.initial_conns: Dict[str, str] = {}
        self.seen_conns: Dict[str, List[str]] = {t["terminal_id"]: [] for t in self.terminals}
        self.page_errors: Dict[str, List[str]] = {t["terminal_id"]: [] for t in self.terminals}
        self.console_errors: Dict[str, List[str]] = {t["terminal_id"]: [] for t in self.terminals}
        self.captures: List[Dict[str, Any]] = []
        self.probe_index: Dict[str, int] = {t["terminal_id"]: 0 for t in self.terminals}
        self.browser_version = ""
        # Telemetry honesty counters reported by the page itself.
        self.telemetry_notes: Dict[str, Dict[str, int]] = {
            t["terminal_id"]: {"sample_unusable": 0, "clock_jump": 0} for t in self.terminals}

    # ---- file helpers -----------------------------------------------------
    def open_handles(self):
        for t in self.terminals:
            tid = t["terminal_id"]
            self.handles[tid] = {}
            for key in ("probes", "buckets", "samples", "clock", "heartbeats", "events"):
                fh = (self.raw_dir / f"{tid}_{key}.jsonl").open("w", encoding="utf-8")
                self.handles[tid][key] = fh

    def close_handles(self):
        for tid, hs in self.handles.items():
            for fh in hs.values():
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass

    def write_rows(self, tid: str, key: str, rows: List[Dict[str, Any]]):
        if not rows:
            return
        fh = self.handles[tid][key]
        for r in rows:
            r.setdefault("run_id", self.run_id)
            r.setdefault("candidate_sha", self.sha)
            r.setdefault("terminal_id", tid)
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()

    # ---- setup ------------------------------------------------------------
    def launch(self):
        from playwright.sync_api import sync_playwright
        import playwright as pw_pkg
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(
            executable_path=self.chrome, headless=True,
            args=["--no-sandbox", "--disable-background-timer-throttling",
                  "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
                  "--disable-features=CalculateNativeWinOcclusion",
                  "--unsafely-treat-insecure-origin-as-secure=" + self.base,
                  "--window-size=1440,900"])
        self.browser_version = self.browser.version
        log(f"browser launched version={self.browser_version} playwright={getattr(pw_pkg, '__version__', '?')}")

    def open_terminal(self, t: Dict[str, Any]):
        tid = t["terminal_id"]
        kw = {"viewport": t["viewport"]}
        if t.get("ua"):
            kw["user_agent"] = t["ua"]
        if t.get("is_mobile"):
            kw["is_mobile"] = True
            kw["has_touch"] = True
            kw["device_scale_factor"] = 1
        ctx = self.browser.new_context(**kw)
        init_cfg = json.dumps({
            "run_id": self.run_id, "candidate_sha": self.sha,
            "terminal_id": tid, "expected_tier": t["tier"],
            "network_kind": t["network_kind"]})
        ctx.add_init_script(
            "window.__NETCAM_R4_TELEMETRY__ = true;\n"
            f"window.__NETCAM_R4_CONFIG__ = {init_cfg};\n")
        page = ctx.new_page()
        page.set_default_timeout(20000)
        page.on("pageerror", lambda e, tid=tid: self.page_errors[tid].append(str(e)[:300]))
        page.on("console", lambda m, tid=tid: self.console_errors[tid].append(m.text[:200])
                if m.type == "error" else None)
        self.ctxs[tid] = ctx
        self.pages[tid] = page
        page.goto(self.base + "/login.html", wait_until="domcontentloaded")
        page.fill("#username", "viewer1")
        page.fill("#password", "viewer-password-1")
        page.fill("#device_name", f"r4-{tid}")
        page.click("#submit")
        page.wait_for_url(lambda u: "/login" not in u, timeout=15000)
        after_login = page.evaluate("location.pathname")
        page.wait_for_function(
            "window.__netcamWatch && window.__netcamWatch.getState().ready === true",
            timeout=10000)
        # wait until the page paints its first valid frame using its own default tier
        page.wait_for_function(
            "window.__netcamWatch.getState().displayed_frames >= 1", timeout=15000)
        st = page.evaluate("window.__netcamWatch.getState()")
        self.initial_conns[tid] = st["connection_id"]
        self.seen_conns[tid].append(st["connection_id"])
        self.first_displays[tid] = {
            "source_frame_seq": st["last_source_seq"],
            "latency_ms": st["first_display_latency_ms"],
        }
        t["after_login_url_path"] = after_login
        log(f"{tid} logged in -> {after_login} tier={st['tier_selected']} "
            f"conn={st['connection_id']} dims={st['decoded_width']}x{st['decoded_height']} "
            f"first_ms={st['first_display_latency_ms']}")
        return st

    # ---- probes / drains / captures --------------------------------------
    def probe_terminal(self, tid: str, expected_tier: str):
        page = self.pages[tid]
        try:
            data = page.evaluate(PROBE_JS)
        except Exception as exc:
            data = {"error": str(exc)[:200]}
        wall = time.time()
        if data.get("error"):
            rec = {"event": "watch_probe", "schema_revision": "p50r4",
                   "run_id": self.run_id, "candidate_sha": self.sha, "terminal_id": tid,
                   "probe_index": self.probe_index[tid], "wall_unix": wall,
                   "gw_unix": wall, "ok": False, "error": data["error"],
                   "page": "watch.html", "url_path": "/", "visibility": "hidden"}
        else:
            st = data["state"]
            rec = {
                "event": "watch_probe", "schema_revision": "p50r4",
                "run_id": self.run_id, "candidate_sha": self.sha, "terminal_id": tid,
                "probe_index": self.probe_index[tid], "wall_unix": wall,
                "gw_unix": data.get("gw_unix", wall),
                "page": st.get("page"), "url_path": st.get("url_path"),
                "visibility": "visible" if st.get("visible") else "hidden",
                "ok": True, "error": None,
                "tier_selected": st.get("tier_selected"), "tier_active": st.get("tier_active"),
                "expected_tier": expected_tier,
                "connection_id": st.get("connection_id"),
                "decoded_width": st.get("decoded_width"), "decoded_height": st.get("decoded_height"),
                "canvas_width": st.get("canvas_width"), "canvas_height": st.get("canvas_height"),
                "header_width": st.get("header_width"), "header_height": st.get("header_height"),
                "layout": st.get("layout"), "stream_tier_header": st.get("stream_tier_header"),
                "received_frames": st.get("received_frames"), "decoded_frames": st.get("decoded_frames"),
                "displayed_frames": st.get("displayed_frames"), "render_callbacks": st.get("render_callbacks"),
                "decode_errors": st.get("decode_errors"), "dimension_mismatches": st.get("dimension_mismatches"),
                "header_mismatches": st.get("header_mismatches"),
                "last_source_seq": st.get("last_source_seq"),
                "frame_fresh": st.get("frame_fresh"),
                "stall_count": st.get("stall_count"), "stall_ms": st.get("stall_ms"),
                "overlay_visible": st.get("overlay_visible"),
                "loading_visible": st.get("loading_visible"),
                "live_badge": st.get("live_badge"),
                "first_display_latency_ms": st.get("first_display_latency_ms"),
                "clock": {
                    "ok": (st.get("clock") or {}).get("ok"),
                    "offset_ms": (st.get("clock") or {}).get("offset_ms"),
                    "error_ms": (st.get("clock") or {}).get("base_error_ms"),
                    "rtt_ms": (st.get("clock") or {}).get("rtt_ms"),
                    "updated_unix": (st.get("clock") or {}).get("updated_unix"),
                    "drift_rate_ms_per_s": (st.get("clock") or {}).get("drift_rate_ms_per_s"),
                },
                "ocr": data.get("ocr"),
            }
        self.write_rows(tid, "probes", [rec])
        self.probe_index[tid] += 1

    def drain_terminal(self, tid: str, finalize: bool = False):
        page = self.pages[tid]
        try:
            data = page.evaluate(FINALIZE_JS if finalize else DRAIN_JS)
        except Exception as exc:
            log(f"drain {tid} failed: {str(exc)[:120]}")
            return
        if not isinstance(data, dict):
            return
        for key, file_key in (("buckets", "buckets"), ("samples", "samples"),
                              ("clocks", "clock"), ("heartbeats", "heartbeats"),
                              ("events", "events")):
            rows = data.get(key) or []
            if key == "events":
                for row in rows:
                    kind = str(row.get("kind") or "")
                    if kind in self.telemetry_notes.get(tid, {}):
                        self.telemetry_notes[tid][kind] += 1
            self.write_rows(tid, file_key, rows)

    def capture_terminal(self, tid: str, seg: int, seq_hint: int):
        page = self.pages[tid]
        try:
            data = page.evaluate(CAPTURE_JS)
        except Exception as exc:
            log(f"capture {tid} failed: {str(exc)[:120]}")
            return
        st = data.get("state") or {}
        ocr_page = data.get("ocr") or {}
        data_url = data.get("dataUrl")
        if not data_url:
            return
        png_bytes = base64.b64decode(data_url.split(",", 1)[1])
        seq = st.get("last_source_seq")
        rel = f"browser/captures/{tid}/seg{seg}_{seq}.png"
        fp = self.work / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(png_bytes)
        dims = (st.get("decoded_width"), st.get("decoded_height"))
        py = png_ocr(fp, int(dims[0] or 0), int(dims[1] or 0)) if dims[0] else {"ok": False}
        agree = bool(ocr_page.get("ok") and py.get("ok") and
                     ocr_page.get("frame") == py.get("frame") and
                     ocr_page.get("timecode") == py.get("timecode"))
        rec = {
            "terminal_id": tid, "segment": seg,
            "gw_unix": data.get("gw_unix"), "source_frame_seq": seq,
            "png": rel, "sha256": hashlib.sha256(png_bytes).hexdigest(),
            "bytes": len(png_bytes), "width": dims[0], "height": dims[1],
            "tier": st.get("tier_selected"), "layout": st.get("layout"),
            "ocr_frame": ocr_page.get("frame"), "timecode": ocr_page.get("timecode"),
            "ocr_page_ok": bool(ocr_page.get("ok")),
            "ocr_py_ok": bool(py.get("ok")), "ocr_py_frame": py.get("frame"),
            "ocr_py_timecode": py.get("timecode"), "ocr_agree": agree,
            "capture_basis": "identity_only",
            "captured_unix": time.time(),
            "connection_id": st.get("connection_id"),
        }
        self.captures.append(rec)
        log(f"capture {tid} seg={seg} seq={seq} frame={ocr_page.get('frame')} "
            f"py_agree={agree} dims={dims[0]}x{dims[1]}")

    def record_final_state(self, tid: str):
        st = self.pages[tid].evaluate("window.__netcamWatch.getState()")
        self.final_states[tid] = st
        if st.get("connection_id") and st["connection_id"] not in self.seen_conns[tid]:
            self.seen_conns[tid].append(st["connection_id"])
        return st

    def write_captures_index(self):
        p = self.work / "browser" / "captures" / "captures_index.json"
        p.write_text(json.dumps({
            "schema_revision": "p50r4", "run_id": self.run_id,
            "candidate_sha": self.sha, "captures": self.captures
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    def write_summary(self, started_unix: float, end_states: Dict[str, Any], interrupted: bool = False):
        terms = {}
        for t in self.terminals:
            tid = t["terminal_id"]
            st = self.final_states.get(tid) or {}
            terms[tid] = {
                "role": t["role"], "client_kind": t["client_kind"],
                "network_kind": t["network_kind"], "tier": t["tier"],
                "expected_width": t["expected_width"], "expected_height": t["expected_height"],
                "viewport": t["viewport"], "user_agent": t.get("ua") or "desktop Chrome",
                "connection_id": self.initial_conns.get(tid),
                "connection_ids": self.seen_conns[tid],
                "tier_switches": 0,
                "final_url_path": st.get("url_path") or "/",
                "after_login_url_path": t.get("after_login_url_path") or "/",
                "page_marker": st.get("page") or "watch.html",
                "first_display": self.first_displays.get(tid),
                "final_state": {
                    "displayed_frames": st.get("displayed_frames", 0),
                    "received_frames": st.get("received_frames", 0),
                    "decoded_frames": st.get("decoded_frames", 0),
                    "render_callbacks": st.get("render_callbacks", 0),
                    "decoded_width": st.get("decoded_width", 0),
                    "decoded_height": st.get("decoded_height", 0),
                    "overlay_visible": st.get("overlay_visible", False),
                    "url_path": st.get("url_path") or "/",
                    "reconnect_count": st.get("reconnect_count", 0),
                    "stall_count": st.get("stall_count", 0),
                },
                "end_state": end_states.get(tid) or {"reason": "interrupted"},
                "page_errors": self.page_errors[tid],
                "console_errors": self.console_errors[tid],
                "telemetry_dropped": dict(self.telemetry_notes.get(tid, {})),
            }
        summary = {
            "schema_revision": "p50r4", "run_id": self.run_id,
            "candidate_sha": self.sha, "scenario": self.args.scenario,
            "page": "watch.html", "entry_path": "/", "login_path": "/login.html",
            "login_url": self.base + "/login.html",
            "used_accept_page": False, "used_debug_player": False,
            "telemetry_enabled": True, "probe_interval_s": self.interval,
            "started_unix": started_unix, "ended_unix": time.time(),
            "planned_duration_s": self.duration,
            "browser": {"engine": "chromium", "version": self.browser_version,
                        "executable": self.chrome, "headless": True,
                        "automation": "Playwright"},
            "terminals": terms,
            "probe_count": dict(self.probe_index),
            "capture_count": len(self.captures),
            "telemetry_dropped": {k: dict(v) for k, v in self.telemetry_notes.items()},
            "interrupted": interrupted,
        }
        p = self.work / "browser" / "browser_summary.json"
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    # ---- main run ---------------------------------------------------------
    def run(self) -> int:
        t_start_wall = time.time()
        self.open_handles()
        self.launch()
        try:
            for t in self.terminals:
                self.open_terminal(t)
            log(f"all three watch terminals playing; duration={self.duration}s probes={self.interval}s")
            schedule = []
            for seg in range(6):
                for j in range(self.caps_per_seg):
                    schedule.append((seg, (seg + (j + 0.5) / self.caps_per_seg) * self.duration / 6.0))
            schedule.sort(key=lambda x: x[1])
            cap_i = 0
            t0 = time.monotonic()
            next_probe = 0.0
            while True:
                elapsed = time.monotonic() - t0
                if elapsed >= self.duration:
                    break
                if elapsed >= next_probe:
                    for t in self.terminals:
                        tid = t["terminal_id"]
                        self.probe_terminal(tid, t["tier"])
                        self.drain_terminal(tid)
                    next_probe += self.interval
                while cap_i < len(schedule) and elapsed >= schedule[cap_i][1]:
                    seg = schedule[cap_i][0]
                    for t in self.terminals:
                        self.capture_terminal(t["terminal_id"], seg, cap_i)
                    cap_i += 1
                wake = min(next_probe, schedule[cap_i][1] if cap_i < len(schedule) else 1e18,
                           self.duration)
                time.sleep(max(0.0, min(0.25, wake - (time.monotonic() - t0))))
            # final probe + drain + finalized buckets
            for t in self.terminals:
                tid = t["terminal_id"]
                self.probe_terminal(tid, t["tier"])
                self.drain_terminal(tid, finalize=True)
                self.record_final_state(tid)
            self.write_captures_index()
            end_states = {}
            for t in self.terminals:
                tid = t["terminal_id"]
                page = self.pages[tid]
                try:
                    page.click("#logout", timeout=5000)
                    page.wait_for_url(lambda u: "/login" in u, timeout=10000)
                    end_states[tid] = {"reason": "user_logout", "logged_out": True,
                                       "ended_unix": time.time()}
                except Exception as exc:
                    end_states[tid] = {"reason": "closed_after_run", "logged_out": False,
                                       "ended_unix": time.time(), "error": str(exc)[:120]}
            summary = self.write_summary(t_start_wall, end_states)
            log(f"run finished: probes={summary['probe_count']} captures={len(self.captures)} "
                f"errors={ {k: len(v) for k, v in self.page_errors.items()} }")
            return 0
        finally:
            self.close_handles()
            try:
                self.browser.close()
            except Exception:
                pass
            try:
                self.pw.stop()
            except Exception:
                pass


def run_switch_probe(base: str, work_dir: Path, run_id: str, sha: str,
                     chrome: str = "/usr/bin/google-chrome") -> Dict[str, Any]:
    """Phase E1: one terminal switches HD raw -> SD -> live -> HD, 10 rapid switches.

    Uses the real watch page buttons and records tier, route, decoded dims,
    layout, first-display latency per switch and connection churn.
    """
    from playwright.sync_api import sync_playwright
    out = {"schema_revision": "p50r4", "run_id": run_id, "candidate_sha": sha,
           "page": "watch.html", "login_path": "/login.html", "entry_path": "/",
           "used_accept_page": False, "transitions": [], "rapid_switches": []}
    pw = sync_playwright().start()
    browser = pw.chromium.launch(executable_path=chrome, headless=True,
                                 args=["--no-sandbox", "--disable-background-timer-throttling",
                                       "--disable-backgrounding-occluded-windows",
                                       "--disable-renderer-backgrounding",
                                       "--unsafely-treat-insecure-origin-as-secure=" + base])
    try:
        ctx = browser.new_context(viewport={"width": 1366, "height": 768})
        ctx.add_init_script(
            "window.__NETCAM_R4_TELEMETRY__ = true;"
            f"window.__NETCAM_R4_CONFIG__ = {json.dumps({'run_id': run_id, 'candidate_sha': sha, 'terminal_id': 'T01', 'expected_tier': 'raw', 'network_kind': 'lan'})};")
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        page.goto(base + "/login.html", wait_until="domcontentloaded")
        page.fill("#username", "viewer1")
        page.fill("#password", "viewer-password-1")
        page.fill("#device_name", "r4-switch")
        page.click("#submit")
        page.wait_for_url(lambda u: "/login" not in u, timeout=15000)
        page.wait_for_function("window.__netcamWatch && window.__netcamWatch.getState().displayed_frames >= 1",
                               timeout=15000)
        caps = Path(work_dir) / "browser" / "captures" / "T01"
        caps.mkdir(parents=True, exist_ok=True)

        def snapshot():
            data = page.evaluate(CAPTURE_JS)
            st = data["state"]
            return st, data.get("ocr") or {}, data.get("dataUrl")

        def wait_tier(tier, not_before, timeout=12000):
            t0 = time.time()
            while time.time() - t0 < timeout / 1000.0:
                st, ocr, data_url = snapshot()
                if (st.get("tier_selected") == tier and st.get("stream_tier_header") == tier
                        and st.get("displayed_frames", 0) >= 1
                        and st.get("connection_id") != not_before
                        and st.get("last_valid_unix", 0) > 0
                        and st.get("overlay_visible") is False
                        and (st.get("first_display_latency_ms") is not None)):
                    return time.time() - t0, st, ocr, data_url
                time.sleep(0.05)
            return None, None, None, None

        # initial raw already playing (recorded as-is; subsequent transitions click)
        st0, ocr0, data_url0 = snapshot()
        seq = 0
        init_rec = {
            "tier": "raw", "clicked_unix": time.time(),
            "first_frame_after_click_s": 0.0,
            "previous_connection_id": None,
            "connection_id": st0.get("connection_id"),
            "decoded_width": st0.get("decoded_width"),
            "decoded_height": st0.get("decoded_height"),
            "header_width": st0.get("header_width"),
            "header_height": st0.get("header_height"),
            "layout": st0.get("layout"),
            "stream_tier_header": st0.get("stream_tier_header"),
            "stream_url_expected": "/api/v1/stream/raw",
            "ocr": ocr0,
            "ok": bool(st0.get("decoded_width") == 1280 and st0.get("decoded_height") == 720
                       and st0.get("stream_tier_header") == "raw" and ocr0.get("ok")),
        }
        out["transitions"].append(init_rec)
        seq = 1
        for tier in ("sd", "live", "raw"):
            t_click = time.time()
            prev_conn = page.evaluate("window.__netcamWatch.getState().connection_id")
            page.click(f"#tier-{tier}")
            dt, st, ocr, data_url = wait_tier(tier, prev_conn)
            if dt is not None and data_url:
                raw = base64.b64decode(data_url.split(",", 1)[1])
                fp = caps / f"switch_{seq}_{tier}.png"
                fp.write_bytes(raw)
            seq += 1
            exp_w = {"raw": 1280, "sd": 640, "live": 1280}[tier]
            exp_h = {"raw": 720, "sd": 360, "live": 360}[tier]
            rec = {"tier": tier, "clicked_unix": t_click,
                   "first_frame_after_click_s": round(dt, 3) if dt is not None else None,
                   "previous_connection_id": prev_conn,
                   "connection_id": (st or {}).get("connection_id"),
                   "decoded_width": (st or {}).get("decoded_width"),
                   "decoded_height": (st or {}).get("decoded_height"),
                   "header_width": (st or {}).get("header_width"),
                   "header_height": (st or {}).get("header_height"),
                   "layout": (st or {}).get("layout"),
                   "stream_tier_header": (st or {}).get("stream_tier_header"),
                   "stream_url_expected": "/api/v1/stream/" + tier,
                   "ocr": ocr,
                   "ok": bool(dt is not None and (st or {}).get("decoded_width") == exp_w
                              and (st or {}).get("decoded_height") == exp_h
                              and (st or {}).get("stream_tier_header") == tier
                              and (st or {}).get("connection_id") != prev_conn)}
            out["transitions"].append(rec)
            log(f"switch -> {tier}: {rec['first_frame_after_click_s']}s dims="
                f"{rec['decoded_width']}x{rec['decoded_height']} conn={rec['connection_id']}")
        # 10 rapid alternating switches raw <-> sd (click then wait for new first frame)
        times = []
        for i in range(10):
            tier = "sd" if i % 2 == 0 else "raw"
            t_click = time.time()
            prev_conn = page.evaluate("window.__netcamWatch.getState().connection_id")
            page.click(f"#tier-{tier}")
            dt, st, ocr, _ = wait_tier(tier, prev_conn, timeout=12000)
            times.append({"i": i, "tier": tier, "s": round(dt, 3) if dt is not None else None,
                          "ok": dt is not None,
                          "connection_id": (st or {}).get("connection_id"),
                          "decoded_width": (st or {}).get("decoded_width"),
                          "decoded_height": (st or {}).get("decoded_height")})
        out["rapid_switches"] = times
        out["page_errors"] = errors
        out["rapid_p95_s"] = _p95([t["s"] for t in times if t["s"] is not None])
        out["rapid_max_s"] = max([t["s"] for t in times if t["s"] is not None] or [None])
        out["final_state"] = page.evaluate("window.__netcamWatch.getState()")
        tel = page.evaluate(FINALIZE_JS)
        out["telemetry_counts"] = {k: len(v) for k, v in tel.items()}
        out["drained"] = tel
        try:
            page.click("#logout", timeout=4000)
            page.wait_for_url(lambda u: "/login" in u, timeout=6000)
            out["logout_ok"] = True
        except Exception as exc:
            out["logout_ok"] = False
            out["logout_error"] = str(exc)[:120]
        try:
            ctx.close()
        except Exception:
            pass
    finally:
        try:
            browser.close()
        except Exception:
            pass
        try:
            pw.stop()
        except Exception:
            pass
    (Path(work_dir) / "switch_probe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _p95(vals):
    if not vals:
        return None
    a = sorted(vals)
    if len(a) == 1:
        return a[0]
    import math
    pos = 19.0 * (len(a) - 1) / 20.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def main() -> int:
    ap = argparse.ArgumentParser(description="R4 formal watch page browser lab")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--candidate-sha", required=True)
    ap.add_argument("--duration", type=float, default=150.0)
    ap.add_argument("--scenario", default="simulated")
    ap.add_argument("--probe-interval", type=float, default=2.0)
    ap.add_argument("--captures-per-segment", type=int, default=1)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = ap.parse_args()
    lab = FormalWatchLab(args)
    return lab.run()


if __name__ == "__main__":
    raise SystemExit(main())
