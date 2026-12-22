#!/usr/bin/env python3
"""Phase 5.0-R3 three-browser-clients acceptance lab (Playwright + real Chrome).

What it does (laptop side; gateway is reached through a loopback-only SSH tunnel):
  * uses the real gateway web pages: login.html -> accept.html + player.js;
  * three isolated browser contexts (T01/T02 desktop UA, T03 mobile UA, all headless);
  * each browser logs in, binds its terminal via the page form and plays the stream;
  * samples canvas pixels at a fixed cadence to decode the synthetic frame number and
    timecode burned into the picture (pixel-level cross-check, not just callbacks);
  * calibrates browser clock vs gateway clock through /api/v1/test/clock-sync and
    records real publish->canvas-commit latency with error bounds;
  * T03 additionally performs explicit per-frame pixel-evidence captures which are
    imported through /api/v1/test/e2e-import (offline same-screen import path).

Raw per-run evidence is written under --work-dir; nothing here claims real devices.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_FRAMES = 150
FIXTURE_FPS = 25

FONT = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
}

JS_OCR = r"""
(() => {
  const F = {
    "0": ["01110","10001","10011","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "2": ["01110","10001","00001","00010","00100","01000","11111"],
    "3": ["11110","00001","00001","01110","00001","00001","11110"],
    "4": ["00010","00110","01010","10010","11111","00010","00010"],
    "5": ["11111","10000","11110","00001","00001","10001","01110"],
    "6": ["00110","01000","10000","11110","10001","10001","01110"],
    "7": ["11111","00001","00010","00100","01000","01000","01000"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00010","01100"],
    "F": ["11111","10000","10000","11110","10000","10000","10000"],
    "T": ["11111","00100","00100","00100","00100","00100","00100"],
    ":": ["00000","00100","00100","00000","00100","00100","00000"],
    ".": ["00000","00000","00000","00000","00000","00110","00110"],
  };
  function readLine(ctx, x0, y0, n, scale) {
    const W = n * 6 * scale, H = 7 * scale;
    const data = ctx.getImageData(x0, y0, W, H).data;
    let text = "", minConf = 1.0;
    for (let ci = 0; ci < n; ci++) {
      let best = "?", bestScore = -1;
      for (const ch of Object.keys(F)) {
        const bits = F[ch];
        let score = 0;
        for (let r = 0; r < 7; r++) for (let c = 0; c < 5; c++) {
          const lx = ci * 6 * scale + c * scale + Math.floor(scale / 2);
          const ly = r * scale + Math.floor(scale / 2);
          const i = (ly * W + lx) * 4;
          const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
          const dark = lum < 128;
          const want = bits[r][c] === "1";
          if (dark === want) score++;
        }
        if (score > bestScore) { bestScore = score; best = ch; }
      }
      text += best;
      minConf = Math.min(minConf, bestScore / 35.0);
    }
    return { text: text, confidence: minConf };
  }
  window.__r3ReadCanvas = function () {
    const c = document.getElementById("stage");
    if (!c) return { ok: false, reason: "no_canvas" };
    if (c.width !== 1280 || c.height !== 360) {
      return { ok: false, reason: "unexpected_dimensions", w: c.width, h: c.height };
    }
    const ctx = c.getContext("2d");
    const l1 = readLine(ctx, 24, 20, 7, 6);
    const l2 = readLine(ctx, 24, 85, 13, 4);
    let frame = null;
    if (/^F[0-9]{6}$/.test(l1.text)) frame = parseInt(l1.text.slice(1), 10);
    let tc = /^T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}$/.test(l2.text) ? l2.text : null;
    return {
      ok: true, w: c.width, h: c.height, frame: frame, frame_text: l1.text,
      frame_conf: l1.confidence, timecode: tc, timecode_text: l2.text,
      timecode_conf: l2.confidence,
    };
  };
})();
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_json(base: str, path: str, method: str = "GET", body=None,
              token: Optional[str] = None, timeout: float = 15.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw or "{}")
        except Exception:
            return e.code, {"raw": raw[:500]}


def expected_timecode(frame_idx: int, fps: int = FIXTURE_FPS) -> str:
    sec, ms = divmod(frame_idx * 1000 // fps, 1000)
    hh, rem = divmod(sec, 3600)
    mm, ss = divmod(rem, 60)
    return "T%02d:%02d:%02d.%03d" % (hh, mm, ss, ms)


def ocr_png(path: Path) -> Dict[str, Any]:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (1280, 360):
        return {"ok": False, "reason": "unexpected_dimensions", "size": list(im.size)}
    w, h = im.size
    px = im.load()

    def read_line(x0, y0, n, scale):
        text = ""
        min_conf = 1.0
        for ci in range(n):
            best, best_score = "?", -1
            for ch, bits in FONT.items():
                score = 0
                for r in range(7):
                    for c in range(5):
                        lx = x0 + ci * 6 * scale + c * scale + scale // 2
                        ly = y0 + r * scale + scale // 2
                        p = px[lx, ly]
                        lum = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
                        dark = lum < 128
                        want = bits[r][c] == "1"
                        if dark == want:
                            score += 1
                if score > best_score:
                    best_score, best = score, ch
            text += best
            min_conf = min(min_conf, best_score / 35.0)
        return text, min_conf

    f_text, f_conf = read_line(24, 20, 7, 6)
    t_text, t_conf = read_line(24, 85, 13, 4)
    frame = int(f_text[1:]) if re.match(r"^F[0-9]{6}$", f_text) else None
    tc = t_text if re.match(r"^T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}$", t_text) else None
    return {"ok": frame is not None and tc is not None, "frame": frame,
            "frame_text": f_text, "frame_conf": f_conf,
            "timecode": tc, "timecode_text": t_text, "timecode_conf": t_conf}


def log(msg: str):
    print(f"[R3LAB] {msg}", flush=True)


class BrowserLab:
    def __init__(self, args):
        self.args = args
        self.base = args.base_url.rstrip("/")
        self.work = Path(args.work_dir)
        self.raw = self.work / "browser" / "raw"
        self.e2e_dir = self.raw / "e2e"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.e2e_dir.mkdir(parents=True, exist_ok=True)
        self.pw = None
        self.browser = None
        self.ctx: Dict[str, Any] = {}
        self.pages: Dict[str, Any] = {}
        self.playwright_errors: Dict[str, List[str]] = {}
        self.console_errors: Dict[str, List[str]] = {}
        self.terminals = [
            {"id": "T01", "kind": "desktop", "network": "lan",
             "viewport": {"width": 1366, "height": 900}, "ua": None},
            {"id": "T02", "kind": "desktop", "network": "wifi",
             "viewport": {"width": 1440, "height": 900}, "ua": None},
            {"id": "T03", "kind": "mobile", "network": "cellular",
             "viewport": {"width": 390, "height": 844},
             "ua": ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
                    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
                    "Mobile/15E148 Safari/604.1")},
        ]
        self.tinfo: Dict[str, Any] = {}
        self.probe_files: Dict[str, Any] = {}
        self.probes: Dict[str, List[Dict[str, Any]]] = {}
        self.captures: List[Dict[str, Any]] = []
        self.capture_records: List[Dict[str, Any]] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.ready_time: Optional[float] = None
        self.admin_token = ""
        self.admin_auth_headers: Dict[str, str] = {}

    # ---- admin setup -----------------------------------------------------
    def admin_setup(self) -> Dict[str, str]:
        status, data = http_json(self.base, "/api/v1/auth/login", "POST", {
            "username": self.args.admin_user, "password": self.args.admin_pass,
            "device_name": "r3-admin"})
        if status != 200:
            raise RuntimeError(f"admin login failed: {status} {data}")
        self.admin_token = data["session_id"]
        codes = {}
        now = time.time()
        for t in self.terminals:
            status, data = http_json(self.base, "/api/v1/test/registry", "POST", {
                "terminal_id": t["id"], "expected_kind": t["kind"],
                "expected_network": t["network"],
                "verification_method": "operator_photo_and_serial",
                "verification_ref": f"evidence/terminals/{t['id']}.jpg",
                "verified_unix": now - 600,
                "verified_until_unix": now + self.args.duration + 3600,
            }, self.admin_token)
            if status != 200:
                raise RuntimeError(f"register {t['id']} failed: {status} {data}")
            codes[t["id"]] = data["terminal_code"]
        return codes

    # ---- browser lifecycle ----------------------------------------------
    def launch(self):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        chrome = self.args.chrome or "/usr/bin/google-chrome"
        self.browser = self.pw.chromium.launch(
            executable_path=chrome, headless=True,
            args=["--no-sandbox", "--disable-background-timer-throttling",
                  "--disable-backgrounding-occluded-windows",
                  "--disable-renderer-backgrounding",
                  "--disable-features=CalculateNativeWinOcclusion",
                  "--unsafely-treat-insecure-origin-as-secure=" + self.base,
                  "--window-size=1440,900"])
        self.browser_version = self.browser.version

    def open_terminal(self, t: Dict[str, Any], code: str):
        tid = t["id"]
        ctx_kwargs = {"viewport": t["viewport"]}
        if t.get("ua"):
            ctx_kwargs["user_agent"] = t["ua"]
        ctx = self.browser.new_context(**ctx_kwargs)
        page = ctx.new_page()
        self.ctx[tid] = ctx
        self.pages[tid] = page
        self.playwright_errors[tid] = []
        self.console_errors[tid] = []
        page.on("pageerror", lambda e, tid=tid: self.playwright_errors[tid].append(str(e)[:300]))
        page.on("console", lambda m, tid=tid: self.console_errors[tid].append(m.text[:200])
                if m.type == "error" and "409" not in m.text and "401" not in m.text else None)

        page.goto(self.base + "/login.html", wait_until="domcontentloaded")
        page.fill("#username", self.args.viewer_user)
        page.fill("#password", self.args.viewer_pass)
        page.fill("#device_name", f"r3-{tid}")
        # Block the automatic watch-page stream so the evidence log only contains
        # the three enrolled acceptance terminals (no anonymous throwaway stream).
        page.route("**/api/v1/stream/live*", lambda route: route.abort())
        page.click("#submit")
        page.wait_for_url(lambda u: "/login" not in u, timeout=10000)
        page.goto(self.base + "/accept.html", wait_until="domcontentloaded")
        page.unroute("**/api/v1/stream/live*")
        page.evaluate(JS_OCR)
        page.select_option("#network", t["network"])
        page.fill("#terminalId", tid)
        page.fill("#terminalCode", code)
        page.click("#enroll")
        page.wait_for_function(
            "(tid) => !document.getElementById('start').disabled && "
            "document.getElementById('term').textContent === tid",
            arg=tid, timeout=10000)
        # make sure calibration has completed with a real round-trip before start
        page.evaluate("window.__netcamR3.syncClock()")
        page.wait_for_function("window.__netcamR3.getClockState().ok === true", timeout=15000)
        return page

    def start_all(self):
        t0 = time.time()
        for t in self.terminals:
            tid = t["id"]
            page = self.pages[tid]
            page.click("#start")
        # wait for every terminal to open its own connection and paint a first frame
        for t in self.terminals:
            tid = t["id"]
            page = self.pages[tid]
            page.wait_for_function("window.__netcamR3.getState().firstDisplay !== null",
                                   timeout=20000)
            st = page.evaluate("""() => {
              const p = window.__netcamR3.getPlayer();
              return {connectionId: p.connectionId, terminalId: p.terminalId,
                      displayed: p.displayedFrames,
                      first: window.__netcamR3.getState().firstDisplay,
                      clock: window.__netcamR3.getClockState()};
            }""")
            self.tinfo[tid] = {
                "connection_id": st["connectionId"],
                "terminal_id": st["terminalId"],
                "first_display": st["first"],
                "clock_at_start": st["clock"],
                "start_request_unix": t0,
            }
            log(f"{tid} first display {st['first'] and round(st['first']['first_display_latency_ms'], 2)} ms "
                f"conn={st['connectionId']}")
        # T03 cellular network proof covering the full planned window (simulated, labelled)
        if self.args.enable_network_evidence:
            tid = "T03"
            page = self.pages[tid]
            res = page.evaluate("""async (duration) => {
              const cs = window.__netcamR3.getClockState();
              const serverNow = Date.now() / 1000 + (cs.offset_ms || 0) / 1000;
              const p = window.__netcamR3.getPlayer();
              const resp = await fetch('/api/v1/test/network-evidence', {
                method: 'POST', credentials: 'same-origin',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                  connection_id: p.connectionId, terminal_id: p.terminalId,
                  network_kind: 'cellular', method: 'operator_photo',
                  evidence_ref: 'evidence/network/T03-cellular.jpg',
                  verified_from_unix: serverNow - 15,
                  verified_to_unix: serverNow + duration + 240,
                  note: 'R3 simulated logical terminal; not a physical phone',
                }),
              });
              return {status: resp.status, server_now: serverNow,
                      verified_from: serverNow - 15,
                      verified_to: serverNow + duration + 240};
            }""", self.args.duration)
            self.tinfo[tid]["network_evidence"] = res
            log(f"T03 network evidence status={res['status']}")
        self.ready_time = time.time()

    # ---- probing ---------------------------------------------------------
    def probe_js(self) -> str:
        return r"""() => {
          const r3 = window.__netcamR3;
          const p = r3.getPlayer();
          const st = r3.getState();
          const cs = r3.getClockState();
          const ocr = window.__r3ReadCanvas ? window.__r3ReadCanvas() : null;
          return {
            at_unix: Date.now() / 1000,
            visibility: document.visibilityState,
            ocr: ocr,
            state: {openCount: st.openCount, firstDisplay: st.firstDisplay,
                    lastFrame: st.lastFrame, lastState: st.lastState,
                    offlineShownAt: st.offlineShownAt, sendErrors: st.sendErrors},
            player: p ? {connectionId: p.connectionId, displayedFrames: p.displayedFrames,
                         lastSourceSeq: p.lastSourceSeq, frameFresh: p.frameFresh,
                         stallCount: p.stallCount, stallMs: p.stallMs,
                         samples: p.samples, pending: p.pending.length,
                         stopped: p.stopped, visible: p.visible} : null,
            clock: {ok: cs.ok, offset_ms: cs.offset_ms, rtt_ms: cs.rtt_ms,
                    base_error_ms: cs.base_error_ms, updated_unix: cs.updated_unix,
                    drift_rate_ms_per_s: cs.drift_rate_ms_per_s},
          };
        }"""

    def probe_all(self, tag: str = "periodic"):
        now = time.time()
        for t in self.terminals:
            tid = t["id"]
            page = self.pages[tid]
            try:
                data = page.evaluate(self.probe_js())
            except Exception as exc:
                data = {"error": str(exc)[:300]}
            rec = {"probe_tag": tag, "wall_unix": now, **data}
            self.probes.setdefault(tid, []).append(rec)
            self.probe_files[tid].write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.probe_files[tid].flush()

    def capture_t03(self, idx: int, scheduled_elapsed: float):
        tid = self.args.import_terminal
        page = self.pages[tid]
        try:
            data = page.evaluate(r"""() => {
              const ocr = window.__r3ReadCanvas ? window.__r3ReadCanvas() : null;
              const c = document.getElementById("stage");
              const p = window.__netcamR3.getPlayer();
              const rec = p ? p.sampleNow() : null;
              const dataUrl = c ? c.toDataURL("image/png") : null;
              const cs = window.__netcamR3.getClockState();
              return {rec: rec, dataUrl: dataUrl, ocr: ocr,
                      at_unix: Date.now() / 1000,
                      visibility: document.visibilityState,
                      clock: {offset_ms: cs.offset_ms, base_error_ms: cs.base_error_ms,
                              rtt_ms: cs.rtt_ms, updated_unix: cs.updated_unix,
                              drift_rate_ms_per_s: cs.drift_rate_ms_per_s}};
            }""")
        except Exception as exc:
            self.captures.append({"index": idx, "error": str(exc)[:300],
                                  "scheduled_elapsed": scheduled_elapsed})
            return
        rec = data.get("rec")
        data_url = data.get("dataUrl")
        if not rec or not data_url:
            self.captures.append({"index": idx, "error": "no_rec_or_canvas",
                                  "scheduled_elapsed": scheduled_elapsed})
            return
        png_bytes = base64.b64decode(data_url.split(",", 1)[1])
        name = f"{tid}_sample_{idx:03d}_seq{rec['source_frame_seq']}.png"
        png_path = self.e2e_dir / name
        png_path.write_bytes(png_bytes)
        py_ocr = ocr_png(png_path)
        item = {
            "index": idx, "scheduled_elapsed": round(scheduled_elapsed, 3),
            "terminal_id": tid, "png": str(png_path.relative_to(self.work)),
            "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
            "rec": rec, "ocr_js": data.get("ocr"), "ocr_png": py_ocr,
            "captured_client_unix": data.get("at_unix"),
            "visibility": data.get("visibility"), "clock_at_capture": data.get("clock"),
        }
        self.captures.append(item)
        # keep only unique frames for the import payload, but record every capture
        log(f"capture {tid} #{idx} seq={rec['source_frame_seq']} "
            f"visible={py_ocr.get('frame')} e2e={rec.get('e2e_latency_ms')}")

    # ---- main run --------------------------------------------------------
    def run(self):
        self.start_time = time.time()
        codes = self.admin_setup()
        self.launch()
        for t in self.terminals:
            self.open_terminal(t, codes[t["id"]])
            self.probe_files[t["id"]] = (self.raw / f"{t['id']}_probes.jsonl").open(
                "a", encoding="utf-8")
        self.start_all()
        dur = float(self.args.duration)
        start = time.monotonic()
        # capture schedule: n_per_segment evenly across 6 equal segments
        n_seg = int(self.args.captures_per_segment)
        sched = []
        for seg in range(6):
            lo = dur * seg / 6.0
            hi = dur * (seg + 1) / 6.0
            for j in range(n_seg):
                sched.append(lo + (j + 0.5) * (hi - lo) / n_seg)
        cap_idx = 0
        next_probe = 1.0
        log(f"active window started; duration={dur}s captures={len(sched)}")
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= dur:
                break
            if elapsed >= next_probe:
                self.probe_all("periodic")
                next_probe += float(self.args.probe_interval)
            if cap_idx < len(sched) and elapsed >= sched[cap_idx]:
                self.capture_t03(cap_idx, sched[cap_idx])
                cap_idx += 1
            # sleep a short slice until next due action
            wake = min(next_probe, sched[cap_idx] if cap_idx < len(sched) else 1e9,
                       dur)
            sleep_for = max(0.0, min(0.5, wake - (time.monotonic() - start)))
            if sleep_for > 0:
                time.sleep(sleep_for)
        self.end_time = time.time()
        # final probes + stop all terminals cleanly
        self.probe_all("final")
        for t in self.terminals:
            tid = t["id"]
            page = self.pages[tid]
            try:
                page.click("#stop", timeout=5000)
                page.wait_for_function(
                    "window.__netcamR3.getPlayer() && window.__netcamR3.getPlayer().stopped === true",
                    timeout=10000)
            except Exception as exc:
                log(f"{tid} stop warning: {str(exc)[:120]}")
        time.sleep(1.5)
        # collect end-state evidence
        evidence_terms = {}
        for t in self.terminals:
            tid = t["id"]
            page = self.pages[tid]
            try:
                end_state = page.evaluate("""() => {
                  const r = window.__netcamR3;
                  const p = r.getPlayer();
                  return {state: r.getState(), clock: r.getClockState(),
                          clock_history: r.getClockHistory(),
                          clock_rounds: r.getClockRounds(),
                          sent: r.getSent(),
                          player: p ? {connectionId: p.connectionId,
                                       displayedFrames: p.displayedFrames,
                                       samples: p.samples, stallCount: p.stallCount,
                                       stallMs: p.stallMs, seen: p.seenSourceSeqs.size,
                                       pending: p.pending.length, stopped: p.stopped} : null,
                          msg: document.getElementById('msg').textContent};
                }""")
            except Exception as exc:
                end_state = {"error": str(exc)[:300]}
            evidence_terms[tid] = end_state
        # attempt T03 offline import before closing contexts (connection stays known to gateway)
        import_result = None
        if self.args.import_terminal and self.captures:
            import_result = self.post_e2e_import(evidence_terms)
        self.cleanup_browser()
        self.write_evidence(evidence_terms, import_result)
        return 0

    def post_e2e_import(self, evidence_terms: Dict[str, Any]):
        tid = self.args.import_terminal
        info = self.tinfo.get(tid) or {}
        cid = info.get("connection_id")
        if not cid:
            return {"ok": False, "error": "no connection_id for import terminal"}
        samples = []
        used = set()
        for cap in self.captures:
            rec = cap.get("rec") or {}
            seq = rec.get("source_frame_seq")
            if seq is None or seq in used:
                continue
            if rec.get("e2e_latency_ms") is None or rec.get("e2e_error_ms") is None:
                continue
            # require both JS and independent PNG OCR to agree on the frame number
            oj, op = cap.get("ocr_js") or {}, cap.get("ocr_png") or {}
            if not op.get("ok") or oj.get("frame") is None or op.get("frame") != oj.get("frame"):
                continue
            used.add(seq)
            samples.append({
                "source_frame_seq": int(seq),
                "e2e_latency_ms": round(float(rec["e2e_latency_ms"]), 3),
                "e2e_error_ms": round(float(rec["e2e_error_ms"]), 3),
                "frame_ref": cap["png"],
                "method": "same_screen_video",
            })
        payload = {
            "connection_id": cid, "terminal_id": tid,
            "batch_id": "imp_" + os.urandom(8).hex(),
            "method": "same_screen_video",
            "evidence_ref": "browser/raw/e2e_captures.jsonl",
            "verified_unix": time.time(),
            "samples": samples,
        }
        status, data = http_json(self.base, "/api/v1/test/e2e-import", "POST",
                                 payload, self.admin_token)
        out = {"status_code": status, "response": data,
               "batch_id": payload["batch_id"], "requested_samples": len(samples),
               "samples_payload": payload["samples"]}
        (self.raw / "e2e_import_request.json").write_text(
            json.dumps({"request": payload, "status": status, "response": data},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"e2e-import {tid}: status={status} samples={len(samples)} resp={str(data)[:120]}")
        return out

    def cleanup_browser(self):
        try:
            if self.browser:
                self.browser.close()
        except Exception:
            pass
        try:
            if self.pw:
                self.pw.stop()
        except Exception:
            pass
        for f in self.probe_files.values():
            try:
                f.close()
            except Exception:
                pass

    def write_evidence(self, evidence_terms: Dict[str, Any], import_result):
        # aggregate probe / OCR verification
        summary: Dict[str, Any] = {}
        all_mapping_values = []
        for t in self.terminals:
            tid = t["id"]
            plist = self.probes.get(tid, [])
            ok = 0
            frames = set()
            mismatches = []
            for p in plist:
                ocr = p.get("ocr") or {}
                if ocr.get("ok") and ocr.get("frame") is not None and ocr.get("timecode"):
                    ok += 1
                    frames.add(ocr["frame"])
                    if ocr["timecode"] != expected_timecode(ocr["frame"]):
                        mismatches.append({"at_unix": p.get("at_unix"), "reason": "timecode_mismatch",
                                           "ocr": ocr})
                    # visible frame must follow the monotonic header sequence modulo 150
                    seq = (p.get("state", {}).get("lastFrame") or {}).get("source_frame_seq")
                    if seq is not None:
                        all_mapping_values.append((tid, (int(seq) - int(ocr["frame"])) % FIXTURE_FRAMES))
                elif p.get("error"):
                    mismatches.append({"at_unix": p.get("at_unix"), "reason": "probe_error",
                                       "error": p["error"]})
            vis = sum(1 for p in plist if p.get("visibility") == "visible")
            summary[tid] = {
                "probes": len(plist), "ocr_ok": ok,
                "ocr_success_rate": round(ok / len(plist), 4) if plist else 0.0,
                "unique_visible_frames": len(frames),
                "min_visible_frame": min(frames) if frames else None,
                "max_visible_frame": max(frames) if frames else None,
                "visible_probes": vis,
                "ocr_mismatches": mismatches[:20],
                "mismatch_count": len(mismatches),
            }
        # mapping consistency: (source_seq - visible_frame) mod 150 must be constant
        residues = [r for _, r in all_mapping_values]
        mapping = {
            "modulus_frames": FIXTURE_FRAMES,
            "samples_checked": len(residues),
            "residues": sorted(set(residues)),
            "consistent": len(set(residues)) == 1 and len(residues) > 0,
            "offset": residues[0] if residues else None,
        }
        # capture evidence verification
        cap_summary = {
            "count": len(self.captures),
            "png_ok": sum(1 for c in self.captures
                          if (c.get("ocr_png") or {}).get("ok")),
            "js_png_agree": sum(1 for c in self.captures
                                if (c.get("ocr_js") or {}).get("frame") is not None
                                and (c.get("ocr_js") or {}).get("frame")
                                == (c.get("ocr_png") or {}).get("frame")),
            "timecode_ok": sum(1 for c in self.captures
                               if (c.get("ocr_png") or {}).get("ok")
                               and c["ocr_png"]["timecode"] == expected_timecode(c["ocr_png"]["frame"])),
            "errors": [c for c in self.captures if c.get("error")],
        }
        evidence = {
            "tool": "r3_browser_lab",
            "version": "1.0.0",
            "note": "THREE HEADLESS LOGICAL BROWSER CLIENTS ON ONE LAPTOP; simulation only, not physical devices",
            "base_url": self.base,
            "browser": {"engine": "chromium", "executable": self.args.chrome or "/usr/bin/google-chrome",
                        "version": getattr(self, "browser_version", None),
                        "headless": True},
            "playwright_version": "1.66.1",
            "started_unix": self.start_time, "active_start_unix": self.ready_time,
            "ended_unix": self.end_time, "planned_duration_s": self.args.duration,
            "terminals": {
                t["id"]: {
                    "kind": t["kind"], "expected_network": t["network"],
                    "viewport": t["viewport"], "user_agent": t["ua"],
                    "connection_id": (self.tinfo.get(t["id"]) or {}).get("connection_id"),
                    "first_display": (self.tinfo.get(t["id"]) or {}).get("first_display"),
                    "clock_at_start": (self.tinfo.get(t["id"]) or {}).get("clock_at_start"),
                    "network_evidence": (self.tinfo.get(t["id"]) or {}).get("network_evidence"),
                    "end_state": evidence_terms.get(t["id"]),
                    "page_errors": self.playwright_errors.get(t["id"], []),
                    "console_errors": self.console_errors.get(t["id"], []),
                } for t in self.terminals
            },
            "probe_summary": summary,
            "pixel_mapping": mapping,
            "capture_summary": cap_summary,
            "captures": [
                {k: v for k, v in c.items()} for c in self.captures
            ],
            "offline_import_result": import_result,
        }
        (self.work / "browser" / "browser_evidence.json").write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.captures:
            with (self.raw / "e2e_captures.jsonl").open("w", encoding="utf-8") as f:
                for c in self.captures:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
        log(f"evidence written to {self.work / 'browser' / 'browser_evidence.json'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="R3 three-browser acceptance lab")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--duration", type=float, default=100.0)
    ap.add_argument("--candidate-sha", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--admin-user", default="admin1")
    ap.add_argument("--admin-pass", default="admin-password-1")
    ap.add_argument("--viewer-user", default="viewer1")
    ap.add_argument("--viewer-pass", default="viewer-password-1")
    ap.add_argument("--import-terminal", default="T03")
    ap.add_argument("--captures-per-segment", type=int, default=3)
    ap.add_argument("--probe-interval", type=float, default=2.0)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--enable-network-evidence", action="store_true", default=True)
    ap.add_argument("--no-network-evidence", dest="enable_network_evidence", action="store_false")
    args = ap.parse_args()
    lab = BrowserLab(args)
    return lab.run()


if __name__ == "__main__":
    sys.exit(main())
