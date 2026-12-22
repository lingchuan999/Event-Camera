#!/usr/bin/env python3
"""Phase 5.0-R3 controlled fault-injection batches (single browser terminal T01).

Each scenario starts its own isolated stack (mock RTSP / event_sim / gateway on Jetson
loopback + SSH tunnel), runs one real headless Chrome client on accept.html/player.js,
applies a controlled fault, records observable results, and stops only owned processes.
Evidence is written under /home/cuizhekai/Projects/EventCamera-R3-Evidence/faults/.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import r3_browser_run as R  # noqa: E402
from r3_browser_lab import http_json, JS_OCR, log, sha256_file  # noqa: E402

FAULT_BASE = Path("/home/cuizhekai/Projects/EventCamera-R3-Evidence/faults")
VENV_PY = ROOT / ".venv-r3" / "bin" / "python"


class Stack:
    def __init__(self, name: str, *, mock_extra: str = "", backend_extra: str = "",
                 sha: str = ""):
        self.name = name
        self.sha = sha or R.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
        utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.work = FAULT_BASE / f"{name}_{utc}_{os.urandom(2).hex()}"
        self.work.mkdir(parents=True, exist_ok=True)
        self.evidence = self.work / "evidence"
        self.runtime = self.work / "runtime"
        (self.evidence / "logs").mkdir(parents=True, exist_ok=True)
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.tag = self.work.name
        self.rdir = f"/tmp/r3faults/{self.tag}"
        self.mock_extra = mock_extra
        self.backend_extra = backend_extra or "--no-trt --no-export --cpu"
        self.run_id = "run_" + os.urandom(8).hex()
        self.tunnel = None
        self.pids = {}
        self.ports = {}
        self.base = ""
        self.health = ""

    def start(self, duration: int = 180, reuse_rdir: str | None = None):
        R.ssh(f"rm -rf {self.rdir} && mkdir -p {self.rdir}/logs")
        R.write_users(self.rdir, "viewer1", "viewer-password-1", "admin1", "admin-password-1")
        if reuse_rdir:
            fixture = f"{reuse_rdir}/fixture.h264"
        else:
            fixture = f"{self.rdir}/fixture.h264"
            R.ssh(f"cd /tmp/r3build && python3 -B tools/make_r3_fixture.py --out {fixture} "
                  f"--frames 150 --width 1280 --height 720 --fps 25")
        self.fixture = fixture
        rtsp, backend, gw = R.remote_free_ports(3)
        lport = R.free_port_local()
        self.ports = {"rtsp": rtsp, "backend": backend, "gateway": gw, "local": lport}
        R.ssh(f"cd /tmp/r3build; nohup python3 -B tools/mock_rtsp_source.py --fixture {fixture} "
              f"--host 127.0.0.1 --port {rtsp} --path test --fps 25 --max-seconds {duration} --quiet "
              f"{self.mock_extra} > {self.rdir}/mock.log 2>&1 < /dev/null & echo $! > {self.rdir}/mock.pid")
        time.sleep(1.2)
        R.ssh(f"cd /tmp/r3build; nohup ./build/event_sim --source rtsp://127.0.0.1:{rtsp}/test "
              f"--port {backend} --bind 127.0.0.1 {self.backend_extra} "
              f"> {self.rdir}/backend.log 2>&1 < /dev/null & echo $! > {self.rdir}/backend.pid")
        time.sleep(3.0)
        R.ssh(f"cd /tmp/r3build; nohup python3 -B netcam/gateway.py --host 127.0.0.1 --port {gw} "
              f"--backend-host 127.0.0.1 --backend-port {backend} --users {self.rdir}/users.json "
              f"--log-dir {self.rdir}/logs --run-id {self.run_id} --scenario simulated "
              f"--candidate-sha {self.sha} --health-interval 5 > {self.rdir}/gateway.log 2>&1 < /dev/null "
              f"& echo $! > {self.rdir}/gateway.pid")
        time.sleep(1.5)
        for n in ("mock", "backend", "gateway"):
            self.pids[n] = int(R.ssh(f"cat {self.rdir}/{n}.pid").stdout.decode().strip())
        self.tunnel = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
             "-L", f"127.0.0.1:{lport}:127.0.0.1:{gw}", "jetson"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.base = f"http://127.0.0.1:{lport}"
        deadline = time.time() + 30
        last = None
        while time.time() < deadline:
            if self.tunnel.poll() is not None:
                raise RuntimeError("tunnel died: " + self.tunnel.stderr.read().decode()[:300])
            try:
                with urllib.request.urlopen(self.base + "/api/v1/health", timeout=2) as r:
                    h = json.loads(r.read().decode())
                last = h
                if h.get("stream_state") == "online" and h.get("backend_reachable"):
                    self.health = h
                    return
            except Exception as exc:
                last = str(exc)
            time.sleep(0.4)
        raise RuntimeError(f"stack not online: {last}")

    def restart_backend(self, log_suffix: str = "backend_restart.log"):
        port = self.ports["backend"]
        rtsp = self.ports["rtsp"]
        R.ssh(f"cd /tmp/r3build; nohup ./build/event_sim --source rtsp://127.0.0.1:{rtsp}/test "
              f"--port {port} --bind 127.0.0.1 {self.backend_extra} "
              f"> {self.rdir}/{log_suffix} 2>&1 < /dev/null & echo $! > {self.rdir}/backend_restart.pid")
        time.sleep(0.8)
        pid = int(R.ssh(f"cat {self.rdir}/backend_restart.pid").stdout.decode().strip())
        self.pids["backend_restart"] = pid
        return pid

    def restart_gateway(self):
        port = self.ports["gateway"]
        backend = self.ports["backend"]
        R.ssh(f"cd /tmp/r3build; nohup python3 -B netcam/gateway.py --host 127.0.0.1 --port {port} "
              f"--backend-host 127.0.0.1 --backend-port {backend} --users {self.rdir}/users.json "
              f"--log-dir {self.rdir}/logs --run-id {self.run_id} --scenario simulated "
              f"--candidate-sha {self.sha} --health-interval 5 > {self.rdir}/gateway_restart.log 2>&1 "
              f"< /dev/null & echo $! > {self.rdir}/gateway_restart.pid")
        time.sleep(1.2)
        pid = int(R.ssh(f"cat {self.rdir}/gateway_restart.pid").stdout.decode().strip())
        self.pids["gateway_restart"] = pid
        return pid

    def kill_pid(self, pid: int):
        R.ssh(f"kill {pid} 2>/dev/null || true")

    def collect(self, keep_remote: bool = False):
        try:
            R.collect_remote_dir(self.rdir, self.evidence, self.runtime)
        except Exception as exc:
            log(f"collect warning: {exc}")

    def stop(self):
        try:
            R.cleanup_stack(self.rdir, self.pids, "/tmp/r3build")
        except Exception as exc:
            log(f"cleanup warning: {exc}")
        if self.tunnel is not None:
            try:
                self.tunnel.terminate()
                self.tunnel.wait(timeout=4)
            except Exception:
                try:
                    self.tunnel.kill()
                except Exception:
                    pass


def admin_register(base: str, tid: str = "T01", kind: str = "desktop",
                   network: str = "lan"):
    st, data = http_json(base, "/api/v1/auth/login", "POST", {
        "username": "admin1", "password": "admin-password-1", "device_name": "fault-admin"})
    assert st == 200, data
    tok = data["session_id"]
    now = time.time()
    st, d = http_json(base, "/api/v1/test/registry", "POST", {
        "terminal_id": tid, "expected_kind": kind, "expected_network": network,
        "verification_method": "operator_photo_and_serial",
        "verification_ref": f"evidence/terminals/{tid}.jpg",
        "verified_unix": now - 600, "verified_until_unix": now + 3600}, tok)
    assert st == 200, d
    return tok, d["terminal_code"]


def launch_browser():
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                 args=["--no-sandbox", "--disable-background-timer-throttling",
                                       "--disable-backgrounding-occluded-windows",
                                       "--disable-renderer-backgrounding"])
    return pw, browser


def open_accept(browser, base: str, tid: str, code: str, network: str = "lan"):
    ctx = browser.new_context(viewport={"width": 1366, "height": 900})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append("pageerror:" + str(e)[:300]))
    page.on("console", lambda m: errors.append("console:" + m.text[:200])
            if m.type == "error" and "401" not in m.text and "409" not in m.text else None)
    page.goto(base + "/login.html", wait_until="domcontentloaded")
    page.fill("#username", "viewer1")
    page.fill("#password", "viewer-password-1")
    page.fill("#device_name", f"fault-{tid}")
    page.route("**/api/v1/stream/live*", lambda route: route.abort())
    page.click("#submit")
    page.wait_for_url(lambda u: "/login" not in u, timeout=10000)
    page.goto(base + "/accept.html", wait_until="domcontentloaded")
    page.unroute("**/api/v1/stream/live*")
    page.evaluate(JS_OCR)
    page.select_option("#network", network)
    page.fill("#terminalId", tid)
    page.fill("#terminalCode", code)
    page.click("#enroll")
    page.wait_for_function("!document.getElementById('start').disabled", timeout=10000)
    page.evaluate("window.__netcamR3.syncClock()")
    page.wait_for_function("window.__netcamR3.getClockState().ok === true", timeout=15000)
    page.click("#start")
    page.wait_for_function("window.__netcamR3.getState().firstDisplay !== null", timeout=20000)
    return ctx, page, errors


def page_probe(page):
    return page.evaluate(r"""() => {
      const r = window.__netcamR3; const p = r.getPlayer(); const st = r.getState();
      const ocr = window.__r3ReadCanvas ? window.__r3ReadCanvas() : null;
      return {now: Date.now()/1000, visibility: document.visibilityState,
              msg: document.getElementById('msg').textContent,
              state: {openCount: st.openCount, lastState: st.lastState,
                      offlineShownAt: st.offlineShownAt,
                      firstDisplay: st.firstDisplay, lastFrame: st.lastFrame},
              player: p ? {connectionId: p.connectionId, displayedFrames: p.displayedFrames,
                           lastSourceSeq: p.lastSourceSeq, frameFresh: p.frameFresh,
                           stallCount: p.stallCount, stallMs: p.stallMs,
                           samples: p.samples, pending: p.pending.length,
                           stopped: p.stopped, visible: p.visible} : null,
              ocr: ocr};
    }""")


def stop_page(page):
    try:
        page.click("#stop", timeout=4000)
        page.wait_for_function("window.__netcamR3.getPlayer() && window.__netcamR3.getPlayer().stopped === true",
                               timeout=8000)
    except Exception:
        pass
    time.sleep(0.8)


def finish_stack(st: Stack, result: dict, logs_analysis=None):
    st.collect()
    st.stop()
    if logs_analysis:
        result["logs"] = logs_analysis
    result["finished_unix"] = time.time()
    (st.work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{st.name}] pass={result.get('pass')} -> {st.work / 'result.json'}")
    return result


def analyze_logs(evidence_logs: Path):
    out = {}
    for name in ("client_sessions.jsonl", "test_registry.jsonl", "test_network_evidence.jsonl"):
        p = evidence_logs / name
        rows = []
        if p.is_file():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out[name] = rows
    return out


def scenario_stream_drop(sha: str):
    st = Stack("stream_drop", sha=sha); st.start(duration=120)
    pw, browser = launch_browser()
    res = {"scenario": "stream_drop_recovery", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        old = page_probe(page)
        old_cid = old["player"]["connectionId"]
        time.sleep(2.0)
        t_kill = time.time()
        st.kill_pid(st.pids["backend"])
        offline = None
        while time.time() - t_kill < 8.0:
            p = page_probe(page)
            sig = p["state"].get("lastState") or {}
            if (p["state"].get("offlineShownAt") and p["state"]["offlineShownAt"] >= t_kill - 0.2) or \
                    "连接中断" in p["msg"] or sig.get("kind") in ("eof", "error", "closed"):
                offline = p
                break
            time.sleep(0.1)
        offline_delay = (time.time() - t_kill) if offline else None
        time.sleep(0.8)
        t_restart = time.time()
        st.restart_backend("backend_restart.log")
        recovered = None
        while time.time() - t_restart < 35.0:
            p = page_probe(page)
            pl = p.get("player") or {}
            if pl.get("connectionId") and pl["connectionId"] != old_cid and (pl.get("displayedFrames") or 0) > 0:
                recovered = p
                break
            time.sleep(0.25)
        recovery_delay = (time.time() - t_restart) if recovered else None
        res.update({
            "old_connection_id": old_cid,
            "new_connection_id": (recovered or {}).get("player", {}).get("connectionId"),
            "offline_detected": bool(offline), "offline_delay_s": round(offline_delay, 3) if offline_delay is not None else None,
            "offline_probe": offline,
            "recovered": bool(recovered), "recovery_delay_s": round(recovery_delay, 3) if recovery_delay is not None else None,
            "recovered_probe": recovered, "page_errors": errors,
            "criteria": {"offline_le_5s": offline_delay is not None and offline_delay <= 5.0,
                         "recovery_le_30s": recovery_delay is not None and recovery_delay <= 30.0,
                         "new_connection_id": bool(recovered and recovered["player"]["connectionId"] != old_cid)},
        })
        res["pass"] = all(res["criteria"].values())
        stop_page(page)
        ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    logs = analyze_logs(st.evidence / "logs") if (st.evidence / "logs").exists() else {}
    # log analysis after collect
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    res["log_summary"] = {
        "proxy_first_connections": sorted({r.get("connection_id") for r in cs if r.get("event") == "proxy_first_frame"}),
        "proxy_closed": [(r.get("connection_id"), r.get("frames_received")) for r in cs if r.get("event") == "proxy_stream_closed"],
        "session_ends": [(r.get("connection_id"), r.get("reason")) for r in cs if r.get("event") == "session_end"],
    }
    return st, res


def scenario_frozen(sha: str):
    st = Stack("frozen_old_frames", mock_extra="--freeze-after 12", sha=sha)
    st.start(duration=120)
    pw, browser = launch_browser()
    res = {"scenario": "frozen_old_frames", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        polls = []
        t0 = time.time()
        while time.time() - t0 < 22.0:
            p = page_probe(page)
            p["t_rel"] = round(time.time() - t0, 2)
            polls.append(p)
            time.sleep(0.5)
        # detect a sustained frozen window: OCR visible frame constant while header seq changes
        frozen_window = []
        for i in range(1, len(polls)):
            a, b = polls[i - 1], polls[i]
            fa, fb = (a.get("ocr") or {}).get("frame"), (b.get("ocr") or {}).get("frame")
            sa, sb = (a.get("player") or {}).get("lastSourceSeq"), (b.get("player") or {}).get("lastSourceSeq")
            if fa is not None and fa == fb and sa != sb:
                frozen_window.append((a["t_rel"], b["t_rel"]))
        # aggregate longest contiguous frozen stretch
        def window_stats(items):
            if not items:
                return None
            start = polls[0]["t_rel"]
            return items
        # find all polls in the frozen stretch after t_rel >= 4
        frozen_polls = []
        for i in range(1, len(polls)):
            a, b = polls[i - 1], polls[i]
            fa, fb = (a.get("ocr") or {}).get("frame"), (b.get("ocr") or {}).get("frame")
            sa, sb = (a.get("player") or {}).get("lastSourceSeq"), (b.get("player") or {}).get("lastSourceSeq")
            if fa is not None and fa == fb and sa != sb:
                if not frozen_polls:
                    frozen_polls.extend([a, b])
                else:
                    frozen_polls.append(b)
        stats = None
        if frozen_polls:
            frames = sorted({(p.get("ocr") or {}).get("frame") for p in frozen_polls})
            dfs = [(p.get("player") or {}).get("displayedFrames") for p in frozen_polls]
            seqs = [(p.get("player") or {}).get("lastSourceSeq") for p in frozen_polls]
            stats = {
                "start_rel": frozen_polls[0]["t_rel"], "end_rel": frozen_polls[-1]["t_rel"],
                "probe_count": len(frozen_polls), "unique_visible_frames": len(frames),
                "visible_frame_values": frames,
                "displayed_frames_first_last": [dfs[0], dfs[-1]],
                "displayed_delta": (dfs[-1] - dfs[0]) if dfs[0] is not None and dfs[-1] is not None else None,
                "header_seq_first_last": [seqs[0], seqs[-1]],
                "header_seq_advanced": seqs[0] != seqs[-1],
                "frame_fresh_values": [(p.get("player") or {}).get("frameFresh") for p in frozen_polls],
            }
        pre_frames = {(p.get("ocr") or {}).get("frame") for p in polls if p["t_rel"] < 4 and (p.get("ocr") or {}).get("ok")}
        res.update({
            "polls": polls, "pre_playback_unique_visible_frames": len(pre_frames),
            "frozen_stats": stats, "page_errors": errors,
        })
        ok = bool(stats and stats["probe_count"] >= 3 and stats["unique_visible_frames"] == 1
                  and stats["displayed_delta"] == 0 and stats["header_seq_advanced"])
        res["criteria"] = {
            "normal_playback_before_freeze": len(pre_frames) >= 2,
            "frozen_unique_visible_frames_stays_one": bool(stats and stats["unique_visible_frames"] == 1),
            "displayed_frames_do_not_advance_while_bytes_arrive": bool(stats and stats["displayed_delta"] == 0),
            "bytes_or_header_still_arriving": bool(stats and stats["header_seq_advanced"]),
        }
        res["pass"] = ok and len(pre_frames) >= 2
        stop_page(page); ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    return st, res


def scenario_corrupted_image():
    from PIL import Image
    work = FAULT_BASE / f"corrupted_image_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    work.mkdir(parents=True, exist_ok=True)
    jpgs = []
    for color in ((200, 40, 40), (40, 200, 40), (40, 40, 200)):
        im = Image.new("RGB", (640, 360), color)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=80); jpgs.append(buf.getvalue())
    frames = [jpgs[0], b"NOT_A_VALID_JPEG" * 100, jpgs[2]]
    state = {"requests": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path.startswith("/player.js"):
                data = (ROOT / "netcam" / "web" / "player.js").read_bytes()
                self.send_response(200); self.send_header("Content-Type", "application/javascript")
                self.send_header("Content-Length", str(len(data))); self.end_headers()
                self.wfile.write(data); return
            if self.path.startswith("/test.html"):
                html = b"""<!doctype html><canvas id="stage"></canvas><script src="/player.js"></script>
<script>
window.__events=[]; window.__first=null;
const p=new VerifiablePlayer({canvas:document.getElementById('stage'), url:'/mock_stream',
  onFirstDisplay:d=>{window.__first=d;}, onFrame:f=>{window.__events.push(f);}});
window.__player=p; p.start();
</script>"""
                self.send_response(200); self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html))); self.end_headers()
                self.wfile.write(html); return
            if self.path.startswith("/mock_stream"):
                state["requests"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("X-Connection-Id", "con_1234567890abcdef")
                self.send_header("X-Terminal-Id", "T01")
                self.send_header("X-Gateway-Clock-Id", "gwc_1234567890abcdef")
                self.send_header("X-Run-Id", "run_1234567890abcdef")
                self.end_headers()
                for i, body in enumerate(frames):
                    try:
                        head = (f"--frame\r\nContent-Type: image/jpeg\r\nX-Frame-Seq: {i+1}\r\n"
                                f"X-Frame-Fresh: 1\r\nX-Frame-Unix: {time.time():.6f}\r\n"
                                f"Content-Length: {len(body)}\r\n\r\n").encode()
                        self.wfile.write(head + body + b"\r\n"); self.wfile.flush()
                    except Exception:
                        break
                    time.sleep(0.25)
                return
            self.send_response(404); self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    pw, browser = launch_browser()
    res = {"scenario": "corrupted_image", "pass": False}
    try:
        ctx = browser.new_context(viewport={"width": 1366, "height": 900})
        page = ctx.new_page()
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)[:300]))
        page.goto(f"http://127.0.0.1:{port}/test.html", wait_until="domcontentloaded")
        page.wait_for_timeout(1800)
        out = page.evaluate("""() => {
          const p = window.__player;
          return {displayedFrames: p.displayedFrames, samples: p.samples,
                  pending: p.pending, frames: window.__events, first: window.__first,
                  stallCount: p.stallCount, stallMs: p.stallMs};
        }""")
        dec_events = [r for r in out.get("pending", []) if r.get("event") == "client_event"
                      and r.get("kind") == "decode_error"]
        res.update({"result": out, "decode_error_events": dec_events,
                    "page_errors": errs, "requests": state["requests"],
                    "criteria": {"three_frames_sent": state["requests"] >= 1,
                                 "displayed_frames_equals_2": out.get("displayedFrames") == 2,
                                 "decode_error_recorded": len(dec_events) == 1,
                                 "corrupt_frame_not_counted": out.get("displayedFrames") == 2}})
        res["pass"] = all(res["criteria"].values())
        res["note"] = "real Chrome createImageBitmap decode path; frame 2 body intentionally invalid JPEG"
        ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
        srv.shutdown()
        srv.server_close()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[corrupted_image] pass={res['pass']} -> {work / 'result.json'}")
    return res


def scenario_hidden(sha: str):
    st = Stack("hidden_page", sha=sha); st.start(duration=90)
    pw, browser = launch_browser()
    res = {"scenario": "hidden_page", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        time.sleep(1.5)
        before = page_probe(page)
        page.evaluate("""() => {
          Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'hidden'});
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        time.sleep(2.6)
        hidden = page_probe(page)
        page.evaluate("""() => {
          Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'visible'});
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        time.sleep(2.6)
        visible = page_probe(page)
        res.update({"before": before, "hidden": hidden, "visible_again": visible,
                    "page_errors": errors,
                    "note": "headless Chrome pages all report visible; the page's real visibilitychange handler is exercised with visibilityState overridden (limitation recorded, not an OS tab hide)"})
        stop_page(page); ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    hbs = [r for r in cs if r.get("event") == "playback_heartbeat"]
    vis_false = [r for r in hbs if r.get("visible") is False]
    res["log_summary"] = {"heartbeats": len(hbs),
                          "heartbeats_visible_false": len(vis_false),
                          "visible_false_lines": [r.get("ts_mono") for r in vis_false[:5]]}
    res["criteria"] = {
        "player_visible_false_after_hidden_event": (hidden.get("player") or {}).get("visible") is False,
        "heartbeat_visible_false_logged": len(vis_false) >= 1,
        "visible_restored": (visible.get("player") or {}).get("visible") is True,
    }
    res["pass"] = all(res["criteria"].values())
    return st, res


def scenario_manual_refresh(sha: str):
    st = Stack("manual_refresh", sha=sha); st.start(duration=90)
    pw, browser = launch_browser()
    res = {"scenario": "manual_refresh", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        time.sleep(1.5)
        before = page_probe(page)
        cid = before["player"]["connectionId"]
        page.evaluate("window.__netcamR3.noteManualRefresh()")
        time.sleep(2.5)
        after = page_probe(page)
        # reload triggers pagehide -> sendBeacon session_end(page_unload)
        page.reload(wait_until="domcontentloaded")
        time.sleep(1.2)
        res.update({"before": before, "after_refresh": after, "connection_id": cid,
                    "reloaded": True, "page_errors": errors})
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    refresh_rows = [r for r in cs if r.get("event") == "client_event" and r.get("kind") == "manual_refresh"]
    page_unload = [r for r in cs if r.get("event") == "session_end" and r.get("reason") == "page_unload"]
    closed = [r for r in cs if r.get("event") == "proxy_stream_closed"]
    res["log_summary"] = {
        "manual_refresh_rows": [{k: r.get(k) for k in ("ts_mono", "client_seq", "kind", "source_frame_seq", "connection_id", "visible")} for r in refresh_rows],
        "session_end_page_unload": [{k: r.get(k) for k in ("ts_mono", "reason", "connection_id", "displayed_frames")} for r in page_unload],
        "proxy_stream_closed": len(closed),
    }
    res["criteria"] = {
        "manual_refresh_event_logged": len(refresh_rows) >= 1,
        "page_unload_terminal_logged": len(page_unload) >= 1,
        "connection_closed": len(closed) >= 1,
    }
    res["pass"] = all(res["criteria"].values())
    return st, res


def scenario_connection_switch(sha: str):
    st = Stack("connection_switch", sha=sha); st.start(duration=100)
    pw, browser = launch_browser()
    res = {"scenario": "connection_switch", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        time.sleep(1.5)
        before = page_probe(page)
        old_cid = before["player"]["connectionId"]
        page.evaluate("window.__netcamR3.noteEvent('network_change', 'lan->cellular')")
        time.sleep(1.0)
        # force reconnect via brief backend restart (new connection id)
        old_backend = st.pids["backend"]
        st.kill_pid(old_backend)
        time.sleep(0.6)
        st.restart_backend("backend_switch.log")
        t0 = time.time()
        new = None
        while time.time() - t0 < 25:
            p = page_probe(page)
            pl = p.get("player") or {}
            if pl.get("connectionId") and pl["connectionId"] != old_cid and (pl.get("displayedFrames") or 0) > 0:
                new = p; break
            time.sleep(0.25)
        res.update({"before": before, "after": new, "old_connection_id": old_cid,
                    "new_connection_id": (new or {}).get("player", {}).get("connectionId"),
                    "switch_delay_s": round(time.time() - t0, 2), "page_errors": errors})
        time.sleep(1.5)
        stop_page(page); ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    nchange = [r for r in cs if r.get("event") == "client_event" and r.get("kind") == "network_change"]
    conn_ids = []
    for r in cs:
        cid = r.get("connection_id")
        if cid and cid not in conn_ids:
            conn_ids.append(cid)
    supports = [r.get("connection_id") for r in cs if r.get("event") == "proxy_first_frame"]
    # each connection's first client record must start at client_seq 1
    first_seq = {}
    for r in cs:
        cid = r.get("connection_id")
        if cid and r.get("client_seq") is not None:
            first_seq.setdefault(cid, r.get("client_seq"))
    res["log_summary"] = {
        "network_change_rows": [{k: r.get(k) for k in ("ts_mono", "kind", "detail", "connection_id", "visible")} for r in nchange],
        "connection_ids": conn_ids, "proxy_first_connections": supports,
        "first_client_seq_by_conn": first_seq,
    }
    res["criteria"] = {
        "new_connection_id_after_switch": bool(res["new_connection_id"] and res["new_connection_id"] != old_cid),
        "network_change_event_logged": len(nchange) >= 1,
        "multiple_connections_observed": len(set(supports)) >= 2,
        "seq_restarts_at_1_per_connection": all(v == 1 for v in first_seq.values()) and len(first_seq) >= 2,
    }
    res["pass"] = all(res["criteria"].values())
    return st, res


def scenario_lost_heartbeat(sha: str):
    st = Stack("lost_heartbeat", sha=sha); st.start(duration=100)
    pw, browser = launch_browser()
    res = {"scenario": "lost_heartbeat", "pass": False}
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        time.sleep(3.0)
        before = page_probe(page)
        blocked = {"active": True}

        def handler(route):
            if blocked["active"]:
                route.abort()
            else:
                route.continue_()

        page.route("**/api/v1/test/report", handler)
        t_block = time.time()
        time.sleep(6.5)
        blocked["active"] = False
        t_restore = time.time()
        page.unroute("**/api/v1/test/report", handler)
        time.sleep(7.0)
        after = page_probe(page)
        res.update({"before": before, "after_restore": after,
                    "block_duration_s": round(t_restore - t_block, 2),
                    "page_errors": errors})
        stop_page(page); ctx.close()
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    hbs = [r for r in cs if r.get("event") == "playback_heartbeat"]
    pts = sorted((r.get("ts_mono"), r.get("displayed_frames"), r.get("source_frame_seq"))
                 for r in hbs if r.get("ts_mono") is not None)
    gaps = []
    for i in range(1, len(pts)):
        gaps.append((round(pts[i][0] - pts[i - 1][0], 3), pts[i - 1][0], pts[i][0]))
    max_gap = max((g[0] for g in gaps), default=None)
    res["log_summary"] = {
        "heartbeats": len(hbs), "max_gap_s": max_gap,
        "gaps_gt_3s": [g for g in gaps if g[0] > 3.0][:5],
        "displayed_frames_advance": (pts[-1][1] - pts[0][1]) if len(pts) >= 2 else None,
        "recovered_display_after_gap": bool((res.get("after_restore") or {}).get("player", {}).get("displayedFrames", 0) > 0),
    }
    res["criteria"] = {
        "heartbeat_gap_gt_3s_observed": max_gap is not None and max_gap > 3.0,
        "playback_continued_after_restore": bool(res["log_summary"]["recovered_display_after_gap"]),
    }
    res["pass"] = all(res["criteria"].values())
    return st, res


def scenario_gateway_restart(sha: str):
    st = Stack("gateway_restart", sha=sha); st.start(duration=100)
    pw, browser = launch_browser()
    res = {"scenario": "gateway_restart", "pass": False}
    old_tok = None
    try:
        admin_tok, code = admin_register(st.base)
        ctx, page, errors = open_accept(browser, st.base, "T01", code, "lan")
        time.sleep(1.5)
        before = page_probe(page)
        old_cid = before["player"]["connectionId"]
        old_url = page.url
        t_kill = time.time()
        st.kill_pid(st.pids["gateway"])
        offline = None
        while time.time() - t_kill < 8:
            p = page_probe(page)
            sig = p["state"].get("lastState") or {}
            if "连接中断" in p["msg"] or sig.get("kind") in ("eof", "error", "closed"):
                offline = p; break
            time.sleep(0.1)
        offline_delay = time.time() - t_kill if offline else None
        time.sleep(0.8)
        t_restart = time.time()
        st.restart_gateway()
        # wait for gateway health and for browser to be pushed to login (401 -> login)
        logged_in = False
        redirect_delay = None
        while time.time() - t_restart < 25:
            try:
                path_now = page.evaluate("location.pathname")
            except Exception:
                path_now = ""
            if "login" in path_now:
                logged_in = True
                redirect_delay = time.time() - t_restart
                break
            time.sleep(0.25)
        # old session cookie must be unauthorized on the restarted gateway
        old_cookie_status = None
        try:
            ctx_cookies = ctx.cookies()
            cookie_hdr = "; ".join(f"{c['name']}={c['value']}" for c in ctx_cookies)
            req = urllib.request.Request(st.base + "/api/v1/status")
            req.add_header("Cookie", cookie_hdr)
            with urllib.request.urlopen(req, timeout=4) as r:
                old_cookie_status = r.status
        except urllib.error.HTTPError as e:
            old_cookie_status = e.code
        except Exception as e:
            old_cookie_status = str(e)[:120]
        # new login + stream on restarted gateway -> observe NEW gateway clock/connection id
        status, ld = http_json(st.base, "/api/v1/auth/login", "POST", {
            "username": "viewer1", "password": "viewer-password-1", "device_name": "post-restart"})
        new_cid = None
        new_clock = None
        if status == 200:
            tok = ld["session_id"]
            s2, e2 = http_json(st.base, "/api/v1/test/enroll", "POST",
                               {"terminal_id": "T01", "terminal_code": code}, tok)
            if s2 == 200:
                req = urllib.request.Request(st.base + "/api/v1/stream/live")
                req.add_header("Authorization", "Bearer " + tok)
                try:
                    with urllib.request.urlopen(req, timeout=8) as r:
                        new_cid = r.headers.get("X-Connection-Id")
                        new_clock = r.headers.get("X-Gateway-Clock-Id")
                        r.read(200)
                except Exception as exc:
                    new_clock = "err:" + str(exc)[:100]
        try:
            final_probe = page_probe(page)
        except Exception as exc:
            final_probe = {"error": str(exc)[:200]}
        res.update({
            "before": before, "old_connection_id": old_cid, "old_url": old_url,
            "offline_detected": bool(offline), "offline_delay_s": round(offline_delay, 3) if offline_delay is not None else None,
            "offline_probe": offline, "final_probe_before_close": final_probe,
            "new_gateway_restarted": True, "browser_redirected_to_login": logged_in,
            "redirect_delay_s": round(redirect_delay, 3) if redirect_delay is not None else None,
            "old_session_cookie_status_after_restart": old_cookie_status,
            "new_connection_id": new_cid, "new_gateway_clock_id": new_clock,
            "page_errors": errors,
        })
        try: page.close(); ctx.close()
        except Exception: pass
    finally:
        try: browser.close(); pw.stop()
        except Exception: pass
    st.collect()
    logs = analyze_logs(st.evidence / "logs")
    cs = logs.get("client_sessions.jsonl", [])
    clocks = []
    for r in cs:
        g = r.get("gateway_clock_id")
        if g and g not in clocks: clocks.append(g)
    closed = [r for r in cs if r.get("event") == "proxy_stream_closed"]
    old_clocks = sorted({r.get("gateway_clock_id") for r in cs
                         if r.get("connection_id") == old_cid and r.get("gateway_clock_id")})
    new_clock_rows = [r for r in cs if r.get("gateway_clock_id") == new_clock]
    old_cid_stitched = any(r.get("connection_id") == old_cid for r in new_clock_rows)
    res["log_summary"] = {
        "gateway_clock_ids": clocks,
        "old_connection_clock_ids": old_clocks,
        "proxy_stream_closed": len(closed),
        "old_connection_closed_row": any(r.get("connection_id") == old_cid for r in closed),
        "old_connection_reused_in_new_clock": old_cid_stitched,
    }
    res["criteria"] = {
        "offline_within_5s": res.get("offline_delay_s") is not None and res["offline_delay_s"] <= 5.0,
        "old_cookie_unauthorized_after_restart": old_cookie_status == 401,
        "browser_forced_to_login": logged_in,
        "new_connection_id_differs": bool(new_cid and new_cid != old_cid),
        "new_clock_id_differs": bool(new_clock and old_clocks and new_clock not in old_clocks),
        "old_connection_not_reused_in_new_clock": not old_cid_stitched,
    }
    res["pass"] = all(res["criteria"].values())
    return st, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="all")
    ap.add_argument("--sha", default="")
    args = ap.parse_args()
    R.deploy_tree("working", args.sha or R.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip(),
                  "/tmp/r3build")
    sha = args.sha or R.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
    wanted = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    runners = [
        ("stream_drop", lambda: scenario_stream_drop(sha)),
        ("frozen", lambda: scenario_frozen(sha)),
        ("corrupted", lambda: scenario_corrupted_image()),
        ("hidden", lambda: scenario_hidden(sha)),
        ("manual_refresh", lambda: scenario_manual_refresh(sha)),
        ("connection_switch", lambda: scenario_connection_switch(sha)),
        ("lost_heartbeat", lambda: scenario_lost_heartbeat(sha)),
        ("gateway_restart", lambda: scenario_gateway_restart(sha)),
    ]
    all_res = {}
    for name, fn in runners:
        if wanted and "all" not in wanted and name not in wanted:
            continue
        log(f"=== fault scenario {name} ===")
        try:
            got = fn()
            if isinstance(got, tuple):
                st, res = got
                finish_stack(st, res)
                all_res[name] = {"pass": res.get("pass"), "dir": str(st.work)}
            else:
                all_res[name] = {"pass": got.get("pass")}
        except Exception as exc:
            import traceback
            log(f"scenario {name} error: {type(exc).__name__}: {exc}")
            all_res[name] = {"pass": False, "error": f"{type(exc).__name__}: {exc}",
                             "trace": traceback.format_exc()[-1500:]}
    out = FAULT_BASE / f"summary_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    out.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(all_res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
