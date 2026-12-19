#!/usr/bin/env python3
"""Phase 5.0-R4 controlled fault-injection scenarios on the formal watch page.

Each scenario runs in an isolated Jetson temp stack + own tunnel, uses the real
watch.html/player.js (no player replacement), records observable browser state,
and stops only its own processes within seconds. Result JSON per scenario.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import r4_common as C  # noqa: E402
from r4_common import http_json  # noqa: E402

log = C.log
RUN_ID_BASE = "run_" + os.urandom(8).hex()
SHA = C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()

PROBE_JS = r"""() => {
  const w = window.__netcamWatch;
  if (!w) return {error: 'no_watch'};
  const st = w.getState();
  let ocr = null;
  try { ocr = w.readCanvas(); } catch (e) { ocr = {ok: false, error: String(e)}; }
  return {state: st, ocr: ocr, now_unix: Date.now()/1000};
}"""


def launch_browser():
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch(
        executable_path="/usr/bin/google-chrome", headless=True,
        args=["--no-sandbox", "--disable-background-timer-throttling",
              "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
              "--disable-features=CalculateNativeWinOcclusion"])
    return pw, browser


def open_watch(browser, base: str, tid: str = "T01", viewport=(1366, 768),
               ua: Optional[str] = None, device_name: str = "fault-T01",
               telemetry: bool = True, tier: str = "raw", is_mobile: bool = False):
    kw = {"viewport": {"width": viewport[0], "height": viewport[1]}}
    if ua:
        kw["user_agent"] = ua
    if is_mobile:
        kw["is_mobile"] = True
        kw["has_touch"] = True
    ctx = browser.new_context(**kw)
    if telemetry:
        cfg = json.dumps({"run_id": RUN_ID_BASE, "candidate_sha": SHA, "terminal_id": tid,
                          "expected_tier": tier, "network_kind": "lan"})
        ctx.add_init_script(
            "window.__NETCAM_R4_TELEMETRY__ = true;"
            f"window.__NETCAM_R4_CONFIG__ = {cfg};")
    page = ctx.new_page()
    page.set_default_timeout(20000)
    errors: List[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.goto(base + "/login.html", wait_until="domcontentloaded")
    page.fill("#username", "viewer1")
    page.fill("#password", "viewer-password-1")
    page.fill("#device_name", device_name)
    page.click("#submit")
    page.wait_for_url(lambda u: "/login" not in u, timeout=15000)
    page.wait_for_function(
        "window.__netcamWatch && window.__netcamWatch.getState().displayed_frames >= 1",
        timeout=15000)
    return ctx, page, errors


def probe(page) -> Dict[str, Any]:
    try:
        d = page.evaluate(PROBE_JS)
    except Exception as exc:
        return {"error": str(exc)[:160], "state": {}, "ocr": {}}
    st = d.get("state") or {}
    return {"state": st, "ocr": d.get("ocr") or {}, "now_unix": d.get("now_unix")}


def stop_page(page, ctx):
    try:
        page.click("#logout", timeout=2500)
        page.wait_for_url(lambda u: "/login" in u, timeout=4000)
    except Exception:
        pass
    try:
        ctx.close()
    except Exception:
        pass


def read_logs(work: Path) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for name in ("access.jsonl", "client_sessions.jsonl", "stream_events.jsonl"):
        p = work / "logs" / name
        if p.is_file():
            out[name] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def scenario_stream_drop(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "stream_drop"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_drop", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=120).start()
    res: Dict[str, Any] = {"scenario": "stream_drop", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        time.sleep(1.5)
        base_p = probe(page)
        old_conn = base_p["state"].get("connection_id")
        old_disp = base_p["state"].get("displayed_frames", 0)
        t_kill = time.time()
        stack.kill_pid(stack.pids["backend"])
        offline = None
        while time.time() - t_kill < 8:
            p = probe(page)
            st = p.get("state") or {}
            if st.get("overlay_visible") or st.get("live_badge") in ("离线", "画面停滞") or \
                    "中断" in str(st.get("overlay_text", "")):
                offline = p
                break
            time.sleep(0.05)
        offline_delay = time.time() - t_kill if offline else None
        time.sleep(0.8)
        t_restart = time.time()
        stack.restart_backend("backend_restart.log")
        recovered = None
        while time.time() - t_restart < 30:
            p = probe(page)
            st = p.get("state") or {}
            if (st.get("connection_id") and st["connection_id"] != old_conn
                    and st.get("displayed_frames", 0) > old_disp
                    and st.get("overlay_visible") is False):
                recovered = p
                break
            time.sleep(0.2)
        rec_delay = time.time() - t_restart if recovered else None
        res.update({
            "old_connection_id": old_conn,
            "offline_detected": bool(offline), "offline_delay_s": round(offline_delay, 3) if offline_delay is not None else None,
            "offline_snapshot": {"overlay_visible": (offline or {}).get("state", {}).get("overlay_visible"),
                                 "overlay_text": (offline or {}).get("state", {}).get("overlay_text"),
                                 "live_badge": (offline or {}).get("state", {}).get("live_badge")},
            "recovered": bool(recovered), "recovery_delay_s": round(rec_delay, 3) if rec_delay is not None else None,
            "new_connection_id": (recovered or {}).get("state", {}).get("connection_id"),
            "page_errors": errors,
        })
        res["criteria"] = {
            "offline_within_5s": offline_delay is not None and offline_delay <= 5.0,
            "recovered_within_30s": rec_delay is not None and rec_delay <= 30.0,
            "new_connection_id": bool(recovered and res["new_connection_id"] != old_conn),
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    logs = read_logs(work)
    res["log_summary"] = {
        "stream_opens": len([x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_open"]),
        "proxy_closed": len([x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "proxy_stream_closed"]),
    }
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[stream_drop] pass={res['pass']} offline={res['offline_delay_s']}s recovery={res['recovery_delay_s']}s")
    return res


def scenario_frozen(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "frozen_frames"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_freeze", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=120, mock_extra="--freeze-after 12").start()
    res: Dict[str, Any] = {"scenario": "frozen_frames", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        polls = []
        t0 = time.time()
        while time.time() - t0 < 20:
            p = probe(page)
            p["t"] = round(time.time() - t0, 2)
            polls.append(p)
            time.sleep(0.5)
        # frozen window: OCR frame constant while received_frames keeps increasing
        frozen = []
        for i in range(1, len(polls)):
            a, b = polls[i - 1], polls[i]
            fa, fb = (a.get("ocr") or {}).get("frame"), (b.get("ocr") or {}).get("frame")
            ra, rb = a["state"].get("received_frames", 0), b["state"].get("received_frames", 0)
            da, db = a["state"].get("displayed_frames", 0), b["state"].get("displayed_frames", 0)
            if fa is not None and fa == fb and rb > ra and db == da:
                frozen.append(b)
        st_any = [p["state"] for p in polls]
        overlay_seen = any(s.get("overlay_visible") for s in st_any)
        stale_badge = any(s.get("live_badge") in ("画面停滞", "离线") for s in st_any)
        disp_vals = [p["state"].get("displayed_frames", 0) for p in (frozen or polls)]
        recv_vals = [p["state"].get("received_frames", 0) for p in polls]
        res.update({
            "polls": [{"t": p["t"], "ocr_frame": (p.get("ocr") or {}).get("frame"),
                       "displayed_frames": p["state"].get("displayed_frames"),
                       "received_frames": p["state"].get("received_frames"),
                       "frame_fresh": p["state"].get("frame_fresh"),
                       "overlay_visible": p["state"].get("overlay_visible"),
                       "live_badge": p["state"].get("live_badge")} for p in polls],
            "frozen_probe_count": len(frozen),
            "unique_visible_frames_while_receiving": len({(p.get("ocr") or {}).get("frame") for p in frozen}),
            "displayed_delta_during_frozen_s": (max(disp_vals) - min(disp_vals)),
            "received_increase": (max(recv_vals) - min(recv_vals)),
            "overlay_seen": overlay_seen, "stale_badge_seen": stale_badge,
            "page_errors": errors,
        })
        res["criteria"] = {
            "visible_picture_frozen": len(frozen) >= 3 and res["unique_visible_frames_while_receiving"] == 1,
            "valid_draw_counter_stops": len(frozen) >= 3 and (max(disp_vals) - min(disp_vals)) <= 1,
            "bytes_still_arriving": (max(recv_vals) - min(recv_vals)) >= 20,
            "stale_or_offline_indicator": overlay_seen or stale_badge,
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[frozen_frames] pass={res['pass']} frozen_probes={res['frozen_probe_count']} "
        f"indicators={res.get('overlay_seen')}/{res.get('stale_badge_seen')}")
    return res


def scenario_legal_static(browser, root: Path):
    fixture = C.ensure_fixture("static", 60)
    work = root / "legal_static_scene"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_static", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "legal_static_scene", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        base = probe(page)
        t0 = time.time()
        polls = []
        while time.time() - t0 < 10:
            p = probe(page)
            p["t"] = round(time.time() - t0, 2)
            polls.append(p)
            time.sleep(0.5)
        sts = [p["state"] for p in polls]
        disp0, disp1 = base["state"].get("displayed_frames", 0), sts[-1].get("displayed_frames", 0)
        recv0, recv1 = base["state"].get("received_frames", 0), sts[-1].get("received_frames", 0)
        elapsed = polls[-1]["t"] - base["state"].get("last_valid_unix", 0) * 0 and (polls[-1]["t"] - polls[0]["t"] + 0.5)
        valid_rate = (disp1 - disp0) / max(12.0 - 2.0, 1.0)
        overlays = sum(1 for s in sts if s.get("overlay_visible"))
        fresh = sum(1 for s in sts if s.get("frame_fresh"))
        res.update({
            "displayed_delta": disp1 - disp0, "received_delta": recv1 - recv0,
            "overlay_seen": overlays > 0,
            "fresh_ratio": round(fresh / max(1, len(sts)), 3),
            "stall_count_delta": sts[-1].get("stall_count", 0) - base["state"].get("stall_count", 0),
            "page_errors": errors,
            "note": "legally static scene: every frame is newly encoded (subtle sensor noise + OSD); "
                    "player must keep counting valid draws and not declare the stream frozen",
        })
        res["criteria"] = {
            "playback_continues": (disp1 - disp0) >= 120 and (recv1 - recv0) >= 120,
            "no_offline_overlay": overlays == 0,
            "fresh_most_probes": res["fresh_ratio"] >= 0.9,
            "no_stall": res["stall_count_delta"] == 0,
            "no_page_errors": not errors,
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[legal_static_scene] pass={res['pass']} disp_delta={res.get('displayed_delta')} "
        f"fresh={res.get('fresh_ratio')} overlay={res.get('overlay_seen')}")
    return res


def scenario_rapid_clicks(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "rapid_tier_clicks"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_click", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "rapid_tier_clicks", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        old_conn = page.evaluate("window.__netcamWatch.getState().connection_id")
        seq = ["raw", "sd", "live", "raw", "sd", "live", "raw", "sd", "live", "sd"]
        t_click = time.time()
        for i, tier in enumerate(seq):
            page.click(f"#tier-{tier}", timeout=3000)
            page.wait_for_timeout(40)
        t_last = time.time()
        # wait until settled on final tier with a new valid frame
        settled = None
        while time.time() - t_last < 10:
            st = page.evaluate("window.__netcamWatch.getState()")
            if (st.get("tier_selected") == "sd" and st.get("decoded_width") == 640 and
                    st.get("connection_id") and st.get("connection_id") != old_conn and
                    st.get("displayed_frames", 0) >= 2 and st.get("overlay_visible") is False):
                settled = st
                break
            time.sleep(0.05)
        res.update({
            "clicks": len(seq), "final_tier_expected": "sd",
            "settle_s": round(time.time() - t_last, 3) if settled else None,
            "final_state": {k: (settled or {}).get(k) for k in (
                "tier_selected", "decoded_width", "decoded_height", "stream_tier_header",
                "layout", "connection_id", "displayed_frames", "overlay_visible",
                "dimension_mismatches", "header_mismatches")},
            "page_errors": errors,
        })
        res["criteria"] = {
            "settled_on_last_tier": bool(settled and settled.get("tier_selected") == "sd"),
            "real_sd_dims": bool(settled and settled.get("decoded_width") == 640 and settled.get("decoded_height") == 360),
            "settle_within_8s": res["settle_s"] is not None and res["settle_s"] <= 8.0,
            "no_dimension_or_header_mismatch": bool(settled and settled.get("dimension_mismatches") == 0 and settled.get("header_mismatches") == 0),
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    logs = read_logs(work)
    opens = [x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_open"]
    closed = [x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "proxy_stream_closed"]
    res["log_summary"] = {"stream_opens": len(opens), "proxy_closed": len(closed),
                          "distinct_connection_ids": len({x.get("connection_id") for x in opens}),
                          "tiers_requested": sorted({x.get("tier") for x in opens})}
    res["criteria"]["old_connections_reclaimed"] = len(closed) >= 5
    res["pass"] = all(res["criteria"].values())
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[rapid_tier_clicks] pass={res['pass']} settle={res['settle_s']}s opens={len(opens)} closed={len(closed)}")
    return res


def scenario_manual_refresh(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "manual_refresh"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_reload", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "manual_refresh", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        old_conn = page.evaluate("window.__netcamWatch.getState().connection_id")
        old_disp = page.evaluate("window.__netcamWatch.getState().displayed_frames")
        t_reload = time.time()
        page.reload(wait_until="domcontentloaded")
        page.wait_for_function(
            "window.__netcamWatch && window.__netcamWatch.getState().ready === true", timeout=10000)
        page.wait_for_function(
            "window.__netcamWatch.getState().displayed_frames >= 1", timeout=12000)
        st = page.evaluate("window.__netcamWatch.getState()")
        delay = time.time() - t_reload
        res.update({
            "old_connection_id": old_conn, "old_displayed_frames": old_disp,
            "new_connection_id": st.get("connection_id"), "recovery_s": round(delay, 3),
            "state_after": {k: st.get(k) for k in ("displayed_frames", "tier_selected",
                                                   "decoded_width", "decoded_height",
                                                   "overlay_visible", "first_display_latency_ms")},
            "page_errors": errors,
        })
        res["criteria"] = {
            "new_connection_after_reload": bool(st.get("connection_id") and st.get("connection_id") != old_conn),
            "first_frame_within_8s": delay <= 8.0,
            "page_ready": st.get("displayed_frames", 0) >= 1,
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    logs = read_logs(work)
    res["log_summary"] = {
        "proxy_closed": len([x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "proxy_stream_closed"]),
        "stream_opens": len([x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_open"]),
    }
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[manual_refresh] pass={res['pass']} recovery={res['recovery_s']}s")
    return res


def scenario_auth_revoke(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "auth_revoke"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_revoke", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "auth_revoke", "pass": False}
    try:
        st_admin, admin = http_json(stack.base, "/api/v1/auth/login", "POST",
                                    {"username": "admin1", "password": "admin-password-1",
                                     "device_name": "admin-fault"})
        admin_tok = admin["session_id"]
        _, d0 = http_json(stack.base, "/api/v1/admin/devices", "GET", token=admin_tok)
        before = {d["device_id"] for d in (d0.get("devices") or [])}
        ctx, page, errors = open_watch(browser, stack.base, device_name="fault-revoke-T01")
        _, d1 = http_json(stack.base, "/api/v1/admin/devices", "GET", token=admin_tok)
        new_devs = [d for d in (d1.get("devices") or []) if d["device_id"] not in before]
        device_id = new_devs[0]["device_id"] if new_devs else None
        time.sleep(1.0)
        st_before = page.evaluate("window.__netcamWatch.getState()")
        t_revoke = time.time()
        st_code, _ = http_json(stack.base, f"/api/v1/admin/devices/{device_id}/revoke", "POST",
                               {}, token=admin_tok)
        redirected = False
        unauthorized_state = None
        while time.time() - t_revoke < 60:
            try:
                cur_path = page.evaluate("location.pathname")
            except Exception:
                cur_path = ""
            if "login" in cur_path:
                redirected = True
                break
            try:
                s = page.evaluate("window.__netcamWatch.getState()")
                if s.get("live_badge") == "无权访问" or "会话已失效" in str(s.get("overlay_text", "")):
                    unauthorized_state = {"live_badge": s.get("live_badge"),
                                          "overlay_text": s.get("overlay_text")}
            except Exception:
                pass
            time.sleep(0.1)
        stop_delay = time.time() - t_revoke
        # old browser cookie must be refused by the gateway on every stream tier
        cookies = ctx.cookies()
        cookie_hdr = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
        old_status = {}
        for path in ("/api/v1/stream/raw", "/api/v1/stream/sd", "/api/v1/stream/live"):
            req = urllib.request.Request(stack.base + path)
            req.add_header("Cookie", cookie_hdr)
            try:
                r = urllib.request.urlopen(req, timeout=2)
                old_status[path] = r.status
                r.close()
            except urllib.error.HTTPError as e:
                old_status[path] = e.code
            except Exception as exc:
                old_status[path] = str(exc)[:60]
        res.update({
            "device_id": device_id, "revoke_http_status": st_code,
            "old_connection_id": st_before.get("connection_id"),
            "stop_and_redirect_s": round(stop_delay, 3),
            "redirected_to_login": redirected, "unauthorized_state_seen": unauthorized_state,
            "page_after": {"url_path": page.evaluate("location.pathname") if redirected else None},
            "old_cookie_stream_status": old_status,
            "page_errors": errors,
        })
        res["criteria"] = {
            "revoked_within_60s": stop_delay <= 60.0,
            "browser_redirected_to_login": redirected,
            "old_cookie_refused_all_tiers": all(v == 401 for v in old_status.values()),
        }
        res["pass"] = all(res["criteria"].values())
        try:
            ctx.close()
        except Exception:
            pass
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    logs = read_logs(work)
    res["log_summary"] = {
        "stream_cut": [{"reason": x.get("reason"), "frames": x.get("frames")}
                       for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_cut"],
    }
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[auth_revoke] pass={res['pass']} delay={res['stop_and_redirect_s']}s "
        f"old_cookie={res['old_cookie_stream_status']}")
    return res


def scenario_slow_client(root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "slow_client"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_slow", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=120).start()
    res: Dict[str, Any] = {"scenario": "slow_client", "pass": False}
    try:
        st, login_data = http_json(stack.base, "/api/v1/auth/login", "POST",
                                   {"username": "viewer1", "password": "viewer-password-1",
                                    "device_name": "slow-client"})
        tok = login_data["session_id"]
        # raw socket through the local tunnel so we control reading exactly
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16384)
        sock.settimeout(5)
        sock.connect(("127.0.0.1", stack.local_port))
        req = (f"GET /api/v1/stream/raw?t={int(time.time() * 1000)} HTTP/1.1\r\n"
               f"Host: 127.0.0.1:{stack.local_port}\r\nAuthorization: Bearer {tok}\r\n"
               f"Connection: close\r\n\r\n")
        sock.sendall(req.encode())
        first = sock.recv(4096)
        schema_ok = b"200 OK" in first and b"multipart/x-mixed-replace" in first
        # stop reading for a while so the client is genuinely slow; backend/gateway
        # send buffers fill and the relay must reap the slow client
        t_slow = time.time()
        time.sleep(9.0)
        # resume draining; once buffered bytes are consumed the socket must reach EOF
        sock.settimeout(5.0)
        total = len(first)
        eof = False
        deadline = time.time() + 8.0
        while time.time() < deadline:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                break
            except OSError:
                eof = True
                break
            if not chunk:
                eof = True
                break
            total += len(chunk)
        elapsed = time.time() - t_slow
        try:
            sock.close()
        except Exception:
            pass
        st_stats = stack.backend_stats()
        res.update({
            "first_response_ok": bool(schema_ok), "bytes_read_total": total,
            "slow_period_s": 9.0, "reclaimed_after_s": round(elapsed, 2),
            "connection_closed": eof,
            "backend_stats_after": {k: st_stats.get(k) for k in (
                "tier_subscribers", "tier_overwrites", "stream_clients", "source_frame_seq")},
            "note": "client stopped reading for 8 s; gateway/backend send timeout must close the "
                    "slow relay instead of blocking the shared encoder or other viewers",
        })
        res["criteria"] = {
            "stream_opened": bool(schema_ok),
            "slow_client_reclaimed": eof and elapsed <= 14.0,
            "no_remaining_subscriber": (st_stats.get("tier_subscribers") or {}).get("raw", 0) == 0,
        }
        res["pass"] = all(res["criteria"].values())
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[slow_client] pass={res['pass']} closed={res.get('connection_closed')} in {res.get('reclaimed_after_s')}s")
    return res


def scenario_background(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "background_visibility"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_vis", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "background_visibility", "pass": False,
                           "real_desktop_tab_switch": {"status": "BLOCKED",
                           "reason": "headless Chrome contexts have no desktop window/tab switch; "
                                     "only a JS visibilitychange simulation is possible here"}}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        time.sleep(1.0)
        before = probe(page)
        # simulated visibility event (single-listed; does NOT replace a real desktop test)
        page.evaluate(r"""() => {
          Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'hidden'});
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        time.sleep(2.2)
        hidden = probe(page)
        page.evaluate(r"""() => {
          Object.defineProperty(document, 'visibilityState', {configurable: true, get: () => 'visible'});
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        time.sleep(2.2)
        visible = probe(page)
        ev = page.evaluate("window.__netcamWatch.getState().page_events || []")
        vis_events = [e for e in ev if e.get("kind") == "visibility_change"]
        res["simulated_js_visibility"] = {
            "status": "PASS" if (hidden["state"].get("visible") is False and
                                 any(e.get("detail") == "visible_to_hidden" for e in vis_events)) else "FAIL",
            "before_visible": before["state"].get("visible"),
            "hidden_visible": hidden["state"].get("visible"),
            "restored_visible": visible["state"].get("visible"),
            "visibility_events": vis_events,
            "note": "single-listed JS-only simulation; cannot substitute for real background test",
        }
        res["criteria"] = {
            "hidden_state_observed": hidden["state"].get("visible") is False,
            "restored": visible["state"].get("visible") is True,
        }
        res["simulated_pass"] = all(res["criteria"].values())
        # overall pass is False because real desktop tab switching is BLOCKED
        res["pass"] = False
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[background_visibility] real=BLOCKED simulated_pass={res.get('simulated_pass')}")
    return res


def scenario_ai_offline(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "ai_offline"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_ai", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "ai_offline", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        base = probe(page)
        t0 = time.time()
        ai_texts = set()
        while time.time() - t0 < 5:
            ai_texts.add(page.inner_text("#aiText"))
            time.sleep(0.4)
        end = probe(page)
        res.update({
            "ai_badge_texts": sorted(ai_texts),
            "displayed_delta": end["state"].get("displayed_frames", 0) - base["state"].get("displayed_frames", 0),
            "overlay_seen": end["state"].get("overlay_visible"),
            "live_badge": end["state"].get("live_badge"),
            "decoded_dims": [end["state"].get("decoded_width"), end["state"].get("decoded_height")],
            "page_errors": errors,
        })
        res["criteria"] = {
            "ai_marked_offline": any("AI 离线" in t for t in ai_texts),
            "raw_playback_continues": res["displayed_delta"] >= 80,
            "no_offline_overlay": res["overlay_seen"] is False,
            "live_badge_stays_realtime": res["live_badge"] == "实时",
        }
        res["pass"] = all(res["criteria"].values())
        stop_page(page, ctx)
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[ai_offline] pass={res['pass']} ai_texts={res['ai_badge_texts']} delta={res['displayed_delta']}")
    return res


def scenario_gateway_restart(browser, root: Path):
    fixture = C.ensure_fixture("main", 750)
    work = root / "gateway_restart"; work.mkdir(parents=True)
    stack = C.JetsonStack(name="fault_gw", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=SHA,
                          duration_s=90).start()
    res: Dict[str, Any] = {"scenario": "gateway_restart", "pass": False}
    try:
        ctx, page, errors = open_watch(browser, stack.base)
        time.sleep(1.0)
        before = probe(page)
        old_conn = before["state"].get("connection_id")
        cookies = ctx.cookies()
        old_cookie = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
        t_kill = time.time()
        stack.kill_pid(stack.pids["gateway"])
        offline_delay = None
        while time.time() - t_kill < 8:
            p = probe(page)
            st = p.get("state") or {}
            if st.get("overlay_visible") or "中断" in str(st.get("overlay_text", "")) \
                    or st.get("live_badge") in ("离线", "画面停滞"):
                offline_delay = time.time() - t_kill
                break
            time.sleep(0.05)
        time.sleep(0.8)
        t_restart = time.time()
        stack.restart_gateway()
        old_cookie_after = None
        try:
            req = urllib.request.Request(stack.base + "/api/v1/stream/raw")
            req.add_header("Cookie", old_cookie)
            urllib.request.urlopen(req, timeout=3).close()
            old_cookie_after = 200
        except urllib.error.HTTPError as e:
            old_cookie_after = e.code
        except Exception as exc:
            old_cookie_after = str(exc)[:60]
        redirected = False
        redirect_delay = None
        while time.time() - t_restart < 25:
            try:
                path = page.evaluate("location.pathname")
            except Exception:
                path = ""
            if "login" in path:
                redirected = True
                redirect_delay = time.time() - t_restart
                break
            time.sleep(0.15)
        # new gateway clock id via fresh login/stream on the restarted gateway
        new_clock = None
        try:
            _, ld = http_json(stack.base, "/api/v1/auth/login", "POST",
                              {"username": "viewer1", "password": "viewer-password-1",
                               "device_name": "after-restart"})
            tok = ld.get("session_id")
            req = urllib.request.Request(stack.base + "/api/v1/stream/raw")
            req.add_header("Authorization", "Bearer " + tok)
            r = urllib.request.urlopen(req, timeout=5)
            new_clock = r.headers.get("X-Gateway-Clock-Id")
            new_conn = r.headers.get("X-Connection-Id")
            r.read(256)
            r.close()
        except Exception as exc:
            new_conn = None
            new_clock = "err:" + str(exc)[:60]
        res.update({
            "old_connection_id": old_conn,
            "offline_detected": offline_delay is not None,
            "offline_delay_s": round(offline_delay, 3) if offline_delay is not None else None,
            "old_cookie_status_after_restart": old_cookie_after,
            "redirected_to_login": redirected,
            "redirect_delay_s": round(redirect_delay, 3) if redirect_delay is not None else None,
            "new_gateway_clock_id": new_clock, "new_connection_id": new_conn,
            "page_errors": errors,
        })
        res["criteria"] = {
            "offline_within_5s": offline_delay is not None and offline_delay <= 5.0,
            "old_session_refused": old_cookie_after == 401,
            "browser_forced_to_login": redirected,
            "new_connection_id_differs": bool(new_conn and new_conn != old_conn),
        }
        res["pass"] = all(res["criteria"].values())
        try:
            ctx.close()
        except Exception:
            pass
    finally:
        stack.collect_logs(work, work / "runtime")
        res["cleanup"] = stack.stop()
    logs = read_logs(work)
    opens = [x for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_open"]
    res["log_summary"] = {
        "stream_open_clock_ids": sorted({x.get("gateway_clock_id") for x in opens if x.get("gateway_clock_id")}),
        "stream_cut": [x.get("reason") for x in logs.get("client_sessions.jsonl", []) if x.get("event") == "stream_cut"],
    }
    (work / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[gateway_restart] pass={res['pass']} offline={res['offline_delay_s']}s "
        f"redirect={res['redirect_delay_s']}s old_cookie={res['old_cookie_status_after_restart']}")
    return res


# ---------------------------------------------------------------------------
# local fake-stream browser tests (no Jetson): right-half motion + corrupt JPEG
# ---------------------------------------------------------------------------

def _solid_jpeg(w: int, h: int, color) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _local_player_test(browser, root: Path, name: str, *, tier: str,
                       frames_spec: List[Dict[str, Any]], expected: Dict[str, Any],
                       check_fields: List[str]):
    import re
    work = root / name
    work.mkdir(parents=True, exist_ok=True)
    player_js = (ROOT / "netcam" / "web" / "player.js").read_bytes()
    from PIL import Image
    # frames_spec items: {"body": bytes, "headers": extra dict}
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def do_GET(self):
            if self.path.startswith("/player.js"):
                self.send_response(200); self.send_header("Content-Type", "application/javascript")
                self.send_header("Content-Length", str(len(player_js))); self.end_headers()
                self.wfile.write(player_js); return
            if self.path.startswith("/test.html"):
                html = (b"<!doctype html><canvas id='stage'></canvas><script src='/player.js'></script><script>\n"
                        b"window.__events=[]; window.__pending=[]; window.__first=null;\n"
                        b"const p = new VerifiablePlayer({canvas: document.getElementById('stage'), url: '/s',\n"
                        + ("  tier: '" + tier + "',\n").encode()
                        + b"  clockProvider: () => ({offset_ms: 0, error_ms: 2}),\n"
                        b"  onFirstDisplay: d => { window.__first = d; },\n"
                        b"  onFrame: f => { window.__events.push(f); },\n"
                        b"  onTelemetry: (k, v) => { window.__pending.push({k:k, v:v}); }});\n"
                        b"window.__player = p; p.start();\n</script>")
                self.send_response(200); self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html))); self.end_headers()
                self.wfile.write(html); return
            if self.path.startswith("/s"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("X-Connection-Id", "con_0123456789abcdef")
                self.send_header("X-Terminal-Id", "T01")
                self.end_headers()
                for i, spec in enumerate(frames_spec):
                    body = spec["body"]
                    hdr = (f"--frame\r\nContent-Type: image/jpeg\r\n"
                           f"X-Frame-Seq: {spec['seq']}\r\nX-Frame-Fresh: 1\r\n"
                           f"X-Frame-Unix: {time.time():.6f}\r\n"
                           f"X-Stream-Tier: {tier}\r\n")
                    for k, v in spec.get("headers", {}).items():
                        hdr += f"{k}: {v}\r\n"
                    hdr += f"Content-Length: {len(body)}\r\n\r\n"
                    try:
                        self.wfile.write(hdr.encode() + body + b"\r\n"); self.wfile.flush()
                    except Exception:
                        return
                    time.sleep(spec.get("sleep", 0.2))
                return
            self.send_response(404); self.end_headers()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out: Dict[str, Any] = {"scenario": name, "pass": False,
                           "note": "real Chrome VerifiablePlayer on a local synthetic multipart stream"}
    page = None
    try:
        ctx = browser.new_context(viewport={"width": 1366, "height": 768})
        page = ctx.new_page()
        page.goto(f"http://127.0.0.1:{port}/test.html", wait_until="domcontentloaded")
        page.wait_for_timeout(2300)
        res = page.evaluate("""() => {
          const p = window.__player;
          return {displayed: p.displayedFrames, decoded: p.decodedFrames,
                  received: p.receivedFrames, decodeErrors: p.decodeErrors,
                  renderCallbacks: p.renderCallbacks,
                  events: window.__events, pending: window.__pending,
                  first: window.__first, stop: p.stopped};
        }""")
        out["observed"] = res
        out["criteria"] = {k: (res.get(k) == expected[k]) for k in expected}
        pending = res.get("pending") or []
        if name == "right_half_motion":
            stale = [e for e in pending if e.get("k") == "stale"]
            out["stale_events"] = len(stale)
            out["criteria"]["left_frozen_right_moving_detected"] = (
                res.get("displayed") == 1 and len(stale) >= 2)
        if name == "corrupted_jpeg":
            dec = [e for e in (res.get("pending") or []) if e.get("k") == "event"
                   and (e.get("v") or {}).get("kind") == "decode_error"]
            out["decode_error_events"] = dec
            out["criteria"]["decode_error_recorded"] = len(dec) == 1
        out["pass"] = all(out["criteria"].values())
        page.close()
        ctx.close()
    finally:
        srv.shutdown(); srv.server_close()
    (work / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[{name}] pass={out['pass']} criteria={out['criteria']}")
    return out


def scenario_right_half_motion(browser, root: Path):
    # live layout: left (colour) half identical across frames, right (event) half changes
    base_left = _solid_jpeg(640, 360, (60, 90, 120))
    from PIL import Image
    frames = []
    for i in range(4):
        im = Image.new("RGB", (1280, 360), (20, 30, 40))
        im.paste(Image.open(io.BytesIO(base_left)), (0, 0))
        right = Image.new("RGB", (640, 360), (240 if i % 2 else 20, 30, 200))
        im.paste(right, (640, 0))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
        frames.append({"seq": 10 + i, "body": buf.getvalue(),
                       "headers": {"X-Frame-Width": "1280", "X-Frame-Height": "360",
                                   "X-Layout": "side_by_side;color=640x360;event=640x360;total=1280x360"}})
    return _local_player_test(browser, root, "right_half_motion", tier="live",
                              frames_spec=frames, expected={"displayed": 1, "decodeErrors": 0},
                              check_fields=["displayed"])


def scenario_corrupted_jpeg(browser, root: Path):
    good = _solid_jpeg(640, 360, (90, 140, 60))
    frames = [
        {"seq": 1, "body": good, "headers": {"X-Frame-Width": "640", "X-Frame-Height": "360",
                                             "X-Layout": "single;scale=0.5;source=1280x720;out=640x360"}},
        {"seq": 2, "body": b"NOT_A_VALID_JPEG" * 80,
         "headers": {"X-Frame-Width": "640", "X-Frame-Height": "360",
                     "X-Layout": "single;scale=0.5;source=1280x720;out=640x360"}},
        {"seq": 3, "body": _solid_jpeg(640, 360, (200, 120, 30)),
         "headers": {"X-Frame-Width": "640", "X-Frame-Height": "360",
                     "X-Layout": "single;scale=0.5;source=1280x720;out=640x360"}},
    ]
    return _local_player_test(browser, root, "corrupted_jpeg", tier="sd",
                              frames_spec=frames, expected={"displayed": 2, "decodeErrors": 1},
                              check_fields=["displayed", "decodeErrors"])


def main_cli(args) -> int:
    tag = getattr(args, "run_tag", "") or f"r4_faults_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    root = C.EVIDENCE_BASE / "faults" / tag
    if root.exists():
        raise SystemExit(f"fault dir exists: {root}")
    root.mkdir(parents=True)
    deploy = C.deploy_tree(getattr(args, "source", "working"),
                           SHA if getattr(args, "source", "working") == "commit" else None)
    pw, browser = launch_browser()
    results = {}
    try:
        runners = [
            ("stream_drop", lambda: scenario_stream_drop(browser, root)),
            ("frozen_frames", lambda: scenario_frozen(browser, root)),
            ("legal_static_scene", lambda: scenario_legal_static(browser, root)),
            ("right_half_motion", lambda: scenario_right_half_motion(browser, root)),
            ("corrupted_jpeg", lambda: scenario_corrupted_jpeg(browser, root)),
            ("rapid_tier_clicks", lambda: scenario_rapid_clicks(browser, root)),
            ("manual_refresh", lambda: scenario_manual_refresh(browser, root)),
            ("auth_revoke", lambda: scenario_auth_revoke(browser, root)),
            ("slow_client", lambda: scenario_slow_client(root)),
            ("background_visibility", lambda: scenario_background(browser, root)),
            ("ai_offline", lambda: scenario_ai_offline(browser, root)),
            ("gateway_restart", lambda: scenario_gateway_restart(browser, root)),
        ]
        only = [x.strip() for x in (getattr(args, "only", "") or "").split(",") if x.strip()]
        for name, fn in runners:
            if only and name not in only:
                continue
            try:
                results[name] = fn()
            except Exception as exc:
                import traceback
                log(f"scenario {name} ERROR {type(exc).__name__}: {exc}")
                results[name] = {"scenario": name, "pass": False,
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "trace": traceback.format_exc()[-1200:]}
                (root / name).mkdir(exist_ok=True)
                (root / name / "result.json").write_text(
                    json.dumps(results[name], ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        try:
            browser.close()
        except Exception:
            pass
        try:
            pw.stop()
        except Exception:
            pass
    passed = [k for k, v in results.items() if v.get("pass")]
    blocked = [k for k, v in results.items() if v.get("scenario") == "background_visibility"]
    summary = {
        "op": "faults", "run_tag": tag, "candidate_sha": SHA, "deploy": deploy,
        "finished_unix": time.time(),
        "passed": passed,
        "failed": [k for k, v in results.items() if not v.get("pass") and k not in blocked],
        "blocked_items": blocked,
        "results": {k: {kk: v.get(kk) for kk in (
            "scenario", "pass", "criteria", "offline_delay_s", "recovery_delay_s",
            "settle_s", "recovery_s", "stop_and_redirect_s", "redirect_delay_s",
            "reclaimed_after_s", "frozen_probe_count", "displayed_delta",
            "simulated_pass", "error") if kk in v} for k, v in results.items()},
    }
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    expect = [k for k in results if k != "background_visibility"]
    ok = all(results.get(k, {}).get("pass") for k in expect) if not (getattr(args, "only", "") or "") else \
        all(v.get("pass") for k, v in results.items() if k != "background_visibility")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main_cli(argparse.Namespace()))
