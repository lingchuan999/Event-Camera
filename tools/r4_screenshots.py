#!/usr/bin/env python3
"""Capture sanitized screenshots of the formal watch page (synthetic fixture only).

Outputs:
  desktop_hd_page.png / desktop_hd_canvas.png
  desktop_sd_page.png / desktop_sd_canvas.png
  desktop_live_page.png / desktop_live_canvas.png
  mobile_portrait_sd_page.png
  mobile_landscape_sd_page.png
  desktop_offline_overlay.png
  detail_hd_vs_sd_comparison.png
  screenshots_manifest.json (viewports, overflow checks, touch sizes, fullscreen)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import r4_common as C  # noqa: E402

log = C.log
MOBILE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
             "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
             "Mobile/15E148 Safari/604.1")
SHA = C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()


def launch():
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                 args=["--no-sandbox", "--disable-background-timer-throttling",
                                       "--disable-backgrounding-occluded-windows",
                                       "--disable-renderer-backgrounding",
                                       "--disable-features=CalculateNativeWinOcclusion",
                                       "--window-size=1440,900"])
    return pw, browser


def login_watch(browser, base: str, viewport, ua: Optional[str], is_mobile: bool):
    kw = {"viewport": {"width": viewport[0], "height": viewport[1]}}
    if ua:
        kw["user_agent"] = ua
    if is_mobile:
        kw["is_mobile"] = True
        kw["has_touch"] = True
        kw["device_scale_factor"] = 2
    ctx = browser.new_context(**kw)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.goto(base + "/login.html", wait_until="domcontentloaded")
    page.fill("#username", "viewer1")
    page.fill("#password", "viewer-password-1")
    page.fill("#device_name", "screenshot")
    page.click("#submit")
    page.wait_for_url(lambda u: "/login" not in u, timeout=15000)
    page.wait_for_function(
        "window.__netcamWatch && window.__netcamWatch.getState().displayed_frames >= 3",
        timeout=15000)
    return ctx, page, errors


def canvas_png(page) -> bytes:
    url = page.evaluate("document.getElementById('stage').toDataURL('image/png')")
    return base64.b64decode(url.split(",", 1)[1])


def layout_metrics(page) -> Dict[str, Any]:
    return page.evaluate(r"""() => {
      const btns = Array.from(document.querySelectorAll('button'))
        .filter(b => b.getClientRects().length > 0 && b.getBoundingClientRect().width > 0)
        .map(b => {
          const r = b.getBoundingClientRect();
          return {id: b.id, w: Math.round(r.width), h: Math.round(r.height)};
        });
      const st = window.__netcamWatch.getState();
      return {
        viewport: {w: window.innerWidth, h: window.innerHeight},
        doc_width: document.documentElement.scrollWidth,
        horizontal_overflow: document.documentElement.scrollWidth > window.innerWidth,
        buttons: btns,
        min_button_w: Math.min(...btns.map(b => b.w)),
        min_button_h: Math.min(...btns.map(b => b.h)),
        tier_selected: st.tier_selected,
        decoded: [st.decoded_width, st.decoded_height],
        overlay_visible: st.overlay_visible,
        scroll_y_max: document.documentElement.scrollHeight,
      };
    }""")


def main_cli(args) -> int:
    tag = getattr(args, "run_tag", "") or f"r4_shots_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out = C.EVIDENCE_BASE / "report_assets" / tag
    if out.exists():
        raise SystemExit(f"screenshot dir exists: {out}")
    out.mkdir(parents=True)
    if getattr(args, "source", "working") == "commit":
        sha = getattr(args, "sha", "") or SHA
        C.deploy_tree("commit", sha)
    else:
        C.deploy_tree("working", None)
        sha = SHA
    fixture = C.ensure_fixture("main", 750)
    stack = C.JetsonStack(name="screenshots", fixture=fixture,
                          run_id="run_" + os.urandom(8).hex(), candidate_sha=sha,
                          duration_s=240).start()
    pw = browser = None
    manifest: Dict[str, Any] = {"op": "screenshots", "candidate_sha": sha,
                                "note": "synthetic fixture only; no credentials/PII in images",
                                "files": {}, "checks": {}}
    try:
        pw, browser = launch()
        # ---------- desktop 1366x768: HD raw -> SD -> live -> fullscreen ----------
        ctx, page, errors = login_watch(browser, stack.base, (1366, 768), None, False)
        time.sleep(0.8)
        page.screenshot(path=str(out / "desktop_hd_page.png"), full_page=True)
        (out / "desktop_hd_canvas.png").write_bytes(canvas_png(page))
        manifest["files"]["desktop_hd_page.png"] = "watch.html default desktop HD raw (1366x768)"
        manifest["files"]["desktop_hd_canvas.png"] = "real 1280x720 decoded raw canvas"
        manifest["checks"]["desktop_hd"] = layout_metrics(page)
        hd_canvas = out / "desktop_hd_canvas.png"
        # fullscreen
        fs_ok = False
        try:
            page.click("#fullscreen")
            page.wait_for_timeout(700)
            fs_ok = page.evaluate("!!document.fullscreenElement")
            if fs_ok:
                page.screenshot(path=str(out / "desktop_fullscreen.png"))
                manifest["files"]["desktop_fullscreen.png"] = "watch page in fullscreen stage"
                if page.is_visible("#fsExit"):
                    page.click("#fsExit")
                else:
                    page.keyboard.press("Escape")
                page.wait_for_timeout(700)
                if page.evaluate("!!document.fullscreenElement"):
                    page.evaluate("document.exitFullscreen()")
                    page.wait_for_timeout(500)
        except Exception as exc:
            manifest["checks"]["fullscreen_error"] = str(exc)[:160]
            try:
                if page.evaluate("!!document.fullscreenElement"):
                    page.evaluate("document.exitFullscreen()")
                    page.wait_for_timeout(400)
            except Exception:
                pass
        manifest["checks"]["fullscreen_entered"] = bool(fs_ok)
        manifest["checks"]["fullscreen_exited"] = not page.evaluate("!!document.fullscreenElement")
        # SD
        page.click("#tier-sd")
        page.wait_for_function(
            "window.__netcamWatch.getState().tier_selected==='sd' && "
            "window.__netcamWatch.getState().decoded_width===640 && "
            "window.__netcamWatch.getState().displayed_frames>=3", timeout=12000)
        time.sleep(0.6)
        page.screenshot(path=str(out / "desktop_sd_page.png"), full_page=True)
        (out / "desktop_sd_canvas.png").write_bytes(canvas_png(page))
        manifest["files"]["desktop_sd_page.png"] = "watch.html desktop SD (640x360) view"
        manifest["files"]["desktop_sd_canvas.png"] = "real 640x360 decoded SD canvas"
        manifest["checks"]["desktop_sd"] = layout_metrics(page)
        sd_canvas = out / "desktop_sd_canvas.png"
        # live
        page.click("#tier-live")
        page.wait_for_function(
            "window.__netcamWatch.getState().stream_tier_header==='live' && "
            "window.__netcamWatch.getState().displayed_frames>=3", timeout=12000)
        time.sleep(0.6)
        page.screenshot(path=str(out / "desktop_live_page.png"), full_page=True)
        (out / "desktop_live_canvas.png").write_bytes(canvas_png(page))
        manifest["files"]["desktop_live_page.png"] = "watch.html live overlay + event composite view"
        manifest["files"]["desktop_live_canvas.png"] = "real 1280x360 side-by-side live canvas"
        manifest["checks"]["desktop_live"] = layout_metrics(page)
        # back to raw for clean offline screenshot, then kill backend
        page.click("#tier-raw")
        page.wait_for_function(
            "window.__netcamWatch.getState().tier_selected==='raw' && "
            "window.__netcamWatch.getState().displayed_frames>=3", timeout=12000)
        time.sleep(0.5)
        stack.kill_pid(stack.pids["backend"])
        page.wait_for_function(
            "window.__netcamWatch.getState().overlay_visible === true", timeout=8000)
        page.screenshot(path=str(out / "desktop_offline_overlay.png"), full_page=True)
        manifest["files"]["desktop_offline_overlay.png"] = "offline overlay with last-frame time + reconnect banner"
        manifest["checks"]["offline_overlay_shown"] = True
        manifest["checks"]["desktop_page_errors"] = errors
        try:
            ctx.close()
        except Exception:
            pass
        # restart backend for mobile contexts
        stack.restart_backend("backend_restart.log")
        time.sleep(3.0)
        # ---------- mobile portrait 390x844 (default SD) ----------
        ctx2, page2, errors2 = login_watch(browser, stack.base, (390, 844), MOBILE_UA, True)
        time.sleep(0.8)
        page2.screenshot(path=str(out / "mobile_portrait_sd_page.png"), full_page=True)
        manifest["files"]["mobile_portrait_sd_page.png"] = "mobile portrait 390x844 default SD layout"
        manifest["checks"]["mobile_portrait"] = layout_metrics(page2)
        manifest["checks"]["mobile_portrait_page_errors"] = errors2
        try:
            ctx2.close()
        except Exception:
            pass
        # ---------- mobile landscape 844x390 (select SD for phone data) ----------
        ctx3, page3, errors3 = login_watch(browser, stack.base, (844, 390), MOBILE_UA, True)
        if page3.evaluate("window.__netcamWatch.getState().tier_selected") != "sd":
            page3.click("#tier-sd")
        page3.wait_for_function(
            "window.__netcamWatch.getState().tier_selected==='sd' && "
            "window.__netcamWatch.getState().decoded_width===640 && "
            "window.__netcamWatch.getState().displayed_frames>=3", timeout=12000)
        time.sleep(0.8)
        page3.screenshot(path=str(out / "mobile_landscape_sd_page.png"), full_page=True)
        manifest["files"]["mobile_landscape_sd_page.png"] = "mobile landscape 844x390 SD layout"
        manifest["checks"]["mobile_landscape"] = layout_metrics(page3)
        manifest["checks"]["mobile_landscape_page_errors"] = errors3
        try:
            ctx3.close()
        except Exception:
            pass
    finally:
        try:
            if browser:
                browser.close()
        except Exception:
            pass
        try:
            if pw:
                pw.stop()
        except Exception:
            pass
        stack.collect_logs(out / "runtime", out / "runtime")
        manifest["cleanup"] = stack.stop()
    # ---------- HD vs SD detail comparison crop ----------
    try:
        from PIL import Image, ImageDraw
        hd = Image.open(out / "desktop_hd_canvas.png").convert("RGB")
        sd = Image.open(out / "desktop_sd_canvas.png").convert("RGB")
        box = (250, 490, 1150, 670)
        hd_crop = hd.crop(box)
        sd_crop = sd.crop((box[0] // 2, box[1] // 2, box[2] // 2, box[3] // 2)).resize(
            (box[2] - box[0], box[3] - box[1]), Image.BILINEAR)
        canvas = Image.new("RGB", (hd_crop.width, hd_crop.height * 2 + 44), (18, 20, 24))
        canvas.paste(hd_crop, (0, 22))
        canvas.paste(sd_crop, (0, hd_crop.height + 44))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 4), "HD raw 1280x720 native (detail stripe region 1:1)", fill=(235, 240, 245))
        dr.text((8, hd_crop.height + 26),
                "SD 640x360 upscaled 2x to 1280x720 (same region)", fill=(235, 240, 245))
        canvas.save(out / "detail_hd_vs_sd_comparison.png")
        manifest["files"]["detail_hd_vs_sd_comparison.png"] = (
            "top: HD native 1280x720 canvas detail region; bottom: SD 640x360 upscaled 2x (blurred)")
    except Exception as exc:
        manifest["checks"]["comparison_error"] = str(exc)[:160]
    # copy selected sanitized screenshots to docs/figures/r4 if requested
    docs_dir = getattr(args, "docs_dir", "") or ""
    if docs_dir:
        dd = Path(docs_dir)
        dd.mkdir(parents=True, exist_ok=True)
        keep = ["desktop_hd_page.png", "desktop_sd_page.png", "desktop_live_page.png",
                "mobile_portrait_sd_page.png", "mobile_landscape_sd_page.png",
                "desktop_offline_overlay.png", "detail_hd_vs_sd_comparison.png"]
        manifest["docs_copied"] = []
        for name in keep:
            src = out / name
            if src.is_file():
                shutil.copy2(src, dd / name)
                manifest["docs_copied"].append(name)
    (out / "screenshots_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # evidence copy (sealed) too
    (C.EVIDENCE_BASE / "report_assets").mkdir(parents=True, exist_ok=True)
    latest = C.EVIDENCE_BASE / "report_assets" / "screenshots_latest.json"
    latest.write_text(json.dumps({"dir": str(out), "manifest": manifest}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(json.dumps({"screenshots_dir": str(out),
                      "checks": {k: v for k, v in manifest["checks"].items()
                                 if k in ("fullscreen_entered", "fullscreen_exited",
                                          "offline_overlay_shown")},
                      "files": sorted(manifest["files"].keys())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli(argparse.Namespace()))
