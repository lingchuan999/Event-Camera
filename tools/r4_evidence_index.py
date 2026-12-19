#!/usr/bin/env python3
"""Generate the sanitized R4 evidence index (docs/phase5-0-r4-evidence-index.json).

Only paths, hashes, counts and measured metrics are included; raw browser logs,
PNG evidence and private screenshots stay in the private evidence directory.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = Path("/home/cuizhekai/Projects/EventCamera-R4-Evidence")
OUT = ROOT / "docs" / "phase5-0-r4-evidence-index.json"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    idx = {
        "schema_revision": "p50r4-evidence-index",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "project": "EventCamera",
        "branch": "feat/network-camera-v1",
        "candidate_commit": "41ffc8a692a7349ed4a31b67443f0fc7ba072c58",
        "base_commit": "51734e45cd693abe6eb79edc7312bf99e532120a",
        "environment": "SIMULATED: Jetson /tmp/r4build temp tree + 127.0.0.1 stack + loopback-only SSH tunnels + synthetic RTSP/H.264 fixtures; three headless Chrome contexts on one laptop; not physical phones/cameras/desktop background",
        "browser": {"engine": "chromium", "version": "159.0.8154.58", "headless": True,
                    "automation": "Playwright 1.66.1"},
        "local_evidence_root": str(E),
        "r4_plan": "evtest/watch_r4_spec.py (frozen thresholds / terminal plan)",
    }
    q_dir = E / "quality" / "r4_quality_official4"
    q = load(q_dir / "quality" / "b2_summary.json")
    if q:
        idx["quality"] = {
            "dir": str(q_dir), "run_id": q.get("run_id"), "candidate_sha": q.get("candidate_sha"),
            "passed": q.get("passed"),
            "dims": q.get("dims"),
            "fov": {k: q.get("fov", {}).get(k) for k in ("passed", "marks", "raw_has_overlay", "sd_has_overlay", "raw_vs_ref_mae")},
            "detail": {k: q.get("detail", {}).get(k) for k in (
                "passed", "hd_retention_median", "neg_retention_median", "margin_pp",
                "hd_frame_pass_ratio", "frames_raw", "frames_neg", "retention_metric")},
            "live_isolation": {k: q.get("live_isolation", {}).get(k) for k in (
                "passed", "det_on", "det_off", "raw_diff", "sd_diff", "live_left_overlay_diff",
                "detection_on_off_tested", "deterministic_overlay_seen",
                "raw_sd_no_overlay_with_detection", "live_differs_from_raw", "frames")},
            "bandwidth": q.get("bandwidth"),
            "seal": load(q_dir / "input_manifest.json") and {
                "sha256": __import__("hashlib").sha256((q_dir / "input_manifest.json").read_bytes()).hexdigest(),
                "files": len((load(q_dir / "input_manifest.json") or {}).get("files", []))},
        }
    short = load(E / "runs" / "r4_short_official6" / "summary.json")
    if short:
        idx["short_run"] = {
            "dir": str(E / "runs" / "r4_short_official6"),
            "run_id": short.get("run_id"), "candidate_sha": short.get("candidate_sha"),
            "lab_duration_s": 150.0,
            "overlap_s": (short.get("watch_r4") or {}).get("overlap_duration_s"),
            "preflight_exit": short.get("preflight_exit_code"),
            "software_status": short.get("status"),
            "formal_a2_status": short.get("formal_a2_status"),
            "short_window_ok": (short.get("short_eval") or {}).get("short_window_ok"),
            "fatal_reasons": short.get("fatal_reasons"),
            "terminals": short.get("terminals"),
            "switch_probe": short.get("short_eval", {}).get("switch_probe"),
            "seal": short.get("seal"), "cleanup": short.get("cleanup"),
        }
    res = load(E / "resources" / "r4_resources_official3" / "summary.json")
    if res:
        idx["resources"] = {
            "dir": str(E / "resources" / "r4_resources_official3"),
            "run_tag": res.get("run_tag"), "duration_s": res.get("duration_s"),
            "all_pass": res.get("all_pass"),
            "scenarios": {k: {
                "pass": v.get("pass"), "backend": v.get("backend"),
                "system": v.get("system"), "criteria": v.get("criteria"),
                "clients": [{kk: c.get(kk) for kk in ("tier", "frames", "mean_mbps", "dims")}
                            for c in v.get("clients", [])],
                "outbound_mean_mbps_by_tier": v.get("outbound_mean_mbps_by_tier"),
            } for k, v in (res.get("scenarios") or {}).items()},
        }
    f = load(E / "faults" / "r4_faults_official3" / "summary.json")
    if f:
        idx["faults"] = {
            "dir": str(E / "faults" / "r4_faults_official3"),
            "run_tag": f.get("run_tag"), "passed": f.get("passed"),
            "failed": f.get("failed"), "blocked_items": f.get("blocked_items"),
            "results": f.get("results"),
        }
    shots = load(E / "report_assets" / "r4_screenshots_official4" / "screenshots_manifest.json")
    if shots:
        idx["screenshots"] = {
            "evidence_dir": str(E / "report_assets" / "r4_screenshots_official4"),
            "docs_dir": "docs/figures/r4",
            "files": shots.get("files"), "copied": shots.get("docs_copied"),
            "checks": {k: v for k, v in (shots.get("checks") or {}).items()},
        }
    neg = load(E / "report_assets" / "negatives" / "negative_matrix.json")
    if neg:
        idx["negatives"] = {
            "dir": str(E / "report_assets" / "negatives"),
            "tests_run": neg.get("tests_run"), "ok": neg.get("ok"),
            "cases": [{"case": c.get("case"), "status": c.get("status")} for c in neg.get("cases", [])],
            "positive_diff_ok": (neg.get("positive_diff") or {}).get("ok"),
            "positive_diff_items": len((neg.get("positive_diff") or {}).get("items") or []),
        }
    # preserved earlier / failed long runs (kept as-is, never overwritten)
    preserved = []
    for tag in ("r4_long_official", "r4_long_official2",
                "r4_long_official3_invalidated_by_stale_cleanup",
                "r4_long_official4", "r4_long_official5"):
        d = E / "runs" / tag
        if not d.is_dir():
            continue
        sm = load(d / "summary.json") or {}
        preserved.append({
            "dir": str(d), "run_id": sm.get("run_id"), "candidate_sha": sm.get("candidate_sha"),
            "preflight_exit": sm.get("preflight_exit_code"), "status": sm.get("status"),
            "formal_a2_status": sm.get("formal_a2_status"),
            "overlap_s": (sm.get("watch_r4") or {}).get("overlap_duration_s"),
            "fatal_reasons": sm.get("fatal_reasons"),
        })
    if preserved:
        idx["preserved_long_runs"] = preserved
    # long run (last, once completed)
    lng = load(E / "runs" / "r4_long_official6" / "summary.json")
    if lng:
        idx["long_run"] = {
            "dir": str(E / "runs" / "r4_long_official6"),
            "run_id": lng.get("run_id"), "candidate_sha": lng.get("candidate_sha"),
            "preflight_exit": lng.get("preflight_exit_code"),
            "software_status": lng.get("status"),
            "evidence_complete": lng.get("evidence_complete"),
            "browser_playback_ok": lng.get("browser_playback_ok"),
            "latency_comparable_ok": lng.get("latency_comparable_ok"),
            "software_preflight_ok": lng.get("software_preflight_ok"),
            "formal_a2_status": lng.get("formal_a2_status"),
            "diff_ok": lng.get("diff_ok"),
            "checks_statuses": lng.get("checks_statuses"),
            "fatal_reasons": lng.get("fatal_reasons"),
            "blocked_reasons": lng.get("blocked_reasons"),
            "overlap_s": (lng.get("watch_r4") or {}).get("overlap_duration_s"),
            "terminals": lng.get("terminals"),
            "display": lng.get("display"),
            "bandwidth": lng.get("bandwidth"),
            "browser": lng.get("browser"),
            "seal": lng.get("seal"),
            "readonly_copy": lng.get("readonly_copy"),
            "cleanup": lng.get("cleanup"),
            "deploy": lng.get("deploy"),
            "fixture": {k: (lng.get("fixture") or {}).get(k) for k in ("sha256", "frames", "fps", "bytes")},
            "diff_items": lng.get("diff_items"),
            "quality_source": (load(E / "runs" / "r4_long_official6" / "run_meta.json") or {}).get("quality_source"),
            "recheck_readonly": load(E / "runs" / "r4_long_official6" / "eval" / "recheck_readonly" / "preflight.json") and {
                k: (load(E / "runs" / "r4_long_official6" / "eval" / "recheck_readonly" / "preflight.json") or {}).get("summary", {}).get(k)
                for k in ("exit_code", "software_preflight_ok", "status", "formal_a2_status", "diff_ok")},
        }
    OUT.write_text(json.dumps(idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, "sections", [k for k in idx if k not in ("schema_revision", "generated_utc")])


if __name__ == "__main__":
    main()
