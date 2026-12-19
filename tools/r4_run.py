#!/usr/bin/env python3
"""Phase 5.0-R4 unified experimental entry point.

Subcommands:
  short       formal watch-page switch test + three-terminal 150 s warmup
  quality     B2 quality evidence: native HD/SD/live dims, FoV, detail retention,
              detection isolation and >=120 s HD vs SD bandwidth
  resources   resource / bandwidth comparison: single HD, two HD, two HD + SD
  faults      controlled fault injection on the formal watch page
  long        frozen-candidate formal watch-page 1960 s three-terminal run
  screenshots desktop/mobile/landscape/offline/live screenshots + quality crops
  recompute   read-only watch_r4 preflight / independent recomputation
  negatives   rerun positive + all verifier counterexamples and diff table

Every Jetson action uses /tmp temp dirs and loopback-only tunnels. ~/EventCamera
on the Jetson is never modified and no public port is opened.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "p50r2_evtest"))

import r4_common as C  # noqa: E402


def candidate_sha(args) -> str:
    if getattr(args, "sha", None):
        return args.sha
    if getattr(args, "source", "working") == "commit":
        return C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
    return C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()


def new_run_dir(tag: str) -> Path:
    d = C.EVIDENCE_BASE / "runs" / tag
    if d.exists():
        raise SystemExit(f"run directory already exists (use a fresh --run-tag): {d}")
    d.mkdir(parents=True)
    return d


def refuse_existing_run(path: Path):
    if path.exists():
        raise SystemExit(f"evidence directory already exists (refusing to overwrite): {path}")


def make_readonly_copy(src: Path, dst: Path) -> Dict[str, Any]:
    if dst.exists():
        C.run(["chmod", "-R", "u+w", str(dst)], check=False)
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    os.chmod(dst, 0o555)
    for p in dst.rglob("*"):
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    return {"path": str(dst), "files": sum(1 for p in dst.rglob("*") if p.is_file())}


def run_preflight_cli(evidence_root: Path, out_dir: Path, environment: str = "simulated",
                      mode: str = "watch_r4") -> subprocess.CompletedProcess:
    tool = ROOT / "tools" / "p50r2_evtest"
    return subprocess.run(
        [sys.executable, "-B", "-m", "evtest", "preflight", "--mode", mode,
         "--evidence-root", str(evidence_root), "--environment", environment,
         "--out", str(out_dir)],
        cwd=str(tool), capture_output=True, text=True, timeout=600)


def write_summary_from_preflight(run_root: Path, meta: Dict[str, Any], pf_out: Path,
                                 evidence_root: Path) -> Dict[str, Any]:
    pf = json.loads((pf_out / "preflight.json").read_text(encoding="utf-8"))
    s = pf["summary"]
    w = pf.get("watch_r4") or {}
    diff = pf.get("diff") or {}
    be_path = evidence_root / "browser" / "browser_summary.json"
    be = json.loads(be_path.read_text(encoding="utf-8")) if be_path.is_file() else {}
    summary = {
        "run_tag": meta.get("run_tag"), "op": meta.get("op"),
        "run_id": meta.get("run_id"), "candidate_sha": meta.get("candidate_sha"),
        "scenario": meta.get("scenario", "simulated"),
        "preflight_exit_code": s.get("exit_code"),
        "mode": s.get("mode"),
        "status": s.get("status"), "software_status": s.get("software_status"),
        "evidence_complete": s.get("evidence_complete"),
        "browser_playback_ok": s.get("browser_playback_ok"),
        "latency_comparable_ok": s.get("latency_comparable_ok"),
        "software_preflight_ok": s.get("software_preflight_ok"),
        "formal_a2_status": s.get("formal_a2_status"),
        "formal_a2_algorithm_verdict": s.get("formal_a2_algorithm_verdict"),
        "contract_ok": s.get("contract_ok"), "files_ok": s.get("files_ok"),
        "diff_ok": s.get("diff_ok"), "checks_statuses": s.get("checks_statuses"),
        "fatal_reasons": s.get("fatal_reasons"), "blocked_reasons": s.get("blocked_reasons"),
        "problems": s.get("problems"),
        "watch_r4": {k: v for k, v in w.items() if k not in ("display",)},
        "display": w.get("display"), "terminals": w.get("terminals"),
        "bandwidth": w.get("bandwidth"),
        "diff_items": diff.get("items"), "diff_ok": diff.get("ok"),
        "browser": {
            "browser": be.get("browser"), "started_unix": be.get("started_unix"),
            "ended_unix": be.get("ended_unix"), "probe_count": be.get("probe_count"),
            "capture_count": be.get("capture_count"),
            "terminals": {tid: {k: v for k, v in (t or {}).items()
                                if k in ("connection_id", "tier", "first_display",
                                         "final_state", "end_state", "viewport",
                                         "after_login_url_path")}
                          for tid, t in (be.get("terminals") or {}).items()},
        },
        "seal": meta.get("seal"), "readonly_copy": meta.get("readonly_copy"),
        "cleanup": meta.get("cleanup"),
        "deploy": meta.get("deploy"), "fixture": meta.get("fixture"),
    }
    (run_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return summary


def run_watch_lab(base_url: str, work_dir: Path, run_id: str, sha: str, duration: float,
                  captures_per_segment: int, scenario: str = "simulated",
                  probe_interval: float = 2.0) -> subprocess.CompletedProcess:
    cmd = [str(C.VENV_PY), str(ROOT / "tools" / "r4_watch_lab.py"),
           "--base-url", base_url, "--work-dir", str(work_dir),
           "--run-id", run_id, "--candidate-sha", sha,
           "--duration", str(duration), "--scenario", scenario,
           "--probe-interval", str(probe_interval),
           "--captures-per-segment", str(captures_per_segment)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 180)


# ---------------------------------------------------------------------------
# short
# ---------------------------------------------------------------------------

def op_short(args) -> int:
    sha = candidate_sha(args)
    tag = args.run_tag or f"r4_short_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    run_root = new_run_dir(tag)
    meta: Dict[str, Any] = {"op": "short", "run_tag": tag, "candidate_sha": sha,
                            "scenario": "simulated"}
    deploy = C.deploy_tree(args.source, sha if args.source == "commit" else None)
    meta["deploy"] = deploy
    fixture = C.ensure_fixture("main", 750)
    meta["fixture"] = fixture
    C.log(f"fixture main sha={fixture['sha256'][:16]} frames={fixture['frames']}")

    # ---- Phase E1: tier switching on one terminal (real watch page) ----
    from r4_watch_lab import run_switch_probe
    sw_id = "run_" + os.urandom(8).hex()
    stack_sw = C.JetsonStack(name="short_switch", fixture=fixture, run_id=sw_id,
                             candidate_sha=sha, duration_s=200).start()
    try:
        sw = run_switch_probe(stack_sw.base, run_root / "switch", sw_id, sha)
        meta["switch_probe"] = {
            "run_id": sw_id, "dir": str(run_root / "switch"),
            "transitions": [{k: t[k] for k in ("tier", "first_frame_after_click_s",
                                               "decoded_width", "decoded_height", "layout",
                                               "connection_id", "ok")}
                            for t in sw.get("transitions", [])],
            "rapid_p95_s": sw.get("rapid_p95_s"), "rapid_max_s": sw.get("rapid_max_s"),
            "rapid_ok": all(x.get("ok") for x in sw.get("rapid_switches", [])),
            "page_errors": sw.get("page_errors"),
            "logout_ok": sw.get("logout_ok"),
        }
        C.log(f"switch probe: rapid_p95={sw.get('rapid_p95_s')} max={sw.get('rapid_max_s')} "
              f"errors={sw.get('page_errors')}")
    finally:
        stack_sw.collect_logs(run_root / "switch", run_root / "runtime_switch")
        meta["switch_cleanup"] = stack_sw.stop()

    # ---- Phase E2: three terminals on formal watch page 150 s warmup ----
    run_id = "run_" + os.urandom(8).hex()
    meta["run_id"] = run_id
    evidence_root = run_root / "evidence"
    evidence_root.mkdir()
    stack = C.JetsonStack(name="short_watch", fixture=fixture, run_id=run_id,
                          candidate_sha=sha, duration_s=350).start()
    lab_rc = 1
    try:
        p = run_watch_lab(stack.base, evidence_root, run_id, sha, args.duration, 1)
        (run_root / "runtime_label").mkdir(exist_ok=True)
        (run_root / "runtime_label" / "lab.stdout.txt").write_text(p.stdout[-20000:], encoding="utf-8")
        (run_root / "runtime_label" / "lab.stderr.txt").write_text(p.stderr[-20000:], encoding="utf-8")
        lab_rc = p.returncode
        C.log(f"short watch lab rc={lab_rc}")
        stack.collect_logs(evidence_root, run_root / "runtime")
    finally:
        meta["cleanup"] = stack.stop()
    meta["lab_rc"] = lab_rc
    clock_id = C.gateway_clock_id_from_logs(evidence_root / "logs")
    manifest = C.write_run_manifest(
        evidence_root, run_id=run_id, candidate_sha=sha, scenario="simulated",
        gateway_clock_id=clock_id,
        input_spec={"source_kind": "rtsp_mock_h264", "width": 1280, "height": 720,
                    "fps": 25, "fixture_sha256": fixture["sha256"],
                    "fixture_frames": fixture["frames"], "simulated": True},
        extra={"short_run": True, "planned_duration_s": args.duration})
    seal = C.seal_evidence(evidence_root)
    meta["seal"] = seal
    pf_out = run_root / "eval" / "preflight"
    p = run_preflight_cli(evidence_root, pf_out, "simulated", "watch_r4")
    (run_root / "runtime_label" / "preflight.stdout.txt").write_text(p.stdout[-20000:], encoding="utf-8")
    summary = write_summary_from_preflight(run_root, meta, pf_out, evidence_root)
    # short-specific evaluation: all checks except the 1800 s overlap requirement
    checks = summary.get("checks_statuses") or {}
    short_ignore = ("R4.display_continuity", "R4.quality_b2")
    short_ok = all(st == "PASS" for cid, st in checks.items()
                   if cid not in short_ignore) and lab_rc == 0
    summary["short_eval"] = {
        "note": "E1/E2 short warmup: evaluated on a 150 s window; the formal 1800 s "
                "watch_r4 gate must reject it and does (display_continuity/overlap).",
        "expected_formal_reject": summary.get("status") != "PASS",
        "checks_except_continuity": {k: v for k, v in checks.items()
                                     if k not in short_ignore},
        "short_window_ok": short_ok,
        "switch_probe": meta.get("switch_probe"),
    }
    (run_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    (run_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({"run_root": str(run_root), "lab_rc": lab_rc,
                      "formal_status": summary.get("status"),
                      "formal_exit": summary.get("preflight_exit_code"),
                      "short_window_ok": short_ok,
                      "switch": meta.get("switch_probe")}, ensure_ascii=False, indent=2))
    return 0 if lab_rc == 0 and summary.get("short_eval", {}).get("short_window_ok") else 1


# ---------------------------------------------------------------------------
# long
# ---------------------------------------------------------------------------

def op_long(args) -> int:
    sha = candidate_sha(args)
    tag = args.run_tag or f"r4_long_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    run_root = new_run_dir(tag)
    run_id = args.run_id or ("run_" + os.urandom(8).hex())
    meta: Dict[str, Any] = {"op": "long", "run_tag": tag, "run_id": run_id,
                            "candidate_sha": sha, "scenario": "simulated"}
    deploy = C.deploy_tree(args.source, sha if args.source == "commit" else None)
    meta["deploy"] = deploy
    fixture = C.ensure_fixture("main", 750)
    meta["fixture"] = fixture
    evidence_root = run_root / "evidence"
    evidence_root.mkdir()
    C.log(f"LONG run tag={tag} run_id={run_id} sha={sha} duration={args.duration}")
    stack = C.JetsonStack(name="long_formal", fixture=fixture, run_id=run_id,
                          candidate_sha=sha, duration_s=args.duration + 400).start()
    lab_code = 1
    try:
        lab_proc = subprocess.Popen(
            [str(C.VENV_PY), str(ROOT / "tools" / "r4_watch_lab.py"),
             "--base-url", stack.base, "--work-dir", str(evidence_root),
             "--run-id", run_id, "--candidate-sha", sha,
             "--duration", str(args.duration), "--scenario", "simulated",
             "--probe-interval", "2.0", "--captures-per-segment", "2"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = lab_proc.communicate(timeout=args.duration + 240)
        (run_root / "runtime").mkdir(exist_ok=True)
        (run_root / "runtime" / "lab.stdout.txt").write_text(out[-30000:], encoding="utf-8")
        (run_root / "runtime" / "lab.stderr.txt").write_text(err[-30000:], encoding="utf-8")
        lab_code = lab_proc.returncode
        C.log(f"long lab finished rc={lab_code}: {out.strip().splitlines()[-1] if out.strip() else ''}")
        stack.collect_logs(evidence_root, run_root / "runtime")
    finally:
        meta["cleanup"] = stack.stop()
    meta["lab_rc"] = lab_code
    clock_id = C.gateway_clock_id_from_logs(evidence_root / "logs")
    # attach the B2 quality evidence produced for the same candidate / run id
    if args.quality_dir:
        q_src = Path(args.quality_dir)
        if (q_src / "quality" / "b2_summary.json").is_file():
            (evidence_root / "quality").mkdir(exist_ok=True)
            shutil.copy2(q_src / "quality" / "b2_summary.json",
                         evidence_root / "quality" / "b2_summary.json")
            for extra in ("quality/b2_metrics.json",):
                if (q_src / extra).is_file():
                    (evidence_root / extra).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(q_src / extra, evidence_root / extra)
            meta["quality_source"] = str(q_src)
        else:
            C.log(f"WARNING: quality_dir {q_src} has no quality/b2_summary.json")
    manifest = C.write_run_manifest(
        evidence_root, run_id=run_id, candidate_sha=sha, scenario="simulated",
        gateway_clock_id=clock_id,
        input_spec={"source_kind": "rtsp_mock_h264", "width": 1280, "height": 720,
                    "fps": 25, "fixture_sha256": fixture["sha256"],
                    "fixture_frames": fixture["frames"], "simulated": True},
        extra={"planned_duration_s": args.duration})
    seal = C.seal_evidence(evidence_root)
    meta["seal"] = seal
    ro = make_readonly_copy(evidence_root, run_root / "readonly_reference")
    meta["readonly_copy"] = ro
    pf_out = run_root / "eval" / "preflight"
    p = run_preflight_cli(evidence_root, pf_out, "simulated", "watch_r4")
    (run_root / "runtime" / "preflight.stdout.txt").write_text(p.stdout[-30000:], encoding="utf-8")
    (run_root / "runtime" / "preflight.stderr.txt").write_text(p.stderr[-10000:], encoding="utf-8")
    # independent preflight against the read-only reference copy
    p2 = run_preflight_cli(run_root / "readonly_reference", run_root / "eval" / "recheck_readonly",
                           "simulated", "watch_r4")
    C.log(f"preflight rc={p.returncode} readonly_recheck rc={p2.returncode}")
    summary = write_summary_from_preflight(run_root, meta, pf_out, evidence_root)
    meta["finished_unix"] = time.time()
    (run_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({k: summary.get(k) for k in (
        "run_tag", "run_id", "candidate_sha", "preflight_exit_code", "status",
        "formal_a2_status", "evidence_complete", "browser_playback_ok",
        "latency_comparable_ok", "diff_ok")}, ensure_ascii=False, indent=2))
    print("overlap_s", summary.get("watch_r4", {}).get("overlap_duration_s"))
    print("terminals", json.dumps(summary.get("terminals"), ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# recompute
# ---------------------------------------------------------------------------

def op_recompute(args) -> int:
    ev = Path(args.evidence_root)
    out = Path(args.out)
    p = run_preflight_cli(ev, out, args.environment, "watch_r4")
    print(p.stdout[-4000:])
    if p.stderr.strip():
        print(p.stderr[-2000:], file=sys.stderr)
    return p.returncode


# ---------------------------------------------------------------------------
# negatives
# ---------------------------------------------------------------------------

def op_negatives(args) -> int:
    out_dir = Path(args.out) if args.out else (C.EVIDENCE_BASE / "report_assets" / "negatives")
    out_dir.mkdir(parents=True, exist_ok=True)
    tests_dir = ROOT / "tools" / "p50r2_evtest"
    loader = unittest.TestLoader()
    suite = loader.discover(str(tests_dir / "tests"), pattern="test_watch_r4.py",
                            top_level_dir=str(tests_dir))
    result_holder: Dict[str, Any] = {"cases": [], "started_unix": time.time()}
    class Res(unittest.TextTestResult):
        def startTest(self, test):
            super().startTest(test)
            result_holder["cases"].append({"case": test.id(), "status": "RUN"})
        def addSuccess(self, test):
            super().addSuccess(test)
            result_holder["cases"][-1]["status"] = "PASS"
        def addFailure(self, test, err):
            super().addFailure(test, err)
            result_holder["cases"][-1]["status"] = "FAIL"
            result_holder["cases"][-1]["detail"] = self._exc_info_to_string(err, test)[-500:]
        def addError(self, test, err):
            super().addError(test, err)
            result_holder["cases"][-1]["status"] = "ERROR"
            result_holder["cases"][-1]["detail"] = self._exc_info_to_string(err, test)[-500:]
        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            result_holder["cases"][-1]["status"] = "SKIP"
    runner = unittest.TextTestRunner(verbosity=2, resultclass=Res)
    res = runner.run(suite)
    result_holder["tests_run"] = res.testsRun
    result_holder["ok"] = res.wasSuccessful()
    result_holder["finished_unix"] = time.time()
    # difference table for the positive case (main vs independent preflight diff)
    pos = C.EVIDENCE_BASE / "report_assets" / "r4fix_positive_diff.json"
    if pos.is_file():
        result_holder["positive_diff"] = json.loads(pos.read_text(encoding="utf-8"))
    (out_dir / "negative_matrix.json").write_text(
        json.dumps(result_holder, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in result_holder["cases"]:
        print(f"{c['status']:5s} {c['case']}")
    print(f"NEGATIVES_OK={res.wasSuccessful()} tests={res.testsRun} -> {out_dir / 'negative_matrix.json'}")
    return 0 if res.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# remaining operations delegate to their modules
# ---------------------------------------------------------------------------

def op_quality(args) -> int:
    import r4_quality
    return r4_quality.main_cli(args)


def op_resources(args) -> int:
    import r4_resources
    return r4_resources.main_cli(args)


def op_faults(args) -> int:
    import r4_faults
    return r4_faults.main_cli(args)


def op_screenshots(args) -> int:
    import r4_screenshots
    return r4_screenshots.main_cli(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="op", required=True)

    def common(sp):
        sp.add_argument("--source", choices=["working", "commit"], default="working")
        sp.add_argument("--sha", default="", help="candidate 40-hex SHA for commit runs")
        sp.add_argument("--run-tag", default="")

    s = sub.add_parser("short", help="switch probe + 150 s three-terminal warmup")
    common(s)
    s.add_argument("--duration", type=float, default=150.0)
    s.set_defaults(func=op_short)

    s = sub.add_parser("quality", help="B2 quality / detail / isolation / bandwidth evidence")
    common(s)
    s.add_argument("--run-id", default="")
    s.set_defaults(func=op_quality)

    s = sub.add_parser("resources", help="resource comparison: 1HD, 2HD, 2HD+SD")
    common(s)
    s.add_argument("--run-id", default="")
    s.set_defaults(func=op_resources)

    s = sub.add_parser("faults", help="formal watch-page fault injection")
    common(s)
    s.add_argument("--run-id", default="")
    s.add_argument("--only", default="", help="comma-separated subset of scenarios (dev only)")
    s.set_defaults(func=op_faults)

    s = sub.add_parser("long", help="frozen-candidate 1960 s three-terminal formal run")
    common(s)
    s.add_argument("--duration", type=float, default=1960.0)
    s.add_argument("--run-id", default="")
    s.add_argument("--quality-dir", default="")
    s.set_defaults(func=op_long)

    s = sub.add_parser("recompute", help="read-only watch_r4 preflight / independent recompute")
    s.add_argument("--evidence-root", required=True)
    s.add_argument("--environment", default="simulated", choices=["simulated", "real"])
    s.add_argument("--out", required=True)
    s.set_defaults(func=op_recompute)

    s = sub.add_parser("negatives", help="rerun positive + counterexample verifier matrix")
    s.add_argument("--out", default="")
    s.set_defaults(func=op_negatives)

    s = sub.add_parser("screenshots", help="capture formal page screenshots & quality crops")
    common(s)
    s.add_argument("--docs-dir", default="")
    s.set_defaults(func=op_screenshots)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
