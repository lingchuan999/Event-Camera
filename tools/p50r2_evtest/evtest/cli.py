"""命令行入口。

子命令：
  selftest            一键本地自测（单测 + 夹具 + 故障注入 + 导出）
  fixtures            生成合成夹具
  run-fixtures        运行夹具并核对检出
  faults              运行故障注入场景
  recompute           对 Phase 4.8 运行目录做独立复算（只读）
  analyze-frames      分析帧时间戳文件
  analyze-session     分析会话证据
  contract            显示当前契约状态

所有命令只读输入文件，只写 --out 指定目录。
"""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import (authz, faults, fixture_runner, independent, loaders,
               numstat, p50_fixture_runner, preflight, report, session, stream,
               verdict)
from .contract import contract_summary, load_contract
from .frames import analyze_timestamps, judge_frames
from .verdict import Report

ROOT = Path(__file__).resolve().parents[1]


def _print(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


# --------------------------------------------------------------------------

def cmd_contract(args) -> int:
    c = load_contract(args.contract)
    _print(contract_summary(c))
    if not c.confirmed:
        print("\n[注意] 契约状态为 PROVISIONAL：尚未与 INTERFACE.md 对齐，"
              "不得声称工具与实际接口匹配。", file=sys.stderr)
    return 0


def cmd_fixtures(args) -> int:
    sys.path.insert(0, str(ROOT / "fixtures"))
    import make_fixtures  # type: ignore
    manifest = make_fixtures.build_all(args.out)
    _print({"fixtures": manifest, "out": args.out,
            "warning": "合成数据，不得计为实机验收结果"})
    return 0


def cmd_run_fixtures(args) -> int:
    c = load_contract(args.contract)
    r = fixture_runner.run_all_fixtures(args.fixtures, c)
    if args.out:
        report.write_json(str(Path(args.out) / "fixtures_result.json"), r)
    for name, v in r["fixtures"].items():
        print(f"{name:26s} overall={v['overall']:16s} "
              f"expected={v['expected']} match={v['overall_matches']} "
              f"detected={v['all_detected']}")
    print(f"\nALL_OK={r['all_ok']}")
    return 0 if r["all_ok"] else 1


def cmd_faults(args) -> int:
    r = faults.run_all()
    if args.out:
        report.write_json(str(Path(args.out) / "faults_result.json"), r)
    for name, v in r["scenarios"].items():
        print(f"{name:26s} overall={v['overall']:16s} failed={v['failed_checks']}")
    print(f"\nbaseline_clean={r['baseline_clean']} "
          f"all_counterexamples_detected={r['all_counterexamples_detected']}")
    return 0 if (r["baseline_clean"] and r["all_counterexamples_detected"]) else 1


def cmd_recompute(args) -> int:
    c = load_contract(args.contract)
    results: Dict[str, Any] = {}
    for d in args.run_dir:
        res = _recompute_one(d, args)
        results[res["run_id"]] = res
        print(f"{res['run_id']:26s} overall={res['overall']}")
        for ck in res["non_pass"]:
            print(f"    {ck['status']:14s} {ck['check_id']:32s} obs={ck['observed']}")
    if args.out:
        report.write_json(str(Path(args.out) / "recompute_result.json"), results)
    return 0


def _recompute_one(run_dir: str, args) -> Dict[str, Any]:
    from .adapters import recompute
    r = recompute.recompute_run(
        run_dir,
        run_id=args.run_id or Path(run_dir).name,
        target_seconds=args.target_seconds,
        expected_commit=args.expected_commit,
        read_trace=not args.skip_trace,
    )
    return {
        "run_id": r.report.run_id,
        "overall": r.report.overall,
        "counts": r.report.counts(),
        "non_pass": [c.to_dict() for c in r.report.checks
                     if c.status != verdict.PASS],
        "report": r.report.to_dict(),
        "detail": r.detail,
    }


def cmd_analyze_frames(args) -> int:
    c = load_contract(args.contract)
    frames = loaders.load_frames(args.frames, c)
    a = analyze_timestamps(frames, min_fps=args.min_fps, evidence=[args.frames])
    rep = Report(run_id=Path(args.frames).stem, meta={
        "input": args.frames, "simulated": args.simulated,
        "frame_analysis": {k: v for k, v in a.items() if k != "evidence"},
    })
    for ck in judge_frames(a, min_fps=args.min_fps, evidence=[args.frames]):
        rep.add(ck)
    if args.out:
        report.export_report(rep, args.out, stem="frames_analysis")
    _print(rep.to_dict())
    return 0


def cmd_analyze_session(args) -> int:
    raw = loaders.read_json(args.session)
    frames = []
    if args.frames:
        c = load_contract(args.contract)
        frames = [f.ts_ms for f in loaders.load_frames(args.frames, c)]
    ev = session.SessionEvidence(
        run_id=raw.get("run_id", "session"),
        target_seconds=raw.get("target_seconds"),
        frame_ts_ms=frames or raw.get("frame_ts_ms", []),
        log_spans=raw.get("log_spans", []),
        self_reported=raw.get("self_reported", {}),
        exit_signal=raw.get("exit_signal"),
        exit_code=raw.get("exit_code"),
        trigger_terminal=raw.get("trigger_terminal"),
        git_commit=raw.get("git_commit"),
        git_dirty=raw.get("git_dirty"),
        input_type=raw.get("input_type"),
        evidence_paths=raw.get("evidence_paths", []),
    )
    a = session.analyze_session(ev)
    rep = Report(run_id=ev.run_id, meta={"session_analysis": a,
                                         "simulated": args.simulated})
    for ck in session.judge_session(a, expected_commit=args.expected_commit,
                                    require_real_input=args.require_real_input):
        rep.add(ck)
    rep.add(session.cross_check_summary(a))
    if args.out:
        report.export_report(rep, args.out, stem="session_analysis")
    _print(rep.to_dict())
    return 0


def cmd_p50_fixtures(args) -> int:
    sys.path.insert(0, str(ROOT / "fixtures"))
    import make_p50_fixtures  # type: ignore
    manifest = make_p50_fixtures.build_p50(args.out)
    _print({"fixtures": manifest, "out": args.out,
            "warning": "合成数据，不得计为实机验收结果"})
    return 0


def cmd_run_p50_fixtures(args) -> int:
    c = load_contract(args.contract)
    r = p50_fixture_runner.run_all_p50(args.fixtures, c)
    if args.out:
        report.write_json(str(Path(args.out) / "p50_fixtures_result.json"), r)
    for name, v in r["fixtures"].items():
        if "error" in v:
            print(f"{name:22s} ERROR {v['error']}")
            continue
        print(f"{name:22s} overall={v['overall']:16s} "
              f"no_fail={v['no_failures']} detected={v['all_detected']} "
              f"missing={v['missing_detections']}")
    print(f"\nALL_OK={r['all_ok']}")
    print(f"说明：{r['warning']}")
    return 0 if r["all_ok"] else 1


def cmd_a2(args) -> int:
    """单独跑 A2 多端判定（与 acceptance 共用 evtest.a2.judge_a2）。"""
    from . import a2 as a2_engine
    from . import a2_ingest

    c = load_contract(args.contract)
    declared = loaders.read_json(args.declared) if args.declared else {}
    bundle = a2_ingest.load_bundle(args.evidence_root, c.log_files)
    gates = {
        "overlap_s": c.gate("multi_device_minutes", 30) * 60.0,
        "max_heartbeat_gap_s": c.gate("max_heartbeat_gap_s", 3.0),
        "first_frame_ms": c.gate("first_frame_s", 8.0) * 1000.0,
        "latency_samples_per_device": c.gate("latency_samples_per_device", 20),
        "latency_p95_lan_ms": c.gate("latency_p95_lan_s", 2.0) * 1000.0,
        "latency_p95_cellular_ms": c.gate("latency_p95_cellular_s", 5.0) * 1000.0,
    }
    env_kind = "real" if args.environment == "real" else "simulated"
    out = a2_engine.judge_a2(
        bundle.records, registry=bundle.registry,
        network_evidence=bundle.network_evidence,
        imports=bundle.imports, manifest=bundle.manifest,
        declared=declared, environment_kind=env_kind, gates=gates)
    result = {
        "status": out.status,
        "algorithm_verdict": out.algorithm_verdict,
        "checks": [ck.to_dict() for ck in out.checks],
        "detail": out.detail,
    }
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        report.write_json(str(Path(args.out) / "a2_result.json"), result)
    print(f"A2 status={out.status} algorithm_verdict={out.algorithm_verdict}")
    for ck in out.checks:
        if ck.status != "PASS":
            print(f"  {ck.status:10s} {ck.check_id:36s} "
                  f"{'; '.join(ck.notes)[:120]}")
    return 0


def cmd_independent(args) -> int:
    """独立原始日志复算（不调用主解析器/主算法）。"""
    res = independent.recompute(
        args.evidence_root, contract_path=args.contract,
        declared_path=args.declared, environment_kind=args.environment)
    out = args.out or str(ROOT / "out" / "independent")
    Path(out).mkdir(parents=True, exist_ok=True)
    report.write_json(str(Path(out) / "independent_result.json"), res)
    if args.with_main:
        from . import a2_ingest
        from .adapters import acceptance as acc_mod
        c = load_contract(args.contract)
        declared = loaders.read_json(args.declared) if args.declared else {}
        env = {"kind": "real" if args.environment == "real" else "synthetic"}
        rep = acc_mod.build_acceptance(args.evidence_root, c, run_id="independent",
                                       environment=env, declared=declared)
        a2c = rep.get("A2_multi_client")
        diff = independent.diff_with_main(res, a2c.to_dict() if a2c else {})
        report.write_json(str(Path(out) / "diff_vs_main.json"), diff)
        print(f"diff_ok={diff['ok']} overlap={res.get('overlap_duration_s')} "
              f"alg={res.get('algorithm_verdict')} status={res.get('status')}")
    print(f"independent algorithm_verdict={res.get('algorithm_verdict')} "
          f"status={res.get('status')} overlap_s={res.get('overlap_duration_s')}")
    print(f"-> {Path(out) / 'independent_result.json'}")
    return 0


def cmd_preflight(args) -> int:
    """一键交接预检：契约哈希 + 五类证据 + 主入口 + 独立复算 + 差异。"""
    res = preflight.run_preflight(
        args.evidence_root, args.out, contract_path=args.contract,
        declared_path=args.declared, environment_kind=args.environment,
        interface_path=args.interface_r2, run_id=args.run_id,
        mode=getattr(args, "mode", "legacy"))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    md = preflight.render_markdown(res)
    (Path(args.out) / "preflight.md").write_text(md, encoding="utf-8")
    summ = res["summary"]
    print(f"software_preflight_ok={summ['software_preflight_ok']} "
          f"formal_a2_status={summ['formal_a2_status']} "
          f"algorithm_verdict={summ['formal_a2_algorithm_verdict']}")
    print(f"diff_ok={summ['diff_ok']} contract_ok={summ['contract_ok']} "
          f"evidence_ok={summ['evidence_ok']}")
    if summ["problems"]:
        for p in summ["problems"]:
            print(f"  PROBLEM {p.get('code')}: {json.dumps(p, ensure_ascii=False)}")
    print(f"EXIT_CODE={summ['exit_code']} ({summ['exit_code_meaning']})")
    print(f"-> {Path(args.out) / 'preflight.json'}")
    return int(summ["exit_code"])


def cmd_watch_r4_recompute(args) -> int:
    """Independent recomputation of watch_r4 evidence (no main verdict imported)."""
    from . import watch_r4_independent
    res = watch_r4_independent.recompute_watch_r4(args.evidence_root, args.environment)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "watch_r4_independent.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res.get(k) for k in (
        "algorithm", "status", "formal_a2_status", "overlap_duration_s",
        "checks_statuses")}, ensure_ascii=False, indent=2))
    return 0 if res.get("status") in ("PASS", "BLOCKED") else 1


def cmd_acceptance(args) -> int:
    """对 Phase 5.0 证据目录产出 A1–A7 acceptance.json。"""
    from .adapters import acceptance
    c = load_contract(args.contract)
    declared = loaders.read_json(args.declared) if args.declared else None

    authz_rep = authz.run_negative_suite() if args.with_authz else None

    p48_rep = None
    if args.p48_run_dir:
        from .adapters import recompute
        p48_rep = recompute.recompute_run(
            args.p48_run_dir, run_id=Path(args.p48_run_dir).name,
            target_seconds=args.p48_target_seconds,
            expected_commit=args.expected_commit).report

    env = {"kind": args.environment,
           "note": ("合成夹具结果，不得计为实机通过"
                    if args.environment == "synthetic" else "")}
    rep = acceptance.build_acceptance(
        args.evidence_root, c, run_id=args.run_id, environment=env,
        authz_report=authz_rep, p48_report=p48_rep, declared=declared)

    out_dir = Path(args.out or str(ROOT / "results" / args.run_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    acc = acceptance.to_acceptance_json(rep, c)
    p = report.write_json(str(out_dir / "acceptance.json"), acc)
    report.export_report(rep, str(out_dir), stem="acceptance_detail",
                         title=f"Phase 5.0 验收 {args.run_id}")
    print(f"overall={rep.overall}")
    for ck in rep.checks:
        print(f"  {ck.status:16s} {ck.check_id}")
    print(f"\nacceptance.json -> {p}")
    print(f"summary={acc['summary']}")
    if acc.get("_warning"):
        print(f"[警告] {acc['_warning']}")
    return 0


def cmd_selftest(args) -> int:
    """一键自测：契约 + 单测 + P48 夹具 + P50 夹具 + 故障注入，并导出。"""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"out": str(out)}

    c = load_contract(args.contract)
    summary["contract"] = contract_summary(c)

    # 1) 单元测试
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)
    summary["unit_tests"] = {
        "ran": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "skipped": len(res.skipped),
        "ok": res.wasSuccessful(),
    }

    # 2) Phase 4.8 合成夹具
    sys.path.insert(0, str(ROOT / "fixtures"))
    import make_fixtures  # type: ignore
    import make_p50_fixtures  # type: ignore
    fx_dir = str(out / "fixtures")
    make_fixtures.build_all(fx_dir)
    fr = fixture_runner.run_all_fixtures(fx_dir, c)
    summary["p48_fixtures"] = {
        "all_ok": fr["all_ok"],
        "detail": {k: {kk: vv for kk, vv in v.items() if kk != "checks"}
                   for k, v in fr["fixtures"].items()},
    }

    # 3) Phase 5.0 合成夹具
    p50_dir = str(out / "p50_fixtures")
    make_p50_fixtures.build_p50(p50_dir)
    pr = p50_fixture_runner.run_all_p50(p50_dir, c)
    summary["p50_fixtures"] = {
        "all_ok": pr["all_ok"],
        "baseline_no_failures": pr["baseline_no_failures"],
        "detail": {k: {kk: vv for kk, vv in v.items() if kk != "checks"}
                   for k, v in pr["fixtures"].items()},
    }

    # 4) 故障注入
    fl = faults.run_all()
    summary["faults"] = {
        "baseline_clean": fl["baseline_clean"],
        "all_counterexamples_detected": fl["all_counterexamples_detected"],
        "detection": fl["detection"],
    }

    summary["simulated"] = True
    summary["warning"] = ("自测只验证工具自身，全部为合成/模拟数据，"
                          "不得计为实机验收结果")

    report.write_json(str(out / "selftest_result.json"), summary)
    print("\n=== 自测汇总 ===")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("p48_fixtures", "p50_fixtures", "contract")},
                     ensure_ascii=False, indent=2))
    print(f"p48_fixtures all_ok = {fr['all_ok']}")
    print(f"p50_fixtures all_ok = {pr['all_ok']}")

    ok = (summary["unit_tests"]["ok"] and fr["all_ok"] and pr["all_ok"]
          and fl["baseline_clean"] and fl["all_counterexamples_detected"])
    print(f"\nSELFTEST_OK={ok}")
    return 0 if ok else 1


# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evtest", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contract", default=None, help="契约 JSON 路径（默认用内置）")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("contract", help="显示契约状态")
    s.set_defaults(func=cmd_contract)

    s = sub.add_parser("fixtures", help="生成合成夹具")
    s.add_argument("--out", default=str(ROOT / "out" / "fixtures"))
    s.set_defaults(func=cmd_fixtures)

    s = sub.add_parser("run-fixtures", help="运行夹具并核对检出")
    s.add_argument("--fixtures", default=str(ROOT / "out" / "fixtures"))
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_run_fixtures)

    s = sub.add_parser("p50-fixtures", help="生成 Phase 5.0 合成夹具")
    s.add_argument("--out", default=str(ROOT / "out" / "p50_fixtures"))
    s.set_defaults(func=cmd_p50_fixtures)

    s = sub.add_parser("run-p50-fixtures", help="运行 Phase 5.0 夹具并核对检出")
    s.add_argument("--fixtures", default=str(ROOT / "out" / "p50_fixtures"))
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_run_p50_fixtures)

    s = sub.add_parser("a2", help="单独跑 A2 多端判定（与 acceptance 同一函数）")
    s.add_argument("--evidence-root", required=True)
    s.add_argument("--declared", default=None)
    s.add_argument("--environment", default="simulated",
                   choices=["simulated", "real"])
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_a2)

    s = sub.add_parser("independent", help="独立原始日志复算（time-boundary sweep）")
    s.add_argument("--evidence-root", required=True)
    s.add_argument("--declared", default=None)
    s.add_argument("--environment", default="simulated",
                   choices=["simulated", "real"])
    s.add_argument("--with-main", action="store_true",
                   help="同时与主入口结果做差异表")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_independent)

    s = sub.add_parser("preflight", help="一键交接预检（契约/证据/主入口/独立复算/差异）")
    s.add_argument("--evidence-root", required=True)
    s.add_argument("--declared", default=None)
    s.add_argument("--environment", default="simulated",
                   choices=["simulated", "real"])
    s.add_argument("--interface-r2", default=None,
                   help="INTERFACE-R2.md 路径（默认自动查找）")
    s.add_argument("--run-id", default="preflight")
    s.add_argument("--out", required=True)
    s.add_argument("--mode", default="legacy", choices=["legacy", "watch_r4"],
                   help="legacy = R2/R3 evidence pipeline; watch_r4 = formal watch-page R4 gate")
    s.set_defaults(func=cmd_preflight)

    s = sub.add_parser("watch-r4-recompute",
                       help="独立复算 R4 正式监控页证据（只读，不调用主判定）")
    s.add_argument("--evidence-root", required=True)
    s.add_argument("--environment", default="simulated", choices=["simulated", "real"])
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_watch_r4_recompute)

    s = sub.add_parser("acceptance", help="产出 Phase 5.0 A1–A7 acceptance.json")
    s.add_argument("--evidence-root", default=None,
                   help="Phase 5.0 证据目录（含 logs/*.jsonl）")
    s.add_argument("--run-id", default="flash_run")
    s.add_argument("--declared", default=None,
                   help="运行方声明的补充信息 JSON（如相机源、重叠时长）")
    s.add_argument("--environment", default="synthetic",
                   choices=["synthetic", "real"])
    s.add_argument("--with-authz", action="store_true",
                   help="同时跑本地模拟权限负测")
    s.add_argument("--p48-run-dir", default=None,
                   help="Phase 4.8 运行目录，用于 A7 冻结 30FPS 复算")
    s.add_argument("--p48-target-seconds", type=float, default=None)
    s.add_argument("--expected-commit", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_acceptance)

    s = sub.add_parser("faults", help="运行故障注入场景")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_faults)

    s = sub.add_parser("recompute", help="Phase 4.8 独立复算（只读）")
    s.add_argument("run_dir", nargs="+")
    s.add_argument("--run-id", default=None)
    s.add_argument("--target-seconds", type=float, default=None)
    s.add_argument("--expected-commit", default=None)
    s.add_argument("--skip-trace", action="store_true",
                   help="跳过 trace.csv（仅看会话与资源）")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_recompute)

    s = sub.add_parser("analyze-frames", help="分析帧时间戳文件")
    s.add_argument("frames")
    s.add_argument("--min-fps", type=float, default=numstat.DEFAULT_MIN_FPS)
    s.add_argument("--simulated", action="store_true", default=True)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_analyze_frames)

    s = sub.add_parser("analyze-session", help="分析会话证据")
    s.add_argument("session")
    s.add_argument("--frames", default=None)
    s.add_argument("--expected-commit", default=None)
    s.add_argument("--require-real-input", action="store_true")
    s.add_argument("--simulated", action="store_true", default=True)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_analyze_session)

    s = sub.add_parser("selftest", help="一键本地自测")
    s.add_argument("--out", default=str(ROOT / "out"))
    s.set_defaults(func=cmd_selftest)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
