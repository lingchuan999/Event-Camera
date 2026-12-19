"""夹具运行器：把合成夹具喂给分析模块，核对「反例必须被检出」。

这是工具自测的核心：验证工具本身能识别问题，
**不是**验证产品通过。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import loaders, multidevice, session, stream, verdict
from .contract import Contract, load_contract
from .frames import analyze_timestamps, judge_frames
from .verdict import Check, Report


def run_single_fixture(fixture_dir: str, contract: Contract) -> Report:
    """运行单端夹具（normal / clock_regression / ...）。"""
    d = Path(fixture_dir)
    meta = loaders.read_json(str(d / "meta.json"))
    rep = Report(run_id=meta.get("fixture", d.name), meta={
        "fixture_dir": str(d),
        "simulated": True,
        "description": meta.get("description"),
        "expected_overall": meta.get("expected_overall"),
        "must_detect": meta.get("must_detect", []),
        "warning": "合成夹具，不得计为实机验收结果",
    })

    frames = loaders.load_frames(str(d / "frames.jsonl"), contract)
    ev = [str(d / "frames.jsonl")]
    fa = analyze_timestamps(frames, evidence=ev)
    rep.meta["frame_analysis"] = {k: v for k, v in fa.items()
                                  if k not in ("evidence",)}
    for c in judge_frames(fa, min_frames=meta.get("min_decoded_frames", 1),
                          evidence=ev):
        rep.add(c)

    events_path = d / "events.jsonl"
    if events_path.is_file():
        events = loaders.load_events(str(events_path), contract)
        da = stream.analyze_disconnects(events)
        rep.meta["disconnect_analysis"] = da
        # 只有夹具声明测恢复、或确实出现断流时，才把恢复门控计入整体判定。
        # 否则「未发现断流」会变成 NOT_RUN，污染与恢复无关的基线夹具。
        if meta.get("tests_recovery") or da.get("incident_count", 0) > 0:
            for c in stream.judge_disconnects(da, evidence=[str(events_path)]):
                rep.add(c)
        else:
            rep.meta["recovery_skipped"] = "夹具未声明测恢复且无断流事件"

    lat_path = d / "latency.jsonl"
    if lat_path.is_file():
        samples = loaders.load_latency(str(lat_path), contract)
        la = stream.analyze_latency(samples)
        rep.meta["latency_analysis"] = la
        for c in stream.judge_latency(la, evidence=[str(lat_path)]):
            rep.add(c)

    sess_path = d / "session.json"
    if sess_path.is_file():
        raw = loaders.read_json(str(sess_path))
        se = session.SessionEvidence(
            run_id=raw.get("run_id", d.name),
            target_seconds=raw.get("target_seconds"),
            frame_ts_ms=[f.ts_ms for f in frames],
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
        sa = session.analyze_session(se)
        rep.meta["session_analysis"] = sa
        for c in session.judge_session(sa, evidence=raw.get("evidence_paths", [])):
            rep.add(c)
        rep.add(session.cross_check_summary(sa))
    return rep


def run_multidevice_fixture(fixture_dir: str, contract: Contract) -> Report:
    d = Path(fixture_dir)
    meta = loaders.read_json(str(d / "meta.json"))
    cfg = loaders.read_json(str(d / "devices.json"))
    rep = Report(run_id=meta.get("fixture", d.name), meta={
        "fixture_dir": str(d),
        "simulated": True,
        "description": meta.get("description"),
        "expected_overall": meta.get("expected_overall"),
        "must_detect": meta.get("must_detect", []),
        "warning": "合成夹具，不得计为实机验收结果",
    })

    start = cfg.get("session_start_ts_ms", 0.0)
    streams: List[multidevice.DeviceStream] = []
    for dv in cfg.get("devices", []):
        dev = dv["device_id"]
        fp = d / f"frames_{dev}.jsonl"
        lp = d / f"latency_{dev}.jsonl"
        frames = loaders.load_frames(str(fp), contract) if fp.is_file() else []
        lat = loaders.load_latency(str(lp), contract) if lp.is_file() else []
        streams.append(multidevice.DeviceStream(
            device_id=dev,
            role=dv.get("role", "unknown"),
            network=dv.get("network", "unknown"),
            frame_ts_ms=[f.ts_ms for f in frames],
            first_frame_ts_ms=dv.get("first_frame_ts_ms"),
            session_start_ts_ms=start,
            latency_samples_ms=[s.latency_ms for s in lat],
            http_ok=dv.get("http_ok"),
            evidence=[str(fp), str(lp)],
        ))

    required = cfg.get("required_devices") or [s.device_id for s in streams]
    analysis = multidevice.analyze_devices(streams, required_devices=required)
    rep.meta["device_analysis"] = analysis
    for c in multidevice.judge_devices(
            analysis,
            min_overlap_s=cfg.get("min_overlap_s", 60.0),
            evidence=[str(d / "devices.json")]):
        rep.add(c)
    return rep


MULTI_FIXTURES = ("multi_device_ok", "multi_device_partial")


def run_all_fixtures(fixtures_dir: str,
                     contract: Optional[Contract] = None) -> Dict[str, Any]:
    """跑全部夹具并核对检出情况。"""
    c = contract or load_contract()
    root = Path(fixtures_dir)
    manifest = loaders.read_json(str(root / "MANIFEST.json"))

    results: Dict[str, Any] = {}
    for item in manifest.get("fixtures", []):
        name = item["name"]
        d = item["dir"]
        if not Path(d).is_dir():
            d = str(root / name)
        if name in MULTI_FIXTURES:
            rep = run_multidevice_fixture(d, c)
        else:
            rep = run_single_fixture(d, c)
        meta = rep.meta
        expected = meta.get("expected_overall")
        if isinstance(expected, str):
            expected = [expected]
        must = meta.get("must_detect") or []
        detected_ids = [ck.check_id for ck in rep.checks
                        if ck.status in (verdict.FAIL, verdict.INVALID,
                                         verdict.INTERRUPTED, verdict.NOT_EVALUABLE)]
        missing_detections = [m for m in must if m not in detected_ids]
        results[name] = {
            "overall": rep.overall,
            "expected": expected,
            "overall_matches": (not expected or rep.overall in expected),
            "must_detect": must,
            "missing_detections": missing_detections,
            "all_detected": not missing_detections,
            "counts": rep.counts(),
            "checks": [ck.to_dict() for ck in rep.checks],
        }

    ok = all(r["all_detected"] and r["overall_matches"] for r in results.values())
    return {
        "fixtures": results,
        "all_ok": ok,
        "simulated": True,
        "warning": "全部为合成夹具结果，仅验证工具自身，不得计为实机验收",
    }
