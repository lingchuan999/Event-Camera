"""Phase 5.0 夹具运行器。

判定原则（合成夹具）：
  * 反例必须被检出（must_detect 全部命中 FAIL/INVALID）；
  * 基线不得出现任何 FAIL / INVALID；
  * 基线整体**不要求 PASS**：A5 权限负测在模拟环境执行，
    `A5.real_environment` 恒为 NOT_EVALUABLE，因此整体应为 NOT_EVALUABLE。
    这是设计使然，不是缺陷。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import authz, loaders, verdict
from .adapters import acceptance
from .contract import Contract, load_contract
from .verdict import Report

P50_FIXTURES = ("p50_ok", "p50_unrecovered", "p50_seq_stall",
                "p50_leak", "p50_short")

#: 基线夹具：不允许出现任何失败项
BASELINE = "p50_ok"


def _synthetic_p48_report() -> Report:
    """合成一份全 PASS 的 Phase 4.8 复算报告，仅供夹具自测使用。"""
    from .verdict import Check
    rep = Report(run_id="synthetic_p48", meta={
        "simulated": True,
        "note": "合成报告，仅用于 P50 夹具自测，不得计为实机通过",
    })
    for cid in ("criteria.fps_mean", "criteria.complete_second_pct",
                "criteria.event_p95", "criteria.detection_p95",
                "criteria.vlm_p95", "criteria.ram",
                "criteria.trigger_partition"):
        rep.add(Check(cid, verdict.PASS, "synthetic pass", "synthetic"))
    return rep


def run_p50_fixture(fixture_dir: str, contract: Contract,
                    *, authz_report: Optional[Report] = None) -> Report:
    d = Path(fixture_dir)
    meta = loaders.read_json(str(d / "meta.json"))
    rep = acceptance.build_acceptance(
        str(d), contract,
        run_id=meta.get("fixture", d.name),
        environment=meta.get("environment",
                             {"kind": "synthetic",
                              "note": "合成夹具，不得计为实机通过"}),
        authz_report=authz_report,
        p48_report=_synthetic_p48_report(),
        declared=meta.get("declared"),
    )
    rep.meta["fixture_dir"] = str(d)
    rep.meta["expected_overall"] = meta.get("expected_overall")
    rep.meta["must_detect"] = meta.get("must_detect", [])
    rep.meta["description"] = meta.get("description")
    return rep


def run_all_p50(fixtures_dir: str,
                contract: Optional[Contract] = None) -> Dict[str, Any]:
    """跑全部 Phase 5.0 夹具并核对检出。"""
    c = contract or load_contract()
    root = Path(fixtures_dir)

    # 权限负测用干净基线（模拟环境）
    authz_rep = authz.run_negative_suite()

    results: Dict[str, Any] = {}
    for name in P50_FIXTURES:
        d = root / name
        if not d.is_dir():
            results[name] = {"error": f"夹具目录不存在: {d}"}
            continue
        rep = run_p50_fixture(str(d), c, authz_report=authz_rep)
        meta = rep.meta
        must = meta.get("must_detect") or []
        failed_ids = [ck.check_id for ck in rep.checks
                      if ck.status in (verdict.FAIL, verdict.INVALID)]

        # 旧 v1 格式夹具（无 p50r1 记录）：R1 之后 A2 必须为非 PASS
        cs_file = d / "logs" / "client_sessions.jsonl"
        legacy_v1 = True
        if cs_file.is_file():
            head = cs_file.read_text(encoding="utf-8", errors="ignore")[:200000]
            legacy_v1 = ('"schema_revision": "p50r1"' not in head
                         and '"schema_revision":"p50r1"' not in head)
        a2_check = rep.get("A2_multi_client")
        a2_status = a2_check.status if a2_check else None
        # 旧夹具只用于 A1/A3–A7 与其它检测项；A2 的证据要求已升级到 p50r1，
        # 因此旧夹具的 A2 非 PASS 属预期，不计入基线失败项。
        non_a2_failed = [x for x in failed_ids if x != "A2_multi_client"]
        a2_non_pass = a2_status != verdict.PASS

        # must_detect 指向细项 id；从 A 项的 sub_check_statuses 里核对
        sub_statuses: Dict[str, str] = {}
        for ck in rep.checks:
            obs = ck.observed if isinstance(ck.observed, dict) else {}
            sub_statuses.update(obs.get("sub_check_statuses") or {})

        detected = []
        for m in must:
            st = sub_statuses.get(m)
            if st in (verdict.FAIL, verdict.INVALID):
                detected.append(m)
        missing = [m for m in must if m not in detected]
        is_baseline = name == BASELINE
        results[name] = {
            "overall": rep.overall,
            "expected": meta.get("expected_overall"),
            "must_detect": must,
            "missing_detections": missing,
            "all_detected": not missing,
            "failed_checks": failed_ids,
            "non_a2_failed_checks": non_a2_failed,
            "legacy_v1_fixture": legacy_v1,
            "a2_status": a2_status,
            "a2_non_pass": a2_non_pass,
            # 旧夹具：A2 已被新规则判非 PASS，基线只看非 A2 项是否无失败
            "no_failures": not non_a2_failed if legacy_v1 else not failed_ids,
            "is_baseline": is_baseline,
            "counts": rep.counts(),
            "sub_check_statuses": sub_statuses,
            "checks": [ck.to_dict() for ck in rep.checks],
        }

    baseline = results.get(BASELINE, {})
    ok = True
    for name, r in results.items():
        if "error" in r:
            ok = False
            continue
        if r["is_baseline"]:
            # 基线不得有失败项（旧 v1 夹具的 A2 除外，但 A2 必须非 PASS）
            if not r["no_failures"]:
                ok = False
            if r.get("legacy_v1_fixture") and not r.get("a2_non_pass"):
                ok = False
        else:
            if not r["all_detected"]:
                ok = False

    return {
        "fixtures": results,
        "all_ok": ok,
        "baseline_no_failures": baseline.get("no_failures"),
        "simulated": True,
        "environment": {"kind": "synthetic",
                        "note": "合成夹具，不得计为实机通过"},
        "warning": ("基线整体为 NOT_EVALUABLE 属设计使然："
                    "A5 权限负测仅在模拟环境执行，不得判 PASS；"
                    "旧 v1 格式夹具的 A2 依 R1 规则判非 PASS（缺 p50r1 客户端证据）"),
    }
