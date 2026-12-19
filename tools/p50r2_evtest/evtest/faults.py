"""故障注入编排（仅模拟环境）。

用于验证「工具能识别故障」，不是验证产品能扛住故障。
每个场景产出一份判定报告；反例场景必须被判为 FAIL/INVALID。
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import authz, verdict
from .mock_server import MockState
from .verdict import Report


def scenario_clean_baseline() -> Report:
    """无故障基线：全部可判项应通过。"""
    return authz.run_negative_suite()


def scenario_revoke_not_enforced() -> Report:
    """反例：撤销后仍放行。"""
    return authz.run_negative_suite(state=MockState(revoke_not_enforced=True))


def scenario_segment_unprotected() -> Report:
    """反例：分片/截图/录像不校验权限。"""
    return authz.run_negative_suite(state=MockState(segment_unprotected=True))


def scenario_direct_backend_open() -> Report:
    """反例：后端可无凭据直连。"""
    return authz.run_negative_suite(state=MockState(direct_backend_open=True))


def scenario_readonly_can_write() -> Report:
    """反例：viewer 可写配置。"""
    return authz.run_negative_suite(state=MockState(readonly_can_write=True))


def scenario_stream_stall() -> Report:
    """反例：HTTP 200 但 X-Frame-Seq 不变（无新解码帧）。"""
    return authz.run_negative_suite(state=MockState(stream_stall=True))


def scenario_url_token_accepted() -> Report:
    """反例：接受 ?token= 传凭据。"""
    return authz.run_negative_suite(state=MockState(url_token_accepted=True))


def scenario_seq_regression() -> Report:
    """反例：X-Frame-Seq 回退（重复旧帧）。"""
    return authz.run_negative_suite(state=MockState(seq_regression=True))


ALL_SCENARIOS = {
    "clean_baseline": scenario_clean_baseline,
    "revoke_not_enforced": scenario_revoke_not_enforced,
    "segment_unprotected": scenario_segment_unprotected,
    "direct_backend_open": scenario_direct_backend_open,
    "readonly_can_write": scenario_readonly_can_write,
    "stream_stall": scenario_stream_stall,
    "url_token_accepted": scenario_url_token_accepted,
    "seq_regression": scenario_seq_regression,
}

#: 反例场景必须被工具判为非 PASS
MUST_DETECT = (
    "revoke_not_enforced", "segment_unprotected", "direct_backend_open",
    "readonly_can_write", "stream_stall", "url_token_accepted",
    "seq_regression",
)


def run_all() -> Dict[str, Any]:
    """跑全部故障场景，并核对「反例必须被检出」。"""
    results: Dict[str, Any] = {}
    for name, fn in ALL_SCENARIOS.items():
        rep = fn()
        results[name] = {
            "overall": rep.overall,
            "counts": rep.counts(),
            "failed_checks": [c.check_id for c in rep.checks
                              if c.status in (verdict.FAIL, verdict.INVALID)],
            "report": rep.to_dict(),
        }

    detection: List[Dict[str, Any]] = []
    for name in MUST_DETECT:
        r = results[name]
        detected = r["overall"] != verdict.PASS
        detection.append({
            "scenario": name,
            "expected": "工具必须判非 PASS",
            "overall": r["overall"],
            "detected": detected,
            "ok": detected,
        })

    base = results["clean_baseline"]
    # 基线要求：没有任何 FAIL / INVALID。
    # N10_public_port 在模拟环境恒为 NOT_EVALUABLE（无法验证公网暴露），
    # 因此不要求基线整体 PASS，只要求无失败项。
    baseline_ok = not base["failed_checks"]
    return {
        "scenarios": results,
        "detection": detection,
        "all_counterexamples_detected": all(d["ok"] for d in detection),
        "baseline_clean": baseline_ok,
        "baseline_failed_checks": base["failed_checks"],
        "simulated": True,
        "environment": {"kind": "synthetic",
                        "note": "本地模拟网关，不得计为实机通过"},
        "warning": "全部为本地模拟环境结果，不得计为产品验收通过",
    }
