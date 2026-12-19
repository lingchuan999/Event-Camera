"""Phase 5.0 上线门槛判定（A1–A7），对齐 INTERFACE.md v1。

输入是 Phase 5.0 网关日志（logs/*.jsonl）。
输出遵循 INTERFACE §5.1：
  * status 只允许 PASS | FAIL | NOT_RUN | BLOCKED | INTERRUPTED；
  * 内部 NOT_EVALUABLE → 对外 NOT_RUN；内部 INVALID → 对外 FAIL；
  * 原始判定保留在 raw_status 与 notes；
  * 每项必须给 evidence 路径与分子/分母原始计数。

**本模块不做任何实机测量。** 没有证据就填 NOT_RUN / BLOCKED。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .. import a2 as a2_engine
from .. import a2_ingest, numstat, verdict
from ..contract import Contract
from ..verdict import Check, Report
from . import p50

A1 = "A1_real_input"
A2 = "A2_multi_client"
A3 = "A3_standalone"
A4 = "A4_recovery"
A5 = "A5_permission"
A6 = "A6_sustained"
A7 = "A7_ai_recording"

TITLES = {
    A1: "真实输入",
    A2: "多端",
    A3: "常开",
    A4: "恢复",
    A5: "权限",
    A6: "持续运行",
    A7: "AI 与录像",
}

EXPECTED = {
    A1: "真实户外相机运行，记录协议、分辨率、源 FPS、网络质量；建议最低 720p25",
    A2: "三端（2 台独立电脑 + 1 部手机走蜂窝）同一合格窗口内有效播放交集 ≥1800 s；"
        "每端 ≥20 个不同源帧的有效延迟样本，P95 局域网 ≤2s、蜂窝 ≤5s；"
        "客户端首帧 ≤8s；全程无人工刷新；须有明确终态与网络核实",
    A3: "关笔记本、拔 USB 网络依赖后从手机和另一电脑观看 ≥30 分钟；"
        "Jetson 独立供电；受控重启后 120 秒内可看",
    A4: "模拟断流 3 次，5 秒内标记离线，恢复供流后 30 秒内自动恢复；"
        "停止 AI 后视频仍可看，界面明确 AI 离线",
    A5: "未登录、只读越权、已撤销设备、直连后端均做负测；"
        "撤权后 60 秒内停止获取新画面；无口令泄露、无公网裸端口",
    A6: "2 小时预验收后同一版本连续运行 ≥24 小时；可观看时间 ≥99.5%；"
        "单次不可用 ≤60 秒；无 OOM、无磁盘写满、无人工重启",
    A7: "分列相机输入、网页播放、AI 处理 FPS；冻结 30 FPS 回放沿用 4.8 七项标准；"
        "录像启用时实测录制、授权回放、配额与低空间行为",
}


def _status_for(internal: str, contract: Contract) -> str:
    """内部状态 → INTERFACE §5.1 允许的五个取值。"""
    m = contract.status_mapping or {
        "PASS": "PASS", "FAIL": "FAIL", "INTERRUPTED": "INTERRUPTED",
        "NOT_RUN": "NOT_RUN", "BLOCKED": "BLOCKED",
        "NOT_EVALUABLE": "NOT_RUN", "INVALID": "FAIL",
    }
    return m.get(internal, "NOT_RUN")


def _aggregate(checks: List[Check], cid: str, contract: Contract,
               evidence: List[str]) -> Check:
    """把一组细项聚合成一个 A 项。

    优先级：INVALID > INTERRUPTED > FAIL > NOT_EVALUABLE > BLOCKED > NOT_RUN > PASS
    细项明细写入 observed.sub_checks，便于检出核对。
    """
    if not checks:
        return Check(cid, verdict.NOT_RUN, EXPECTED[cid], None, evidence=evidence,
                     notes=["无任何细项证据"])
    order = [verdict.INVALID, verdict.INTERRUPTED, verdict.FAIL,
             verdict.NOT_EVALUABLE, verdict.BLOCKED, verdict.NOT_RUN, verdict.PASS]
    worst = verdict.PASS
    for s in order:
        if any(c.status == s for c in checks):
            worst = s
            break
    notes = []
    for c in checks:
        if c.status != verdict.PASS:
            notes.append(f"{c.check_id}: {c.status}"
                         + (f"（{'; '.join(c.notes)}）" if c.notes else ""))
    num = sum(1 for c in checks if c.status == verdict.PASS)
    return Check(cid, worst, EXPECTED[cid],
                 {"sub_checks": len(checks), "passed": num,
                  "raw_status": worst,
                  "sub_check_statuses": {c.check_id: c.status for c in checks}},
                 numerator=num, denominator=len(checks),
                 evidence=evidence, notes=notes)


def build_acceptance(
    evidence_root: Optional[str],
    contract: Contract,
    *,
    run_id: str,
    environment: Dict[str, Any],
    authz_report: Optional[Report] = None,
    p48_report: Optional[Report] = None,
    declared: Optional[Dict[str, Any]] = None,
) -> Report:
    """构建 A1–A7 验收报告。

    evidence_root 为 None 时，全部 A 项填 NOT_RUN / BLOCKED。
    """
    declared = declared or {}
    rep = Report(run_id=run_id, meta={
        "tool_version": "1.1.0-r1",
        "interface_version": contract.interface_version,
        "contract_status": contract.status,
        "environment": environment,
        "evidence_root": evidence_root,
    })

    if evidence_root is None:
        for cid in contract.required_check_ids or [A1, A2, A3, A4, A5, A6, A7]:
            rep.add(Check(cid, verdict.NOT_RUN, EXPECTED.get(cid, ""), None,
                          evidence=[],
                          notes=["未提供 Phase 5.0 证据目录"]))
        return rep

    ev = p50.load_evidence(evidence_root, contract)
    ev_paths = [str(ev.root / p) for p in contract.log_files.values()]
    rep.meta["missing_evidence"] = list(ev.missing)

    # ---------------- A1 真实输入 ----------------
    a1: List[Check] = []
    src_kind = declared.get("camera_source_kind")
    a1.append(Check(
        "A1.camera_source", verdict.PASS if src_kind == "rtsp" else verdict.NOT_EVALUABLE,
        "相机源为真实 RTSP 网络相机", src_kind, evidence=ev_paths,
        notes=[] if src_kind == "rtsp" else ["未确认真实相机源"]))
    fps = p50.fps_columns(ev)
    src_fps = (fps.get("source_fps") or {}).get("mean")
    a1.append(verdict.threshold_gate(
        "A1.source_fps", src_fps, contract.gate("min_source_fps", 25.0), mode="ge",
        evidence=ev_paths, expected_text="相机源 FPS >= 25",
        numerator=(fps.get("source_fps") or {}).get("n")))
    res = declared.get("camera_resolution")
    height = (res or {}).get("height") if isinstance(res, dict) else None
    a1.append(verdict.threshold_gate(
        "A1.resolution_height", height, contract.gate("min_resolution_height", 720),
        mode="ge", evidence=ev_paths, expected_text="分辨率高度 >= 720"))
    rep.add(_aggregate(a1, A1, contract, ev_paths))

    # ---------------- A2 多端（R1：真实三端区间交集） ----------------
    a2_bundle = p50.load_a2_bundle(str(ev.root), contract)
    a2_gates = {
        "overlap_s": contract.gate("multi_device_minutes", 30) * 60.0,
        "max_heartbeat_gap_s": contract.gate("max_heartbeat_gap_s", 3.0),
        "first_frame_ms": contract.gate("first_frame_s", 8.0) * 1000.0,
        "latency_samples_per_device": contract.gate(
            "latency_samples_per_device", 20),
        "latency_p95_lan_ms": contract.gate("latency_p95_lan_s", 2.0) * 1000.0,
        "latency_p95_cellular_ms": contract.gate(
            "latency_p95_cellular_s", 5.0) * 1000.0,
        "required_desktops": 2,
        "required_mobiles": 1,
    }
    env_kind = "real" if (environment or {}).get("kind") == "real" else "simulated"
    a2_out = a2_engine.judge_a2(
        a2_bundle.records,
        registry=a2_bundle.registry,
        network_evidence=a2_bundle.network_evidence,
        imports=a2_bundle.imports,
        manifest=a2_bundle.manifest,
        declared=declared,
        environment_kind=env_kind, gates=a2_gates)
    a2_checks = list(a2_out.checks)
    if a2_bundle.errors:
        a2_checks.append(Check(
            "A2.parse_errors", verdict.FAIL,
            "client_sessions/registry/network_evidence 每行均为合法 JSON 对象",
            len(a2_bundle.errors), evidence=[a2_bundle.files.get("client_sessions", "")],
            notes=[f"{len(a2_bundle.errors)} 行无法解析，证据不可信"]))
    a2_ev = sorted({e for ck in a2_checks for e in ck.evidence}) or [
        a2_bundle.files.get("client_sessions", "")]

    passed = sum(1 for ck in a2_checks if ck.status == verdict.PASS)
    non_pass_notes = []
    for ck in a2_checks:
        if ck.status != verdict.PASS:
            tail = f"（{'; '.join(ck.notes)}）" if ck.notes else ""
            non_pass_notes.append(f"{ck.check_id}: {ck.status}{tail}")
    a2_obs = {
        "sub_checks": len(a2_checks),
        "passed": passed,
        "raw_status": a2_out.algorithm_verdict,
        "algorithm_verdict": a2_out.algorithm_verdict,
        "formal_status": a2_out.status,
        "environment_kind": env_kind,
        "declared_overlap_s": a2_out.detail.get("declared_overlap_s"),
        "overlap": a2_out.detail.get("overlap"),
        "manifest": a2_out.detail.get("manifest"),
        "network": a2_out.detail.get("network"),
        "client_seq": a2_out.detail.get("client_seq"),
        "imports": a2_out.detail.get("imports"),
        "device_coverage": a2_out.detail.get("device_coverage"),
        "latency": a2_out.detail.get("latency"),
        "import_integrity": a2_out.detail.get("import_integrity"),
        "sub_check_statuses": {ck.check_id: ck.status for ck in a2_checks},
    }
    a2_notes = list(non_pass_notes)
    if a2_out.detail.get("formal_note"):
        a2_notes.append(a2_out.detail["formal_note"])
    a2_top = Check(
        A2, a2_out.status, EXPECTED[A2], a2_obs,
        numerator=passed, denominator=len(a2_checks),
        evidence=a2_ev, notes=a2_notes)
    rep.add(a2_top)
    rep.meta["a2_detail"] = a2_out.detail

    # ---------------- A3 常开 ----------------
    a3: List[Check] = []
    for key, exp in (("laptop_off_verified", "笔记本关机后仍可观看"),
                     ("usb_dependency_removed", "已拔除 USB 网络依赖"),
                     ("jetson_independent_power", "Jetson 独立供电")):
        v = declared.get(key)
        a3.append(Check(f"A3.{key}",
                        verdict.PASS if v is True else verdict.NOT_EVALUABLE,
                        exp, v, evidence=ev_paths,
                        notes=[] if v is True else ["未提供该项确认"]))
    rr = declared.get("restart_recover_s")
    a3.append(verdict.threshold_gate(
        "A3.restart_recover", rr, contract.gate("restart_recover_s", 120.0),
        mode="le", evidence=ev_paths, expected_text="受控重启后 <= 120 s 可看"))
    a3.append(verdict.threshold_gate(
        "A3.always_on_minutes", declared.get("always_on_minutes"),
        contract.gate("always_on_minutes", 30), mode="ge", evidence=ev_paths,
        expected_text="常开观看 >= 30 分钟"))
    rep.add(_aggregate(a3, A3, contract, ev_paths))

    # ---------------- A4 恢复 ----------------
    a4: List[Check] = []
    inc = p50.incidents_from_events(ev)
    req = contract.gate("disconnect_injections", 3)
    a4.append(verdict.threshold_gate(
        "A4.injections", inc["incident_count"], req, mode="ge",
        evidence=[str(ev.root / contract.log_files.get("stream_events", ""))],
        expected_text=f"断流次数 >= {req}",
        numerator=inc["incident_count"], denominator=req))
    a4.append(Check(
        "A4.all_recovered",
        verdict.PASS if inc["unrecovered_count"] == 0 else verdict.FAIL,
        "所有断流均恢复", inc["unrecovered_count"],
        numerator=inc["unrecovered_count"], denominator=max(1, inc["incident_count"]),
        evidence=[str(ev.root / contract.log_files.get("stream_events", ""))],
        notes=([f"{inc['unrecovered_count']} 次未恢复"]
               if inc["unrecovered_count"] else [])))
    dts = inc["downtime_s"]
    if dts:
        a4.append(verdict.threshold_gate(
            "A4.recover_within", max(dts), contract.gate("recover_within_s", 30.0),
            mode="le", evidence=[str(ev.root / contract.log_files.get("stream_events", ""))],
            expected_text="恢复 <= 30 s", numerator=len(dts)))
    else:
        a4.append(Check("A4.recover_within", verdict.NOT_EVALUABLE,
                        "恢复 <= 30 s", None, evidence=ev_paths,
                        notes=["无恢复时长数据"]))
    # 离线标记 ≤5 秒：since_last_frame_mono 即断流到标记的时长
    marks = [i.get("since_last_frame_mono") for i in inc["incidents"]
             if i.get("since_last_frame_mono") is not None]
    if marks:
        a4.append(verdict.threshold_gate(
            "A4.offline_mark_within", max(marks),
            contract.gate("offline_mark_within_s", 5.0), mode="le",
            evidence=[str(ev.root / contract.log_files.get("stream_events", ""))],
            expected_text="离线标记 <= 5 s", numerator=len(marks)))
    else:
        a4.append(Check("A4.offline_mark_within", verdict.NOT_EVALUABLE,
                        "离线标记 <= 5 s", None, evidence=ev_paths,
                        notes=["无 since_last_frame_mono 数据"]))
    ai = p50.ai_state_changes(ev)
    if ai["change_count"] == 0:
        a4.append(Check("A4.ai_offline_video_ok", verdict.NOT_RUN,
                        "停止 AI 后视频仍可看且界面标 AI 离线", None,
                        evidence=ev_paths, notes=["未执行 AI 停止测试"]))
    else:
        v = declared.get("video_ok_during_ai_offline")
        a4.append(Check(
            "A4.ai_offline_video_ok",
            verdict.PASS if v is True else verdict.NOT_EVALUABLE,
            "停止 AI 后视频仍可看且界面标 AI 离线",
            {"ai_changes": ai["change_count"], "video_ok": v},
            evidence=ev_paths,
            notes=[] if v is True else ["未确认 AI 离线期间视频可看"]))
    if inc["unknown_events"]:
        a4.append(Check("A4.unknown_events", verdict.NOT_EVALUABLE,
                        "事件名均在契约已知列表内", inc["unknown_events"],
                        evidence=ev_paths,
                        notes=[f"出现未识别事件：{', '.join(inc['unknown_events'])}"]))
    rep.add(_aggregate(a4, A4, contract, ev_paths))

    # ---------------- A5 权限 ----------------
    a5: List[Check] = []
    if authz_report is None:
        a5.append(Check("A5.negative_suite", verdict.NOT_RUN,
                        "N1–N10 负测全部执行", None, evidence=[],
                        notes=["未提供权限负测结果"]))
    else:
        failed = [c.check_id for c in authz_report.checks
                  if c.status in (verdict.FAIL, verdict.INVALID)]
        a5.append(Check(
            "A5.negative_suite",
            verdict.PASS if not failed else verdict.FAIL,
            "N1–N10 负测无失败项", failed or "all passed",
            numerator=sum(1 for c in authz_report.checks
                          if c.status == verdict.PASS),
            denominator=len(authz_report.checks),
            evidence=["authz_report"],
            notes=[] if not failed else [f"失败项：{', '.join(failed)}"]))
        if authz_report.meta.get("simulated"):
            a5.append(Check(
                "A5.real_environment", verdict.NOT_EVALUABLE,
                "权限负测在真实部署上执行", "simulated",
                evidence=["authz_report"],
                notes=["负测仅在模拟环境执行，不得计为实机通过"]))
    leaks = p50.scan_evidence_for_leaks(ev)
    a5.append(Check(
        "A5.credential_leak",
        verdict.PASS if leaks["total_leaks"] == 0 else verdict.FAIL,
        "日志中无口令/token/userinfo", leaks["total_leaks"],
        numerator=leaks["total_leaks"], denominator=len(leaks["by_file"]),
        evidence=ev_paths,
        notes=[] if leaks["total_leaks"] == 0 else ["日志中出现凭据"]))
    a5.append(Check("A5.public_ports", verdict.NOT_EVALUABLE,
                    "无 554/8080/8081/8443 裸开", None, evidence=[],
                    notes=["须在真实部署上从外部探测，工具无法验证"]))
    rep.add(_aggregate(a5, A5, contract, ev_paths))

    # ---------------- A6 持续运行 ----------------
    a6: List[Check] = []
    ha = p50.health_availability(ev)
    a6.append(verdict.threshold_gate(
        "A6.availability", ha["availability_pct"],
        contract.gate("availability_pct", 99.5), mode="ge",
        evidence=[ha["evidence"]],
        expected_text="可观看时间 >= 99.5%",
        numerator=ha["online_count"], denominator=ha["sample_count"]))
    a6.append(verdict.threshold_gate(
        "A6.max_outage", ha["max_outage_s"],
        contract.gate("max_single_outage_s", 60.0), mode="le",
        evidence=[ha["evidence"]], expected_text="单次不可用 <= 60 s"))
    a6.append(verdict.threshold_gate(
        "A6.probe_interval", ha["max_probe_interval_s"],
        contract.gate("probe_interval_max_s", 10.0), mode="le",
        evidence=[ha["evidence"]], expected_text="探针间隔 <= 10 s",
        numerator=ha["sample_count"]))
    a6.append(verdict.threshold_gate(
        "A6.run_hours", declared.get("run_hours"),
        contract.gate("soak_hours", 24), mode="ge", evidence=ev_paths,
        expected_text="连续运行 >= 24 小时"))
    a6.append(Check(
        "A6.seq_stall",
        verdict.PASS if ha["seq_stall_count"] == 0 else verdict.FAIL,
        "online 采样必须伴随 frame_seq 严格递增", ha["seq_stall_count"],
        numerator=ha["seq_stall_count"], denominator=max(1, ha["sample_count"]),
        evidence=[ha["evidence"]],
        notes=(["存在 stream_state=online 但 frame_seq 未递增的采样"]
               if ha["seq_stall_count"] else [])))
    for key, exp in (("no_oom", "无 OOM"), ("no_disk_full", "无磁盘写满"),
                     ("no_manual_restart", "无人工重启")):
        v = declared.get(key)
        a6.append(Check(f"A6.{key}",
                        verdict.PASS if v is True else verdict.NOT_EVALUABLE,
                        exp, v, evidence=ev_paths,
                        notes=[] if v is True else ["未提供该项确认"]))
    rep.add(_aggregate(a6, A6, contract, ev_paths))

    # ---------------- A7 AI 与录像 ----------------
    a7: List[Check] = []
    a7.append(Check(
        "A7.fps_columns",
        verdict.PASS if all((fps.get(k) or {}).get("n", 0) > 0
                            for k in ("source_fps", "process_fps", "web_fps"))
        else verdict.NOT_EVALUABLE,
        "相机输入 / AI 处理 / 网页播放 FPS 三列分列",
        {k: (fps.get(k) or {}).get("n") for k in
         ("source_fps", "process_fps", "web_fps")},
        evidence=[ha["evidence"]],
        notes=["三列必须分列，不得用相机 25 FPS 证明 30 FPS"]))
    if p48_report is None:
        a7.append(Check("A7.frozen_30fps", verdict.NOT_RUN,
                        "冻结 30 FPS 回放沿用 4.8 七项标准并独立报告", None,
                        evidence=[], notes=["未提供 Phase 4.8 复算结果"]))
    else:
        failed = [c.check_id for c in p48_report.checks
                  if c.status in (verdict.FAIL, verdict.INVALID)]
        a7.append(Check(
            "A7.frozen_30fps",
            verdict.PASS if not failed else verdict.FAIL,
            "冻结 30 FPS 回放七项标准", failed or "all passed",
            numerator=sum(1 for c in p48_report.checks
                          if c.status == verdict.PASS),
            denominator=len(p48_report.checks),
            evidence=["p48_report"],
            notes=[] if not failed else [f"失败项：{', '.join(failed)}"]))
    rec = declared.get("recording")
    if not rec or not rec.get("enabled"):
        a7.append(Check("A7.recording", verdict.NOT_RUN,
                        "录像启用时实测录制、授权回放、配额与低空间", None,
                        evidence=ev_paths, notes=["录像未启用或未提供证据"]))
    else:
        for key, exp in (("record_verified", "录制已实测"),
                         ("auth_playback_verified", "授权回放已实测"),
                         ("quota_verified", "配额已实测"),
                         ("low_space_verified", "低空间行为已实测")):
            v = rec.get(key)
            a7.append(Check(f"A7.recording.{key}",
                            verdict.PASS if v is True else verdict.NOT_EVALUABLE,
                            exp, v, evidence=ev_paths,
                            notes=[] if v is True else ["未提供该项确认"]))
    rep.add(_aggregate(a7, A7, contract, ev_paths))
    return rep


def to_acceptance_json(rep: Report, contract: Contract) -> Dict[str, Any]:
    """按 INTERFACE §5.1 输出机器可读 acceptance.json。"""
    allowed = set(contract.allowed_statuses or
                  ["PASS", "FAIL", "NOT_RUN", "BLOCKED", "INTERRUPTED"])
    checks = []
    counts = {"pass": 0, "fail": 0, "not_run": 0, "blocked": 0, "interrupted": 0}
    for c in rep.checks:
        st = _status_for(c.status, contract)
        if st not in allowed:
            st = "NOT_RUN"
        key = st.lower()
        if key in counts:
            counts[key] += 1
        checks.append({
            "id": c.check_id,
            "title": TITLES.get(c.check_id, c.check_id),
            "status": st,
            "raw_status": c.status,
            "expected": c.expected,
            "observed": c.observed,
            "numerator": c.numerator,
            "denominator": c.denominator,
            "evidence": list(c.evidence),
            "notes": list(c.notes),
        })
    return {
        "run_id": rep.run_id,
        "tool_version": rep.meta.get("tool_version", "1.1.0-r1"),
        "interface_version": rep.meta.get("interface_version"),
        "environment": rep.meta.get("environment", {}),
        "evidence_root": rep.meta.get("evidence_root"),
        "checks": checks,
        "summary": counts,
        "_warning": ("合成/模拟结果不得计为实机通过"
                     if (rep.meta.get("environment") or {}).get("kind") == "synthetic"
                     else None),
    }
