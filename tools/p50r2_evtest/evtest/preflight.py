"""Phase 5.0-R2 一键交接预检（handoff preflight）。

职责（DeepSeek-Flash-R2 D3 额外任务二）：
  1. 核验契约哈希（contract 文件 → interface_r2.sha256，以及可选 INTERFACE-R2.md）；
  2. 核验五类所需证据：运行清单、终端登记、网络证明、客户端会话、
     选用离线路径时的逐帧导入；核对版本（schema_revision）与时钟实例；
  3. 执行主入口（acceptance / judge_a2）、独立复算器，并做差异检查；
  4. 区分「软件自测成功」与「正式 A2 通过」；
  5. 打印实际状态、退出码定义、失败定位，以及 MiniMax 可直接执行的命令。

退出码：
  0  = 软件预检通过 且 正式 A2 == PASS（实机证据齐全且全部达标）
  10 = 软件预检通过，但正式 A2 非 PASS（模拟样例/证据不足/未达阈值 —— 正常情况）
  20 = 契约或哈希不一致
  21 = 必需证据缺失 / 无法解析 / 版本不一致
  22 = 主算法与独立复算结论或数值差异超限
  1  = 内部异常

只读证据目录；只写 `--out` 目录。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapters import acceptance
from .contract import DEFAULT_CONTRACT_PATH, load_contract

EXIT_OK_FORMAL_PASS = 0
EXIT_SOFTWARE_OK_NOT_FORMAL = 10
EXIT_CONTRACT_MISMATCH = 20
EXIT_EVIDENCE_MISSING = 21
EXIT_DIFF_MISMATCH = 22
EXIT_FILE_INTEGRITY = 23
EXIT_INTERNAL_ERROR = 1

EXIT_CODES = {
    0: "software preflight OK and formal A2 == PASS",
    10: "software preflight OK, formal A2 != PASS (simulated / insufficient evidence / threshold)",
    20: "contract or hash mismatch",
    21: "required evidence / input seal missing, unparseable or schema mismatch",
    22: "main vs independent recompute disagreement",
    23: "input file / batch integrity mismatch (seal hash, digest, counts or batch structure)",
    1: "internal error",
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_interface(contract_path: Path, explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    # 契约通常位于 <flash>/p50r2/contract/，INTERFACE 在 H/p50r2-m4/
    par = contract_path.resolve().parents
    cands = [
        par[3] / "p50r2-m4" / "INTERFACE-R2.md",
        par[2] / "p50r2-m4" / "INTERFACE-R2.md",
        par[2] / "INTERFACE-R2.md",
        par[1] / "INTERFACE-R2.md",
        par[0] / "INTERFACE-R2.md",
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


_LEGACY_IGNORED_OUTPUTS = {
    "preflight.json", "preflight.md", "diff.json", "independent_result.json",
    "main_a2.json", "a2_result.json", "rehearsal_summary.json", "SHA256SUMS",
}


def _safe_rel(path: str) -> bool:
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        return False
    parts = Path(path).parts
    return all(p not in ("", ".", "..") for p in parts)


def check_input_files(evidence_root: str,
                      manifest: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verify the sealed input file manifest (R3) or legacy R2 SHA256SUMS.

    New batches carry `input_manifest.json` covering only original inputs. Legacy R2
    `SHA256SUMS` mixes inputs and generated outputs; for compatibility only its raw
    input entries (run_manifest.json and logs/*) are required to exist and match, so
    a fresh copy can be re-evaluated without pre-existing report output files.
    """
    from . import a2_ingest
    d = Path(evidence_root)
    probs: List[Dict[str, Any]] = []
    needed = ["run_manifest.json", "logs/client_sessions.jsonl",
              "logs/test_registry.jsonl", "logs/test_network_evidence.jsonl"]
    lp = {}
    if manifest is not None:
        lp = dict(manifest.latency_path or {})
        if "same_screen_import" in lp.values():
            needed.append("logs/test_e2e_import.jsonl")
    info: Dict[str, Any] = {
        "root": str(d.resolve()), "manifest": None, "verified": False,
        "files_checked": 0, "ignored_output_entries": 0, "problems": probs,
    }
    new_manifest = d / "input_manifest.json"
    legacy = d / "SHA256SUMS"

    def verify(rel: str, expected: str, label: str):
        fp = d / rel
        if not fp.is_file():
            probs.append({"code": "input_file_missing", "file": rel,
                          "manifest": label})
            return False
        got = _sha256_file(fp)
        if got != expected.lower():
            probs.append({"code": "input_file_mismatch", "file": rel,
                          "expected": expected.lower(), "actual": got,
                          "manifest": label})
            return False
        return True

    if new_manifest.is_file():
        label = "input_manifest.json"
        info["manifest"] = label
        try:
            raw = json.loads(new_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            probs.append({"code": "input_manifest_unparseable",
                          "file": label, "detail": str(exc)})
            return info, probs
        files = raw.get("files") if isinstance(raw, dict) else None
        if not isinstance(files, list) or not files:
            probs.append({"code": "input_manifest_unparseable",
                          "file": label, "detail": "missing non-empty files list"})
            return info, probs
        entries: Dict[str, str] = {}
        for item in files:
            if not isinstance(item, dict):
                probs.append({"code": "input_manifest_unparseable",
                              "file": label, "detail": "file entry is not an object"})
                continue
            rel = item.get("path")
            sha = item.get("sha256")
            if not _safe_rel(rel) or not isinstance(sha, str) or \
                    len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha):
                probs.append({"code": "input_manifest_unparseable", "file": str(rel),
                              "detail": "bad path or sha256"})
                continue
            if rel in entries:
                probs.append({"code": "input_manifest_unparseable", "file": rel,
                              "detail": "duplicate path in manifest"})
                continue
            entries[rel] = sha.lower()
        info["files_checked"] = len(entries)
        for rel, sha in entries.items():
            verify(rel, sha, label)
        for rel in needed:
            if rel not in entries:
                probs.append({"code": "input_manifest_incomplete", "file": rel,
                              "manifest": label})
        logs_dir = d / "logs"
        if logs_dir.is_dir():
            for fp in sorted(logs_dir.iterdir()):
                if fp.is_file() and fp.suffix in (".jsonl", ".json"):
                    rel = f"logs/{fp.name}"
                    if rel not in entries:
                        probs.append({"code": "input_file_unlisted", "file": rel,
                                      "manifest": label})
    elif legacy.is_file():
        label = "SHA256SUMS(legacy)"
        info["manifest"] = label
        entries = {}
        for line in legacy.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                probs.append({"code": "input_manifest_unparseable",
                              "file": label, "detail": line[:80]})
                continue
            sha, rel = parts[0].lower(), parts[1].lstrip("*").strip()
            if rel.startswith("./"):
                rel = rel[2:]
            if rel == "run_manifest.json" or rel.startswith("logs/"):
                entries[rel] = sha
            else:
                info["ignored_output_entries"] += 1
        if not entries:
            probs.append({"code": "input_manifest_unverifiable", "file": label})
        info["files_checked"] = len(entries)
        for rel, sha in entries.items():
            verify(rel, sha, label)
        for rel in needed:
            if rel not in entries:
                probs.append({"code": "input_manifest_incomplete", "file": rel,
                              "manifest": label})
    else:
        probs.append({"code": "input_manifest_missing",
                      "file": "input_manifest.json"})
    info["verified"] = not probs
    return info, probs


def run_preflight(
    evidence_root: str,
    out_dir: str,
    *,
    contract_path: Optional[str] = None,
    declared_path: Optional[str] = None,
    environment_kind: str = "simulated",
    interface_path: Optional[str] = None,
    run_id: str = "preflight",
) -> Dict[str, Any]:
    from . import a2_ingest, independent

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cpath = Path(contract_path) if contract_path else DEFAULT_CONTRACT_PATH
    contract = load_contract(str(cpath))
    raw = contract.raw or {}

    result: Dict[str, Any] = {
        "tool": "evtest.preflight",
        "version": "1.0.0-r2",
        "evidence_root": str(Path(evidence_root).resolve()),
        "out_dir": str(out.resolve()),
        "credentials": {"contract_path": str(cpath)},
    }

    problems: List[Dict[str, Any]] = []
    contract_info: Dict[str, Any] = {
        "path": str(cpath),
        "sha256": _sha256_file(cpath) if cpath.is_file() else None,
    }
    r2 = raw.get("interface_r2") or {}
    expected_sha = r2.get("sha256")
    interface_file = _find_interface(cpath, interface_path)
    if interface_file is not None:
        got = _sha256_file(interface_file)
        contract_info["interface_r2"] = {
            "path": str(interface_file), "sha256": got,
            "expected": expected_sha, "match": (got == expected_sha)}
        if expected_sha and got != expected_sha:
            problems.append({"code": "contract_sha_mismatch",
                             "expected": expected_sha, "actual": got})
    else:
        contract_info["interface_r2"] = {
            "path": None, "expected": expected_sha,
            "match": None,
            "note": "未找到 INTERFACE-R2.md 实体文件；仅校验 contract 内 expected 值存在性"}
        if not expected_sha:
            problems.append({"code": "contract_expected_sha_missing"})
    contract_ok = (not problems) and bool(expected_sha)
    result["contract_info"] = contract_info

    # ---------- 证据装载 ----------
    declared: Dict[str, Any] = {}
    if declared_path and Path(declared_path).is_file():
        try:
            declared = json.loads(Path(declared_path).read_text(encoding="utf-8"))
        except Exception as e:
            problems.append({"code": "declared_unparseable", "detail": str(e)})
    bundle = a2_ingest.load_bundle(str(evidence_root), contract.log_files)
    manifest = bundle.manifest
    if manifest is None and declared:
        if all(declared.get(k) for k in ("run_id", "candidate_sha", "scenario",
                                         "gateway_clock_id", "terminals")):
            manifest = a2_ingest.manifest_from_obj(declared, file="<declared>")
    result["manifest"] = ({
        "run_id": manifest.run_id, "candidate_sha": manifest.candidate_sha,
        "scenario": manifest.scenario, "gateway_clock_id": manifest.gateway_clock_id,
        "terminals": list(manifest.terminals),
        "latency_path": dict(manifest.latency_path),
        "source": manifest.file,
    } if manifest else None)

    # 封存文件清单：新批次 input_manifest.json；兼容旧 R2 SHA256SUMS（忽略产物条目）
    files_info, files_probs = check_input_files(evidence_root, manifest)
    result["file_integrity"] = files_info
    problems.extend(files_probs)

    # 五类证据
    chosen_paths = set((manifest.latency_path if manifest else {}).values())
    needs_import = "same_screen_import" in chosen_paths
    classes = {
        "run_manifest": {"required": True,
                         "present": manifest is not None,
                         "rows": 1 if manifest is not None else 0,
                         "file": bundle.files.get("run_manifest") or
                                 ("<declared>" if manifest else None)},
        "terminal_registry": {"required": True,
                              "present": len(bundle.registry) > 0,
                              "rows": len(bundle.registry),
                              "file": bundle.files.get("registry")},
        "network_evidence": {"required": True,
                             "present": len(bundle.network_evidence) > 0,
                             "rows": len(bundle.network_evidence),
                             "file": bundle.files.get("network_evidence")},
        "client_sessions": {"required": True,
                            "present": len(bundle.records) > 0,
                            "rows": len(bundle.records),
                            "file": bundle.files.get("client_sessions")},
        "offline_import": {"required": needs_import,
                           "present": len(bundle.imports) > 0,
                           "rows": len(bundle.imports),
                           "file": bundle.files.get("e2e_import"),
                           "required_by": ("latency_path contains same_screen_import"
                                           if needs_import else "not selected")},
    }
    result["evidence_classes"] = classes
    for name, info in classes.items():
        if info["required"] and not info["present"]:
            problems.append({"code": "required_evidence_missing",
                             "class": name, "file": info.get("file")})
    if bundle.errors:
        problems.append({"code": "evidence_parse_errors",
                         "count": len(bundle.errors),
                         "examples": bundle.errors[:5]})

    # 版本与时钟
    schema_counts: Dict[str, int] = {}
    for r in bundle.records:
        key = r.schema_revision or "<missing>"
        schema_counts[key] = schema_counts.get(key, 0) + 1
    clocks: Dict[str, set] = {}
    for r in bundle.records:
        if r.terminal_id and r.gateway_clock_id:
            clocks.setdefault(r.terminal_id, set()).add(r.gateway_clock_id)
    mixed_clocks = {k: sorted(v) for k, v in clocks.items() if len(v) > 1}
    version_info = {
        "expected_schema_revision": contract.raw.get("interface_r2", {}).get(
            "schema_revision", "p50r2"),
        "record_schema_counts": schema_counts,
        "mixed_gateway_clock_ids": mixed_clocks,
        "legacy_records": sum(v for k, v in schema_counts.items()
                              if k != contract.raw.get("interface_r2", {}).get(
                                  "schema_revision", "p50r2")),
    }
    result["version_and_clock"] = version_info
    if version_info["legacy_records"] > 0:
        problems.append({"code": "legacy_schema_records",
                         "count": version_info["legacy_records"]})
    if mixed_clocks:
        problems.append({"code": "mixed_gateway_clock_id", "detail": mixed_clocks})

    evidence_ok = not any(p["code"] in (
        "required_evidence_missing", "evidence_parse_errors",
        "legacy_schema_records", "mixed_gateway_clock_id",
        "declared_unparseable") for p in problems)

    # ---------- 主入口 ----------
    env = {"kind": "real" if environment_kind == "real" else "synthetic",
           "note": ("实机声明" if environment_kind == "real"
                    else "模拟/合成证据：正式 A2 不得报 PASS")}
    main_report = acceptance.build_acceptance(
        str(evidence_root), contract, run_id=run_id, environment=env,
        declared=declared)
    a2_check = main_report.get("A2_multi_client")
    main_result = {
        "overall": main_report.overall,
        "a2": a2_check.to_dict() if a2_check else None,
    }
    result["main_result"] = main_result

    # ---------- 独立复算 ----------
    ind = independent.recompute(str(evidence_root), contract_path=str(cpath),
                                declared_path=declared_path,
                                environment_kind=environment_kind)
    diff = independent.diff_with_main(ind, main_result["a2"] or {})
    result["independent"] = {
        "algorithm": ind.get("algorithm"),
        "algorithm_verdict": ind.get("algorithm_verdict"),
        "status": ind.get("status"),
        "overlap_duration_s": ind.get("overlap_duration_s"),
        "terminals": ind.get("terminals"),
        "fatal_reasons": ind.get("fatal_reasons"),
        "blocked_reasons": ind.get("blocked_reasons"),
        "latency": {t: {"path": v.get("path"), "n": v.get("n"),
                        "p95": v.get("p95"), "p95_status": v.get("p95_status"),
                        "valid_frame_ids": [x["sf"] for x in v.get("valid", [])],
                        "reasons": v.get("reasons")}
                    for t, v in (ind.get("latency") or {}).items()},
        "inputs": ind.get("inputs"),
        "record_counts": ind.get("record_counts"),
    }
    result["diff"] = diff
    diff_ok = bool(diff.get("ok"))

    # ---------- 导入批次完整性违规（主算法 + 独立复算） ----------
    a2_obs = (a2_check.observed if a2_check else {}) or {}
    main_imp_viol = ((a2_obs.get("import_integrity") or {}).get("violations") or [])
    ind_imp_viol = list(ind.get("integrity_violations") or [])
    all_viol = []
    seen_v = set()
    for v in list(main_imp_viol) + list(ind_imp_viol):
        key = (v.get("terminal_id"), v.get("batch_id"),
               tuple(v.get("codes", [])), tuple(v.get("lines", [])))
        if key in seen_v:
            continue
        seen_v.add(key)
        all_viol.append(v)
    if all_viol:
        problems.append({"code": "evidence_integrity_violation",
                         "count": len(all_viol), "examples": all_viol[:10]})
    integrity_ok = not all_viol
    result["integrity"] = {"ok": integrity_ok, "violations": all_viol}

    # ---------- 退出码与结论 ----------
    formal_status = a2_check.status if a2_check else "NOT_RUN"
    formal_alg = (a2_check.observed or {}).get("algorithm_verdict") if a2_check else None
    files_ok = bool(files_info.get("verified"))
    missing_file_codes = ("input_manifest_missing", "input_file_missing",
                          "input_manifest_incomplete", "input_manifest_unparseable",
                          "input_manifest_unverifiable")
    files_missing = any(p.get("code") in missing_file_codes for p in files_probs)
    files_mismatch = any(p.get("code") in ("input_file_mismatch", "input_file_unlisted")
                         for p in files_probs)
    software_ok = contract_ok and evidence_ok and files_ok and integrity_ok and diff_ok

    if not contract_ok:
        code = EXIT_CONTRACT_MISMATCH
    elif not evidence_ok or files_missing:
        code = EXIT_EVIDENCE_MISSING
    elif files_mismatch or not integrity_ok:
        code = EXIT_FILE_INTEGRITY
    elif not diff_ok:
        code = EXIT_DIFF_MISMATCH
    elif formal_status == "PASS":
        code = EXIT_OK_FORMAL_PASS
    else:
        code = EXIT_SOFTWARE_OK_NOT_FORMAL

    result["summary"] = {
        "contract_ok": contract_ok,
        "evidence_ok": evidence_ok,
        "files_ok": files_ok,
        "integrity_ok": integrity_ok,
        "diff_ok": diff_ok,
        "software_preflight_ok": software_ok,
        "formal_a2_status": formal_status,
        "formal_a2_algorithm_verdict": formal_alg,
        "formal_a2_pass": formal_status == "PASS",
        "exit_code": code,
        "exit_code_meaning": EXIT_CODES.get(code),
        "problems": problems,
    }
    result["exit_codes"] = {str(k): v for k, v in EXIT_CODES.items()}
    result["commands"] = {
        "main_acceptance": (
            f"python3 -B -m evtest acceptance --evidence-root {Path(evidence_root).resolve()} "
            f"--run-id {run_id} --environment {environment_kind} --out {out.resolve()}/main"
            + (f" --declared {declared_path}" if declared_path else "")),
        "independent": (
            f"python3 -B -m evtest independent --evidence-root {Path(evidence_root).resolve()} "
            f"--environment {environment_kind} --out {out.resolve()}/independent"
            + (f" --declared {declared_path}" if declared_path else "")),
        "a2_only": (
            f"python3 -B -m evtest a2 --evidence-root {Path(evidence_root).resolve()} "
            f"--environment {environment_kind}"
            + (f" --declared {declared_path}" if declared_path else "")),
        "preflight": (
            f"python3 -B -m evtest preflight --evidence-root {Path(evidence_root).resolve()} "
            f"--environment {environment_kind} --out {out.resolve()}"
            + (f" --declared {declared_path}" if declared_path else "")),
    }

    # 写产物
    (out / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "independent_result.json").write_text(
        json.dumps(ind, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "diff.json").write_text(
        json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
    if a2_check is not None:
        (out / "main_a2.json").write_text(
            json.dumps(a2_check.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8")
    return result


def render_markdown(result: Dict[str, Any]) -> str:
    s = result["summary"]
    lines = ["# Preflight 报告", "",
             f"- 证据根：`{result['evidence_root']}`",
             f"- 契约：`{result['credentials']['contract_path']}`",
             f"- 软件预检：**{'OK' if s['software_preflight_ok'] else 'NOT OK'}**",
             f"- 正式 A2 状态：**{s['formal_a2_status']}**"
             f"（algorithm_verdict={s['formal_a2_algorithm_verdict']}）",
             f"- 退出码：**{s['exit_code']}**（{s['exit_code_meaning']}）", "",
             "## 证据类别", "",
             "| 类别 | 必需 | 存在 | 行数 | 文件 |", "|---|---|---|---|---|"]
    for k, v in result["evidence_classes"].items():
        lines.append(f"| {k} | {v['required']} | {v['present']} | {v['rows']} | {v.get('file') or '—'} |")
    fi = result.get("file_integrity") or {}
    lines += ["", "## 封存文件清单", "",
              f"- 清单：`{fi.get('manifest')}`，已核验输入 {fi.get('files_checked', 0)} 个，"
              f"忽略旧清单产物条目 {fi.get('ignored_output_entries', 0)} 个，"
              f"结果：**{'通过' if fi.get('verified') else '未通过'}**"]
    for p in (fi.get("problems") or [])[:10]:
        lines.append(f"- `{p.get('code')}` {p.get('file')} {p.get('expected', '')}".rstrip())
    lines += ["", "## 版本与时钟", ""]
    vc = result["version_and_clock"]
    lines.append(f"- schema 计数：{vc['record_schema_counts']}")
    lines.append(f"- 混合 gateway_clock_id：{vc['mixed_gateway_clock_ids'] or '无'}")
    lines += ["", "## 主算法 vs 独立复算", ""]
    diff = result["diff"]
    lines.append(f"- 差异检查：**{'一致' if diff['ok'] else '不一致'}**")
    lines += ["", "| 项 | 独立 | 主 | 结果 |", "|---|---|---|---|"]
    for it in diff["items"]:
        lines.append(f"| {it['item']} | {it['independent']} | {it['main']} | {'OK' if it['ok'] else 'DIFF'} |")
    lines += ["", "## 问题定位", ""]
    if s["problems"]:
        for p in s["problems"]:
            lines.append(f"- `{p.get('code')}` {json.dumps(p, ensure_ascii=False)}")
    else:
        lines.append("- 无")
    lines += ["", "## 可直接执行的命令", ""]
    for k, v in result["commands"].items():
        lines.append(f"- {k}: `{v}`")
    lines += ["", "## 退出码定义", ""]
    for k, v in result["exit_codes"].items():
        lines.append(f"- `{k}`: {v}")
    return "\n".join(lines) + "\n"
