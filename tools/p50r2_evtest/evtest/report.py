"""JSON 与 Markdown 导出。

导出内容保留原始计数、分母和证据位置，便于第三方复核。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import verdict
from .verdict import Check, Report

STATUS_ICON = {
    verdict.PASS: "PASS",
    verdict.FAIL: "FAIL",
    verdict.INTERRUPTED: "INTERRUPTED",
    verdict.NOT_RUN: "NOT_RUN",
    verdict.BLOCKED: "BLOCKED",
    verdict.NOT_EVALUABLE: "NOT_EVALUABLE",
    verdict.INVALID: "INVALID",
}


def report_to_dict(rep: Report) -> Dict[str, Any]:
    return rep.to_dict()


def write_json(path: str, data: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(p)


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def report_to_markdown(rep: Report, *, title: Optional[str] = None) -> str:
    lines: List[str] = []
    lines.append(f"# {title or rep.run_id}")
    lines.append("")
    lines.append(f"- 整体判定：**{rep.overall}**")
    counts = rep.counts()
    lines.append("- 计数：" + "，".join(
        f"{k}={v}" for k, v in counts.items() if v))
    if rep.meta:
        lines.append("")
        lines.append("## 元信息")
        lines.append("")
        for k, v in rep.meta.items():
            if isinstance(v, (dict, list)) and len(json.dumps(v, ensure_ascii=False)) > 200:
                lines.append(f"- `{k}`：见 JSON（内容较长）")
            else:
                lines.append(f"- `{k}`：{_fmt(v)}")
    lines.append("")
    lines.append("## 逐项判定")
    lines.append("")
    lines.append("| 检查项 | 状态 | 期望 | 实测 | 分子/分母 | 证据 | 备注 |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in rep.checks:
        nd = "—"
        if c.numerator is not None or c.denominator is not None:
            nd = f"{_fmt(c.numerator)}/{_fmt(c.denominator)}"
        ev = "; ".join(c.evidence) if c.evidence else "—"
        notes = "; ".join(c.notes) if c.notes else "—"
        lines.append("| " + " | ".join([
            _md_escape(c.check_id),
            STATUS_ICON.get(c.status, c.status),
            _md_escape(c.expected),
            _md_escape(_fmt(c.observed)),
            _md_escape(nd),
            _md_escape(ev),
            _md_escape(notes),
        ]) + " |")
    lines.append("")
    if rep.overall != verdict.PASS:
        lines.append("> 本次判定不是 PASS。不得据此声称通过。")
        lines.append("")
    return "\n".join(lines)


def write_markdown(path: str, rep: Report, *, title: Optional[str] = None) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report_to_markdown(rep, title=title), encoding="utf-8")
    return str(p)


def export_report(rep: Report, out_dir: str, *, stem: str,
                  title: Optional[str] = None) -> Dict[str, str]:
    """同时导出 JSON 与 Markdown。"""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    j = write_json(str(base / f"{stem}.json"), rep.to_dict())
    m = write_markdown(str(base / f"{stem}.md"), rep, title=title)
    return {"json": j, "markdown": m}


def summarize_dicts(results: Dict[str, Any], *, title: str) -> str:
    """把多运行结果汇总成一份 Markdown。"""
    lines = [f"# {title}", ""]
    lines.append("| 运行 | 整体 | 计数 |")
    lines.append("|---|---|---|")
    for name, r in results.items():
        counts = r.get("counts") or {}
        cs = "，".join(f"{k}={v}" for k, v in counts.items() if v)
        lines.append(f"| {_md_escape(name)} | {r.get('overall')} | {_md_escape(cs)} |")
    lines.append("")
    return "\n".join(lines)
