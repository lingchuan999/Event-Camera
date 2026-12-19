"""接口契约加载与字段映射。

契约来源：MiniMax 发布的 `INTERFACE.md`（`interface_version = 1`）。
机器可读版本在 `contract/interface_contract.json`。

字段名全部来自 JSON，代码不硬编码，因此接口变更时只需改契约文件。
破坏性变更必须递增 `interface_version` 并在 flash/ 放 `INTERFACE-CHANGE.md`。

用法：
    from evtest.contract import load_contract
    c = load_contract()
    c = load_contract("/path/to/other.json")   # 参数化覆盖
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "contract" / "interface_contract.json"

#: 契约状态
CONFIRMED = "CONFIRMED"        # 已与 INTERFACE.md 逐项对齐
PROVISIONAL = "PROVISIONAL"    # 尚未发布或未对齐，仅为约定


@dataclass
class Contract:
    """接口契约。"""

    raw: Dict[str, Any]
    path: Optional[str] = None

    # ---- 通用 ----
    @property
    def version(self) -> str:
        return str(self.raw.get("contract_version", "unknown"))

    @property
    def interface_version(self) -> Optional[int]:
        v = self.raw.get("interface_version")
        return int(v) if v is not None else None

    @property
    def status(self) -> str:
        return str(self.raw.get("contract_status", PROVISIONAL))

    @property
    def source(self) -> str:
        return str(self.raw.get("source_document", ""))

    @property
    def confirmed(self) -> bool:
        return self.status == CONFIRMED

    # ---- 时间与时钟 ----
    @property
    def time_unit(self) -> str:
        return str(self.raw.get("time", {}).get("unit", "s"))

    @property
    def clock(self) -> str:
        return str(self.raw.get("time", {}).get("clock", "monotonic"))

    @property
    def ts_field(self) -> str:
        return str(self.raw.get("time", {}).get("frame_ts_field", "ts_mono"))

    @property
    def to_ms(self) -> float:
        """契约时间单位 → 毫秒 的换算系数。"""
        return float(self.raw.get("time", {}).get("to_ms", 1000.0))

    # ---- 帧记录 ----
    @property
    def frame_fields(self) -> Dict[str, str]:
        return dict(self.raw.get("frame_record", {}).get("fields", {}))

    def frame_field(self, logical: str, default: Optional[str] = None) -> Optional[str]:
        return self.frame_fields.get(logical, default)

    @property
    def source_states(self) -> List[str]:
        return list(self.raw.get("frame_record", {}).get("source_states", []))

    @property
    def ai_states(self) -> List[str]:
        return list(self.raw.get("frame_record", {}).get("ai_states", []))

    # ---- 事件 ----
    @property
    def event_fields(self) -> Dict[str, str]:
        return dict(self.raw.get("event_record", {}).get("fields", {}))

    @property
    def event_kinds(self) -> Dict[str, List[str]]:
        return dict(self.raw.get("event_record", {}).get("kinds", {}))

    def kinds_for(self, logical: str) -> List[str]:
        return list(self.event_kinds.get(logical, []))

    @property
    def known_events(self) -> List[str]:
        return list(self.raw.get("event_record", {}).get("known_events", []))

    # ---- 客户端会话 ----
    @property
    def client_session_fields(self) -> Dict[str, str]:
        return dict(self.raw.get("client_session_record", {}).get("fields", {}))

    @property
    def client_session_events(self) -> List[str]:
        return list(self.raw.get("client_session_record", {}).get("events", []))

    @property
    def transports(self) -> List[str]:
        return list(self.raw.get("client_session_record", {}).get("transports", []))

    @property
    def client_kinds(self) -> List[str]:
        return list(self.raw.get("client_session_record", {}).get("client_kinds", []))

    # ---- 健康快照 ----
    @property
    def health_fields(self) -> Dict[str, str]:
        return dict(self.raw.get("health_record", {}).get("fields", {}))

    @property
    def availability_rule(self) -> str:
        return str(self.raw.get("health_record", {}).get("availability_rule", ""))

    # ---- 端点 ----
    @property
    def endpoints(self) -> Dict[str, str]:
        return dict(self.raw.get("endpoints", {}))

    def endpoint(self, name: str, default: str = "") -> str:
        return self.endpoints.get(name, default)

    @property
    def base_path(self) -> str:
        return self.endpoint("base", "/api/v1")

    @property
    def device_id_field(self) -> str:
        return str(self.raw.get("device_id_field", "device_id"))

    @property
    def device_id_pattern(self) -> str:
        return str(self.raw.get("device_id_pattern", ""))

    # ---- 权限 ----
    @property
    def roles(self) -> List[str]:
        return list(self.raw.get("auth", {}).get("roles", []))

    @property
    def public_paths(self) -> List[str]:
        return list(self.raw.get("auth", {}).get("public_paths", []))

    @property
    def protected_paths(self) -> List[str]:
        return list(self.raw.get("auth", {}).get("protected_paths", []))

    @property
    def admin_only_paths(self) -> List[str]:
        return list(self.raw.get("auth", {}).get("admin_only_paths", []))

    @property
    def revoke_stop_within_s(self) -> float:
        return float(self.raw.get("auth", {}).get("revoke_stop_within_s", 60.0))

    @property
    def url_token_forbidden(self) -> bool:
        return bool(self.raw.get("auth", {}).get("url_token_forbidden", True))

    @property
    def forbidden_public_ports(self) -> List[int]:
        return [int(p) for p in self.raw.get("forbidden_public_ports", [])]

    # ---- 门控 ----
    @property
    def gates(self) -> Dict[str, Any]:
        return dict(self.raw.get("gates", {}))

    def gate(self, name: str, default: Any = None) -> Any:
        return self.gates.get(name, default)

    # ---- 验收输出 ----
    @property
    def allowed_statuses(self) -> List[str]:
        return list(self.raw.get("acceptance_output", {}).get("allowed_statuses", []))

    @property
    def required_check_ids(self) -> List[str]:
        return list(self.raw.get("acceptance_output", {}).get("required_check_ids", []))

    @property
    def status_mapping(self) -> Dict[str, str]:
        return dict(self.raw.get("acceptance_output", {}).get("status_mapping", {}))

    @property
    def negative_cases(self) -> Dict[str, Any]:
        return dict(self.raw.get("negative_cases", {}))

    @property
    def log_files(self) -> Dict[str, str]:
        return dict(self.raw.get("log_files", {}))

    @property
    def redaction_marker(self) -> str:
        return str(self.raw.get("redaction", {}).get("marker", "***"))

    # ---- 自检 ----
    def missing_frame_fields(self) -> List[str]:
        required = self.raw.get("frame_record", {}).get("required", ["ts", "seq"])
        return [r for r in required if r not in self.frame_fields]

    def validate(self) -> List[str]:
        """返回契约自身的问题列表。空列表表示自洽。"""
        problems: List[str] = []
        if not self.confirmed:
            problems.append("contract_status 不是 CONFIRMED")
        if self.interface_version is None:
            problems.append("缺少 interface_version")
        if self.missing_frame_fields():
            problems.append(f"frame_record 缺必需字段: {self.missing_frame_fields()}")
        if not self.roles:
            problems.append("auth.roles 为空")
        if not self.protected_paths:
            problems.append("auth.protected_paths 为空")
        if not self.allowed_statuses:
            problems.append("acceptance_output.allowed_statuses 为空")
        for cid in self.required_check_ids:
            if not cid.startswith("A"):
                problems.append(f"必测项 id 异常: {cid}")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.raw)


def load_contract(path: Optional[str] = None) -> Contract:
    """加载契约 JSON。文件不存在时抛 FileNotFoundError，不静默降级。"""
    p = Path(path) if path else DEFAULT_CONTRACT_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"契约文件不存在: {p}；请先由 MiniMax 发布 INTERFACE.md 并生成契约 JSON")
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return Contract(raw=raw, path=str(p))


def contract_summary(c: Contract) -> Dict[str, Any]:
    """给报告用的契约摘要。"""
    return {
        "contract_version": c.version,
        "interface_version": c.interface_version,
        "contract_status": c.status,
        "source_document": c.source,
        "path": c.path,
        "time_unit": c.time_unit,
        "clock": c.clock,
        "frame_ts_field": c.ts_field,
        "to_ms": c.to_ms,
        "device_id_field": c.device_id_field,
        "roles": c.roles,
        "protected_paths": c.protected_paths,
        "admin_only_paths": c.admin_only_paths,
        "required_check_ids": c.required_check_ids,
        "allowed_statuses": c.allowed_statuses,
        "missing_frame_fields": c.missing_frame_fields(),
        "problems": c.validate(),
    }
