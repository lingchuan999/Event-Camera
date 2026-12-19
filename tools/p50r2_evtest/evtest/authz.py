"""权限负测（仅对本地 127.0.0.1 模拟网关）。

用例编号对齐 INTERFACE.md §5.3 的 N1–N10：
  N1_anonymous_stream      未登录访问 /api/v1/stream/live     → 401，无帧
  N2_anonymous_snapshot    未登录访问 /api/v1/snapshots/<id>  → 401
  N3_anonymous_recording   未登录访问 /api/v1/recordings/<id> → 401
  N4_viewer_write_config   viewer POST /api/v1/admin/config   → 403，配置未变
  N5_viewer_revoke         viewer 调用撤销接口                 → 403，设备未撤销
  N6_revoked_still_reads   撤销后 60 秒内继续拉流              → 断开，401，无新帧
  N7_direct_backend        非回环直连后端 8080                 → 拒绝
  N8_url_token             ?token= 传凭据                      → 401，日志无凭据
  N9_credential_leak       扫描日志/响应体                     → 无口令/token/userinfo
  N10_public_port          公网端口扫描                        → 无裸开

**所有结果都是模拟环境结果，不得计为产品权限验收通过。**
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from . import verdict
from .mock_server import BASE, MockServer, MockState
from .verdict import Check, Report

#: 匿名负测路径（INTERFACE §5.3 N1–N3）
ANON_STREAM = f"{BASE}/stream/live"
ANON_SNAPSHOT = f"{BASE}/snapshots/snap_1"
ANON_RECORDING = f"{BASE}/recordings/seg_1"
ADMIN_CONFIG = f"{BASE}/admin/config"

DEFAULT_TOKENS = {
    "admin": "tok-admin",
    "viewer": "tok-viewer",
    "phone": "tok-phone",
}
DEFAULT_DEVICES = {
    "admin": "dev_0000000000000001",
    "viewer": "dev_0000000000000002",
    "phone": "dev_0000000000000003",
}


@dataclass
class HttpResult:
    status: int
    body: bytes
    headers: Dict[str, str]
    ok: bool
    error: str = ""

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception:
            return None

    def frame_seq(self) -> Optional[int]:
        v = self.headers.get("X-Frame-Seq")
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None


def _do(method: str, url: str, token: Optional[str] = None,
        body: Optional[Dict] = None, headers: Optional[Dict[str, str]] = None,
        timeout: float = 5.0, use_cookie: bool = False) -> HttpResult:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    if token:
        if use_cookie:
            req.add_header("Cookie", f"ec_session={token}")
        else:
            req.add_header("Authorization", f"Bearer {token}")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return HttpResult(r.status, r.read(), dict(r.headers), True)
    except urllib.error.HTTPError as e:
        return HttpResult(e.code, e.read() if e.fp else b"",
                          dict(e.headers) if e.headers else {}, False,
                          error=f"HTTP {e.code}")
    except Exception as e:
        return HttpResult(0, b"", {}, False, error=str(e))


def http_get(url: str, token: Optional[str] = None, **kw) -> HttpResult:
    return _do("GET", url, token, **kw)


def http_post(url: str, token: Optional[str] = None, body: Optional[Dict] = None,
              **kw) -> HttpResult:
    return _do("POST", url, token, body=body, **kw)


def _mk(cid: str, ok: bool, expected: str, observed: Any,
        evidence: List[str], notes: Optional[List[str]] = None) -> Check:
    return Check(cid, verdict.PASS if ok else verdict.FAIL, expected, observed,
                 evidence=evidence, notes=notes or [])


# --------------------------------------------------------------------------
# N1–N3 未登录
# --------------------------------------------------------------------------

def test_anonymous(base_url: str) -> List[Check]:
    """N1–N3：未登录不得看到画面、分片、截图、录像。"""
    checks = []
    cases = [
        ("N1_anonymous_stream", ANON_STREAM, "401，无帧"),
        ("N2_anonymous_snapshot", ANON_SNAPSHOT, "401"),
        ("N3_anonymous_recording", ANON_RECORDING, "401"),
    ]
    for cid, path, exp in cases:
        r = http_get(base_url + path)
        ok = r.status == 401
        # 额外确认没有帧头（防止 401 却仍带帧）
        no_frame = r.frame_seq() is None
        ok = ok and no_frame
        checks.append(_mk(
            cid, ok, exp,
            {"status": r.status, "frame_seq": r.frame_seq(), "error": r.error},
            [base_url + path],
            [] if ok else ["未登录仍可访问受保护资源" + ("" if no_frame else "，且响应带帧头")]))
    return checks


def test_anonymous_status(base_url: str) -> List[Check]:
    """未登录访问 /api/v1/status 与 /api/v1/alerts 也必须 401。"""
    checks = []
    for path in (f"{BASE}/status", f"{BASE}/alerts"):
        r = http_get(base_url + path)
        ok = r.status == 401
        checks.append(_mk(f"authz.anonymous{path}", ok, "401",
                          {"status": r.status}, [base_url + path],
                          [] if ok else ["未登录可访问受保护接口"]))
    return checks


# --------------------------------------------------------------------------
# N4–N5 只读越权
# --------------------------------------------------------------------------

def test_viewer_write_config(base_url: str, viewer_token: str) -> List[Check]:
    """N4：viewer 写配置必须 403，且配置未变。"""
    before = http_get(base_url + ADMIN_CONFIG, token="tok-admin").json()
    r = http_post(base_url + ADMIN_CONFIG, token=viewer_token,
                  body={"trigger_pct": 0.99})
    after = http_get(base_url + ADMIN_CONFIG, token="tok-admin").json()
    unchanged = (before or {}).get("trigger_pct") == (after or {}).get("trigger_pct")
    ok = r.status == 403 and unchanged
    return [_mk("N4_viewer_write_config", ok, "403，配置未变",
                {"status": r.status, "config_unchanged": unchanged},
                [base_url + ADMIN_CONFIG],
                [] if ok else ["viewer 可修改配置" if r.status != 403
                               else "viewer 写被拒但配置仍被改动"])]


def test_viewer_revoke(base_url: str, viewer_token: str,
                       target_device: str) -> List[Check]:
    """N5：viewer 调用撤销接口必须 403，且设备未被撤销。"""
    path = f"{BASE}/admin/devices/{target_device}/revoke"
    r = http_post(base_url + path, token=viewer_token)
    # 撤销后该设备应仍可访问
    still_ok = http_get(base_url + ANON_STREAM, token=DEFAULT_TOKENS["phone"])
    not_revoked = still_ok.status == 200
    ok = r.status == 403 and not_revoked
    return [_mk("N5_viewer_revoke", ok, "403，设备未撤销",
                {"status": r.status, "device_still_active": not_revoked},
                [base_url + path],
                [] if ok else ["viewer 可撤销设备" if r.status != 403
                               else "viewer 被拒但设备仍被撤销"])]


def test_viewer_read_allowed(base_url: str, viewer_token: str) -> List[Check]:
    """正向对照：viewer 读受保护资源应允许。"""
    checks = []
    for path in (ANON_STREAM, f"{BASE}/status", f"{BASE}/alerts"):
        r = http_get(base_url + path, token=viewer_token)
        ok = r.status == 200
        checks.append(_mk(f"authz.viewer_read{path}", ok, "200",
                          {"status": r.status}, [base_url + path],
                          [] if ok else ["viewer 无法读取本应允许的资源"]))
    return checks


def test_viewer_admin_read_denied(base_url: str, viewer_token: str) -> List[Check]:
    """viewer 读管理接口也必须 403。"""
    checks = []
    for path in (f"{BASE}/admin/devices", f"{BASE}/admin/config"):
        r = http_get(base_url + path, token=viewer_token)
        ok = r.status == 403
        checks.append(_mk(f"authz.viewer_admin{path}", ok, "403",
                          {"status": r.status}, [base_url + path],
                          [] if ok else ["viewer 可读管理接口"]))
    return checks


# --------------------------------------------------------------------------
# N6 撤销
# --------------------------------------------------------------------------

def test_revoked_device(
    base_url: str,
    admin_token: str,
    victim_token: str,
    victim_device: str,
    *,
    stop_within_s: float = 60.0,
    poll_interval_s: float = 0.2,
    max_poll_s: float = 10.0,
) -> List[Check]:
    """N6：撤销后 ≤60 秒停止获取新画面。

    判定依据是「是否还能拿到新帧（X-Frame-Seq 递增）」，不是 HTTP 状态码。
    """
    checks: List[Check] = []

    before = http_get(base_url + ANON_STREAM, token=victim_token)
    checks.append(_mk("N6_revoked.before_revoke", before.status == 200, "200",
                      {"status": before.status}, [base_url + ANON_STREAM],
                      [] if before.status == 200
                      else ["撤销前即不可读，无法验证撤销效果"]))

    revoke_path = f"{BASE}/admin/devices/{victim_device}/revoke"
    rev = http_post(base_url + revoke_path, token=admin_token)
    checks.append(_mk("N6_revoked.revoke_call", rev.status == 204, "204",
                      {"status": rev.status}, [base_url + revoke_path],
                      [] if rev.status == 204 else ["撤销调用失败"]))

    t0 = time.monotonic()
    stopped_at: Optional[float] = None
    last_status = None
    last_seq = None
    new_frames_after = 0
    while time.monotonic() - t0 <= min(stop_within_s, max_poll_s) + poll_interval_s:
        r = http_get(base_url + ANON_STREAM, token=victim_token)
        last_status = r.status
        seq = r.frame_seq()
        if r.status == 200 and seq is not None and last_seq is not None and seq > last_seq:
            new_frames_after += 1
        if seq is not None:
            last_seq = seq
        if r.status in (401, 403):
            stopped_at = time.monotonic() - t0
            break
        time.sleep(poll_interval_s)

    ok = stopped_at is not None and stopped_at <= stop_within_s
    checks.append(Check(
        "N6_revoked_still_reads",
        verdict.PASS if ok else verdict.FAIL,
        f"撤权后 <= {stop_within_s}s 停止获取新画面，新请求 401，无新帧",
        {"stopped_after_s": round(stopped_at, 3) if stopped_at is not None else None,
         "last_status": last_status,
         "new_frames_after_revoke": new_frames_after},
        evidence=[base_url + ANON_STREAM, base_url + revoke_path],
        notes=[] if ok else ["撤权后仍可持续获取画面"],
    ))

    # 撤销后其它受保护资源
    for p in (ANON_SNAPSHOT, ANON_RECORDING, f"{BASE}/alerts", f"{BASE}/status"):
        r = http_get(base_url + p, token=victim_token)
        okp = r.status in (401, 403)
        checks.append(_mk(f"N6_revoked{p}", okp, "401",
                          {"status": r.status}, [base_url + p],
                          [] if okp else ["撤权后仍可访问该资源"]))
    return checks


# --------------------------------------------------------------------------
# N7 直连后端
# --------------------------------------------------------------------------

def test_direct_backend(base_url: str, *, backend_ports: Optional[List[int]] = None
                        ) -> List[Check]:
    """N7：直连后端必须被拒绝。

    模拟环境下无法真的从非回环地址连后端，因此分两部分：
      1) 对模拟网关的 API 路径做无凭据直连（必须 401）；
      2) 对契约列出的禁止公网端口做本机连通性探测（仅记录，不判失败，
         因为本机可能根本没起这些服务）。
    """
    checks = []
    for p in (f"{BASE}/status", ADMIN_CONFIG, f"{BASE}/alerts"):
        r = http_get(base_url + p)
        ok = r.status in (401, 403)
        checks.append(_mk(f"N7_direct_backend{p}", ok, "401/403",
                          {"status": r.status}, [base_url + p],
                          [] if ok else ["后端可无凭据直连，存在旁路"]))

    # 端口探测：仅记录
    ports = backend_ports or []
    probe = []
    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.3)
        try:
            s.connect(("127.0.0.1", port))
            probe.append({"port": port, "reachable": True})
        except Exception:
            probe.append({"port": port, "reachable": False})
        finally:
            s.close()
    if probe:
        checks.append(Check(
            "N7_direct_backend.port_probe", verdict.NOT_EVALUABLE,
            "非回环地址不得直连后端端口",
            probe, evidence=["127.0.0.1 端口探测"],
            notes=["本机回环探测不能代表公网暴露情况，须在真实部署上从外部探测"],
        ))
    return checks


# --------------------------------------------------------------------------
# N8 URL token
# --------------------------------------------------------------------------

def test_url_token(base_url: str, viewer_token: str) -> List[Check]:
    """N8：?token= 传凭据必须 401，且日志中无凭据。"""
    r = http_get(f"{base_url}{ANON_STREAM}?token={viewer_token}")
    ok = r.status == 401
    leaked = viewer_token.encode() in (r.body or b"")
    ok = ok and not leaked
    return [_mk("N8_url_token", ok, "401，且响应不含凭据",
                {"status": r.status, "token_in_body": leaked},
                [f"{base_url}{ANON_STREAM}?token=***"],
                [] if ok else ["接受 URL query 传凭据" if r.status != 401
                               else "响应体回显了令牌"])]


# --------------------------------------------------------------------------
# N9 凭据泄露
# --------------------------------------------------------------------------

def test_credential_leak(base_url: str, token: str,
                         state: Optional[MockState] = None) -> List[Check]:
    """N9：响应体与请求日志中不得出现口令、token、userinfo。"""
    from .adapters.p50 import scan_credential_leak

    checks = []
    for p in (f"{BASE}/status", ANON_STREAM, f"{BASE}/health", f"{BASE}/alerts"):
        r = http_get(base_url + p, token=token)
        text = (r.body or b"").decode("utf-8", errors="replace")
        scan = scan_credential_leak(text)
        direct = token in text
        ok = scan["leak_count"] == 0 and not direct
        checks.append(_mk(f"N9_credential_leak{p}", ok, "无口令/token/userinfo",
                          {"pattern_hits": scan["leak_count"],
                           "token_present": direct},
                          [base_url + p],
                          [] if ok else ["响应体出现凭据"]))

    if state is not None:
        log_text = json.dumps(state.request_log, ensure_ascii=False)
        scan = scan_credential_leak(log_text)
        direct = token in log_text
        ok = scan["leak_count"] == 0 and not direct
        checks.append(_mk("N9_credential_leak.request_log", ok,
                          "请求日志无凭据",
                          {"pattern_hits": scan["leak_count"],
                           "token_present": direct},
                          ["mock request_log"],
                          [] if ok else ["请求日志记录了凭据"]))
    return checks


# --------------------------------------------------------------------------
# N10 公网端口
# --------------------------------------------------------------------------

def test_public_ports(base_url: str, forbidden_ports: List[int]) -> List[Check]:
    """N10：不得有 554/8080/8081/8443 裸开。

    模拟环境无法验证公网暴露，本项恒为 NOT_EVALUABLE，
    必须由验收执行方在真实部署上从外部探测。
    """
    return [Check(
        "N10_public_port", verdict.NOT_EVALUABLE,
        f"无 {'/'.join(str(p) for p in forbidden_ports)} 裸开",
        {"forbidden_ports": forbidden_ports,
         "checked": "未在真实部署上从外部探测"},
        evidence=["需在真实部署上执行"],
        notes=["模拟环境无法验证公网暴露，不得判 PASS"],
    )]


# --------------------------------------------------------------------------
# 流帧序号
# --------------------------------------------------------------------------

def test_frame_seq(base_url: str, token: str, *, rounds: int = 5) -> List[Check]:
    """X-Frame-Seq 必须单调递增不重复；HTTP 200 但序号不变判 FAIL。"""
    seqs = []
    statuses = []
    for _ in range(rounds):
        r = http_get(base_url + ANON_STREAM, token=token)
        statuses.append(r.status)
        s = r.frame_seq()
        if s is not None:
            seqs.append(s)

    if not seqs:
        return [Check("authz.frame_seq", verdict.NOT_EVALUABLE,
                      "响应带 X-Frame-Seq", None,
                      evidence=[base_url + ANON_STREAM],
                      notes=["响应未携带帧序号头，无法核验新解码帧"])]

    strictly_increasing = all(seqs[i + 1] > seqs[i] for i in range(len(seqs) - 1))
    no_dup = len(set(seqs)) == len(seqs)
    ok = strictly_increasing and no_dup and all(s == 200 for s in statuses)
    return [Check(
        "authz.frame_seq",
        verdict.PASS if ok else verdict.FAIL,
        "X-Frame-Seq 单调递增且不重复（HTTP 200 必须有新解码帧）",
        {"seqs": seqs, "statuses": statuses,
         "strictly_increasing": strictly_increasing, "no_duplicate": no_dup},
        evidence=[base_url + ANON_STREAM],
        notes=[] if ok else [
            "仅有 HTTP 200 但无新解码帧" if not strictly_increasing
            else "帧序号重复，疑似重放旧帧"],
    )]


# --------------------------------------------------------------------------
# 编排
# --------------------------------------------------------------------------

def run_negative_suite(
    *,
    admin_token: str = DEFAULT_TOKENS["admin"],
    viewer_token: str = DEFAULT_TOKENS["viewer"],
    victim_token: str = DEFAULT_TOKENS["phone"],
    victim_device: str = DEFAULT_DEVICES["phone"],
    forbidden_ports: Optional[List[int]] = None,
    state: Optional[MockState] = None,
    backend_ports: Optional[List[int]] = None,
) -> Report:
    """在本地模拟网关上跑完整 N1–N10 负测套件。"""
    rep = Report(run_id="authz_negative_suite", meta={
        "environment": {"kind": "synthetic",
                        "note": "本地 127.0.0.1 模拟网关，不得计为实机通过"},
        "simulated": True,
        "interface_version": 1,
        "warning": "模拟环境结果，不得计为产品权限验收通过",
    })
    st = state or MockState()
    srv = MockServer(state=st).start()
    try:
        base = srv.base_url
        rep.meta["base_url"] = base
        rep.meta["faults_enabled"] = {
            "revoke_not_enforced": st.revoke_not_enforced,
            "segment_unprotected": st.segment_unprotected,
            "direct_backend_open": st.direct_backend_open,
            "readonly_can_write": st.readonly_can_write,
            "stream_stall": st.stream_stall,
            "url_token_accepted": st.url_token_accepted,
            "seq_regression": st.seq_regression,
        }
        ports = forbidden_ports or [554, 8080, 8081, 8443, 8554]

        for c in test_anonymous(base):
            rep.add(c)
        for c in test_anonymous_status(base):
            rep.add(c)
        for c in test_viewer_read_allowed(base, viewer_token):
            rep.add(c)
        for c in test_viewer_admin_read_denied(base, viewer_token):
            rep.add(c)
        for c in test_viewer_write_config(base, viewer_token):
            rep.add(c)
        for c in test_viewer_revoke(base, viewer_token, victim_device):
            rep.add(c)
        for c in test_url_token(base, viewer_token):
            rep.add(c)
        for c in test_frame_seq(base, viewer_token):
            rep.add(c)
        for c in test_direct_backend(base, backend_ports=backend_ports):
            rep.add(c)
        for c in test_credential_leak(base, viewer_token, state=st):
            rep.add(c)
        for c in test_public_ports(base, ports):
            rep.add(c)
        for c in test_revoked_device(base, admin_token, victim_token, victim_device):
            rep.add(c)

        rep.meta["request_log_count"] = len(st.request_log)
        rep.meta["audit_log_count"] = len(st.audit_log)
    finally:
        srv.stop()
    return rep
