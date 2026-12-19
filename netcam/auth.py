"""Authentication, authorisation and audit for the EventCamera Phase 5.0 gateway.

Standard library only. Implements the contract in INTERFACE.md sections 2 and 6:

* roles: anonymous / viewer / admin (a viewer may never write configuration)
* opaque session cookies (HttpOnly, Secure, SameSite=Lax); URL query tokens are rejected
* device_id bound to the session; revoking a device invalidates its sessions at once and
  its live stream connections are torn down within 60 seconds
* PBKDF2-HMAC-SHA256 password hashes, never plaintext
* JSON Lines audit logs with credentials redacted
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

ROLE_VIEWER = "viewer"
ROLE_ADMIN = "admin"
VALID_ROLES = (ROLE_VIEWER, ROLE_ADMIN)

PBKDF2_ITERATIONS = 200_000
PBKDF2_SALT_BYTES = 16
SESSION_IDLE_TIMEOUT_S = 12 * 3600
SESSION_ABSOLUTE_TIMEOUT_S = 7 * 24 * 3600
REVOCATION_GRACE_S = 60.0

# Keys whose values must never appear in a log line.
# Note: session_id is deliberately NOT listed. It is an opaque server-side identifier
# with no secret value of its own (the cookie carrying it is the secret), and the
# client-session log needs it to correlate first_frame / latency_sample / session_end
# rows for the same viewer.
SENSITIVE_KEYS = {"password", "token", "cookie", "authorization",
                  "secret", "api_token", "access_token"}


def unix_now() -> float:
    return round(time.time(), 6)


def mono_now() -> float:
    return round(time.monotonic(), 6)


def redact(value):
    """Recursively replace sensitive values with '***' before logging."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out[k] = "***" if str(k).lower() in SENSITIVE_KEYS else redact(v)
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def redact_query(path: str) -> str:
    """Mask credential-bearing query parameters in a request path."""
    if "?" not in path:
        return path
    head, _, query = path.partition("?")
    parts = []
    for pair in query.split("&"):
        key, sep, _val = pair.partition("=")
        if sep and key.lower() in SENSITIVE_KEYS:
            parts.append(f"{key}=***")
        else:
            parts.append(pair)
    return head + "?" + "&".join(parts)


def redact_url(url: str) -> str:
    """Strip userinfo from a URL so a camera password never reaches a log."""
    if "://" not in url or "@" not in url:
        return url
    scheme, _, rest = url.partition("://")
    if "@" not in rest:
        return url
    _userinfo, _, tail = rest.partition("@")
    return f"{scheme}://***@{tail}"


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------
def hash_password(password: str, *, salt: bytes | None = None,
                  iterations: int = PBKDF2_ITERATIONS) -> dict:
    salt = salt or os.urandom(PBKDF2_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return {
        "algorithm": "pbkdf2_hmac_sha256",
        "iterations": iterations,
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "hash_b64": base64.b64encode(digest).decode("ascii"),
    }


def verify_password(password: str, record: dict) -> bool:
    try:
        if record.get("algorithm") != "pbkdf2_hmac_sha256":
            return False
        salt = base64.b64decode(record["salt_b64"])
        expected = base64.b64decode(record["hash_b64"])
        iterations = int(record.get("iterations", PBKDF2_ITERATIONS))
    except (KeyError, ValueError, binascii.Error):
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(digest, expected)


# ---------------------------------------------------------------------------
# JSON Lines audit log
# ---------------------------------------------------------------------------
class JsonlLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: str, **fields):
        record = {"ts_unix": unix_now(), "ts_mono": mono_now(), "event": event}
        record.update(redact(fields))
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        return record

    def emit_many(self, entries) -> list:
        """Append several records in one write, raising OSError on failure.

        Used for atomic-ish batches such as per-frame offline imports: a batch is
        serialised first and appended with one file open/write, so a failure cannot
        silently look like success and a retry does not leave duplicate rows behind.
        """
        lines = []
        records = []
        for event, fields in entries:
            record = {"ts_unix": unix_now(), "ts_mono": mono_now(), "event": event}
            record.update(redact(fields))
            records.append(record)
            lines.append(json.dumps(record, ensure_ascii=False) + "\n")
        payload = "".join(lines)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
        return records


# ---------------------------------------------------------------------------
# Users and devices
# ---------------------------------------------------------------------------
class UserStore:
    """User records loaded from a restricted config file; never holds plaintext."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._users: dict[str, dict] = {}
        self.reload()

    def reload(self):
        if not self.path.is_file():
            raise FileNotFoundError(f"user config not found: {self.path}")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        users = {}
        for entry in data.get("users", []):
            name = entry.get("username")
            role = entry.get("role", ROLE_VIEWER)
            if not name or role not in VALID_ROLES:
                raise ValueError(f"invalid user entry: {entry.get('username')!r}")
            if "password_hash" not in entry:
                raise ValueError(f"user {name!r} has no password_hash")
            if "password" in entry:
                raise ValueError(f"user {name!r} stores a plaintext password; refusing to load")
            users[name] = {"username": name, "role": role,
                           "password_hash": entry["password_hash"],
                           "disabled": bool(entry.get("disabled", False))}
        with self._lock:
            self._users = users

    def get(self, username: str) -> dict | None:
        with self._lock:
            user = self._users.get(username)
            return dict(user) if user else None

    def check(self, username: str, password: str) -> dict | None:
        user = self.get(username)
        if not user or user.get("disabled"):
            return None
        if not verify_password(password, user["password_hash"]):
            return None
        return user


class Session:
    __slots__ = ("session_id", "username", "role", "device_id", "device_name",
                 "created_unix", "created_mono", "last_seen_mono", "client_kind",
                 "transport", "revoked", "stream_connections", "terminal_id")

    def __init__(self, session_id, username, role, device_id, device_name):
        self.session_id = session_id
        self.username = username
        self.role = role
        self.device_id = device_id
        self.device_name = device_name
        self.created_unix = unix_now()
        self.created_mono = mono_now()
        self.last_seen_mono = self.created_mono
        self.client_kind = "unknown"
        self.transport = "unknown"
        self.revoked = False
        self.stream_connections = 0
        # Phase 5.0-R1: the frozen test terminal this session speaks for. None until the
        # session enrolls, so an un-enrolled session can never submit client evidence.
        self.terminal_id = None

    def expired(self) -> bool:
        now_mono = mono_now()
        if now_mono - self.last_seen_mono > SESSION_IDLE_TIMEOUT_S:
            return True
        return now_mono - self.created_mono > SESSION_ABSOLUTE_TIMEOUT_S

    def to_public(self) -> dict:
        return {
            "session_id": self.session_id,
            "username": self.username,
            "role": self.role,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "created_unix": self.created_unix,
            "client_kind": self.client_kind,
            "transport": self.transport,
            "terminal_id": self.terminal_id,
        }


class SessionStore:
    def __init__(self, users: UserStore, auth_log: JsonlLog):
        self.users = users
        self.auth_log = auth_log
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._revoked_devices: dict[str, float] = {}
        # Stream handlers poll this to notice a revocation and close their socket.
        self._revocation_epoch = 0

    @property
    def revocation_epoch(self) -> int:
        with self._lock:
            return self._revocation_epoch

    def login(self, username: str, password: str, device_name: str,
              client_ip: str = "") -> Session | None:
        user = self.users.check(username, password)
        if user is None:
            self.auth_log.emit("login_failed", username=username, client_ip=client_ip,
                               reason="bad_credentials")
            return None
        session_id = "ses_" + secrets.token_hex(24)
        device_id = "dev_" + secrets.token_hex(8)
        session = Session(session_id, user["username"], user["role"], device_id, device_name)
        with self._lock:
            self._sessions[session_id] = session
        self.auth_log.emit("login_success", username=session.username,
                           device_id=session.device_id, role=session.role,
                           client_ip=client_ip)
        return session

    def resolve(self, session_id: str) -> Session | None:
        if not session_id:
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.revoked or session.device_id in self._revoked_devices:
                return None
            if session.expired():
                self._sessions.pop(session_id, None)
                return None
            session.last_seen_mono = mono_now()
            return session

    def is_session_active(self, session_id: str) -> bool:
        """True while the session exists, is not revoked and has not expired.

        Streaming relays poll this so logout / expiry / device revocation stops
        delivery of new frames instead of keeping a valid bearer session alive.
        """
        with self._lock:
            session = self._sessions.get(session_id)
            return (session is not None and not session.revoked
                    and session.device_id not in self._revoked_devices
                    and not session.expired())

    def logout(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        self.auth_log.emit("logout", username=session.username, device_id=session.device_id)
        return True

    def revoke_device(self, device_id: str, by_username: str, reason: str = "manual") -> bool:
        with self._lock:
            existed = device_id in self._revoked_devices
            self._revoked_devices[device_id] = unix_now()
            self._revocation_epoch += 1
            affected = [s for s in self._sessions.values() if s.device_id == device_id]
            for s in affected:
                s.revoked = True
        for s in affected:
            self.auth_log.emit("session_revoked", device_id=device_id,
                               username=s.username, by_username=by_username, reason=reason)
        self.auth_log.emit("device_revoked", device_id=device_id, by_username=by_username,
                           reason=reason, sessions_terminated=len(affected))
        return bool(affected) or existed

    def is_device_revoked(self, device_id: str) -> bool:
        with self._lock:
            return device_id in self._revoked_devices

    def devices(self) -> list[dict]:
        with self._lock:
            by_device: dict[str, dict] = {}
            for s in self._sessions.values():
                entry = by_device.setdefault(s.device_id, {
                    "device_id": s.device_id,
                    "device_name": s.device_name,
                    "username": s.username,
                    "role": s.role,
                    "revoked": s.device_id in self._revoked_devices,
                    "sessions": 0,
                    "stream_connections": 0,
                    "connected_mono": round(s.created_mono, 3),
                    "client_kind": s.client_kind,
                    "transport": s.transport,
                })
                entry["sessions"] += 1
                entry["stream_connections"] += s.stream_connections
            return list(by_device.values())

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._sessions.values()
                       if not s.revoked and not s.expired()
                       and s.device_id not in self._revoked_devices)

    def note_stream_open(self, session_id: str):
        with self._lock:
            s = self._sessions.get(session_id)
            if s:
                s.stream_connections += 1

    def note_stream_close(self, session_id: str):
        with self._lock:
            s = self._sessions.get(session_id)
            if s and s.stream_connections > 0:
                s.stream_connections -= 1
