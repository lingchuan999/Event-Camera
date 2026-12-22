"""Single-use viewer invitations shared by both gateways and the local CLI."""
import fcntl
import hashlib
import json
import os
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from netcam.auth import ROLE_VIEWER, hash_password


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def save(path, data):
    # Commit the new user and consumption of the invitation in one rename.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def digest(code):
    return hashlib.sha256(code.encode()).hexdigest()


def invite(path):
    code = secrets.token_urlsafe(18)
    with locked(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        now = time.time()
        codes = {k: v for k, v in data.get("invitations", {}).items() if v > now}
        codes[digest(code)] = now + 86400
        data["invitations"] = codes
        save(path, data)
    return code


def register(path, body):
    fields = {"username", "password", "invite"}
    if not isinstance(body, dict) or set(body) != fields or not all(
            isinstance(body[k], str) for k in fields):
        raise ValueError("请填写账号、密码和邀请码。")
    name, password, code = body["username"].strip(), body["password"], body["invite"].strip()
    if not re.fullmatch(r"[\w.\-+@]{3,64}", name):
        raise ValueError("账号需为 3–64 个字符，可用中文、英文、数字及 _ . + @ -。")
    if not 12 <= len(password) <= 128 or not password.strip():
        raise ValueError("请使用 12–128 个字符的密码。")
    if not re.fullmatch(r"[A-Za-z0-9_-]{24}", code):
        raise ValueError("邀请码无效、已使用或已过期。")
    with locked(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        codes = data.get("invitations", {})
        key = digest(code)
        if codes.get(key, 0) <= time.time():
            raise ValueError("邀请码无效、已使用或已过期。")
        if any(u["username"].casefold() == name.casefold() for u in data["users"]):
            raise ValueError("账号已存在，请换一个或直接登录。")
        data["users"].append({"username": name, "role": ROLE_VIEWER,
                              "password_hash": hash_password(password)})
        del codes[key]
        save(path, data)
