import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

LAN_IFACE = os.environ.get("LAN_IFACE", "wlP1p1s0")
LAN_PREFIX = os.environ.get("LAN_PREFIX", "192.168.1.")


def ensure(unit, check, limit):
    fail = 0
    while True:
        time.sleep(10)
        if subprocess.call(["systemctl", "--user", "is-active", "--quiet", unit]) != 0:
            fail = 0
            continue
        try:
            ok = check()
        except Exception:
            ok = False
        fail = 0 if ok else fail + 1
        if fail >= limit:
            subprocess.run(["systemctl", "--user", "restart", unit])
            fail = 0


def housekeeping():
    root = Path(os.environ["XDG_RUNTIME_DIR"]) / "ec-camera"
    while True:
        try:
            for f in [root / "alerts.jsonl", *root.glob("event-live-*/trigger_accounting.jsonl")]:
                if f.is_file() and f.stat().st_size > 16 * 1024 * 1024:
                    f.replace(f.with_suffix(".previous"))
            pem = Path.home() / ".config/eventcamera/lan.pem"
            if pem.is_file() and subprocess.call(
                ["openssl", "x509", "-in", str(pem), "-noout", "-checkend", "604800"],
                stdout=subprocess.DEVNULL,
            ):
                subprocess.run(["systemctl", "--user", "restart", "ec-web@lan"])
        except OSError:
            pass
        time.sleep(300)


def camera():
    with urllib.request.urlopen("http://127.0.0.1:18080/api/stats", timeout=4) as resp:
        return json.load(resp)["fps"] > 0


def lan():
    addr = json.loads(
        subprocess.check_output(["ip", "-j", "-4", "addr", "show", "dev", LAN_IFACE])
    )[0]["addr_info"][0]["local"]
    return addr.startswith(LAN_PREFIX) and (addr + ":18443 ") in subprocess.check_output(
        ["ss", "-Hln4t"], text=True
    )


if __name__ == "__main__":
    threading.Thread(target=housekeeping, daemon=True).start()
    threading.Thread(target=ensure, args=("ec-web@lan", lan, 2), daemon=True).start()
    ensure("ec-camera", camera, 5)
