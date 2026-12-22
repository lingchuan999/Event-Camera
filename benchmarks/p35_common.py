#!/usr/bin/env python3
"""Phase 3.5 shared experiment provenance, atomic checkpointing, and config-hash verification."""
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_checkpoint(path: Path, expected_cfg_hash: str) -> dict:
    if path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("config_hash") == expected_cfg_hash:
                return d
        except Exception:
            pass
    return {"config_hash": expected_cfg_hash, "records": {}}


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except Exception:
        return "N/A"


def collect_provenance(repo_root: Path, command: str, cfg: dict, model_paths: list[str] | None = None) -> dict:
    src_files = [
        "src/event_sim.cpp", "src/event_cuda.cu", "src/event_cuda.h",
        "src/scheduler.h", "src/tracker.h", "src/trt_detector.cpp",
    ]
    src_hashes = {p: sha256_file(repo_root / p) for p in src_files}
    mod_hashes = {}
    for mp in (model_paths or []):
        p = Path(mp) if Path(mp).is_absolute() else (repo_root / mp)
        mod_hashes[str(mp)] = sha256_file(p)

    # Read Jetson power mode / GPU freq / temps if on Jetson
    nvp = _cmd_out(["nvpmodel", "-q"])
    nvp_line = nvp.splitlines()[0] if nvp != "N/A" and nvp else "N/A"
    cuda_ver = _cmd_out(["bash", "-c", "nvcc --version 2>/dev/null | grep release || echo N/A"])
    trt_ver = _cmd_out(["bash", "-c", "dpkg -l tensorrt 2>/dev/null | awk '/tensorrt/{print $3}' | head -n1 || echo N/A"])
    jetpack = _cmd_out(["bash", "-c", "head -n1 /etc/nv_tegra_release 2>/dev/null || echo N/A"])

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "arch": platform.machine(),
        "git_commit": _cmd_out(["git", "-C", str(repo_root), "rev-parse", "HEAD"]),
        "git_branch": _cmd_out(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"]),
        "command": command,
        "config": cfg,
        "config_hash": config_hash(cfg),
        "jetpack": jetpack,
        "cuda": cuda_ver,
        "tensorrt": trt_ver,
        "power_mode": nvp_line,
        "source_sha256": src_hashes,
        "model_sha256": mod_hashes,
    }
