#!/usr/bin/env python3
"""Unified runtime configuration & preflight manifest writer for EventCamera."""
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CANDIDATE_ENGINE = "models/yolo11n_fp16.engine"
BASELINE_ENGINE = "models/yolov8n_fp16.engine"
DEFAULT_SCHEDULE = "adaptive"
DEFAULT_TRACKER = "kalman_2stage"
DEFAULT_DET_CONF = 0.35
DEFAULT_BAF_MODE = "adaptive"
DEFAULT_COOLDOWN_CLOCK = "steady_clock_monotonic"
DEFAULT_VLM_CTX = 1024
DEFAULT_VLM_MAX_TOKENS = 160
DEFAULT_VLM_POLL_MS = 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_engine_path(engine_arg: str, root: Path) -> Path:
    """Resolve and strictly verify TensorRT engine file. Never silently fall back."""
    p = Path(engine_arg)
    if not p.is_absolute():
        p = (root / p).resolve()
    if not p.is_file():
        raise FileNotFoundError(
            f"Requested TensorRT engine not found: {p} (silent fallback is disabled)"
        )
    return p


def infer_input_size(engine_path: Path) -> str:
    name = engine_path.name.lower()
    if "960" in name:
        return "960x960"
    return "640x640"


def git_head_sha(root: Path) -> str:
    """Resolve real Git SHA from git repo, env EVENT_GIT_COMMIT, or deploy_manifest.json."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        if sha:
            return sha
    except Exception:
        pass
    import os
    env_sha = os.environ.get("EVENT_GIT_COMMIT", "").strip()
    if env_sha:
        return env_sha
    dm = root / "deploy_manifest.json"
    if dm.is_file():
        try:
            data = json.loads(dm.read_text(encoding="utf-8"))
            if data.get("git_commit"):
                return str(data["git_commit"])
        except Exception:
            pass
    return "unknown"


def git_dirty_status(root: Path) -> Optional[bool]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return bool(out)
    except Exception:
        dm = root / "deploy_manifest.json"
        if dm.is_file():
            try:
                data = json.loads(dm.read_text(encoding="utf-8"))
                if "git_dirty" in data:
                    return bool(data["git_dirty"])
            except Exception:
                pass
        return None


def collect_code_and_binary_hashes(root: Path) -> Dict[str, str]:
    targets = [
        "build/event_sim",
        "src/event_sim.cpp",
        "src/vlm_worker.py",
        "src/trigger_gate.h",
        "scripts/run_jetson.py",
        "scripts/soak.py",
        "scripts/runtime_config.py",
    ]
    out = {}
    for rel in targets:
        p = root / rel
        if p.is_file():
            out[rel] = sha256_file(p)
    return out


def write_deploy_manifest(root: Path, out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate deploy_manifest.json on laptop to carry real Git SHA & hashes to Git-less Jetson."""
    p = out_path or (root / "deploy_manifest.json")
    data = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_head_sha(root),
        "git_dirty": git_dirty_status(root),
        "file_hashes": collect_code_and_binary_hashes(root),
    }
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def write_runtime_manifest(
    out_path: Path,
    *,
    root: Path,
    entrypoint: str,
    source: str,
    engine_path: Path,
    schedule: str = DEFAULT_SCHEDULE,
    tracker: str = DEFAULT_TRACKER,
    det_conf: float = DEFAULT_DET_CONF,
    baf_mode: str = DEFAULT_BAF_MODE,
    trigger_pct: float = 2.0,
    cooldown_sec: float = 3.0,
    cooldown_clock: str = DEFAULT_COOLDOWN_CLOCK,
    vlm_enabled: bool = True,
    vlm_ctx: int = DEFAULT_VLM_CTX,
    vlm_max_tokens: int = DEFAULT_VLM_MAX_TOKENS,
    vlm_poll_ms: int = DEFAULT_VLM_POLL_MS,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    manifest: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entrypoint": entrypoint,
        "git_commit": git_head_sha(root),
        "git_dirty": git_dirty_status(root),
        "source": source,
        "engine_path": str(engine_path),
        "engine_name": engine_path.name,
        "engine_sha256": sha256_file(engine_path),
        "binary_and_source_hashes": collect_code_and_binary_hashes(root),
        "input_size": infer_input_size(engine_path),
        "schedule": schedule,
        "tracker": tracker,
        "det_conf": det_conf,
        "baf_mode": baf_mode,
        "trigger_pct": trigger_pct,
        "cooldown_sec": cooldown_sec,
        "cooldown_clock": cooldown_clock,
        "vlm_enabled": vlm_enabled,
        "vlm_ctx": vlm_ctx if vlm_enabled else 0,
        "vlm_max_tokens": vlm_max_tokens if vlm_enabled else 0,
        "vlm_poll_ms": vlm_poll_ms if vlm_enabled else 0,
    }
    if extra:
        manifest.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return manifest
