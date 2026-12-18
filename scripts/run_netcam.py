#!/usr/bin/env python3
"""Phase 5.0 supervisor: runs the vision backend, the AI worker and the gateway.

Replaces the single-purpose foreground flow for unattended deployment. Design points:

* The gateway is the only externally reachable process; the backend is pinned to
  127.0.0.1 so nothing can bypass authentication.
* The AI branch is optional and isolated: if the VLM worker or llama-server exits, the
  supervisor logs it and keeps video running, because INTERFACE.md requires the console
  to show "AI offline" while the picture stays available.
* Only processes started by THIS supervisor are ever signalled. No wildcard pkill: the
  Phase 4.8 teardown killed an unrelated 30-minute run, which is exactly what must not
  happen again.
* Camera credentials are read from a restricted environment file and passed to the
  backend through the environment, never through a command-line argument.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runtime_config import (  # noqa: E402
    DEFAULT_CANDIDATE_ENGINE,
    DEFAULT_SCHEDULE,
    DEFAULT_VLM_CTX,
    DEFAULT_VLM_MAX_TOKENS,
    DEFAULT_VLM_POLL_MS,
    resolve_engine_path,
    write_runtime_manifest,
)

MODEL = ROOT / "models/vlm"
LLAMA = Path.home() / "llama.cpp/build/bin/llama-server"


def log(msg: str):
    print(f"[SUPERVISOR] {msg}", flush=True)


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def http_ok(url: str, timeout: float = 1.5) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


class Child:
    def __init__(self, name: str, argv: list[str], env: dict, cwd: Path,
                 critical: bool, log_path: Path):
        self.name = name
        self.argv = argv
        self.env = env
        self.cwd = cwd
        self.critical = critical
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._fh = None
        self.restarts = 0

    def start(self):
        self._fh = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.argv, cwd=str(self.cwd), env=self.env,
                                     stdout=self._fh, stderr=subprocess.STDOUT,
                                     start_new_session=False)
        log(f"started {self.name} pid={self.proc.pid}")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, timeout: float = 10.0):
        if not self.proc or self.proc.poll() is not None:
            return
        # Signal only this PID; never a pattern match.
        self.proc.terminate()
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(5)

    def close(self):
        if self._fh:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


def load_env_file(path: Path) -> dict:
    """Read a restricted EnvironmentFile (KEY=VALUE), ignoring comments."""
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def main():
    p = argparse.ArgumentParser(description="EventCamera Phase 5.0 supervisor")
    p.add_argument("--source", required=True,
                   help="rtsp://... | synth | tcp | /dev/videoN")
    p.add_argument("--backend-port", type=int, default=8080)
    p.add_argument("--gateway-port", type=int, default=8443)
    p.add_argument("--gateway-host", default="127.0.0.1",
                   help="Keep on a controlled interface; publish via Tailscale Serve.")
    p.add_argument("--model-port", type=int, default=8081)
    p.add_argument("--users", default=str(ROOT / "config/users.json"))
    p.add_argument("--log-dir", default=str(ROOT / "logs"))
    p.add_argument("--env-file", default=str(ROOT / "config/camera.env"),
                   help="Restricted file holding the camera URL and credentials")
    p.add_argument("--engine", default=DEFAULT_CANDIDATE_ENGINE)
    p.add_argument("--schedule", default=DEFAULT_SCHEDULE,
                   choices=["always", "event", "adaptive"])
    p.add_argument("--tracker-mode", default="kalman", choices=["kalman", "legacy"])
    p.add_argument("--trigger-pct", type=float, default=None)
    p.add_argument("--no-vlm", action="store_true",
                   help="Run without the semantic-analysis branch (video only)")
    p.add_argument("--no-gateway", action="store_true")
    p.add_argument("--rtsp-transport", default="tcp", choices=["tcp", "udp"])
    args = p.parse_args()

    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    runtime = Path(os.environ.get("EVENT_RUNTIME", "/tmp/event_camera"))
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / "triggers").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(load_env_file(Path(args.env_file)))
    env["EVENT_RUNTIME"] = str(runtime)
    env["EVENT_LOGS"] = str(log_dir)

    # The camera URL may carry credentials, so it comes from the environment file and is
    # never taken from argv (which would expose it in the process list).
    source = args.source
    if source.startswith("rtsp://") or source.startswith("rtsps://"):
        source = env.get("EVENT_CAMERA_URL", source)
        if not source.startswith(("rtsp://", "rtsps://")):
            raise SystemExit("EVENT_CAMERA_URL is not an RTSP URL")

    try:
        engine_path = resolve_engine_path(args.engine, ROOT)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))

    ports = [args.backend_port]
    if not args.no_vlm:
        ports.append(args.model_port)
    if not args.no_gateway:
        ports.append(args.gateway_port)
    if len(set(ports)) != len(ports):
        raise SystemExit("ports must be distinct")
    for port in ports:
        if not port_free(port):
            raise SystemExit(f"port {port} is already in use")

    eff_trigger = args.trigger_pct if args.trigger_pct is not None else (
        0.4 if source == "synth" else 2.0)

    backend_argv = [
        str(ROOT / "build/event_sim"),
        "--source", source,
        "--port", str(args.backend_port),
        "--bind", "127.0.0.1",
        "--engine", str(engine_path),
        "--schedule", args.schedule,
        "--tracker-mode", args.tracker_mode,
        "--trigger-pct", str(eff_trigger),
        "--rtsp-transport", args.rtsp_transport,
    ]
    if args.no_vlm:
        backend_argv.append("--no-export")

    children: list[Child] = []
    stopping = False

    def shutdown(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, shutdown)

    backend = Child("backend", backend_argv, env, ROOT, critical=True,
                    log_path=log_dir / "backend.log")
    children.append(backend)
    backend.start()

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not stopping:
        if not backend.alive():
            raise SystemExit("backend exited during startup; see logs/backend.log")
        if http_ok(f"http://127.0.0.1:{args.backend_port}/api/stats"):
            break
        time.sleep(0.3)
    else:
        if not stopping:
            raise SystemExit("backend did not become ready in 60 s")

    model = None
    worker = None
    if not args.no_vlm:
        weights = MODEL / "Qwen3.5-2B-Q4_K_M.gguf"
        projector = MODEL / "mmproj-Qwen3.5-2B-F16.gguf"
        if not (weights.is_file() and projector.is_file() and LLAMA.is_file()):
            log("VLM assets missing; continuing with video only (AI will report offline)")
        else:
            model = Child("llama-server", [
                str(LLAMA), "-m", str(weights), "--mmproj", str(projector), "-ngl", "99",
                "-c", "1024", "--parallel", "1", "--cache-ram", "0",
                "--reasoning-budget", "0", "--port", str(args.model_port),
                "--host", "127.0.0.1"],
                env, ROOT, critical=False, log_path=log_dir / "model.log")
            children.append(model)
            model.start()
            ready = False
            for _ in range(90):
                if stopping or not model.alive():
                    break
                if http_ok(f"http://127.0.0.1:{args.model_port}/health"):
                    ready = True
                    break
                time.sleep(1)
            if ready:
                worker = Child("vlm-worker", [
                    sys.executable, str(ROOT / "src/vlm_worker.py"),
                    "--runtime-dir", str(runtime), "--log-dir", str(log_dir),
                    "--stream-port", str(args.backend_port),
                    "--vlm-url", f"http://127.0.0.1:{args.model_port}",
                    "--max-tokens", str(DEFAULT_VLM_MAX_TOKENS),
                    "--poll-ms", str(DEFAULT_VLM_POLL_MS)],
                    env, ROOT, critical=False, log_path=log_dir / "worker.log")
                children.append(worker)
                worker.start()
            else:
                log("llama-server not ready; video continues with AI offline")

    gateway = None
    if not args.no_gateway:
        if not Path(args.users).is_file():
            raise SystemExit(f"gateway user config missing: {args.users}")
        gateway = Child("gateway", [
            sys.executable, str(ROOT / "netcam/gateway.py"),
            "--host", args.gateway_host, "--port", str(args.gateway_port),
            "--backend-host", "127.0.0.1", "--backend-port", str(args.backend_port),
            "--users", args.users, "--log-dir", str(log_dir),
            "--web-root", str(ROOT / "netcam/web")],
            env, ROOT, critical=True, log_path=log_dir / "gateway.log")
        children.append(gateway)
        gateway.start()

    write_runtime_manifest(
        log_dir / "runtime_manifest.json", root=ROOT,
        entrypoint="scripts/run_netcam.py", source="<redacted>" if "://" in source else source,
        engine_path=engine_path, schedule=args.schedule, tracker=args.tracker_mode,
        trigger_pct=eff_trigger, vlm_enabled=worker is not None,
        vlm_ctx=DEFAULT_VLM_CTX, vlm_max_tokens=DEFAULT_VLM_MAX_TOKENS,
        vlm_poll_ms=DEFAULT_VLM_POLL_MS,
        extra={"backend_port": args.backend_port, "gateway_port": args.gateway_port,
               "gateway_host": args.gateway_host, "rtsp_transport": args.rtsp_transport})

    log("running; gateway is the only external entry point")
    try:
        while not stopping:
            for child in children:
                if child.alive():
                    continue
                code = child.proc.returncode if child.proc else None
                if child.critical:
                    log(f"critical child {child.name} exited ({code}); shutting down")
                    stopping = True
                    break
                # Non-critical (AI branch): log it, keep video running, do not restart
                # in a tight loop.
                log(f"{child.name} exited ({code}); video continues with AI offline")
                child.restarts += 1
                if child.restarts <= 3:
                    time.sleep(5)
                    child.start()
                else:
                    log(f"{child.name} failed {child.restarts} times; leaving it stopped")
                    children.remove(child)
                    child.close()
            time.sleep(1.0)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        for child in reversed(children):
            child.stop()
            child.close()
        log("stopped")


if __name__ == "__main__":
    main()
