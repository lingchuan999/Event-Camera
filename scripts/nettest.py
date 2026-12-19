#!/usr/bin/env python3
"""Phase 5.0-R1 test harness: isolated mock RTSP + vision backend + gateway.

Solves the M1 finding that a finished test left processes holding loopback ports
8080 and 8600, which silently blocked the next board run.

Guarantees implemented here:

* A manifest of every PID this run started is written before anything is spawned, so a
  later cleanup can tell "ours" from "someone else's" without guessing.
* Single-instance mutual exclusion via an exclusive lock file; a second run refuses to
  start instead of racing for the same ports.
* Port pre-check: if a port is already taken, the run exits and names the owning process
  instead of killing it.
* Normal exit, Ctrl+C, startup failure and abnormal termination all release only the
  processes this run owns, in dependency order (consumers before producers).

It never uses a global pkill, killall or a port-based kill: the Phase 4.8 teardown killed
an unrelated 30-minute run that way.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def log(msg: str):
    print(f"[NETTEST] {msg}", flush=True)


class PortBusy(RuntimeError):
    pass


def port_owner(port: int) -> str:
    """Best-effort description of whoever holds a port. Read-only; never kills."""
    try:
        out = subprocess.check_output(
            ["ss", "-ltnp"], stderr=subprocess.DEVNULL, timeout=5).decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return "unknown (ss unavailable)"
    for line in out.splitlines():
        if f":{port} " in line and "LISTEN" in line:
            return line.strip()
    return "unknown"


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


class Manifest:
    """Records the PIDs this run owns so cleanup never touches a foreign process."""

    def __init__(self, path: Path, run_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.entries: list[dict] = []
        self._write()

    def _write(self):
        payload = {
            "run_id": self.run_id,
            "pid": os.getpid(),
            "started_unix": round(time.time(), 6),
            "entries": self.entries,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, name: str, pid: int, argv: list[str]):
        self.entries.append({"name": name, "pid": pid, "argv": argv,
                             "started_unix": round(time.time(), 6)})
        self._write()

    def remove(self, pid: int):
        self.entries = [e for e in self.entries if e["pid"] != pid]
        self._write()


class InstanceLock:
    """Exclusive lock so two harness runs cannot fight over the same ports."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def acquire(self) -> bool:
        try:
            self._fh = open(self.path, "a+")
        except OSError:
            return False
        try:
            import fcntl
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, OSError):
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
            return False
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(json.dumps({"pid": os.getpid(), "unix": round(time.time(), 6)}))
        self._fh.flush()
        return True

    def release(self):
        if self._fh:
            try:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


class Harness:
    def __init__(self, args):
        self.args = args
        self.run_id = args.run_id or f"run_{os.urandom(8).hex()}"
        self.work = Path(args.work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.manifest = Manifest(self.work / "process_manifest.json", self.run_id)
        self.lock = InstanceLock(self.work / "instance.lock")
        self.children: list[tuple[str, subprocess.Popen]] = []
        # Log handles opened for children. They must be closed explicitly: a Popen keeps
        # the descriptor open in the parent, and leaving them open leaks one file object
        # per spawned process (surfaced as ResourceWarning under -W always).
        self._log_handles: dict[int, object] = {}
        self._stopping = False

    # -- lifecycle ---------------------------------------------------------
    def check_ports(self):
        busy = []
        for port in (self.args.rtsp_port, self.args.backend_port, self.args.gateway_port):
            if not port_free(port):
                busy.append((port, port_owner(port)))
        if busy:
            lines = "\n".join(f"  {p}: {owner}" for p, owner in busy)
            raise PortBusy(
                "port(s) already in use; refusing to start and NOT killing anything:\n"
                f"{lines}\n"
                "Stop the owning process yourself, or pass different ports.")

    def spawn(self, name: str, argv: list[str], log_name: str) -> subprocess.Popen:
        log_path = self.work / log_name
        fh = open(log_path, "ab")
        try:
            proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=fh,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            fh.close()
            raise
        self.children.append((name, proc))
        self._log_handles[proc.pid] = fh
        self.manifest.add(name, proc.pid, argv)
        log(f"started {name} pid={proc.pid} log={log_path.name}")
        return proc

    def _close_log(self, pid: int):
        fh = self._log_handles.pop(pid, None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass

    def alive(self, proc: subprocess.Popen) -> bool:
        return proc.poll() is None

    def shutdown(self, reason: str):
        if self._stopping:
            return
        self._stopping = True
        log(f"shutting down ({reason}); {len(self.children)} child(ren) owned by this run")
        # Reverse order: consumers (gateway, backend) before producers (mock source).
        for name, proc in reversed(self.children):
            if proc.poll() is not None:
                self._close_log(proc.pid)
                self.manifest.remove(proc.pid)
                continue
            # Re-verify identity before signalling: the PID could have been recycled.
            if not self._owns(proc.pid):
                log(f"skip {name} pid={proc.pid}: no longer identifiable as ours")
                self._close_log(proc.pid)
                self.manifest.remove(proc.pid)
                continue
            try:
                proc.terminate()
            except ProcessLookupError:
                self._close_log(proc.pid)
                self.manifest.remove(proc.pid)
                continue
            try:
                proc.wait(timeout=self.args.stop_timeout)
                log(f"stopped {name} pid={proc.pid}")
            except subprocess.TimeoutExpired:
                log(f"{name} pid={proc.pid} did not exit in {self.args.stop_timeout}s; "
                    "recording and leaving it for manual inspection")
            self._close_log(proc.pid)
            self.manifest.remove(proc.pid)
        # Any handle still open (e.g. a child that was skipped) must be released too.
        for pid in list(self._log_handles):
            self._close_log(pid)
        self.lock.release()

    def _owns(self, pid: int) -> bool:
        """Confirm the PID still looks like the process we started."""
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().decode("utf-8", "replace").replace("\x00", " ")
        except OSError:
            return False
        for entry in self.manifest.entries:
            if entry["pid"] != pid:
                continue
            marker = entry["argv"][0]
            return marker in cmdline
        return False

    # -- run ----------------------------------------------------------------
    def run(self) -> int:
        if not self.lock.acquire():
            log("another harness instance holds the lock; refusing to start")
            return 3
        try:
            self.check_ports()
        except PortBusy as exc:
            log(str(exc))
            self.lock.release()
            return 4

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: self.shutdown(f"signal {sig}"))

        rc = 0
        try:
            mock = self.spawn("mock_rtsp", [
                sys.executable, str(ROOT / "tools/mock_rtsp_source.py"),
                "--fixture", self.args.fixture,
                "--host", "127.0.0.1", "--port", str(self.args.rtsp_port),
                "--path", "test", "--fps", str(self.args.fps),
                "--max-seconds", str(self.args.duration),
                "--quiet"], "mock_rtsp.log")
            time.sleep(1.0)
            if not self.alive(mock):
                log("mock RTSP source exited immediately; aborting")
                return 5

            backend = self.spawn("backend", [
                str(ROOT / "build/event_sim"),
                "--source", f"rtsp://127.0.0.1:{self.args.rtsp_port}/test",
                "--port", str(self.args.backend_port), "--bind", "127.0.0.1",
                "--no-trt", "--no-export", "--cpu"], "backend.log")
            time.sleep(2.0)
            if not self.alive(backend):
                log("vision backend exited during startup; aborting")
                return 6

            if not self.args.no_gateway:
                gateway = self.spawn("gateway", [
                    sys.executable, str(ROOT / "netcam/gateway.py"),
                    "--host", "127.0.0.1", "--port", str(self.args.gateway_port),
                    "--backend-host", "127.0.0.1",
                    "--backend-port", str(self.args.backend_port),
                    "--users", self.args.users, "--log-dir", str(self.work / "logs"),
                    "--run-id", self.run_id,
                    "--scenario", self.args.scenario],
                    "gateway.log")
                time.sleep(1.5)
                if not self.alive(gateway):
                    log("gateway exited during startup; aborting")
                    return 7

            log(f"running for {self.args.duration}s (run_id={self.run_id})")
            deadline = time.monotonic() + self.args.duration
            while time.monotonic() < deadline:
                for name, proc in self.children:
                    if proc.poll() is not None:
                        log(f"{name} exited unexpectedly ({proc.returncode}); stopping")
                        rc = 8
                        raise KeyboardInterrupt
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown("normal" if rc == 0 else "failure")
        return rc


def main():
    p = argparse.ArgumentParser(description="Phase 5.0-R1 isolated test harness")
    p.add_argument("--fixture", required=True, help="Annex-B .h264 fixture")
    p.add_argument("--work-dir", default="/tmp/nettest")
    p.add_argument("--run-id", default="")
    p.add_argument("--rtsp-port", type=int, default=8600)
    p.add_argument("--backend-port", type=int, default=8080)
    p.add_argument("--gateway-port", type=int, default=8443)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--users", default="")
    p.add_argument("--no-gateway", action="store_true")
    p.add_argument("--scenario", default="simulated", choices=["real", "simulated"],
                   help="Evidence scenario recorded by the gateway; simulated and real "
                        "evidence must never be mixed")
    p.add_argument("--stop-timeout", type=float, default=10.0)
    args = p.parse_args()
    if not args.no_gateway and not args.users:
        p.error("--users is required unless --no-gateway is given")
    return Harness(args).run()


if __name__ == "__main__":
    sys.exit(main())
