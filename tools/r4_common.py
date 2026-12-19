#!/usr/bin/env python3
"""Shared helpers for Phase 5.0-R4 experimental tools (Jetson loopback stacks).

Only temporary directories on the Jetson (/tmp/r4build, /tmp/r4fixtures,
/tmp/r4work) are used; ~/EventCamera (the deployed product) is never modified.
All listeners bind 127.0.0.1 on the Jetson and are reached from the laptop via a
loopback-only SSH tunnel. No public port is opened.
"""
from __future__ import annotations

import hashlib
import json
import re
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_BASE = Path("/home/cuizhekai/Projects/EventCamera-R4-Evidence")
#: Remote build tree. Unique per driver process so two concurrent runs never
#: overwrite each other's compiled artefacts on the Jetson.
REMOTE_BUILD = f"/tmp/r4build-{os.getpid()}-{os.urandom(3).hex()}"
REMOTE_FIXTURES = "/tmp/r4fixtures"
REMOTE_WORK = "/tmp/r4work"
VENV_PY = ROOT / ".venv-r3" / "bin" / "python"
#: SSH host for the Jetson. The lab link to the Jetson is selectable because the
#: USB RNDIS path is known to flap (one re-enumeration was observed during the
#: 1960 s run, which froze every client for 1.55 s); R4_SSH_HOST=jetson-wifi
#: selects the stable Wi-Fi path for the measurement transport.
SSH_HOST = os.environ.get("R4_SSH_HOST", "jetson")
SSH = ["ssh", "-o", "ConnectTimeout=8", SSH_HOST]


def log(msg: str):
    print(f"[R4] {msg}", flush=True)


def ssh(cmd: str, *, check: bool = True, timeout: float = 120.0,
        input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    p = subprocess.run(SSH + [cmd], input=input_bytes, capture_output=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"ssh failed rc={p.returncode}: {cmd[:200]}\n"
                           f"stdout={p.stdout[-1500:].decode('utf-8', 'replace')}\n"
                           f"stderr={p.stderr[-1500:].decode('utf-8', 'replace')}")
    return p


def run(cmd: List[str], *, check: bool = True, timeout: Optional[float] = None,
        cwd: Optional[str] = None, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=cwd, input=input_bytes, capture_output=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}\n"
                           f"stdout={p.stdout[-1500:].decode('utf-8', 'replace')}\n"
                           f"stderr={p.stderr[-1500:].decode('utf-8', 'replace')}")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def free_local_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def remote_free_ports(n: int) -> List[int]:
    code = ("import socket\nps=[]\nwhile len(ps)<%d:\n"
            " s=socket.socket(); s.bind(('127.0.0.1',0)); p=s.getsockname()[1]\n"
            " if p not in ps: ps.append(p)\n s.close()\nprint(' '.join(map(str,ps)))\n" % n)
    out = ssh("python3 - <<'PY'\n" + code + "PY").stdout.decode().strip()
    return [int(x) for x in out.split()]


def deploy_tree(source: str = "working", sha: Optional[str] = None,
                keep_build_cache: bool = False) -> Dict[str, Any]:
    """Sync a candidate tree to /tmp/r4build on the Jetson and compile it."""
    log(f"deploying {source} {sha or ''} to {REMOTE_BUILD} and compiling ...")
    if source == "commit":
        if not sha or len(sha) != 40:
            raise RuntimeError("--source commit requires a 40-hex candidate SHA")
        tar_bytes = run(["git", "-C", str(ROOT), "archive", "--format=tar", sha]).stdout
        remote_extract = (f"rm -rf {REMOTE_BUILD} && mkdir -p {REMOTE_BUILD} && "
                          f"tar -xf - -C {REMOTE_BUILD}")
    else:
        cmd = ["tar", "-C", str(ROOT), "-cf", "-", "--exclude=.git", "--exclude=.venv-r3",
               "--exclude=results", "--exclude=.workbuddy", "--exclude=__pycache__",
               "--exclude=build", "--exclude=*.pyc", "."]
        tar_bytes = run(cmd).stdout
        remote_extract = (f"rm -rf {REMOTE_BUILD} && mkdir -p {REMOTE_BUILD} && "
                          f"tar -xf - -C {REMOTE_BUILD}")
    t0 = time.time()
    p = ssh(f"{remote_extract} && cd {REMOTE_BUILD} && make -j4 2>&1 | tail -6 && "
            f"sha256sum build/event_sim", timeout=600, input_bytes=tar_bytes)
    out = p.stdout.decode("utf-8", "replace").strip().splitlines()
    bin_sha = out[-1].split()[0] if out else ""
    # hash of frontend + verifier tool sources shipped to the Jetson temp tree
    src_hash = ssh(f"cd {REMOTE_BUILD} && find netcam tools -type f \\( -name '*.py' -o -name '*.js' "
                   f"-o -name '*.html' \\) | sort | xargs sha256sum | sha256sum").stdout.decode().split()[0]
    log(f"deployed in {time.time() - t0:.1f}s binary_sha={bin_sha[:12]} tree_hash={src_hash[:12]}")
    return {"remote_dir": REMOTE_BUILD, "binary_sha256": bin_sha, "tree_hash": src_hash,
            "source": source, "sha": sha, "ssh_host": SSH_HOST}


def ensure_fixture(mode: str = "main", frames: Optional[int] = None) -> Dict[str, Any]:
    """Generate (once) and cache an R4 synthetic H.264 fixture on the Jetson."""
    if frames is None:
        frames = {"main": 750, "detail": 60, "static": 60, "detect": 60}[mode]
    name = f"{mode}_{frames}.h264"
    path = f"{REMOTE_FIXTURES}/{name}"
    exists = ssh(f"test -s {path} && echo yes || echo no").stdout.decode().strip() == "yes"
    if not exists:
        ssh(f"mkdir -p {REMOTE_FIXTURES}")
        log(f"generating fixture {mode} frames={frames} on Jetson (first time only) ...")
        p = ssh(f"cd {REMOTE_BUILD} && python3 -B tools/make_r4_fixture.py --mode {mode} "
                f"--out {path} --frames {frames}", timeout=600)
        log(p.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    sha = ssh(f"sha256sum {path}").stdout.decode().split()[0]
    size = int(ssh(f"stat -c %s {path}").stdout.decode().strip())
    return {"path": path, "sha256": sha, "bytes": size, "frames": frames,
            "fps": 25, "mode": mode}


def write_users(rdir: str) -> str:
    path = f"{rdir}/users.json"
    code = (
        "import sys,json,os\n"
        f"sys.path.insert(0,'{REMOTE_BUILD}')\n"
        "from netcam.auth import hash_password\n"
        "d={'users':[\n"
        " {'username':'viewer1','role':'viewer','password_hash':hash_password('viewer-password-1')},\n"
        " {'username':'admin1','role':'admin','password_hash':hash_password('admin-password-1')}]}\n"
        f"open({path!r},'w').write(json.dumps(d)); os.chmod({path!r},0o600)\n"
    )
    ssh("python3 - <<'PY'\n" + code + "PY")
    return path


def http_json(base: str, path: str, method: str = "GET", body: Any = None,
              token: Optional[str] = None, timeout: float = 10.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw or "{}")
        except Exception:
            return e.code, {"raw": raw[:300]}


class JetsonStack:
    """One owned Jetson temporary stack (mock RTSP + backend + gateway + tunnel)."""

    def __init__(self, *, name: str, fixture: Dict[str, Any], run_id: str, candidate_sha: str,
                 duration_s: float = 200.0, scenario: str = "simulated",
                 backend_extra: str = "--no-trt --no-export --cpu",
                 mock_extra: str = "", gateway_extra: str = "",
                 start_mock: bool = True, start_backend: bool = True,
                 chdir_build: bool = True):
        self.name = name
        self.fixture = fixture
        self.run_id = run_id
        self.candidate_sha = candidate_sha
        self.duration_s = duration_s
        self.scenario = scenario
        self.backend_extra = backend_extra
        self.mock_extra = mock_extra
        self.gateway_extra = gateway_extra
        self.start_mock = start_mock
        self.start_backend = start_backend
        # unique per run: a crashed/parallel run must never share a work dir,
        # otherwise one run's cleanup can kill the other run's processes
        token = re.sub(r"[^A-Za-z0-9_.-]", "", run_id)[:24] or "run"
        self.rdir = f"{REMOTE_WORK}/{name}-{token}"
        self.pids: Dict[str, int] = {}
        self.tunnel: Optional[subprocess.Popen] = None
        self.ports: Dict[str, int] = {}
        self.base = ""
        self.log_dir_remote = f"{self.rdir}/logs"

    def _sh(self, cmd: str, check: bool = True, timeout: float = 60.0):
        return ssh(cmd, check=check, timeout=timeout)

    def start(self):
        self._sh(f"rm -rf {self.rdir} && mkdir -p {self.rdir}/logs && rm -f {self.rdir}/*.pid")
        write_users(self.rdir)
        rtsp, be, gw = remote_free_ports(3)
        self.ports = {"rtsp": rtsp, "backend": be, "gateway": gw}
        cwd = f"cd {REMOTE_BUILD}; "
        if self.start_mock:
            mock_cmd = (
                f"{cwd}nohup python3 -B tools/mock_rtsp_source.py --fixture {self.fixture['path']} "
                f"--host 127.0.0.1 --port {rtsp} --path test --fps 25 "
                f"--max-seconds {int(self.duration_s + 400)} --quiet {self.mock_extra} "
                f"> {self.rdir}/mock.log 2>&1 < /dev/null & echo $! > {self.rdir}/mock.pid"
            )
            self._sh(mock_cmd)
            time.sleep(1.0)
        if self.start_backend:
            be_cmd = (
                f"{cwd}nohup ./build/event_sim --source rtsp://127.0.0.1:{rtsp}/test "
                f"--port {be} --bind 127.0.0.1 {self.backend_extra} "
                f"> {self.rdir}/backend.log 2>&1 < /dev/null & echo $! > {self.rdir}/backend.pid"
            )
            self._sh(be_cmd)
            time.sleep(2.5)
        gw_cmd = (
            f"{cwd}nohup python3 -B netcam/gateway.py --host 127.0.0.1 --port {gw} "
            f"--backend-host 127.0.0.1 --backend-port {be} --users {self.rdir}/users.json "
            f"--log-dir {self.rdir}/logs --run-id {self.run_id} --candidate-sha {self.candidate_sha} "
            f"--scenario {self.scenario} --health-interval 5 {self.gateway_extra} "
            f"> {self.rdir}/gateway.log 2>&1 < /dev/null & echo $! > {self.rdir}/gateway.pid"
        )
        self._sh(gw_cmd)
        time.sleep(1.5)
        for n in ("mock", "backend", "gateway"):
            r = self._sh(f"cat {self.rdir}/{n}.pid 2>/dev/null || true", check=False).stdout.decode().strip()
            if r.isdigit():
                self.pids[n] = int(r)
        self.local_port = free_local_port()
        self.tunnel = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
             "-L", f"127.0.0.1:{self.local_port}:127.0.0.1:{gw}", SSH_HOST],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.base = f"http://127.0.0.1:{self.local_port}"
        deadline = time.time() + 30
        last = None
        while time.time() < deadline:
            if self.tunnel.poll() is not None:
                raise RuntimeError("ssh tunnel exited: " + self.tunnel.stderr.read().decode()[:300])
            try:
                with urllib.request.urlopen(self.base + "/api/v1/health", timeout=2) as r:
                    h = json.loads(r.read().decode())
                last = h
                if h.get("status") == "ok" and h.get("backend_reachable") and h.get("stream_state") == "online":
                    self.health = h
                    return self
            except Exception as exc:
                last = str(exc)
            time.sleep(0.35)
        raise RuntimeError(f"stack {self.name} not online: {last}")

    @property
    def gateway_port(self):
        return self.ports.get("gateway")

    def backend_stats(self, timeout: float = 4.0) -> Dict[str, Any]:
        code = (f"import urllib.request\nprint(urllib.request.urlopen("
                f"'http://127.0.0.1:{self.ports.get('backend')}/api/stats',"
                f"timeout={timeout}).read().decode())")
        for _ in range(3):
            p = ssh("python3 - <<'PY'\n" + code + "\nPY", check=False)
            try:
                return json.loads(p.stdout.decode())
            except Exception:
                time.sleep(0.3)
        return {}

    def system_sample(self) -> Dict[str, Any]:
        code = (
            "import json,time\n"
            "def rd(p):\n"
            "    try: return open(p).read().strip()\n"
            "    except Exception: return ''\n"
            "load=rd('/proc/loadavg').split()\n"
            "mem={}\n"
            "for l in rd('/proc/meminfo').splitlines():\n"
            "    k,_,v=l.partition(':'); mem[k]=v.strip()\n"
            "cpu=None\n"
        )
        # use /proc/stat delta computed remotely via two reads is complex; return load+mem+thermal
        code = (
            "import json\n"
            "mem={}\n"
            "for l in open('/proc/meminfo'):\n"
            "    k,_,v=l.partition(':')\n"
            "    if k in ('MemTotal','MemAvailable'): mem[k]=int(v.split()[0])//1024\n"
            "load=[float(x) for x in open('/proc/loadavg').read().split()[:3]]\n"
            "therm={}\n"
            "import glob\n"
            "for z in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):\n"
            "    try: therm[z.rsplit('/',1)[-1][-5:]]=int(open(z+'/temp').read())//1000\n"
            "    except Exception: pass\n"
            "print(json.dumps({'mem_avail_mib':mem.get('MemAvailable'),'mem_total_mib':mem.get('MemTotal'),'load':load,'therm_c':therm}))\n"
        )
        p = ssh("python3 - <<'PY'\n" + code + "\nPY", check=False)
        try:
            return json.loads(p.stdout.decode().strip().splitlines()[-1])
        except Exception:
            return {}

    def kill_pid(self, pid: int):
        ssh(f"kill {pid} 2>/dev/null || true", check=False)

    def restart_backend(self, log_name: str = "backend_restart.log") -> int:
        rtsp, be = self.ports["rtsp"], self.ports["backend"]
        cmd = (f"cd {REMOTE_BUILD}; nohup ./build/event_sim --source rtsp://127.0.0.1:{rtsp}/test "
               f"--port {be} --bind 127.0.0.1 {self.backend_extra} "
               f"> {self.rdir}/{log_name} 2>&1 < /dev/null & echo $! > {self.rdir}/backend_restart.pid")
        ssh(cmd)
        time.sleep(0.8)
        pid = int(ssh(f"cat {self.rdir}/backend_restart.pid").stdout.decode().strip())
        self.pids["backend"] = pid
        return pid

    def restart_gateway(self) -> int:
        gw, be = self.ports["gateway"], self.ports["backend"]
        cmd = (f"cd {REMOTE_BUILD}; nohup python3 -B netcam/gateway.py --host 127.0.0.1 --port {gw} "
               f"--backend-host 127.0.0.1 --backend-port {be} --users {self.rdir}/users.json "
               f"--log-dir {self.rdir}/logs --run-id {self.run_id} --candidate-sha {self.candidate_sha} "
               f"--scenario {self.scenario} --health-interval 5 {self.gateway_extra} "
               f"> {self.rdir}/gateway_restart.log 2>&1 < /dev/null & echo $! > {self.rdir}/gateway_restart.pid")
        ssh(cmd)
        time.sleep(1.2)
        pid = int(ssh(f"cat {self.rdir}/gateway_restart.pid").stdout.decode().strip())
        self.pids["gateway"] = pid
        return pid

    def collect_logs(self, evidence_root: Path, runtime_dir: Optional[Path] = None):
        """Copy all gateway logs and runtime logs into the evidence/runtime dirs."""
        evidence_root = Path(evidence_root)
        (evidence_root / "logs").mkdir(parents=True, exist_ok=True)
        if runtime_dir is not None:
            Path(runtime_dir).mkdir(parents=True, exist_ok=True)
        tar_local = (Path(runtime_dir) if runtime_dir else evidence_root) / "remote_collect.tar"
        with tar_local.open("wb") as f:
            subprocess.run(SSH + [f"cd {self.rdir} && tar -cf - . 2>/dev/null || true"],
                           stdout=f, stderr=subprocess.DEVNULL, timeout=60)
        import tarfile
        if tar_local.stat().st_size > 0:
            with tarfile.open(tar_local) as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    name = os.path.basename(m.name)
                    if name.endswith(".pid") or name in ("users.json",):
                        continue
                    if m.name.startswith("./logs/"):
                        dest = evidence_root / "logs" / name
                    else:
                        if runtime_dir is None:
                            continue
                        dest = Path(runtime_dir) / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    data = tf.extractfile(m).read()
                    dest.write_bytes(data)
            try:
                tar_local.unlink()
            except OSError:
                pass

    def _owned_pids(self) -> List[int]:
        """PIDs that provably belong to THIS stack.

        Ownership needs two independent facts, both required:
          * the PID is recorded in one of this stack's pid files, or its command
            line references one of this stack's unique ports, and
          * the live command line of that PID still references one of those
            ports (guards against PID reuse after another run recycled it).

        Never matches on the shared build directory: a concurrent run must not
        be able to kill (or be killed by) an unrelated stack.
        """
        ports = [str(p) for p in self.ports.values() if p]
        if not ports:
            return []
        alt = "|".join(re.escape(p) for p in ports)
        pid_files = ("mock", "backend", "gateway", "backend_restart", "gateway_restart")
        cmd = (f"for n in {' '.join(pid_files)}; do f={self.rdir}/$n.pid; "
               f"[ -f $f ] && cat $f; done; echo ---; "
               f"ps -eo pid,args | grep -E 'event_sim|mock_rtsp_source|gateway.py' | "
               f"grep -E -- '--port ({alt})($| )' | grep -v grep || true")
        out = ssh(cmd, check=False).stdout.decode("utf-8", "replace")
        head, _, tail = out.partition("---")
        candidates: List[int] = []
        for tok in head.split():
            if tok.isdigit() and int(tok) not in candidates:
                candidates.append(int(tok))
        for line in tail.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) not in candidates:
                candidates.append(int(parts[0]))
        owned: List[int] = []
        for pid in candidates:
            live = ssh(f"tr '\\0' ' ' < /proc/{pid}/cmdline 2>/dev/null || true",
                       check=False).stdout.decode("utf-8", "replace")
            if any(f"--port {p}" in live for p in ports):
                owned.append(pid)
        return owned

    def stop(self) -> Dict[str, Any]:
        killed = []
        ports = [str(p) for p in self.ports.values() if p]
        alt = "|".join(re.escape(p) for p in ports) if ports else "NO_PORTS"
        pids = self._owned_pids()
        for pid in pids:
            ssh(f"kill {pid} 2>/dev/null || true", check=False)
            killed.append(pid)
        time.sleep(1.0)
        # re-verify ownership before any SIGKILL (the PID may have been recycled)
        for pid in pids:
            live = ssh(f"tr '\\0' ' ' < /proc/{pid}/cmdline 2>/dev/null || true",
                       check=False).stdout.decode("utf-8", "replace")
            if any(f"--port {p}" in live for p in ports):
                ssh(f"kill -9 {pid} 2>/dev/null || true", check=False)
        time.sleep(0.8)
        leftover = ssh(
            f"ps -eo pid,args | grep -E 'event_sim|mock_rtsp_source|gateway.py' | "
            f"grep -E -- '--port ({alt})($| )' | grep -v grep || true", check=False
        ).stdout.decode("utf-8", "replace").strip()
        if self.tunnel is not None:
            try:
                self.tunnel.terminate()
                self.tunnel.wait(timeout=5)
            except Exception:
                try:
                    self.tunnel.kill()
                except Exception:
                    pass
            self.tunnel = None
        return {"killed_pids": killed, "leftover_after_stop": leftover.splitlines() if leftover else [],
                "stopped_unix": time.time(), "owned_pids_matched": len(pids)}

def seal_evidence(evidence_root: Path) -> Dict[str, Any]:
    root = Path(evidence_root)
    entries = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.name == "input_manifest.json":
            continue
        rel = fp.relative_to(root).as_posix()
        entries.append({"path": rel, "sha256": sha256_file(fp), "bytes": fp.stat().st_size})
    manifest = {"schema_revision": "p50r4-inputs", "sealed_unix": time.time(),
                "note": "seals original inputs only; generated reports stay outside evidence root",
                "files": entries}
    mp = root / "input_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"manifest": str(mp), "sha256": sha256_file(mp), "files": len(entries),
            "bytes": sum(e["bytes"] for e in entries)}


def write_run_manifest(evidence_root: Path, *, run_id: str, candidate_sha: str,
                       scenario: str, gateway_clock_id: str, input_spec: Dict[str, Any],
                       extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from sys import path as _sp
    evtest_dir = str(ROOT / "tools" / "p50r2_evtest")
    if evtest_dir not in _sp:
        _sp.insert(0, evtest_dir)
    from evtest import watch_r4_spec as S
    manifest = {
        "schema_revision": S.R4_SCHEMA, "mode": S.R4_MODE, "run_id": run_id,
        "candidate_sha": candidate_sha, "scenario": scenario,
        "gateway_clock_id": gateway_clock_id,
        "input": input_spec,
        "terminals": [dict(t) for t in S.TERMINAL_PLAN],
        "plan": {"version": S.PLAN_VERSION, "probe_interval_s": 2.0,
                 "capture_per_segment_min": 1, "segments": 6},
        "thresholds": dict(S.THRESHOLDS),
    }
    if extra:
        manifest.update(extra)
    p = Path(evidence_root) / "run_manifest.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def gateway_clock_id_from_logs(evidence_logs: Path) -> str:
    p = Path(evidence_logs) / "client_sessions.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                g = json.loads(line).get("gateway_clock_id")
            except Exception:
                continue
            if isinstance(g, str) and g.startswith("gwc_"):
                return g
    return ""


def cleanup_stale_remote_work(keep: str = "") -> Dict[str, Any]:
    """Remove our own temporary workspace dirs left by crashed runs (never ~/EventCamera).

    A directory is only removed when none of the PIDs it recorded are still
    alive, so a directory belonging to a running stack is never touched.
    """
    keep = keep or ""
    cmd = (f"for d in {REMOTE_WORK}/*; do "
           f"[ -d \"$d\" ] || continue; "
           f"case \"$d\" in *{keep}*) continue;; esac; "
           f"live=0; "
           f"for f in \"$d\"/*.pid; do [ -f \"$f\" ] || continue; "
           f"p=$(cat \"$f\" 2>/dev/null); "
           f"[ -n \"$p\" ] && [ -d \"/proc/$p\" ] && live=1; done; "
           f"[ $live -eq 0 ] && rm -rf \"$d\" && echo REMOVED:$d; done")
    out = ssh(cmd, check=False).stdout.decode("utf-8", "replace")
    return {"removed": [l.split(":", 1)[1] for l in out.splitlines() if l.startswith("REMOVED:")]}
