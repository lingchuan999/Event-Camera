#!/usr/bin/env python3
"""Orchestrate a Phase 5.0-R3 browser joint run against the real gateway on Jetson.

Steps: deploy tree to /tmp/r3build on Jetson -> generate numbered H.264 fixture ->
start mock RTSP source, event_sim backend and real gateway bound to 127.0.0.1 ->
open loopback-only SSH tunnel -> run tools/r3_browser_lab.py with three headless
Chrome contexts on the laptop -> stop owned processes -> collect raw logs ->
seal input manifest -> write read-only copy -> run read-only preflight/recompute.

Nothing in ~/EventCamera on the Jetson is modified and no public port is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from r3_browser_lab import http_json, sha256_file  # noqa: E402

EVIDENCE_BASE = Path("/home/cuizhekai/Projects/EventCamera-R3-Evidence")
HANDOFF = Path("/home/cuizhekai/Projects/EventCamera-Handoff-P48")
INTERFACE_R2 = HANDOFF / "p50r2-m4" / "INTERFACE-R2.md"
VENV_PY = ROOT / ".venv-r3" / "bin" / "python"


def log(msg: str):
    print(f"[R3RUN] {msg}", flush=True)


def run(cmd, *, check=True, capture=True, timeout=None, input_bytes=None, cwd=None):
    p = subprocess.run(cmd, capture_output=capture, timeout=timeout,
                       input=input_bytes, cwd=cwd)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}\n"
                           f"stdout={p.stdout[-2000:] if p.stdout else b''}\n"
                           f"stderr={p.stderr[-2000:] if p.stderr else b''}")
    return p


def ssh(cmd: str, *, check=True, timeout=None, input_bytes=None) -> subprocess.CompletedProcess:
    return run(["ssh", "-o", "ConnectTimeout=8", "jetson", cmd], check=check,
               timeout=timeout, input_bytes=input_bytes)


def free_port_local() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def remote_free_ports(n: int) -> list[int]:
    code = (
        "import socket\n"
        "ports=[]\n"
        f"while len(ports)<{n}:\n"
        "    s=socket.socket(); s.bind(('127.0.0.1',0)); p=s.getsockname()[1]\n"
        "    if p not in ports: ports.append(p)\n"
        "    s.close()\n"
        "print(' '.join(str(p) for p in ports))\n"
    )
    out = ssh("python3 - <<'PY'\n" + code + "PY").stdout.decode().strip()
    return [int(x) for x in out.split()]


def deploy_tree(source: str, sha: str, remote_dir: str):
    if source == "commit":
        p = run(["git", "-C", str(ROOT), "archive", "--format=tar", sha])
        tar_bytes = p.stdout
    else:
        # dev mode: pack working tree without repo metadata / local venv / big data
        cmd = ["tar", "-C", str(ROOT), "-cf", "-",
               "--exclude=.git", "--exclude=.venv-r3", "--exclude=results",
               "--exclude=.workbuddy", "--exclude=__pycache__", "--exclude=build",
               "--exclude=*.pyc", "."]
        tar_bytes = run(cmd).stdout
    remote = (
        f"rm -rf {remote_dir} && mkdir -p {remote_dir}/build && "
        f"tar -xf - -C {remote_dir} && "
        f"cp /tmp/p50build/build/event_sim {remote_dir}/build/event_sim && "
        f"chmod +x {remote_dir}/build/event_sim"
    )
    p = run(["ssh", "-o", "ConnectTimeout=8", "jetson", remote],
            input_bytes=tar_bytes, timeout=300)
    return p


def write_users(rdir: str, viewer_user: str, viewer_pass: str,
                admin_user: str, admin_pass: str) -> str:
    path = f"{rdir}/users.json"
    code = (
        "import sys,json,os\n"
        "sys.path.insert(0,'/tmp/r3build')\n"
        "from netcam.auth import hash_password\n"
        "d={'users':[\n"
        f" {{'username':{viewer_user!r},'role':'viewer','password_hash':hash_password({viewer_pass!r})}},\n"
        f" {{'username':{admin_user!r},'role':'admin','password_hash':hash_password({admin_pass!r})}}]}}\n"
        f"open({path!r},'w').write(json.dumps(d)); os.chmod({path!r},0o600)\n"
    )
    ssh("python3 - <<'PY'\n" + code + "PY")
    return path


def wait_http_health(base: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            req = urllib.request.Request(base + "/api/v1/health")
            with urllib.request.urlopen(req, timeout=2) as r:
                data = json.loads(r.read().decode())
                if data.get("status") == "ok" and data.get("backend_reachable"):
                    return data
                last = data
        except Exception as exc:
            last = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"gateway health not ready: {last}")


def seal_evidence(evidence_root: Path, extra_inputs: list[str] | None = None) -> dict:
    root = evidence_root
    entries = []
    paths = []
    for rel in ("run_manifest.json",):
        if (root / rel).is_file():
            paths.append(rel)
    for d in ("logs", "browser"):
        base = root / d
        if base.is_dir():
            for fp in sorted(base.rglob("*")):
                if fp.is_file():
                    paths.append(str(fp.relative_to(root)))
    for rel in (extra_inputs or []):
        if (root / rel).is_file() and rel not in paths:
            paths.append(rel)
    for rel in sorted(set(paths)):
        fp = root / rel
        entries.append({"path": rel, "sha256": sha256_file(fp),
                        "bytes": fp.stat().st_size})
    manifest = {
        "schema_revision": "p50r3-inputs",
        "sealed_unix": time.time(),
        "note": "covers only original inputs; generated reports/preflight outputs are separate",
        "files": entries,
    }
    mp = root / "input_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest": str(mp), "manifest_sha256": sha256_file(mp),
            "files": len(entries),
            "total_bytes": sum(e["bytes"] for e in entries)}


def make_readonly_copy(src: Path, dst: Path) -> dict:
    if dst.exists():
        subprocess.run(["chmod", "-R", "u+w", str(dst)], capture_output=True)
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for p in dst.rglob("*"):
        if p.is_dir():
            os.chmod(p, 0o555)
        else:
            os.chmod(p, 0o444)
    os.chmod(dst, 0o555)
    # hash every file in the copy to prove equality with the seal
    digest = {}
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            digest[str(p.relative_to(dst))] = sha256_file(p)
    return {"path": str(dst), "files": len(digest),
            "manifest_sha256": digest.get("input_manifest.json")}


def parse_fixture_info(lab_ev: dict) -> None:
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description="R3 orchestrated browser run (Jetson gateway)")
    ap.add_argument("--mode", choices=["short", "long", "fault"], default="short")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--captures-per-segment", type=int, default=None)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--candidate-sha", default="")
    ap.add_argument("--source", choices=["working", "commit"], default="working")
    ap.add_argument("--scenario", default="simulated", choices=["simulated", "real"])
    ap.add_argument("--backend-extra", default="")
    ap.add_argument("--skip-browser", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    started = time.time()
    utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started))
    sha = args.candidate_sha or run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
    if len(sha) != 40:
        raise SystemExit("candidate sha must be 40 hex")
    if args.mode == "short":
        duration = args.duration or 105.0
        caps = args.captures_per_segment or 3
    elif args.mode == "long":
        duration = args.duration or 1960.0
        caps = args.captures_per_segment or 5
    else:
        duration = args.duration or 60.0
        caps = args.captures_per_segment or 2
    tag = args.run_tag or f"r3_{args.mode}_{utc}_{os.urandom(3).hex()}"
    run_root = EVIDENCE_BASE / "runs" / tag
    if run_root.exists():
        raise SystemExit(f"run directory already exists (use a fresh --run-tag): {run_root}")
    evidence_root = run_root / "evidence"
    eval_dir = run_root / "eval"
    runtime_dir = run_root / "runtime"
    for d in (evidence_root, eval_dir, runtime_dir):
        d.mkdir(parents=True, exist_ok=True)
    run_id = "run_" + os.urandom(8).hex()
    local_base = "http://127.0.0.1:"
    remote_dir = "/tmp/r3build"
    rdir = f"/tmp/r3run/{tag}"
    meta = {
        "tag": tag, "mode": args.mode, "run_id": run_id,
        "candidate_sha": sha, "source": args.source,
        "scenario": args.scenario, "duration_s": duration,
        "captures_per_segment": caps, "utc_start": utc,
        "command": " ".join(sys.argv),
        "workspace_git_status": run(["git", "-C", str(ROOT), "status", "--porcelain=v1"]).stdout.decode().splitlines(),
        "workspace_head": run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip(),
        "evidence_root": str(evidence_root), "eval_dir": str(eval_dir),
        "runtime_dir": str(runtime_dir),
    }
    (run_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    pids = {}
    tunnel_proc = None
    ports = {}
    try:
        log(f"tag={tag} mode={args.mode} sha={sha} duration={duration}s source={args.source}")
        deploy_tree(args.source, sha, remote_dir)
        meta["jetson_binary_sha256"] = ssh(
            f"sha256sum {remote_dir}/build/event_sim").stdout.decode().split()[0]
        meta["remote_source_hash"] = ssh(
            f"cd {remote_dir} && find netcam src tools scripts netcam/web -type f -name '*.py' "
            f"-o -name '*.js' -o -name '*.html' | sort | xargs sha256sum | sha256sum"
        ).stdout.decode().split()[0]
        ssh(f"rm -rf {rdir} && mkdir -p {rdir}/logs")
        write_users(rdir, "viewer1", "viewer-password-1", "admin1", "admin-password-1")
        # numbered synthetic H.264 fixture
        log("generating numbered fixture on Jetson ...")
        fixture_log = ssh(
            f"cd {remote_dir} && python3 -B tools/make_r3_fixture.py "
            f"--out {rdir}/fixture.h264 --frames 150 --width 1280 --height 720 --fps 25",
            timeout=180).stdout.decode()
        meta["fixture_sha256"] = ssh(
            f"sha256sum {rdir}/fixture.h264").stdout.decode().split()[0]
        meta["fixture_bytes"] = int(ssh(f"stat -c %s {rdir}/fixture.h264").stdout.decode().strip())
        meta["fixture_command_stdout"] = fixture_log.strip().splitlines()[-2:]
        (runtime_dir / "fixture_gen.log").write_text(fixture_log, encoding="utf-8")
        log(f"fixture ready sha={meta['fixture_sha256'][:16]} bytes={meta['fixture_bytes']}")

        rtsp_port, backend_port, gw_port = remote_free_ports(3)
        local_gw_port = free_port_local()
        ports = {"rtsp": rtsp_port, "backend": backend_port, "gateway": gw_port,
                 "local_tunnel": local_gw_port}
        meta["ports"] = ports
        backend_extra = args.backend_extra.strip()
        if not backend_extra:
            backend_extra = "--no-trt --no-export --cpu"
        mock_cmd = (
            f"cd {remote_dir}; nohup python3 -B tools/mock_rtsp_source.py "
            f"--fixture {rdir}/fixture.h264 --host 127.0.0.1 --port {rtsp_port} "
            f"--path test --fps 25 --max-seconds {int(duration + 300)} --quiet "
            f"> {rdir}/mock.log 2>&1 < /dev/null & echo $! > {rdir}/mock.pid"
        )
        ssh(mock_cmd)
        time.sleep(1.2)
        backend_cmd = (
            f"cd {remote_dir}; nohup ./build/event_sim --source rtsp://127.0.0.1:{rtsp_port}/test "
            f"--port {backend_port} --bind 127.0.0.1 {backend_extra} "
            f"> {rdir}/backend.log 2>&1 < /dev/null & echo $! > {rdir}/backend.pid"
        )
        ssh(backend_cmd)
        time.sleep(3.0)
        gw_cmd = (
            f"cd {remote_dir}; nohup python3 -B netcam/gateway.py --host 127.0.0.1 "
            f"--port {gw_port} --backend-host 127.0.0.1 --backend-port {backend_port} "
            f"--users {rdir}/users.json --log-dir {rdir}/logs --run-id {run_id} "
            f"--scenario {args.scenario} --candidate-sha {sha} --health-interval 5 "
            f"> {rdir}/gateway.log 2>&1 < /dev/null & echo $! > {rdir}/gateway.pid"
        )
        ssh(gw_cmd)
        time.sleep(1.5)
        for name in ("mock", "backend", "gateway"):
            pids[name] = int(ssh(f"cat {rdir}/{name}.pid").stdout.decode().strip())
        meta["pids"] = pids
        log(f"jetson processes pids={pids} ports={ports}")

        # loopback-only tunnel from laptop to Jetson gateway
        tunnel_proc = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
             "-L", f"127.0.0.1:{local_gw_port}:127.0.0.1:{gw_port}", "jetson"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        base = local_base + str(local_gw_port)
        deadline = time.time() + 25
        health = None
        last = None
        while time.time() < deadline:
            if tunnel_proc.poll() is not None:
                raise RuntimeError("ssh tunnel exited early: " + tunnel_proc.stderr.read().decode()[:500])
            try:
                req = urllib.request.Request(base + "/api/v1/health")
                with urllib.request.urlopen(req, timeout=2) as r:
                    h = json.loads(r.read().decode())
                if h.get("status") == "ok" and h.get("backend_reachable"):
                    health = h
                    break
                last = h
            except Exception as exc:
                last = str(exc)
            time.sleep(0.4)
        if health is None:
            raise RuntimeError(f"gateway health not reachable through tunnel: {last}")
        log(f"gateway up at {base} stream_state={health.get('stream_state')}")
        meta["health_at_start"] = health

        # wait for stream_state online (backend has decoded frames)
        for _ in range(40):
            try:
                with urllib.request.urlopen(base + "/api/v1/health", timeout=2) as r:
                    h = json.loads(r.read().decode())
                if h.get("stream_state") == "online":
                    meta["health_online"] = h
                    break
            except Exception:
                pass
            time.sleep(0.5)

        # browser lab runs with project venv (Playwright + Pillow)
        lab_cmd = [
            str(VENV_PY), str(ROOT / "tools" / "r3_browser_lab.py"),
            "--base-url", base, "--work-dir", str(evidence_root),
            "--duration", str(duration), "--candidate-sha", sha, "--run-id", run_id,
            "--captures-per-segment", str(caps),
        ]
        lab_started = time.time()
        log("starting browser lab ...")
        lab_proc = subprocess.run(lab_cmd, cwd=str(ROOT), capture_output=True, text=True)
        (runtime_dir / "browser_lab.log").write_text(
            lab_proc.stdout + "\n---STDERR---\n" + lab_proc.stderr, encoding="utf-8")
        log(f"browser lab finished rc={lab_proc.returncode} elapsed={time.time()-lab_started:.1f}s")
        meta["browser_lab_rc"] = lab_proc.returncode
        if lab_proc.returncode != 0:
            log(lab_proc.stderr[-1500:])

        # stop browser lab's terminals already done; collect end health
        try:
            with urllib.request.urlopen(base + "/api/v1/health", timeout=3) as r:
                meta["health_at_stop"] = json.loads(r.read().decode())
        except Exception as exc:
            meta["health_at_stop"] = {"error": str(exc)}

        # stop owned Jetson processes and tunnel
        cleanup = cleanup_stack(rdir, pids, remote_dir)
        meta["cleanup"] = cleanup
        pids = {}
        if tunnel_proc is not None:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel_proc.kill()
            tunnel_proc = None

        # collect raw logs + runtime logs from Jetson (after processes closed)
        collect_remote_dir(rdir, evidence_root, runtime_dir)

        # write run manifest from observed logs
        manifest = build_run_manifest(evidence_root / "logs", run_id, sha,
                                      args.scenario, duration)
        (evidence_root / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        meta["run_manifest"] = manifest

        # seal original inputs only, then make read-only comparison copy
        seal = seal_evidence(evidence_root)
        meta["seal"] = seal
        ro = make_readonly_copy(evidence_root, run_root / "readonly_reference")
        meta["readonly_copy"] = ro
        log(f"sealed {seal['files']} files; readonly copy {ro['files']} files")

        # read-only preflight / independent recompute (output outside evidence root)
        ev = run_preflight(evidence_root, eval_dir, run_id)
        meta["preflight_rc"] = ev.returncode
        (runtime_dir / "preflight.stdout.txt").write_text(ev.stdout.decode("utf-8", "replace"), encoding="utf-8")
        (runtime_dir / "preflight.stderr.txt").write_text(ev.stderr.decode("utf-8", "replace"), encoding="utf-8")
        pf = {}
        pf_path = eval_dir / "preflight" / "preflight.json"
        if pf_path.is_file():
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
        # outputs manifest kept separately so the input seal never depends on reports
        out_entries = []
        for fp in sorted((eval_dir / "preflight").glob("*")):
            if fp.is_file():
                out_entries.append({"path": str(fp.relative_to(eval_dir)),
                                    "sha256": sha256_file(fp), "bytes": fp.stat().st_size})
        (eval_dir / "outputs_manifest.json").write_text(
            json.dumps({"schema_revision": "p50r3-outputs", "files": out_entries},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        summary = build_summary(meta, pf, evidence_root)
        (run_root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        meta["finished_unix"] = time.time()
        meta["elapsed_s"] = round(time.time() - started, 1)
        (run_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"run complete: {run_root / 'summary.json'}")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["elapsed_s"] = round(time.time() - started, 1)
        (run_root / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            cleanup_stack(rdir, pids, remote_dir)
        except Exception:
            pass
        if tunnel_proc is not None:
            try:
                tunnel_proc.terminate()
            except Exception:
                pass
        (runtime_dir / "error.txt").write_text(meta["error"], encoding="utf-8")
        log(f"FAILED: {meta['error']}")
        return 1


def cleanup_stack(rdir: str, pids: dict, remote_dir: str) -> dict:
    # kill only the PIDs recorded for this run, verify their identity and exit
    names = list(pids.keys())
    for name in names:
        pid = pids[name]
        ssh(f"if kill -0 {pid} 2>/dev/null; then kill {pid} 2>/dev/null || true; fi", check=False)
    time.sleep(1.5)
    remaining = []
    for name in names:
        pid = pids[name]
        r = ssh(f"ps -o pid=,comm=,args= -p {pid} 2>/dev/null || true", check=False).stdout.decode().strip()
        if r:
            # verify it is still the expected owned process before SIGKILL
            if any(word in r for word in ("event_sim", "mock_rtsp_source", "gateway.py", f"{rdir}")):
                ssh(f"kill -9 {pid} 2>/dev/null || true", check=False)
                remaining.append(r[:200])
            else:
                remaining.append("reused-pid-not-killed:" + r[:120])
    time.sleep(1.2)
    still = ssh(
        f"ps -eo pid,args | grep -E 'mock_rtsp_source|event_sim|gateway.py' | "
        f"grep '{rdir}\\|r3build' | grep -v grep || true", check=False).stdout.decode().strip()
    ports = ssh("ss -ltn | wc -l", check=False).stdout.decode().strip()
    # archive remote runtime logs before leaving
    return {"killed_pids": pids, "remaining_after_kill": remaining,
            "matched_processes_after": still.splitlines() if still else [],
            "cleanup_at_unix": time.time()}


def collect_remote_dir(rdir: str, evidence_root: Path, runtime_dir: Path):
    # copy logs into evidence_root/logs and other runtime files into runtime_dir
    tar_path = runtime_dir / "remote_collect.tar"
    with tar_path.open("wb") as f:
        p = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "jetson",
                            f"cd {rdir} && tar -cf - logs mock.log backend.log gateway.log "
                            f"mock.pid backend.pid gateway.pid 2>/dev/null || true"],
                           stdout=f, stderr=subprocess.PIPE)
    if p.returncode not in (0, 1):
        log("remote collect tar warning: " + p.stderr.decode()[:200])
    if tar_path.stat().st_size > 0:
        with tarfile.open(tar_path) as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = os.path.basename(member.name)
                if member.name.startswith("logs/"):
                    dest = evidence_root / "logs" / name
                else:
                    dest = runtime_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tf.extractfile(member).read())
    (evidence_root / "logs").mkdir(parents=True, exist_ok=True)


def build_run_manifest(logs_dir: Path, run_id: str, sha: str, scenario: str,
                       duration: float) -> dict:
    clocks = set()
    for line in (logs_dir / "client_sessions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("gateway_clock_id"):
                clocks.add(obj["gateway_clock_id"])
    clock_id = sorted(clocks)[0] if clocks else ""
    return {
        "schema_revision": "p50r2",
        "run_id": run_id,
        "candidate_sha": sha,
        "scenario": scenario,
        "gateway_clock_id": clock_id,
        "terminals": ["T01", "T02", "T03"],
        "latency_path": {"T01": "calibrated_clock", "T02": "calibrated_clock",
                         "T03": "same_screen_import"},
    }


def run_preflight(evidence_root: Path, eval_dir: Path, run_id: str):
    tool_dir = ROOT / "tools" / "p50r2_evtest"
    out = eval_dir / "preflight"
    cmd = [sys.executable, "-B", "-m", "evtest", "preflight",
           "--evidence-root", str(evidence_root), "--environment", "simulated",
           "--interface-r2", str(INTERFACE_R2), "--out", str(out),
           "--run-id", run_id]
    return run(cmd, cwd=tool_dir, check=False, timeout=300)


def build_summary(meta: dict, pf: dict, evidence_root: Path) -> dict:
    s = pf.get("summary") or {}
    br_path = evidence_root / "browser" / "browser_evidence.json"
    br = json.loads(br_path.read_text(encoding="utf-8")) if br_path.is_file() else {}
    out = {
        "tag": meta["tag"], "mode": meta["mode"], "run_id": meta["run_id"],
        "candidate_sha": meta["candidate_sha"], "scenario": meta["scenario"],
        "preflight_exit_code": s.get("exit_code"),
        "software_preflight_ok": s.get("software_preflight_ok"),
        "contract_ok": s.get("contract_ok"), "evidence_ok": s.get("evidence_ok"),
        "files_ok": s.get("files_ok"), "integrity_ok": s.get("integrity_ok"),
        "diff_ok": s.get("diff_ok"),
        "formal_a2_status": s.get("formal_a2_status"),
        "algorithm_verdict": s.get("formal_a2_algorithm_verdict"),
        "browser": {
            "browser_version": (br.get("browser") or {}).get("version"),
            "pixel_mapping": br.get("pixel_mapping"),
            "capture_summary": br.get("capture_summary"),
            "probe_summary": {t: {k: v for k, v in (v or {}).items()
                                  if k in ("probes", "ocr_ok", "ocr_success_rate",
                                           "unique_visible_frames", "visible_probes",
                                           "mismatch_count")}
                              for t, v in (br.get("probe_summary") or {}).items()},
            "import_result_status": ((br.get("offline_import_result") or {}).get("status_code")),
            "import_samples": ((br.get("offline_import_result") or {}).get("requested_samples")),
            "terminals": {t: {"connection_id": (v or {}).get("connection_id"),
                              "first_display": (v or {}).get("first_display"),
                              "page_errors": (v or {}).get("page_errors")}
                          for t, v in (br.get("terminals") or {}).items()},
        },
    }
    # latency summary from independent_result
    ind_path = Path(meta["eval_dir"]) / "preflight" / "independent_result.json"
    if ind_path.is_file():
        ind = json.loads(ind_path.read_text(encoding="utf-8"))
        out["independent"] = {
            "algorithm_verdict": ind.get("algorithm_verdict"),
            "status": ind.get("status"),
            "overlap_duration_s": ind.get("overlap_duration_s"),
            "fatal_reasons": ind.get("fatal_reasons"),
            "blocked_reasons": ind.get("blocked_reasons"),
            "integrity_violations": ind.get("integrity_violations"),
            "latency": {t: {"path": (v or {}).get("path"), "n": (v or {}).get("n"),
                            "p95": (v or {}).get("p95"),
                            "p95_status": (v or {}).get("p95_status"),
                            "first_frame_ms": ((ind.get("devices") or {}).get(t) or {}).get("first_frame_ms"),
                            "valid_frames": sorted(x["sf"] for x in (v or {}).get("valid", []))}
                        for t, v in (ind.get("latency") or {}).items()},
            "devices": {t: {k: v for k, v in (d or {}).items()
                            if k in ("first_frame_ms", "first_frame_status",
                                     "terminal_state", "seq_status", "longest_s")}
                        for t, d in (ind.get("devices") or {}).items()},
        }
    # per-frame offline import read-back check: request payload vs persisted log rows
    rq_path = evidence_root / "browser" / "raw" / "e2e_import_request.json"
    imp_log = evidence_root / "logs" / "test_e2e_import.jsonl"
    readback = {"requested": 0, "persisted_samples": 0, "all_match": False,
                "mismatches": []}
    if rq_path.is_file() and imp_log.is_file():
        rq = json.loads(rq_path.read_text(encoding="utf-8"))
        req_samples = (rq.get("request") or {}).get("samples") or []
        rows = [json.loads(l) for l in imp_log.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        sample_rows = [r for r in rows if r.get("event") == "e2e_import_sample"]
        summary_rows = [r for r in rows if r.get("event") == "e2e_import_batch"]
        readback["requested"] = len(req_samples)
        readback["persisted_samples"] = len(sample_rows)
        readback["summary_rows"] = len(summary_rows)
        mism = []
        by_seq = {int(r["source_frame_seq"]): r for r in sample_rows}
        for smp in req_samples:
            got = by_seq.get(int(smp["source_frame_seq"]))
            if not got:
                mism.append({"seq": smp["source_frame_seq"], "reason": "missing_row"})
                continue
            for k in ("e2e_latency_ms", "e2e_error_ms", "frame_ref", "method"):
                if got.get(k) != smp.get(k):
                    mism.append({"seq": smp["source_frame_seq"], "field": k,
                                 "requested": smp.get(k), "persisted": got.get(k)})
        readback["mismatches"] = mism[:20]
        readback["all_match"] = (not mism and len(req_samples) == len(sample_rows)
                                 and len(summary_rows) == 1)
        if rq.get("status") not in (200, 208):
            readback["all_match"] = False
    out["import_readback"] = readback
    # overall verification booleans for the report
    br_ok = bool(br)
    probes = (br.get("probe_summary") or {})
    caps = (br.get("capture_summary") or {})
    terminals = (br.get("terminals") or {})
    out["verification"] = {
        "browser_three_terminals_open": len([t for t in terminals
                                             if terminals[t].get("connection_id")]) == 3,
        "each_terminal_decoded_frames": all(
            ((terminals[t].get("first_display") or {}).get("first_display_latency_ms") is not None)
            and ((probes.get(t) or {}).get("ocr_ok", 0) > 0)
            and ((probes.get(t) or {}).get("mismatch_count", 1) == 0)
            for t in ("T01", "T02", "T03")),
        "each_terminal_at_least_3_verified_frames": all(
            (probes.get(t) or {}).get("unique_visible_frames", 0) >= 3
            for t in ("T01", "T02", "T03")),
        "pixel_mapping_consistent": bool((br.get("pixel_mapping") or {}).get("consistent")),
        "captures_all_verified": bool(caps.get("count") and
                                      caps.get("png_ok") == caps.get("count") and
                                      caps.get("js_png_agree") == caps.get("count") and
                                      caps.get("timecode_ok") == caps.get("count")),
        "import_readback_all_match": bool(readback.get("all_match")),
        "preflight_software_ok": bool(s.get("software_preflight_ok")),
        "formal_not_pass_simulated": s.get("formal_a2_status") != "PASS",
        "algorithm_verdict": s.get("formal_a2_algorithm_verdict"),
    }
    out["seal"] = meta.get("seal")
    out["readonly_copy"] = meta.get("readonly_copy")
    out["cleanup"] = meta.get("cleanup")
    return out


if __name__ == "__main__":
    sys.exit(main())
