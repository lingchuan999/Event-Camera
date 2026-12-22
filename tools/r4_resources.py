#!/usr/bin/env python3
"""Phase 5.0-R4 resource and bandwidth comparison on the Jetson (temporary dirs).

Scenarios (>=120 s each, same deterministic input):
  single_hd    one HD raw viewer
  two_hd       two HD raw viewers (shared encoder must not double encode work)
  two_hd_sd    two HD raw + one SD viewer

Records per-tier request counts, observed subscriber counts, backend encodes per
second per tier, single source frame pulls, delivered outbound bytes per tier,
CPU load/utilization, RAM, temperatures and buffer overwrite counters.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import r4_common as C  # noqa: E402
from r4_quality import StreamReader, login, open_stream, jpeg_dims  # noqa: E402

log = C.log


def cpu_remote() -> Dict[str, Any]:
    """One snapshot of /proc/stat, loadavg, meminfo, thermal + tegrastats GR3D."""
    code = r'''
import json, glob, subprocess
def stat():
    f = open('/proc/stat').readline().split()
    vals = [int(x) for x in f[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals), idle
tot, idle = stat()
mem = {}
for l in open('/proc/meminfo'):
    k, _, v = l.partition(':')
    if k in ('MemTotal', 'MemAvailable'):
        mem[k] = int(v.split()[0]) // 1024
load = [float(x) for x in open('/proc/loadavg').read().split()[:3]]
therm = {}
for z in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
    try:
        t = int(open(z + '/temp').read()) // 1000
        typ = open(z + '/type').read().strip()
        therm[typ + ':' + z.rsplit('/', 1)[-1]] = t
    except Exception:
        pass
gpu = None
try:
    out = subprocess.run(['timeout', '2', 'tegrastats', '--interval', '500', '--count', '1'],
                         capture_output=True, text=True).stdout
    import re
    m = re.search(r'GR3D_FREQ (\d+)%', out)
    if m:
        gpu = int(m.group(1))
except Exception:
    pass
print(json.dumps({'total': tot, 'idle': idle, 'mem': mem, 'load': load,
                  'therm': therm, 'gpu_pct': gpu}))
'''
    p = C.ssh("python3 - <<'PY'\n" + code + "\nPY", check=False)
    try:
        return json.loads(p.stdout.decode().strip().splitlines()[-1])
    except Exception:
        return {}


class ViewerThread(threading.Thread):
    def __init__(self, base: str, tier: str, label: str, duration: float):
        super().__init__(daemon=True)
        self.base = base
        self.tier = tier
        self.label = label
        self.duration = duration
        self.result: Dict[str, Any] = {}

    def run(self):
        try:
            tok = login(self.base)
            r = open_stream(self.base, tok, "/api/v1/stream/" + self.tier)
            t0 = time.time()
            frames = 0
            dims = None
            headers0 = None
            total = 0
            try:
                while time.time() - t0 < self.duration:
                    fr = r.take_frame()
                    if fr is None:
                        break
                    headers, body = fr
                    if headers0 is None:
                        headers0 = headers
                        dims = jpeg_dims(body)
                    frames += 1
                    total += len(body)
            finally:
                r.close()
            el = time.time() - t0
            self.result = {"tier": self.tier, "frames": frames, "bytes": total,
                           "elapsed_s": round(el, 2),
                           "mean_mbps": round(total * 8.0 / max(el, 1e-6) / 1e6, 3),
                           "dims": list(dims) if dims else None,
                           "headers_ok": bool(headers0 and headers0.get("x-stream-tier") == self.tier)}
        except Exception as exc:
            self.result = {"tier": self.tier, "error": str(exc)[:200]}


def run_scenario(name: str, viewers: List[str], duration: float, work: Path,
                 fixture: Dict[str, Any], run_id: str, sha: str) -> Dict[str, Any]:
    log(f"resource scenario {name}: viewers={viewers} duration={duration}s")
    stack = C.JetsonStack(name="res_" + name, fixture=fixture, run_id=run_id,
                          candidate_sha=sha, duration_s=duration + 120).start()
    out: Dict[str, Any] = {"scenario": name, "viewers": viewers, "duration_s": duration}
    try:
        s0 = stack.backend_stats()
        c0 = cpu_remote()
        threads = [ViewerThread(stack.base, tier, f"{tier}{i}", duration)
                   for i, tier in enumerate(viewers)]
        t0 = time.time()
        for th in threads:
            th.start()
        samples = []
        while any(th.is_alive() for th in threads) and time.time() - t0 < duration + 40:
            st = stack.backend_stats()
            samples.append({"t": round(time.time() - t0, 2), "stats": st})
            time.sleep(2.0)
        for th in threads:
            th.join(timeout=10)
        elapsed = time.time() - t0
        s1 = stack.backend_stats()
        c1 = cpu_remote()
        # extra system samples during the last seconds are sparse; gather from a few snapshots
        # (we also run a short live sampler thread normally; here sample now is enough with load)
        out["elapsed_s"] = round(elapsed, 2)
        out["clients"] = [th.result for th in threads]
        # ---- backend counters ----
        def delta(k: str) -> int:
            try:
                return int(s1.get(k, 0) or 0) - int(s0.get(k, 0) or 0)
            except Exception:
                return 0

        def mdelta(d0, d1, key):
            try:
                return int(d1.get(key, 0) or 0) - int(d0.get(key, 0) or 0)
            except Exception:
                return 0
        enc_raw = mdelta(s0.get("tier_encoded") or {}, s1.get("tier_encoded") or {}, "raw")
        enc_sd = mdelta(s0.get("tier_encoded") or {}, s1.get("tier_encoded") or {}, "sd")
        enc_live = mdelta(s0.get("tier_encoded") or {}, s1.get("tier_encoded") or {}, "live")
        ov_raw = mdelta(s0.get("tier_overwrites") or {}, s1.get("tier_overwrites") or {}, "raw")
        ov_sd = mdelta(s0.get("tier_overwrites") or {}, s1.get("tier_overwrites") or {}, "sd")
        src_delta = delta("source_frame_seq")
        max_subs = {"raw": 0, "sd": 0, "live": 0}
        for smp in samples:
            subs = (smp["stats"].get("tier_subscribers") or {})
            for k in max_subs:
                max_subs[k] = max(max_subs[k], int(subs.get(k, 0) or 0))
        out["backend"] = {
            "duration_measured_s": round(elapsed, 2),
            "source_frames_decoded": src_delta,
            "source_pull_fps": round(src_delta / max(elapsed, 1e-6), 3),
            "tier_encoded_delta": {"raw": enc_raw, "sd": enc_sd, "live": enc_live},
            "tier_encodes_per_s": {"raw": round(enc_raw / max(elapsed, 1e-6), 3),
                                   "sd": round(enc_sd / max(elapsed, 1e-6), 3),
                                   "live": round(enc_live / max(elapsed, 1e-6), 3)},
            "tier_overwrites_delta": {"raw": ov_raw, "sd": ov_sd},
            "max_subscribers": max_subs,
            "source_fps_expected": 25.0,
            "stats_start": {k: s0.get(k) for k in ("tier_encoded", "tier_overwrites",
                                                   "source_frame_seq", "encoded_fps",
                                                   "tier_fps", "tier_subscribers")},
            "stats_end": {k: s1.get(k) for k in ("tier_encoded", "tier_overwrites",
                                                 "source_frame_seq", "encoded_fps",
                                                 "tier_fps", "tier_subscribers")},
        }
        # ---- CPU / RAM / temp ----
        cpu_busy = None
        if c0 and c1 and c1.get("total", 0) > c0.get("total", 0):
            dt = c1["total"] - c0["total"]
            di = c1["idle"] - c0["idle"]
            cpu_busy = round(100.0 * (1.0 - di / dt), 2)
        mem_avail = []
        for smp in samples:
            pass
        out["system"] = {
            "cpu_busy_pct_avg": cpu_busy,
            "load_avg_end": (c1 or {}).get("load"),
            "nproc": None,
            "mem_avail_mib_end": ((c1 or {}).get("mem") or {}).get("MemAvailable"),
            "mem_total_mib": ((c1 or {}).get("mem") or {}).get("MemTotal"),
            "thermal_c_end": (c1 or {}).get("therm"),
            "gpu_pct_end": (c1 or {}).get("gpu_pct"),
            "gpu_note": "tegrastats GR3D_FREQ when available; CPU-only event pipeline otherwise",
        }
        # total delivered bytes per tier across clients
        per_tier_bytes: Dict[str, int] = {}
        for c in out["clients"]:
            if "bytes" in c:
                per_tier_bytes[c["tier"]] = per_tier_bytes.get(c["tier"], 0) + c["bytes"]
        out["outbound_bytes_per_tier"] = per_tier_bytes
        out["outbound_mean_mbps_by_tier"] = {
            k: round(v * 8.0 / max(elapsed, 1e-6) / 1e6, 3) for k, v in per_tier_bytes.items()}
        # checks
        checks = {}
        if "raw" in viewers:
            checks["hd_encodes_shared_near_source_fps"] = bool(
                18.0 <= out["backend"]["tier_encodes_per_s"]["raw"] <= 30.0 and
                out["backend"]["tier_encodes_per_s"]["raw"] <= 1.15 *
                max(1.0, out["backend"]["source_pull_fps"]))
            checks["subscriber_count_reflects_viewers"] = (
                max_subs["raw"] == viewers.count("raw"))
        if viewers.count("raw") == 2:
            checks["second_hd_viewer_does_not_double_encode"] = bool(
                out["backend"]["tier_encodes_per_s"]["raw"] <= 1.15 * max(1.0, out["backend"]["source_pull_fps"]))
        if "sd" in viewers:
            checks["sd_encodes_present"] = out["backend"]["tier_encodes_per_s"]["sd"] > 15.0
        checks["no_client_errors"] = all("error" not in c for c in out["clients"])
        out["criteria"] = checks
        out["pass"] = all(checks.values())
        out["run_meta"] = {"run_id": run_id, "candidate_sha": sha, "fixture_sha256": fixture["sha256"]}
    finally:
        stack.collect_logs(work / "logs", work / "runtime")
        out["cleanup"] = stack.stop()
    (work / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    log(f"  {name}: raw_enc/s={out['backend']['tier_encodes_per_s']['raw']} "
        f"source_fps={out['backend']['source_pull_fps']} "
        f"subs={out['backend']['max_subscribers']} pass={out['pass']} criteria={out['criteria']}")
    return out


def main_cli(args) -> int:
    sha = getattr(args, "sha", "") or C.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).stdout.decode().strip()
    tag = getattr(args, "run_tag", "") or f"r4_resources_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.urandom(2).hex()}"
    root = C.EVIDENCE_BASE / "resources" / tag
    if root.exists():
        raise SystemExit(f"resource dir exists: {root}")
    root.mkdir(parents=True)
    deploy = C.deploy_tree(getattr(args, "source", "working"),
                           sha if getattr(args, "source", "working") == "commit" else None)
    fixture = C.ensure_fixture("main", 750)
    duration = float(getattr(args, "duration", 122.0))
    scenarios = [
        ("single_hd", ["raw"]),
        ("two_hd", ["raw", "raw"]),
        ("two_hd_sd", ["raw", "raw", "sd"]),
    ]
    results = {}
    for name, viewers in scenarios:
        run_id = "run_" + os.urandom(8).hex()
        work = root / name
        work.mkdir()
        results[name] = run_scenario(name, viewers, duration, work, fixture, run_id, sha)
    summary = {
        "op": "resources", "run_tag": tag, "candidate_sha": sha, "duration_s": duration,
        "deploy": deploy, "fixture": fixture,
        "scenarios": {k: {"pass": v["pass"], "clients": v["clients"],
                          "backend": v["backend"], "system": v["system"],
                          "outbound_bytes_per_tier": v["outbound_bytes_per_tier"],
                          "outbound_mean_mbps_by_tier": v["outbound_mean_mbps_by_tier"],
                          "criteria": v["criteria"]}
                      for k, v in results.items()},
        "all_pass": all(v["pass"] for v in results.values()),
    }
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(json.dumps({"resources_dir": str(root), "all_pass": summary["all_pass"],
                      "scenarios": {k: {"pass": v["pass"],
                                        "raw_enc_per_s": v["backend"]["tier_encodes_per_s"]["raw"],
                                        "source_fps": v["backend"]["source_pull_fps"],
                                        "clients": [{kk: c.get(kk) for kk in ("tier", "frames", "mean_mbps", "dims")}
                                                    for c in v["clients"]],
                                        "criteria": v["criteria"]}
                                    for k, v in results.items()}},
                     ensure_ascii=False, indent=2))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main_cli(argparse.Namespace()))
