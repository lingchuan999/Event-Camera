#!/usr/bin/env python3
"""One-click, offline, reproducible Phase 5.1-A1 retest.

Everything runs locally; no Jetson, no camera, no microphone, no publishing.
Outputs are written under results/phase5_1_a1/retest/.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("A1_WORK", str(ROOT.parent / "EventCamera-DeepSeek-R2/phase5.1-a1-work")))
PY = ROOT / ".venv-r3/bin/python"
AUDIO_PY = Path(os.environ.get("A1_AUDIO_PY", str(WORK.parent / ".venv-a1/bin/python")))

UNIT_MODULES = [
    "tests.test_audio_context",
    "tests.test_fall_temporal",
    "tests.test_alert_dedup",
    "tests.test_p48_vlm_output",
    "tests.test_runtime_config",
    "tests.test_vlm_blind",
    "tests.test_netcam_r4_stream",
    "tests.test_r4_browser",
]


def run(cmd, cwd=ROOT, timeout=1800):
    started = time.monotonic()
    try:
        proc = subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True,
                              text=True, timeout=timeout)
        return {"cmd": [str(x) for x in cmd], "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-8000:], "stderr_tail": proc.stderr[-8000:],
                "elapsed_s": round(time.monotonic() - started, 2)}
    except subprocess.TimeoutExpired as exc:
        return {"cmd": [str(x) for x in cmd], "returncode": "timeout",
                "stdout_tail": str(exc.stdout or "")[-8000:],
                "stderr_tail": str(exc.stderr or "")[-8000:],
                "elapsed_s": round(time.monotonic() - started, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-audio", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results/phase5_1_a1/retest"
    out.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "root": str(ROOT), "work": str(WORK), "units": [], "audio": None,
              "fall_manifest": None, "handheld_manifest": None}

    for module in UNIT_MODULES:
        result = run([PY, "-B", "-m", "unittest", module])
        result["module"] = module
        report["units"].append(result)
        (out / f"{module.replace('.', '_')}.log").write_text(
            result["stdout_tail"] + "\n" + result["stderr_tail"], encoding="utf-8")

    manifest = ROOT / "results/phase5_1_a1/fall/dataset_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        report["fall_manifest"] = {"events": len(data["events"]),
                                   "sha256": __import__("hashlib").sha256(manifest.read_bytes()).hexdigest()}
    handheld = WORK / "handheld/manifest.json"
    if handheld.exists():
        data = json.loads(handheld.read_text(encoding="utf-8"))
        counts = {}
        for sample in data["samples"]:
            counts[sample["class"]] = counts.get(sample["class"], 0) + 1
        report["handheld_manifest"] = {"samples": len(data["samples"]), "by_class": counts}

    if not args.skip_audio and AUDIO_PY.exists() and (WORK / "assets/yamnet.tflite").exists():
        audio_out = ROOT / "results/phase5_1_a1/audio"
        report["audio"] = run([AUDIO_PY, "tools/phase5_1_a1_audio_eval.py",
                               "--assets", WORK / "assets", "--esc50", WORK / "esc50",
                               "--out", audio_out], timeout=1800)
    else:
        report["audio"] = {"skipped": True, "reason": "audio venv or assets unavailable"}

    unit_ok = all(item["returncode"] == 0 for item in report["units"])
    audio_ok = report["audio"].get("returncode") == 0 or report["audio"].get("skipped", False)
    report["overall"] = "PASS" if unit_ok and audio_ok else "FAIL"
    (out / "offline_retest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"overall": report["overall"],
                      "units": {u["module"]: u["returncode"] for u in report["units"]},
                      "audio": "skip" if report["audio"].get("skipped") else report["audio"]["returncode"]},
                     ensure_ascii=False, indent=2))
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
