#!/usr/bin/env python3
"""
Asynchronous VLM Worker for EventCamera.
- Consumes capacity=1 Drop-Oldest triggers from /tmp/event_camera/pending_trigger.json
- Calls local llama-server (Qwen3.5-2B Q4_K_M) over HTTP
- Persists structured alerts + evidence snapshots to NVMe (~/EventCamera/logs/)
- Publishes live alert feed to /tmp/event_camera/alerts.json for the Web Console
"""

import argparse
from collections import deque
import base64
import fcntl
import json
import os
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

RUNNING = True


def handle_sig(_signum, _frame):
    global RUNNING
    RUNNING = False


ALERT_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string"},
        "action": {"type": "string"},
        "description": {"type": "string"},
        "level": {"type": "string", "enum": ["normal", "warn", "alert"]},
    },
    "required": ["target", "action", "description", "level"],
    "additionalProperties": False,
}


def parse_alert(text: str) -> dict:
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != set(ALERT_SCHEMA["required"]):
        raise ValueError("告警字段不完整或包含未知字段")
    if result["level"] not in ALERT_SCHEMA["properties"]["level"]["enum"]:
        raise ValueError("未知告警等级")
    if any(not isinstance(v, str) or not v.strip() for v in result.values()):
        raise ValueError("告警字段必须为非空文本")
    return result


def call_local_vlm_timed(vlm_url: str, image_path: str | None, prompt: str, max_tokens: int = 160, timeout: float = 30.0) -> tuple[str, dict]:
    t_prep0 = time.monotonic()
    if image_path:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("ascii")
        user_content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = prompt

    payload = {
        "model": "local-vlm",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "event_alert", "strict": True, "schema": ALERT_SCHEMA,
        }},
        "messages": [
            {
                "role": "system",
                "content": (
                    "只输出JSON。先描述再定级。普通运动、速度快、轨迹变化、运动器材均属normal。"
                    "仅明确可见危险如人员倒地、碰撞或火情选alert，疑似危险选warn。"
                    "target目标、action动作各限6个汉字，description用15字以内中文描述可见事实。"
                    "不确定时写未知，不要臆测。"
                ),
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    t_http0 = time.monotonic()
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions",
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
    t_http1 = time.monotonic()
    timings = {
        "prep_encode_ms": round((t_http0 - t_prep0) * 1000.0, 2),
        "http_roundtrip_ms": round((t_http1 - t_http0) * 1000.0, 2),
        "http_includes_server_inference": True,
        "payload_bytes": len(body_bytes),
    }
    return content, timings


def call_local_vlm(vlm_url: str, image_path: str | None, prompt: str, max_tokens: int = 160, timeout: float = 30.0) -> str:
    content, _ = call_local_vlm_timed(vlm_url, image_path, prompt, max_tokens, timeout)
    return content


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def log_trigger_stage(runtime_dir: Path, trig_id: int, stage: str, detail: str = "", run_id: str = "default"):
    try:
        with open(runtime_dir / "trigger_accounting.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts_mono_ms": round(time.monotonic() * 1000.0, 2),
                "run_id": run_id,
                "trigger_id": trig_id,
                "stage": stage,
                "detail": detail[:160],
            }, ensure_ascii=False) + "\n")
    except OSError:
        pass


def claim_pending_locked(runtime_dir: Path, pending_path: Path, claiming_path: Path) -> dict | None:
    """Atomically claim pending_trigger.json under shared cross-process flock(LOCK_EX)."""
    lock_path = runtime_dir / "trigger.lock"
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not pending_path.exists():
                return None
            os.replace(pending_path, claiming_path)
            trig = json.loads(claiming_path.read_text(encoding="utf-8"))
            rid = trig.get("run_id", "default")
            tid = int(trig.get("trigger_id", 0))
            log_trigger_stage(runtime_dir, tid, "claimed", run_id=rid)
            return trig
        except FileNotFoundError:
            return None
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description="EventCamera Local VLM Worker")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8081", help="Local llama-server base URL")
    parser.add_argument("--runtime-dir", default="/tmp/event_camera", help="Shared runtime IPC directory")
    parser.add_argument("--log-dir", default=os.path.expanduser("~/EventCamera/logs"), help="Persistent NVMe log dir")
    parser.add_argument("--max-tokens", type=int, default=160, help="Max VLM output tokens")
    parser.add_argument("--poll-ms", type=float, default=20.0, help="Trigger queue poll interval in ms")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--max-alerts", type=int, default=200, help="Max alerts kept in web UI feed")
    parser.add_argument("--stream-port", type=int, default=8080, help="Local preview port, 0 disables clips")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    runtime_dir = Path(args.runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "triggers").mkdir(parents=True, exist_ok=True)

    log_dir = Path(args.log_dir)
    snap_dir = log_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = log_dir / "alerts.jsonl"

    pending_path = runtime_dir / "pending_trigger.json"
    claiming_path = runtime_dir / "claiming_trigger.json"
    alerts_path = runtime_dir / "alerts.json"

    recorder = None
    if args.stream_port:
        from recorder import Recorder
        recorder = Recorder(args.stream_port, log_dir / "clips")
        recorder.start()
    alerts = []
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as f:
            for line in reversed(deque(f, maxlen=args.max_alerts)):
                try:
                    alerts.append(json.loads(line))
                except ValueError:
                    continue
    atomic_write_json(alerts_path, alerts)

    print(f"[VLM-WORKER] Watching {pending_path} -> {args.vlm_url}", flush=True)

    poll_s = max(0.005, args.poll_ms / 1000.0)
    while RUNNING:
        if not pending_path.exists():
            time.sleep(poll_s)
            continue

        try:
            trig = claim_pending_locked(runtime_dir, pending_path, claiming_path)
        except Exception as e:
            print(f"[VLM-WORKER] Failed to claim/parse trigger JSON: {e}", flush=True)
            continue
        if trig is None:
            continue

        t_claim = time.monotonic()
        run_id = trig.get("run_id", "default")
        trig_id = int(trig.get("trigger_id", 0))
        img_path = trig.get("image_path", "")
        if not img_path or not os.path.exists(img_path):
            log_trigger_stage(runtime_dir, trig_id, "vlm_failed", "missing_image", run_id=run_id)
            continue

        act_pct = trig.get("activity_pct", 0.0)
        dets = trig.get("dets", "none")

        trigger_ms = trig.get("trigger_ms")
        wait_claim_ms = round(max(0.0, t_claim * 1000.0 - float(trigger_ms)), 2) if trigger_ms else 0.0
        past = trig.get("past_frames", 0)
        prompt = f"有效历史帧{past}张。目标与速度（右下为正）：{dets[:160]}。"
        if not past:
            prompt += "缺少历史，不推断运动方向。"
        t0 = time.monotonic()
        log_trigger_stage(runtime_dir, trig_id, "http_sent", run_id=run_id)
        vlm_ok = False
        timings = {"prep_encode_ms": 0.0, "http_roundtrip_ms": 0.0, "http_includes_server_inference": True, "parse_ms": 0.0}
        try:
            raw, ctim = call_local_vlm_timed(args.vlm_url, img_path, prompt, args.max_tokens, args.timeout)
            timings.update(ctim)
            log_trigger_stage(runtime_dir, trig_id, "vlm_returned", run_id=run_id)
            t_p0 = time.monotonic()
            try:
                alert = parse_alert(raw)
                timings["parse_ms"] = round((time.monotonic() - t_p0) * 1000.0, 2)
                vlm_ok = True
                log_trigger_stage(runtime_dir, trig_id, "vlm_succeeded", alert.get("level", ""), run_id=run_id)
            except Exception as pe:
                timings["parse_ms"] = round((time.monotonic() - t_p0) * 1000.0, 2)
                log_trigger_stage(runtime_dir, trig_id, "vlm_failed", f"json_parse_error: {pe}", run_id=run_id)
                alert = {"level": "error", "target": "", "action": "",
                         "description": f"本地 VLM JSON 解析失败: {pe}"}
        except Exception as e:
            log_trigger_stage(runtime_dir, trig_id, "vlm_failed", f"http_error: {e}", run_id=run_id)
            alert = {"level": "error", "target": "", "action": "",
                     "description": f"本地 VLM 研判失败: {e}"}
        vlm_text = alert["description"]
        latency_s = time.monotonic() - t0

        t_ev0 = time.monotonic()
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        img_name = os.path.basename(img_path)

        clip = None
        if recorder and trigger_ms and alert["level"] == "alert":
            clip = Path(img_name).stem
            recorder.request(clip, trigger_ms)

        # Persist evidence snapshot to NVMe
        try:
            shutil.copy2(img_path, snap_dir / img_name)
            if Path(img_path).parent == runtime_dir / "triggers":
                Path(img_path).unlink(missing_ok=True)
        except OSError as exc:
            print(f"[SNAPSHOT] {exc}", flush=True)
            img_name = None

        t_done = time.monotonic()
        evidence_ms = round((t_done - t_ev0) * 1000.0, 2)
        e2e_s = round(t_done - float(trigger_ms) / 1000.0, 3) if trigger_ms else None
        timings["wait_claim_ms"] = wait_claim_ms
        timings["evidence_ms"] = evidence_ms
        timings["e2e_total_ms"] = round(e2e_s * 1000.0, 2) if e2e_s is not None else None

        record = {
            "run_id": run_id,
            "id": trig_id,
            "vlm_succeeded": vlm_ok,
            "clip": clip,
            "center": trig.get("center"),
            "past_frames": past,
            "end_to_end_s": e2e_s,
            "timings_ms": timings,
            "time": ts_str,
            "activity_pct": round(float(act_pct), 2),
            "dets": dets,
            "latency_s": round(latency_s, 2),
            **alert,
            "text": vlm_text,
            "image": img_name,
        }

        alerts.insert(0, record)
        alerts = alerts[: args.max_alerts]
        atomic_write_json(alerts_path, alerts)

        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_trigger_stage(runtime_dir, trig_id, "evidence_written", f"ok={vlm_ok},level={record['level']}", run_id=run_id)

        print(
            f"[VLM-ALERT #{trig_id}] ({latency_s:.2f}s) [{record['level']}] {vlm_text}",
            flush=True,
        )

    print("[VLM-WORKER] Stopped.", flush=True)


if __name__ == "__main__":
    main()
