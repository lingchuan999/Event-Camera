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
import hashlib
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

try:
    from alert_policy import AlertDeduplicator, apply_alert_policy
    from fall_temporal import FallTemporalTracker, observations_from_trigger
except ImportError:  # imported as ``src.vlm_worker`` from the repository root
    from src.alert_policy import AlertDeduplicator, apply_alert_policy
    from src.fall_temporal import FallTemporalTracker, observations_from_trigger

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

# Phase 4.8 C: bounded-length variant of the same schema.
# Root cause of the observed JSON failures: the server DOES honour response_format, but the
# model degenerates into a repetition loop inside the free-form ``description`` string and
# always terminates with finish_reason="length", leaving an unterminated JSON string.
# Raising max_tokens (160 -> 224 -> 256) does not help. Constraining each string with
# ``maxLength`` forces the grammar to close the string, so generation ends with
# finish_reason="stop" and a parseable object.
ALERT_SCHEMA_MAXLEN = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "maxLength": 8},
        "action": {"type": "string", "maxLength": 8},
        "description": {"type": "string", "maxLength": 24},
        "level": {"type": "string", "enum": ["normal", "warn", "alert"]},
    },
    "required": ["target", "action", "description", "level"],
    "additionalProperties": False,
}

# NOTE: a top-level GBNF ``grammar`` payload was tested in Phase 4.8 C and returns HTTP 500
# ("Unexpected empty grammar stack after accepting piece") on the deployed llama-server build
# (1.1.1-dev, commit 08c00f2). It is therefore NOT offered as a response mode.

SYSTEM_PROMPT = (
    "只输出JSON。先描述再定级。普通运动、速度快、轨迹变化、运动器材均属normal。"
    "仅明确可见危险如人员倒地、碰撞或火情选alert，疑似危险选warn。"
    "target目标、action动作各限6个汉字，description用15字以内中文描述可见事实。"
    "不确定时写未知，不要臆测。"
)


def audio_context(runtime_dir, trigger_ms):
    """Closest window ending within 600 ms of trigger, in the same monotonic clock."""
    try:
        rows = json.loads((runtime_dir / "audio_events.json").read_text(encoding="utf-8"))
        row = min(rows, key=lambda r: abs(r["end_ms"] - trigger_ms))
        delta = row["end_ms"] - trigger_ms
        if abs(delta) <= 600 and isinstance(row["candidates"], list):
            return {"status": "ok", "end_delta_ms": delta, "candidates": row["candidates"][:5]}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {"status": "unavailable", "candidates": []}


def original_prompt(past, dets):
    """Variant A: the pre-A1 prompt, kept only for the frozen A/B/C comparison."""
    prompt = f"有效历史帧{past}张。目标与速度（右下为正）：{str(dets or '')[:160]}。"
    if not past:
        prompt += "缺少历史，不推断运动方向。"
    return prompt


def visual_prompt(past, dets, hand_crop: bool = False):
    """Prompt variants A/B/C for the frozen small-object comparison.

    A = original closed-set hint, B = current neutral hint, C = B plus an
    explicit note that a clean hand crop is available in the mosaic. The
    caller supplies the crop through the trigger image; this code never
    invents a crop or a detector result.
    """
    hints = str(dets or "")[:160]
    if hand_crop:
        hints = hints.replace("cell phone", "手持物（有干净手部高清裁剪）")
    else:
        hints = hints.replace("cell phone", "待辨物体")
    prompt = f"有效历史帧{past}张。检测候选与速度（右下为正）：{hints}。"
    if hand_crop:
        prompt += "图中右下角如有手部高清裁剪，优先按裁剪辨认；仍看不清则写手持物。"
    prompt += "候选可能错误。手中物品看不清时写手持物，勿推测品名。"
    if not past:
        prompt += "缺少历史，不推断运动方向。"
    return prompt


def apply_fall_decision(alert: dict, decisions: list) -> tuple[dict, dict | None]:
    """Merge temporal evidence with the raw VLM judgement.

    The temporal layer may upgrade a missed fall to alert when geometry
    supports it. It never downgrades a raw alert: absence of geometry is not
    evidence of safety. Raw fields are preserved in the audit record.
    """
    if not decisions:
        return alert, None
    best = max(decisions, key=lambda d: {"normal": 0, "warn": 1, "alert": 2}.get(d.level, 0))
    raw_level = alert.get("level", "normal")
    final_level = "alert" if best.level == "alert" and best.geometry_support else raw_level
    merged = dict(alert)
    merged["level"] = final_level
    fall = {
        "enabled": True,
        "state": best.state,
        "level": best.level,
        "reason": best.reason,
        "emit": best.emit,
        "event_id": best.event_id,
        "landed_ms": best.landed_ms,
        "first_alert_ms": best.first_alert_ms,
        "latency_ms": best.latency_ms,
        "geometry_support": best.geometry_support,
        "id_switch": best.id_switch,
        "person_id": best.person_id,
        "raw_level": raw_level,
        "final_level": final_level,
        "trail": best.trail,
    }
    return merged, fall


def parse_alert(text: str) -> dict:
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != set(ALERT_SCHEMA["required"]):
        raise ValueError("告警字段不完整或包含未知字段")
    if result["level"] not in ALERT_SCHEMA["properties"]["level"]["enum"]:
        raise ValueError("未知告警等级")
    if any(not isinstance(v, str) or not v.strip() for v in result.values()):
        raise ValueError("告警字段必须为非空文本")
    return result


def build_vlm_payload(image_path: str | None, prompt: str, max_tokens: int,
                      response_mode: str = "maxlen") -> dict:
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
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    if response_mode == "current":
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "event_alert", "strict": True, "schema": ALERT_SCHEMA}}
    elif response_mode == "jsonschema":
        payload["response_format"] = {"type": "json_object", "schema": ALERT_SCHEMA}
    elif response_mode == "maxlen":
        payload["response_format"] = {"type": "json_object", "schema": ALERT_SCHEMA_MAXLEN}
    else:
        raise ValueError(f"unknown response_mode: {response_mode}")
    return payload


def call_local_vlm_timed(vlm_url: str, image_path: str | None, prompt: str, max_tokens: int = 160,
                         timeout: float = 30.0, response_mode: str = "maxlen") -> tuple[str, dict]:
    t_prep0 = time.monotonic()
    payload = build_vlm_payload(image_path, prompt, max_tokens, response_mode)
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
        choice = data["choices"][0]
        content = choice["message"]["content"].strip()
    t_http1 = time.monotonic()
    timings = {
        "prep_encode_ms": round((t_http0 - t_prep0) * 1000.0, 2),
        "http_roundtrip_ms": round((t_http1 - t_http0) * 1000.0, 2),
        "http_includes_server_inference": True,
        "payload_bytes": len(body_bytes),
        "finish_reason": choice.get("finish_reason", ""),
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
    }
    return content, timings


def call_local_vlm(vlm_url: str, image_path: str | None, prompt: str, max_tokens: int = 160,
                   timeout: float = 30.0, response_mode: str = "maxlen") -> str:
    content, _ = call_local_vlm_timed(vlm_url, image_path, prompt, max_tokens, timeout, response_mode)
    return content


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def heartbeat_loop(path: Path, interval_s: float = 2.0):
    """Publish liveness so the vision backend can report a truthful AI state.

    Phase 5.0 requires the web console to state explicitly when the AI module is
    offline while video keeps playing. The heartbeat runs on its own thread so a
    long VLM call (up to --timeout seconds) cannot make a healthy worker look dead.
    """
    while RUNNING:
        try:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"ts_unix": round(time.time(), 6),
                           "ts_mono": round(time.monotonic(), 6),
                           "pid": os.getpid()}, f)
            os.replace(tmp, path)
        except OSError:
            pass
        for _ in range(int(max(1, interval_s / 0.2))):
            if not RUNNING:
                return
            time.sleep(0.2)
    try:
        path.unlink()
    except OSError:
        pass


def log_trigger_stage(runtime_dir: Path, trig_id: int, stage: str, detail: str = "",
                      run_id: str = "default", attempt_id: int | None = None):
    try:
        rec = {
            "ts_mono_ms": round(time.monotonic() * 1000.0, 2),
            "run_id": run_id,
            "trigger_id": trig_id,
            "stage": stage,
            "detail": detail[:160],
        }
        if attempt_id is not None:
            rec["attempt_id"] = int(attempt_id)
        with open(runtime_dir / "trigger_accounting.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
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
    parser.add_argument("--timeout", type=float, default=30.0, help="First-attempt HTTP timeout in seconds")
    parser.add_argument("--retry-timeout", type=float, default=4.0, help="Bounded timeout for the single retry (s)")
    parser.add_argument("--max-attempts", type=int, default=2, choices=[1, 2],
                        help="At most one bounded retry on invalid structured output (1 or 2)")
    parser.add_argument("--response-mode", default="maxlen", choices=["current", "jsonschema", "maxlen"],
                        help="Structured-output constraint mode sent to local llama-server "
                             "(maxlen = Phase 4.8 C fix: per-string maxLength forces the JSON string to close)")
    parser.add_argument("--log-probe-excerpt", action="store_true", help="Store truncated raw response excerpts in alerts")
    parser.add_argument("--max-alerts", type=int, default=200, help="Max alerts kept in web UI feed")
    parser.add_argument("--stream-port", type=int, default=8080, help="Local preview port, 0 disables clips")
    parser.add_argument("--audio-events", action="store_true")
    parser.add_argument("--no-evidence", action="store_true",
                        help="Isolated test mode: do not copy snapshots or request clips to NVMe")
    parser.add_argument("--fall-temporal", action="store_true",
                        help="Enable experimental per-person fall state machine (off by default)")
    parser.add_argument("--dedup-window-s", type=float, default=10.0,
                        help="Same target/action ordinary alerts suppressed within this window")
    parser.add_argument("--prompt-variant", choices=["current", "original", "hand-crop"],
                        default="current", help="Small-object prompt used for A/B/C comparison")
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
    if args.stream_port and not args.no_evidence:
        from recorder import Recorder
        recorder = Recorder(args.stream_port, log_dir / "clips")
        recorder.start()
    tracker = FallTemporalTracker() if args.fall_temporal else None
    dedup = AlertDeduplicator(args.dedup_window_s)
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

    # Phase 5.0: liveness heartbeat consumed by event_sim to report ai_online.
    import threading
    heartbeat_path = runtime_dir / "vlm_heartbeat.json"
    threading.Thread(target=heartbeat_loop, args=(heartbeat_path,), daemon=True).start()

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
        if args.prompt_variant == "original":
            prompt = original_prompt(past, dets)
        else:
            prompt = visual_prompt(past, dets, hand_crop=(args.prompt_variant == "hand-crop"))
        t_first = time.monotonic()
        vlm_ok = False
        alert = None
        timings = {"prep_encode_ms": 0.0, "http_roundtrip_ms": 0.0,
                   "http_includes_server_inference": True, "parse_ms": 0.0}
        attempt_log = []
        final_error = ""
        max_attempts = max(1, min(2, int(args.max_attempts)))
        for attempt in range(1, max_attempts + 1):
            attempt_timeout = args.timeout if attempt == 1 else args.retry_timeout
            log_trigger_stage(runtime_dir, trig_id, "http_sent", run_id=run_id, attempt_id=attempt)
            t_att0 = time.monotonic()
            raw = ""
            raw_meta = {}
            exc_text = ""
            if attempt > 1:
                log_trigger_stage(runtime_dir, trig_id, "retry_scheduled", final_error[:120],
                                  run_id=run_id, attempt_id=attempt)
            try:
                raw, ctim = call_local_vlm_timed(args.vlm_url, img_path, prompt, args.max_tokens,
                                                 attempt_timeout, args.response_mode)
                raw_meta = dict(ctim)
                timings["prep_encode_ms"] = round(timings["prep_encode_ms"] + ctim.get("prep_encode_ms", 0.0), 2)
                timings["http_roundtrip_ms"] = round(timings["http_roundtrip_ms"] + ctim.get("http_roundtrip_ms", 0.0), 2)
                timings["finish_reason"] = ctim.get("finish_reason", "")
                timings["completion_tokens"] = ctim.get("completion_tokens")
                timings["payload_bytes"] = ctim.get("payload_bytes")
                log_trigger_stage(runtime_dir, trig_id, "vlm_returned", run_id=run_id, attempt_id=attempt)
                t_p0 = time.monotonic()
                try:
                    alert = parse_alert(raw)
                    timings["parse_ms"] = round(timings["parse_ms"] + (time.monotonic() - t_p0) * 1000.0, 2)
                    vlm_ok = True
                    att = {"attempt_id": attempt, "ok": True, "error": "",
                           "finish_reason": raw_meta.get("finish_reason", ""),
                           "completion_tokens": raw_meta.get("completion_tokens"),
                           "http_roundtrip_ms": raw_meta.get("http_roundtrip_ms"),
                           "latency_ms": round((time.monotonic() - t_att0) * 1000.0, 2),
                           "response_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                           "response_excerpt": raw[:200] if args.log_probe_excerpt else ""}
                    attempt_log.append(att)
                    log_trigger_stage(runtime_dir, trig_id, "vlm_succeeded", alert.get("level", ""),
                                      run_id=run_id, attempt_id=attempt)
                    break
                except Exception as pe:
                    timings["parse_ms"] = round(timings["parse_ms"] + (time.monotonic() - t_p0) * 1000.0, 2)
                    final_error = f"json_parse_error: {pe}"
                    att = {"attempt_id": attempt, "ok": False, "error": final_error,
                           "finish_reason": raw_meta.get("finish_reason", ""),
                           "completion_tokens": raw_meta.get("completion_tokens"),
                           "http_roundtrip_ms": raw_meta.get("http_roundtrip_ms"),
                           "latency_ms": round((time.monotonic() - t_att0) * 1000.0, 2),
                           "response_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                           "response_excerpt": raw[:200] if args.log_probe_excerpt else ""}
                    attempt_log.append(att)
                    log_trigger_stage(runtime_dir, trig_id, "attempt_failed", final_error,
                                      run_id=run_id, attempt_id=attempt)
            except Exception as e:
                final_error = f"http_error: {e}"
                attempt_log.append({"attempt_id": attempt, "ok": False, "error": final_error,
                                    "finish_reason": "http_error", "completion_tokens": None,
                                    "http_roundtrip_ms": round((time.monotonic() - t_att0) * 1000.0, 2),
                                    "latency_ms": round((time.monotonic() - t_att0) * 1000.0, 2),
                                    "response_sha256": "", "response_excerpt": ""})
                log_trigger_stage(runtime_dir, trig_id, "attempt_failed", final_error,
                                  run_id=run_id, attempt_id=attempt)
            if attempt >= max_attempts:
                break
        if not vlm_ok:
            log_trigger_stage(runtime_dir, trig_id, "vlm_failed", final_error,
                              run_id=run_id, attempt_id=len(attempt_log) or 1)
            if final_error.startswith("json_parse_error"):
                alert = {"level": "error", "target": "", "action": "",
                         "description": f"本地 VLM JSON 解析失败: {final_error.split('json_parse_error: ',1)[-1]}"}
            else:
                alert = {"level": "error", "target": "", "action": "",
                         "description": f"本地 VLM 研判失败: {final_error.split('http_error: ',1)[-1]}"}
        vlm_text = alert["description"]
        latency_s = time.monotonic() - t_first

        fall_block = None
        if tracker is not None:
            obs_ms = float(trigger_ms) if trigger_ms else t_claim * 1000.0
            observations = observations_from_trigger(trig, alert, obs_ms)
            decisions = [tracker.observe(item) for item in observations]
            alert, fall_block = apply_fall_decision(alert, decisions)

        t_ev0 = time.monotonic()
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        img_name = os.path.basename(img_path)

        clip = None
        if recorder and trigger_ms and alert["level"] == "alert":
            clip = Path(img_name).stem
            recorder.request(clip, trigger_ms)

        # Persist evidence snapshot to NVMe unless the isolated test mode is on.
        if args.no_evidence:
            img_name = None
        else:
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
            "attempts": len(attempt_log),
            "first_attempt_ok": bool(attempt_log and attempt_log[0]["ok"]),
            "retried": len(attempt_log) > 1,
            "retry_recovered": bool(vlm_ok and len(attempt_log) > 1),
            "attempt_log": attempt_log,
            "response_mode": args.response_mode,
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

        if args.audio_events:
            record["audio"] = audio_context(runtime_dir, trigger_ms)
        apply_alert_policy(record, now_ms=(float(trigger_ms) if trigger_ms else t_claim * 1000.0),
                           dedup=dedup, fall=fall_block)
        if record["announce"]:
            alerts.insert(0, record)
            alerts = alerts[: args.max_alerts]
        atomic_write_json(alerts_path, alerts)

        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_trigger_stage(runtime_dir, trig_id, "evidence_written",
                          f"ok={vlm_ok},level={record['level']},announce={record['announce']}", run_id=run_id)

        print(
            f"[VLM-ALERT #{trig_id}] ({latency_s:.2f}s) [{record['level']}] {vlm_text}",
            flush=True,
        )

    print("[VLM-WORKER] Stopped.", flush=True)


if __name__ == "__main__":
    main()
