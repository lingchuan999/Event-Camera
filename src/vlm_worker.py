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
import queue
import shutil
import signal
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    from alert_policy import AlertDeduplicator, apply_alert_policy, rebuild_dedup_state
    from fall_temporal import FallTemporalTracker, observations_from_trigger, PERSON_LABELS
    from fall_tracker import ContinuousFallJudge, PersonTrackReader
    from object_review import (
        ObjectReviewService, ReviewConfig, OBJECT_REVIEW_SYSTEM,
    )
    from scene_policy import (
        SceneProfile, apply_scene_guard, build_scene_prompt_hint,
        is_exercise_or_deliberate, load_scene_profile,
    )
except ImportError:  # imported as ``src.vlm_worker`` from the repository root
    from src.alert_policy import AlertDeduplicator, apply_alert_policy, rebuild_dedup_state
    from src.fall_temporal import FallTemporalTracker, observations_from_trigger, PERSON_LABELS
    from src.fall_tracker import ContinuousFallJudge, PersonTrackReader
    from src.object_review import (
        ObjectReviewService, ReviewConfig, OBJECT_REVIEW_SYSTEM,
    )
    from src.scene_policy import (
        SceneProfile, apply_scene_guard, build_scene_prompt_hint,
        is_exercise_or_deliberate, load_scene_profile,
    )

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


def hand_crop_is_real(hand_crop) -> bool:
    """Whether a hand crop may be claimed to the model.

    Phase 5.1-A2 / D4: the A1 prompt *claimed* a hand crop while the mosaic
    still showed the event view. The claim is only allowed when the crop
    really exists **and** was taken from the untouched colour frame
    (``color_bgr``). An event-view crop is not a colour crop, and an invalid
    crop must fall back to the plain prompt.
    """
    if not isinstance(hand_crop, dict):
        return False
    if hand_crop.get("valid") is not True:
        return False
    return str(hand_crop.get("source", "")).strip().lower() == "color_bgr"


def visual_prompt(past, dets, hand_crop=None, scene_profile=None,
                  fall_candidate: bool = False, pose_hint: str = ""):
    """Prompt variants A/B/C for the frozen small-object comparison.

    A = original closed-set hint, B = current neutral hint, C = B plus an
    explicit note that a clean hand crop is available in the mosaic.

    ``hand_crop`` is the ``hand_crop`` object of the trigger, i.e. the
    descriptor the vision module produced for the crop it actually took. The
    prompt only mentions the crop when that descriptor says the crop is valid
    and comes from the colour frame; this code never invents a crop.

    When ``scene_profile`` is provided, a compact (~30-60 token) scene prior is
    prepended so the 2B VLM avoids out-of-scene hallucinations without bloating
    the context window. When ``pose_hint`` is provided, live COCO-17 skeleton
    action context is included to guide action recognition.
    """
    crop_ok = hand_crop_is_real(hand_crop)
    hints = str(dets or "")[:160]
    if crop_ok:
        hints = hints.replace("cell phone", "手持物（有干净手部高清裁剪）")
    else:
        hints = hints.replace("cell phone", "待辨物体")
    scene_hint = build_scene_prompt_hint(scene_profile, fall_candidate=fall_candidate)
    pose_part = str(pose_hint or "").strip()
    prompt = f"{scene_hint}{pose_part}有效历史帧{past}张。检测候选与速度（右下为正）：{hints}。"
    if crop_ok:
        prompt += "图中右下角如有手部高清裁剪，优先按裁剪辨认；仍看不清则写手持物。"
    prompt += "候选可能错误。手中物品看不清时写手持物，勿推测品名。"
    if not past:
        prompt += "缺少历史，不推断运动方向。"
    return prompt


def apply_fall_decision(alert: dict, decisions: list,
                        scene_profile=None) -> tuple[dict, dict | None]:
    """Merge temporal evidence with the raw VLM judgement.

    A temporal decision may only upgrade the judgement of the *same* person.
    The alert therefore has to name the person it describes (``person_id``);
    without that attribution nothing is upgraded, because one person's fall
    must never lift an unrelated judgement (Phase 5.1-A2 / D3).

    Bidirectional synergy: if the VLM explicitly identifies a deliberate
    exercise/resting posture (e.g. yoga/push-ups) and there was no rapid
    uncontrolled drop, a geometric alert is not allowed to blindly override it.
    """
    if not decisions:
        return alert, None
    identity = str(alert.get("person_id") or "").strip()
    if not identity:
        # No attribution: the judgement cannot be tied to a tracked person.
        return alert, None
    owned = [d for d in decisions if str(getattr(d, "person_id", "")) == identity]
    if not owned:
        return alert, None
    best = max(owned, key=lambda d: {"normal": 0, "warn": 1, "alert": 2}.get(d.level, 0))
    raw_level = alert.get("level", "normal")
    vlm_text = f"{alert.get('action', '')} {alert.get('description', '')}"
    rapid_drop = bool(getattr(best, "rapid_drop", False))
    exercise_override = (
        raw_level == "normal" and
        not rapid_drop and
        is_exercise_or_deliberate(vlm_text, scene_profile)
    )
    final_level = (
        "alert"
        if best.level == "alert" and best.geometry_support and not exercise_override
        else raw_level
    )
    merged = dict(alert)
    merged["level"] = final_level
    fall = {
        "enabled": True,
        "state": best.state,
        "level": best.level,
        "reason": "suppressed_exercise_semantic" if exercise_override else best.reason,
        "emit": best.emit,
        "event_id": best.event_id,
        "landed_ms": best.landed_ms,
        "first_alert_ms": best.first_alert_ms,
        "latency_ms": best.latency_ms,
        "geometry_support": best.geometry_support,
        "id_switch": best.id_switch,
        "person_id": best.person_id,
        "grounded_ms": best.grounded_ms,
        "recovery_ms": best.recovery_ms,
        "rapid_drop": rapid_drop,
        "controlled_descent": bool(getattr(best, "controlled_descent", False)),
        "periodic_motion": bool(getattr(best, "periodic_motion", False)),
        "edge_truncated": bool(getattr(best, "edge_truncated", False)),
        "raw_level": raw_level,
        "final_level": final_level,
        "upgraded": final_level != raw_level,
        "trail": best.trail,
    }
    return merged, fall


def attribute_person(trig: dict, alert: dict) -> str:
    """The person a judgement is about, when that can be established.

    Only a single visible person can be attributed: with several people in
    view the VLM does not say *which* one fell, and attributing the judgement
    to the wrong person would leak one person's evidence into another
    person's record (Phase 5.1-A2 / D3). Returning an empty identity means
    "unknown", and an unknown identity may never be upgraded.
    """
    target = str(alert.get("target") or "")
    if not any(word in target for word in ("人", "person", "human", "pedestrian")):
        return ""
    boxes = trig.get("boxes") or []
    if isinstance(boxes, dict):
        boxes = boxes.get("people") or boxes.get("boxes") or []
    people = [b for b in boxes
              if isinstance(b, dict)
              and str(b.get("label", "")).strip().lower() in PERSON_LABELS]
    if len(people) != 1:
        return ""
    return str(people[0].get("id", ""))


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


def trigger_images_dir(runtime_dir: Path) -> Path:
    return runtime_dir / "triggers"


def cleanup_trigger_image(img_path, runtime_dir: Path) -> bool:
    """Remove a trigger JPEG from the runtime directory.

    Phase 5.1-A2 / §3: ``--no-evidence`` switched off the NVMe copy, but the
    vision module still writes the trigger JPEG and the old code never
    deleted it on the isolated path, so a "no evidence" run still left image
    files on disk. Every path (success, failure, overwrite, exception, exit)
    calls this helper.
    """
    if not img_path:
        return False
    try:
        path = Path(img_path)
    except TypeError:
        return False
    try:
        path = path.resolve()
        base = trigger_images_dir(runtime_dir).resolve()
    except OSError:
        return False
    try:
        path.relative_to(base)
    except ValueError:
        return False
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def sweep_trigger_images(runtime_dir: Path) -> int:
    """Delete every leftover trigger JPEG in the runtime directory."""
    removed = 0
    base = trigger_images_dir(runtime_dir)
    if not base.is_dir():
        return 0
    for item in base.iterdir():
        if item.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            item.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def runtime_dir_on_tmpfs(runtime_dir: Path) -> bool:
    """Whether the runtime directory lives on a RAM-backed filesystem."""
    try:
        real = runtime_dir.resolve()
    except OSError:
        return False
    best = ""
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount, fstype = parts[1], parts[2]
                if not str(real).startswith(mount):
                    continue
                if len(mount) > len(best):
                    best = mount
                    if fstype in ("tmpfs", "ramfs"):
                        return True
    except OSError:
        return False
    return False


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
    parser.add_argument("--no-fall-track-stream", action="store_true",
                        help="Disable the continuous person-track fall judge (it is on with --fall-temporal)")
    parser.add_argument("--dedup-window-s", type=float, default=10.0,
                        help="Same target/action ordinary alerts suppressed within this window")
    parser.add_argument("--prompt-variant", choices=["current", "original", "hand-crop"],
                        default="current", help="Small-object prompt used for A/B/C comparison")
    parser.add_argument("--object-tracking", action="store_true",
                        help="Phase 5.1-A4 experimental switch: continuous held-object "
                             "tracking and asynchronous VLM re-review "
                             "(off by default; rollback = omit this flag)")
    parser.add_argument("--object-config", default="",
                        help="Optional JSON file overriding object tracking/review parameters")
    parser.add_argument("--object-ipc", default="",
                        help="Phase 5.1-A4-R1: abstract Unix socket name for the in-memory "
                             "candidate stream (event_sim --object-ipc). No image file on disk.")
    parser.add_argument("--object-candidates", default="",
                        help="Offline/synthetic only: JSONL candidate file path. Normal runs "
                             "use --object-ipc; this flag exists for reproducible tests.")
    parser.add_argument("--scene-profile", default="",
                        help="Optional scene profile name (room/road/kitchen/corridor/general) "
                             "or JSON path to constrain VLM prompts and filter out-of-scene hallucinations")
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
    scene_profile: SceneProfile | None = None
    if args.scene_profile:
        try:
            scene_profile = load_scene_profile(args.scene_profile)
            print(f"[VLM-WORKER] Active scene profile: {scene_profile.scene_id} ({scene_profile.scene_name})",
                  flush=True)
        except Exception as exc:
            print(f"[VLM-WORKER] WARNING: failed to load --scene-profile={args.scene_profile}: {exc}",
                  flush=True)
    # Phase 5.1-A2 / D1: the continuous person-track judge runs independently
    # of the semantic trigger, so a fall is still published when the gate
    # never fires, the VLM times out or the VLM answers "normal".
    track_judge = None
    tracker_lock = threading.Lock()
    if args.fall_temporal and not args.no_fall_track_stream:
        # One tracker for both paths: the continuous stream establishes the
        # per-person state, and a semantic judgement about that same person
        # must see the very same state. Two separate instances would make the
        # level/text upgrade impossible.
        track_judge = ContinuousFallJudge(runtime_dir, tracker=tracker)
    dedup = AlertDeduplicator(args.dedup_window_s)
    alerts = []
    startup_rows = []
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as f:
            for line in reversed(deque(f, maxlen=args.max_alerts)):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                startup_rows.append(row)
                # Phase 5.1-A3: a row that was itself suppressed is audit-only.
                # It rebuilds the dedup window but must never reappear on the
                # page after a restart.
                if row.get("announce") is not False:
                    alerts.append(row)
    # Phase 5.1-A2 / D3: rebuild the suppression window from the audit log.
    # Only rows that were actually published may suppress a later event; a row
    # that was itself suppressed stays in the log but must not hide a new
    # event after a restart.
    restored = rebuild_dedup_state(dedup, startup_rows)
    atomic_write_json(alerts_path, alerts)

    # Phase 5.1-A2 / §3: an isolated run must leave no image on disk. Sweep
    # whatever a previous (possibly killed) run left behind.
    if args.no_evidence:
        stale = sweep_trigger_images(runtime_dir)
        if stale:
            print(f"[VLM-WORKER] Swept {stale} stale trigger image(s) from "
                  f"{trigger_images_dir(runtime_dir)}", flush=True)
        if not runtime_dir_on_tmpfs(runtime_dir):
            print("[VLM-WORKER] WARNING: --no-evidence is on but the runtime dir is "
                  "not on tmpfs; the vision module writes the trigger JPEG to disk. "
                  "Use --runtime-dir /dev/shm/event_camera for a RAM-only run.", flush=True)

    print(f"[VLM-WORKER] Watching {pending_path} -> {args.vlm_url}", flush=True)

    # Phase 5.0: liveness heartbeat consumed by event_sim to report ai_online.
    # Started after the object-tracking threads are created so a test that waits
    # for the heartbeat cannot append candidate rows before the reader's initial
    # file offset is taken (those rows would be skipped as pre-start history).
    heartbeat_path = runtime_dir / "vlm_heartbeat.json"

    worker_session = f"vlm_{os.getpid()}_{int(time.time())}"

    # Phase 5.1-A3: one publication entry point for every source (semantic
    # trigger and continuous track judge). The lock makes the shared feed,
    # dedup state and JSONL append atomic across the worker threads.
    publication_lock = threading.Lock()
    fall_queue: queue.Queue = queue.Queue()

    def publish(record: dict) -> dict:
        """Apply the publication policy and persist one alert record."""
        with publication_lock:
            apply_alert_policy(record, now_ms=float(record.get("t_ms") or 0.0),
                               dedup=dedup, fall=record.get("fall"))
            if record["announce"]:
                alerts.insert(0, record)
                del alerts[args.max_alerts:]
            atomic_write_json(alerts_path, alerts)
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def fall_record(decision) -> dict:
        """Build one alert record for a continuous-track fall decision."""
        session_id = track_judge.session_id if track_judge else worker_session
        fall_block = {
            "enabled": True,
            "state": decision.state,
            "level": decision.level,
            "reason": decision.reason,
            "emit": decision.emit,
            "event_id": decision.event_id,
            "landed_ms": decision.landed_ms,
            "first_alert_ms": decision.first_alert_ms,
            "latency_ms": decision.latency_ms,
            "geometry_support": decision.geometry_support,
            "id_switch": decision.id_switch,
            "person_id": decision.person_id,
            "grounded_ms": decision.grounded_ms,
            "recovery_ms": decision.recovery_ms,
            "raw_level": "normal",
            "final_level": "alert",
            "upgraded": True,
            "source": "fall_track_stream",
            "trail": decision.trail,
        }
        text = "检测到人员倒地（连续轨迹时序判定，非VLM文本）"
        return {
            "run_id": "fall_track_stream",
            "session_id": session_id,
            "id": 0,
            "source": "fall_track_stream",
            "vlm_succeeded": False,
            "attempts": 0,
            "first_attempt_ok": False,
            "retried": False,
            "retry_recovered": False,
            "attempt_log": [],
            "response_mode": args.response_mode,
            "clip": None,
            "center": None,
            "past_frames": 0,
            "end_to_end_s": None,
            "timings_ms": {},
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "t_ms": decision.first_alert_ms,
            "activity_pct": 0.0,
            "dets": "",
            "latency_s": None,
            "level": "alert",
            "target": "人",
            "action": "倒地",
            "description": text,
            "person_id": decision.person_id,
            "text": text,
            "image": None,
            "raw_vlm": {"level": "normal", "target": "", "action": "",
                        "description": "无VLM文本：告警来自连续轨迹时序判定"},
            "fall": fall_block,
        }

    def track_pump_loop():
        """Consume the camera-cadence stream, never blocked by the VLM call."""
        while RUNNING:
            if track_judge is None:
                time.sleep(0.05)
                continue
            try:
                with tracker_lock:
                    for decision in track_judge.poll():
                        fall_queue.put(decision)
            except Exception as exc:  # a malformed row must not kill the pump
                print(f"[FALL-TRACK] pump error: {exc}", flush=True)
            time.sleep(0.05)

    def fall_publisher_loop():
        """The single consumer that publishes queued fall decisions."""
        while RUNNING:
            try:
                decision = fall_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                publish(fall_record(decision))
                print(f"[FALL-TRACK] person={decision.person_id} "
                      f"landed={decision.landed_ms}ms alert={decision.first_alert_ms}ms "
                      f"latency={decision.latency_ms}ms", flush=True)
            except Exception as exc:
                print(f"[FALL-TRACK] publish error: {exc}", flush=True)

    threading.Thread(target=track_pump_loop, name="track-pump", daemon=True).start()
    threading.Thread(target=fall_publisher_loop, name="fall-publisher", daemon=True).start()

    # Phase 5.1-A4: continuous held-object tracking + asynchronous VLM review.
    # Disabled by default (experimental switch). The review worker is separate
    # from the fall publisher and never blocks the semantic trigger path: while
    # a dangerous trigger is being processed, ordinary object reviews wait.
    object_service = None
    trigger_busy = threading.Event()
    if args.object_tracking:
        obj_cfg = ReviewConfig()
        if args.object_config:
            try:
                overrides = json.loads(Path(args.object_config).read_text(encoding="utf-8"))
                if isinstance(overrides, dict):
                    obj_cfg = ReviewConfig.from_dict(overrides)
            except (OSError, ValueError) as exc:
                print(f"[OBJECT] config ignored: {exc}", flush=True)
        object_service = ObjectReviewService(
            config=obj_cfg, vlm_url=args.vlm_url, runtime_dir=runtime_dir,
            logger=lambda m: print(f"[OBJECT] {m}", flush=True))
        try:
            object_service.publish(0.0, force=True)
        except Exception:
            pass

        object_source = "ipc" if args.object_ipc else ("file" if args.object_candidates else "none")
        if object_source == "none":
            print("[OBJECT] no candidate source configured (use --object-ipc or --object-candidates); "
                  "only expiry tick runs", flush=True)

        def _handle_socket_loop(name: str):
            """Read length-prefixed JSON rows from the abstract Unix socket."""
            sock = None
            buf = bytearray()
            while RUNNING:
                if sock is None:
                    try:
                        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        sock.settimeout(0.2)
                        sock.connect("\0" + name)
                        buf = bytearray()
                    except OSError:
                        if sock is not None:
                            try:
                                sock.close()
                            except OSError:
                                pass
                        sock = None
                        time.sleep(0.2)
                        continue
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    try:
                        sock.close()
                    except OSError:
                        pass
                    sock = None
                    buf = bytearray()
                    time.sleep(0.05)
                    continue
                buf.extend(chunk)
                if len(buf) > 4 * 1024 * 1024:
                    # Bound memory on a malformed/oversized stream.
                    try:
                        sock.close()
                    except OSError:
                        pass
                    sock = None
                    buf = bytearray()
                    continue
                while len(buf) >= 4:
                    n = struct.unpack("!I", bytes(buf[:4]))[0]
                    if n <= 0 or n > 2 * 1024 * 1024:
                        try:
                            sock.close()
                        except OSError:
                            pass
                        sock = None
                        buf = bytearray()
                        break
                    if len(buf) < 4 + n:
                        break
                    payload = bytes(buf[4:4 + n])
                    del buf[:4 + n]
                    try:
                        row = json.loads(payload.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not RUNNING:
                        break
                    try:
                        object_service.process_row(row)
                    except Exception as exc:
                        print(f"[OBJECT] row error: {exc}", flush=True)
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

        def object_reader_loop():
            if object_source == "ipc":
                _handle_socket_loop(args.object_ipc)
                return
            if object_source == "file":
                reader = PersonTrackReader(Path(args.object_candidates))
                while RUNNING:
                    try:
                        for row in reader.poll():
                            if not RUNNING:
                                break
                            object_service.process_row(row)
                    except Exception as exc:
                        print(f"[OBJECT] reader error: {exc}", flush=True)
                    time.sleep(0.05)
                return
            while RUNNING:
                time.sleep(0.2)

        def object_tick_loop():
            """Timer-driven expiry/publication, independent of any input rows."""
            while RUNNING:
                try:
                    object_service.tick(time.monotonic() * 1000.0)
                except Exception as exc:
                    print(f"[OBJECT] tick error: {exc}", flush=True)
                time.sleep(0.05)

        def object_review_loop():
            while RUNNING:
                now_ms = time.monotonic() * 1000.0
                busy = trigger_busy.is_set() or pending_path.exists()
                try:
                    req = object_service.next_request(now_ms, dangerous_busy=busy)
                except Exception as exc:
                    print(f"[OBJECT] dispatch error: {exc}", flush=True)
                    time.sleep(0.1)
                    continue
                if req is None:
                    time.sleep(0.05)
                    continue
                outcome, raw, err = "ok", "", ""
                try:
                    raw = object_service.vlm_call(
                        req["packet"], req["prompt"], OBJECT_REVIEW_SYSTEM,
                        object_service.cfg.review_timeout_s)
                except (TimeoutError, socket.timeout) as exc:
                    outcome, err = "timeout", str(exc)
                except urllib.error.HTTPError as exc:
                    outcome, err = "error", f"unavailable: HTTP {exc.code}"
                except urllib.error.URLError as exc:
                    if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                        outcome, err = "timeout", str(exc.reason)
                    else:
                        outcome, err = "error", f"unavailable: {exc.reason}"
                except Exception as exc:
                    outcome, err = "error", f"unavailable: {exc}"
                try:
                    object_service.finish_request(
                        outcome, raw if outcome == "ok" else "", err,
                        now_ms=time.monotonic() * 1000.0)
                except Exception as exc:
                    print(f"[OBJECT] finish error: {exc}", flush=True)
                    with object_service.lock:
                        object_service._inflight = None

        threading.Thread(target=object_reader_loop, name="object-reader", daemon=True).start()
        threading.Thread(target=object_tick_loop, name="object-tick", daemon=True).start()
        threading.Thread(target=object_review_loop, name="object-review", daemon=True).start()
        print(f"[OBJECT] continuous object tracking enabled (experimental, source={object_source})",
              flush=True)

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
        trigger_busy.set()
        run_id = trig.get("run_id", "default")
        trig_id = int(trig.get("trigger_id", 0))
        img_path = trig.get("image_path", "")
        if not img_path or not os.path.exists(img_path):
            log_trigger_stage(runtime_dir, trig_id, "vlm_failed", "missing_image", run_id=run_id)
            cleanup_trigger_image(img_path, runtime_dir)
            trigger_busy.clear()
            continue

        act_pct = trig.get("activity_pct", 0.0)
        dets = trig.get("dets", "none")

        trigger_ms = trig.get("trigger_ms")
        wait_claim_ms = round(max(0.0, t_claim * 1000.0 - float(trigger_ms)), 2) if trigger_ms else 0.0
        past = trig.get("past_frames", 0)
        hand_crop = trig.get("hand_crop")
        fall_candidate = False
        pose_hint = ""
        if tracker is not None:
            with tracker_lock:
                fall_candidate = any(
                    d.state in ("candidate", "suspected", "alert")
                    for d in tracker._last_decision.values()
                )
        if track_judge is not None:
            with tracker_lock:
                pose_hint = track_judge.latest_action_hint()
        if args.prompt_variant == "original":
            prompt = original_prompt(past, dets)
        elif args.prompt_variant == "hand-crop":
            # Variant C may only claim a crop that the vision module really
            # produced; the trigger carries that descriptor.
            prompt = visual_prompt(past, dets, hand_crop=hand_crop,
                                   scene_profile=scene_profile,
                                   fall_candidate=fall_candidate,
                                   pose_hint=pose_hint)
        else:
            prompt = visual_prompt(past, dets, hand_crop=None,
                                   scene_profile=scene_profile,
                                   fall_candidate=fall_candidate,
                                   pose_hint=pose_hint)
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

        # Phase 5.1-A2: the raw VLM judgement is captured *before* any
        # upgrade, so a record whose level was raised by the temporal layer
        # still shows what the model actually said.
        raw_vlm = {"level": alert.get("level"), "target": alert.get("target"),
                   "action": alert.get("action"), "description": alert.get("description")}

        # Phase 5.1-A3: identity extraction is independent of the fall flag.
        # A normal judgement about person #1 and one about person #2 must not
        # collide in the dedup key even when --fall-temporal is off.
        alert["person_id"] = attribute_person(trig, alert)
        fall_block = None
        upgraded_text = False
        if tracker is not None:
            obs_ms = float(trigger_ms) if trigger_ms else t_claim * 1000.0
            observations = observations_from_trigger(trig, alert, obs_ms)
            # Prevent multi-person semantic pollution: only pass VLM semantic
            # fields onto the person this judgement is attributed to.
            attributed_pid = str(alert.get("person_id") or "")
            if len(observations) > 1:
                for item in observations:
                    if not attributed_pid or item.person_id != attributed_pid:
                        item.vlm_level = "normal"
                        item.vlm_text = ""
            with tracker_lock:
                decisions = [tracker.observe(item) for item in observations]
            alert, fall_block = apply_fall_decision(alert, decisions, scene_profile=scene_profile)
            upgraded_text = bool(fall_block and fall_block.get("upgraded"))
            if upgraded_text:
                # The visible text must not keep describing a normal scene.
                alert["description"] = "检测到人员倒地（连续轨迹时序判定，非VLM文本）"
                alert["action"] = "倒地"
                alert["target"] = alert.get("target") or "人"

        scene_guard = None
        if scene_profile is not None and vlm_ok and not upgraded_text:
            alert, scene_guard = apply_scene_guard(
                alert, scene_profile, center=trig.get("center"), fall_info=fall_block
            )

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
            # The isolated mode must leave no image behind, on every path.
            cleanup_trigger_image(img_path, runtime_dir)
        else:
            try:
                shutil.copy2(img_path, snap_dir / img_name)
            except OSError as exc:
                print(f"[SNAPSHOT] {exc}", flush=True)
                img_name = None
            cleanup_trigger_image(img_path, runtime_dir)

        t_done = time.monotonic()
        evidence_ms = round((t_done - t_ev0) * 1000.0, 2)
        e2e_s = round(t_done - float(trigger_ms) / 1000.0, 3) if trigger_ms else None
        timings["wait_claim_ms"] = wait_claim_ms
        timings["evidence_ms"] = evidence_ms
        timings["e2e_total_ms"] = round(e2e_s * 1000.0, 2) if e2e_s is not None else None

        record = {
            "run_id": run_id,
            "session_id": str(trig.get("session_id") or worker_session),
            "id": trig_id,
            "source": "vlm",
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
            "t_ms": float(trigger_ms) if trigger_ms else round(t_claim * 1000.0, 2),
            "activity_pct": round(float(act_pct), 2),
            "dets": dets,
            "latency_s": round(latency_s, 2),
            "raw_vlm": raw_vlm,
            "person_id": alert.get("person_id", ""),
            **alert,
            # Phase 5.1-A3: watch.html prefers ``text`` and dashboard.html
            # prefers ``description``. Both must carry the FINAL wording;
            # the original wording lives only in raw_vlm.
            "text": alert.get("description", vlm_text),
            "image": img_name,
        }

        if args.audio_events:
            record["audio"] = audio_context(runtime_dir, trigger_ms)
        if scene_guard is not None:
            record["scene_guard"] = scene_guard
        publish(record)
        log_trigger_stage(runtime_dir, trig_id, "evidence_written",
                          f"ok={vlm_ok},level={record['level']},announce={record['announce']}", run_id=run_id)

        print(
            f"[VLM-ALERT #{trig_id}] ({latency_s:.2f}s) [{record['level']}] {vlm_text}",
            flush=True,
        )
        trigger_busy.clear()

    # Phase 5.1-A2 / §3: on exit nothing may be left behind in the isolated
    # runtime directory.
    if args.no_evidence:
        sweep_trigger_images(runtime_dir)
    print("[VLM-WORKER] Stopped.", flush=True)


if __name__ == "__main__":
    main()
