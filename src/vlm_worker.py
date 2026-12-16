#!/usr/bin/env python3
"""
Slow System (System 2) Asynchronous VLM Worker for EventCamera.
- Consumes capacity=1 Drop-Oldest triggers from /tmp/event_camera/pending_trigger.json
- Calls local llama-server (Qwen2.5-VL-3B-Instruct Q4_K_M / SmolVLM2) over HTTP
- Persists structured alerts + evidence snapshots to NVMe (~/EventCamera/logs/)
- Publishes live alert feed to /tmp/event_camera/alerts.json for the Web Console
"""

import argparse
import base64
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


def call_local_vlm(vlm_url: str, image_path: str, prompt: str, max_tokens: int, timeout: float) -> str:
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("ascii")

    payload = {
        "model": "local-vlm",
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是部署在事件相机上的端侧实时监测助手。"
                    "输入图像左半部分是彩色RGB画面，右半部分是DVS事件运动轮廓（蓝色=变亮，红色=变暗）。"
                    "请用简洁中文在1~2句话内回答：1) 画面中谁/什么在运动或发生了什么行为；2) 是否存在异常（正常/注意/告警）。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
    }

    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def infer_level(text: str) -> str:
    cleaned = text.replace("无异常", "").replace("没有异常", "").replace("未见异常", "").replace("非异常", "")
    if any(k in cleaned for k in ("告警", "高危", "危险", "跌倒", "闯入", "起火", "异常")):
        return "alert"
    if any(k in cleaned for k in ("注意", "快速", "挥手", "靠近")):
        return "warn"
    return "info"


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="EventCamera Slow-System Local VLM Worker")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8081", help="Local llama-server base URL")
    parser.add_argument("--runtime-dir", default="/tmp/event_camera", help="Shared runtime IPC directory")
    parser.add_argument("--log-dir", default=os.path.expanduser("~/EventCamera/logs"), help="Persistent NVMe log dir")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max VLM output tokens")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--max-alerts", type=int, default=20, help="Max alerts kept in web UI feed")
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

    alerts = []
    if alerts_path.exists():
        try:
            alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
        except Exception:
            alerts = []
    else:
        atomic_write_json(alerts_path, alerts)

    print(f"[VLM-WORKER] Watching {pending_path} -> {args.vlm_url}", flush=True)

    while RUNNING:
        if not pending_path.exists():
            time.sleep(0.15)
            continue

        # Atomic claim (Drop-Oldest semantics: always grabs the latest trigger)
        try:
            os.replace(pending_path, claiming_path)
        except FileNotFoundError:
            continue

        try:
            trig = json.loads(claiming_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[VLM-WORKER] Failed to parse trigger JSON: {e}", flush=True)
            continue

        img_path = trig.get("image_path", "")
        if not img_path or not os.path.exists(img_path):
            continue

        trig_id = trig.get("trigger_id", 0)
        act_pct = trig.get("activity_pct", 0.0)
        dets = trig.get("dets", "none")
        roi = trig.get("roi", "full")

        prompt = (
            f"快系统触发信号(#{trig_id})：事件活跃度={act_pct:.2f}%，检测到目标=[{dets}]，运动区域={roi}。"
            "请结合左图彩色画面与右图事件运动轮廓，用1~2句中文说明正在发生的动作/状态及异常等级。"
        )

        t0 = time.monotonic()
        try:
            vlm_text = call_local_vlm(args.vlm_url, img_path, prompt, args.max_tokens, args.timeout)
            status = "ok"
        except Exception as e:
            vlm_text = f"本地 VLM 调用失败: {e}"
            status = "error"
        latency_s = time.monotonic() - t0

        ts_str = datetime.now().strftime("%H:%M:%S")
        img_name = os.path.basename(img_path)

        # Persist evidence snapshot to NVMe
        try:
            shutil.copy2(img_path, snap_dir / img_name)
        except Exception:
            pass

        record = {
            "id": trig_id,
            "time": ts_str,
            "activity_pct": round(float(act_pct), 2),
            "dets": dets,
            "latency_s": round(latency_s, 2),
            "level": infer_level(vlm_text) if status == "ok" else "error",
            "text": vlm_text,
            "image": img_name,
        }

        alerts.insert(0, record)
        alerts = alerts[: args.max_alerts]
        atomic_write_json(alerts_path, alerts)

        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[VLM-ALERT #{trig_id}] ({latency_s:.2f}s) [{record['level']}] {vlm_text}",
            flush=True,
        )

    print("[VLM-WORKER] Stopped.", flush=True)


if __name__ == "__main__":
    main()
