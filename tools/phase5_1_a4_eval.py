#!/usr/bin/env python3
"""Phase 5.1-A4 held-object acceptance evaluation.

Freezes the acceptance thresholds BEFORE any data is scored, then evaluates
real independent video segments through the A/B/C conditions:

  A  original prompt, detector candidate only
  B  neutral prompt, detector candidate only
  C  continuous track -> multi-frame native sharp crops -> asynchronous VLM review

Honesty rules (from the handoff):

* Real, independent video segments are mandatory (>=30 per target class,
  isolated by physical object and capture batch). Static images are supplemental
  and never replace the segment count.
* When real segments, the local VLM, or required prediction/timing inputs are
  missing the affected gate is reported as ``BLOCKED`` with the reason; no
  accuracy number is fabricated and synthetic data is never accepted as real.
* A wrong label is not hidden: per-class unknown rate, missed candidate rate and
  the confusion counts are reported even when the gate fails.

Usage (from repository root):
  python tools/phase5_1_a4_eval.py --freeze-thresholds \
      --out results/phase5_1_a4/eval_status.json
  python tools/phase5_1_a4_eval.py \
      --manifest results/phase5_1_a4/dataset_manifest.json \
      --predictions results/phase5_1_a4/c_predictions.json \
      --abc-predictions A=... B=... C=... \
      --vlm-url http://127.0.0.1:8081 \
      --out results/phase5_1_a4/eval_status.json
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Frozen before scoring. Do not edit after looking at results.
FROZEN_THRESHOLDS = {
    "frozen_before_testing": True,
    "clear_usb_recall_min": 0.80,
    "usb_reported_as_phone_rate_max": 0.05,
    "true_phone_recall_min": 0.85,
    "visible_box_iou_ge_0_5_ratio_min": 0.85,
    "first_stable_to_page_p95_ms_max": 5000.0,
    "duplicate_notifications_within_10s_max": 0,
    "min_independent_segments_per_class": 30,
    "required_classes": ["usb", "phone"],
    "accepted_labels": ["手机", "U盘", "钥匙", "遥控器", "耳机盒", "其他", "未知"],
    "static_images_only_supplemental": True,
    "notes": [
        "分母包含应识别却没有产生候选的片段（missed_candidate_rate 单独列出，计入 recall 分母）。",
        "模型分数未校准，不报告准确率；只报告阈值命中/未命中。",
        "真实样本缺失、VLM 不可达或输入不完整时 gate 为 BLOCKED，不输出伪造数值。",
    ],
}


def probe_vlm(url: str, timeout: float = 2.0) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as resp:
            return 200 <= resp.status < 300, f"HTTP {resp.status}"
    except Exception as exc:  # noqa: BLE001 - report any failure honestly
        return False, f"{type(exc).__name__}: {exc}"


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    idx = min(len(vals) - 1, max(0, int(math.ceil(p * len(vals))) - 1))
    return vals[idx]


def load_json(path: Path | None):
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(manifest: dict | None, thresholds: dict) -> dict:
    issues: list[str] = []
    if not isinstance(manifest, dict):
        return {"ok": False, "issues": ["dataset_manifest.json missing"], "counts": {}}
    segments = manifest.get("segments")
    if not isinstance(segments, list) or not segments:
        return {"ok": False, "issues": ["manifest has no independent segments"], "counts": {}}
    if manifest.get("synthetic") is True:
        issues.append("manifest is synthetic; real captures are required")
    counts: dict[str, int] = {}
    by_class_batches: dict[str, set] = {}
    by_class_objects: dict[str, set] = {}
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        cls = str(seg.get("object_class") or "")
        counts[cls] = counts.get(cls, 0) + 1
        if seg.get("batch_id") is not None:
            by_class_batches.setdefault(cls, set()).add(str(seg["batch_id"]))
        if seg.get("physical_object_id") is not None:
            by_class_objects.setdefault(cls, set()).add(str(seg["physical_object_id"]))
    min_n = int(thresholds["min_independent_segments_per_class"])
    for cls in thresholds["required_classes"]:
        n = counts.get(cls, 0)
        if n < min_n:
            issues.append(f"class {cls}: {n} independent segments < required {min_n}")
    # Physical object and capture batch isolation between classes.
    classes = list(by_class_batches)
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, b = classes[i], classes[j]
            shared_b = by_class_batches.get(a, set()) & by_class_batches.get(b, set())
            if shared_b:
                issues.append(f"batch overlap between {a} and {b}: {sorted(shared_b)[:3]}")
            shared_o = by_class_objects.get(a, set()) & by_class_objects.get(b, set())
            if shared_o:
                issues.append(f"physical object overlap between {a} and {b}: {sorted(shared_o)[:3]}")
    return {"ok": not issues, "issues": issues, "counts": counts,
            "segments": len(segments), "batches_by_class": {k: len(v) for k, v in by_class_batches.items()}}


def score_predictions(predictions: dict | None, thresholds: dict, manifest: dict | None) -> dict:
    """Score a predictions file against frozen thresholds.

    Schema:
      {"synthetic": false,
       "records": [
         {"segment_id": "...", "object_class": "usb|phone|...",
          "clear": true, "predicted": "U盘|手机|...|未知", "has_candidate": true,
          "frames": [{"iou": 0.82, "track_id": 3}],
          "first_stable_ms": 1000.0, "page_named_ms": 1800.0,
          "notifications": [{"label": "U盘", "t_ms": 1500.0}, ...]},
         ...]}
    """
    if not isinstance(predictions, dict) or not isinstance(predictions.get("records"), list):
        return {"status": "BLOCKED", "reason": "predictions file missing or invalid"}
    if predictions.get("synthetic") is True:
        return {"status": "BLOCKED", "reason": "predictions are synthetic; not acceptance evidence"}
    recs = [r for r in predictions["records"] if isinstance(r, dict)]
    if not recs:
        return {"status": "BLOCKED", "reason": "no prediction records"}

    per_class: dict[str, dict] = {}
    for r in recs:
        cls = str(r.get("object_class") or "unknown")
        st = per_class.setdefault(cls, {"n": 0, "correct": 0, "unknown": 0,
                                        "wrong_phone": 0, "missed_candidate": 0,
                                        "clear_n": 0, "clear_correct": 0})
        pred = str(r.get("predicted") or "未知")
        st["n"] += 1
        if pred == "未知":
            st["unknown"] += 1
        if r.get("has_candidate") is False:
            st["missed_candidate"] += 1
        expected = {"usb": "U盘", "phone": "手机"}.get(cls, cls)
        if pred == expected:
            st["correct"] += 1
            if r.get("clear", True):
                st["clear_correct"] += 1
        if cls == "usb" and pred == "手机":
            st["wrong_phone"] += 1
        if r.get("clear", True):
            st["clear_n"] += 1

    usb = per_class.get("usb", {"n": 0, "clear_n": 0, "clear_correct": 0, "wrong_phone": 0})
    phone = per_class.get("phone", {"n": 0, "correct": 0})
    metrics = {
        "clear_usb_recall": (usb["clear_correct"] / usb["clear_n"]) if usb["clear_n"] else None,
        "usb_reported_as_phone_rate": (usb["wrong_phone"] / usb["n"]) if usb["n"] else None,
        "true_phone_recall": (phone["correct"] / phone["n"]) if phone["n"] else None,
        "unknown_rate_by_class": {k: (v["unknown"] / v["n"] if v["n"] else None)
                                  for k, v in per_class.items()},
        "missed_candidate_rate_by_class": {k: (v["missed_candidate"] / v["n"] if v["n"] else None)
                                           for k, v in per_class.items()},
        "counts_by_class": {k: v["n"] for k, v in per_class.items()},
        "per_class_details": per_class,
    }

    # Visible box IoU >= 0.5 ratio and ID switches.
    ious: list[float] = []
    id_switches = 0
    for r in recs:
        prev_id = None
        for f in r.get("frames") or []:
            if not isinstance(f, dict):
                continue
            if f.get("iou") is not None:
                ious.append(float(f["iou"]))
            tid = f.get("track_id")
            if tid is not None and prev_id is not None and tid != prev_id:
                id_switches += 1
            if tid is not None:
                prev_id = tid
    metrics["visible_box_iou_ge_0_5_ratio"] = (
        sum(1 for x in ious if x >= 0.5) / len(ious) if ious else None)
    metrics["id_switch_count"] = id_switches
    metrics["id_switch_note"] = ("ID switches are reported separately; the frozen gate "
                                 "uses the visible box IoU ratio.")

    # First stable display -> correct page name latency P95.
    latencies: list[float] = []
    for r in recs:
        a, b = r.get("first_stable_ms"), r.get("page_named_ms")
        if a is not None and b is not None and b >= a:
            latencies.append(float(b) - float(a))
    metrics["first_stable_to_page_latency_ms_p95"] = percentile(latencies, 0.95)
    metrics["first_stable_to_page_latency_ms_max"] = max(latencies) if latencies else None
    metrics["latency_samples"] = len(latencies)

    # Duplicate notifications for the same track/object and same conclusion within 10 s.
    duplicates = 0
    notif_total = 0
    for r in recs:
        events = [e for e in r.get("notifications") or [] if isinstance(e, dict)]
        notif_total += len(events)
        for i in range(len(events)):
            for j in range(i + 1, len(events)):
                if events[i].get("label") != events[j].get("label"):
                    continue
                if events[i].get("track_key") != events[j].get("track_key"):
                    continue
                t0 = float(events[i].get("t_ms", 0.0))
                t1 = float(events[j].get("t_ms", 0.0))
                if abs(t1 - t0) <= 10000.0:
                    duplicates += 1
    metrics["duplicate_notifications_within_10s"] = duplicates
    metrics["notification_count_total"] = notif_total

    # Gate decisions: BLOCKED unless data sufficiency and VLM status allow scoring.
    data = check_manifest(manifest, thresholds)
    blocked: list[str] = []
    if not data["ok"]:
        blocked.extend(data["issues"])
    checks = {}
    def gate(name, value, ok_fn, missing_reason=None):
        if value is None:
            checks[name] = {"status": "BLOCKED", "value": None,
                            "reason": missing_reason or "no samples"}
            return
        checks[name] = {"status": "PASS" if ok_fn(value) else "FAIL",
                        "value": round(value, 4) if isinstance(value, float) else value}

    gate("clear_usb_recall", metrics["clear_usb_recall"],
         lambda v: v >= thresholds["clear_usb_recall_min"])
    gate("usb_reported_as_phone_rate", metrics["usb_reported_as_phone_rate"],
         lambda v: v <= thresholds["usb_reported_as_phone_rate_max"])
    gate("true_phone_recall", metrics["true_phone_recall"],
         lambda v: v >= thresholds["true_phone_recall_min"])
    gate("visible_box_iou_ge_0_5_ratio", metrics["visible_box_iou_ge_0_5_ratio"],
         lambda v: v >= thresholds["visible_box_iou_ge_0_5_ratio_min"])
    gate("first_stable_to_page_latency_ms_p95", metrics["first_stable_to_page_latency_ms_p95"],
         lambda v: v <= thresholds["first_stable_to_page_p95_ms_max"])
    gate("duplicate_notifications_within_10s", metrics["duplicate_notifications_within_10s"],
         lambda v: v <= thresholds["duplicate_notifications_within_10s_max"])
    if blocked:
        for name, chk in checks.items():
            if chk["status"] != "BLOCKED":
                chk["computed_status_before_block"] = chk["status"]
            chk["status"] = "BLOCKED"
        return {"status": "BLOCKED", "reasons": blocked, "metrics": metrics,
                "gates": checks, "manifest_check": data}
    overall = "PASS" if all(c["status"] == "PASS" for c in checks.values()
                             if c["status"] != "BLOCKED") else "FAIL"
    return {"status": overall, "reasons": [], "metrics": metrics, "gates": checks,
            "manifest_check": data}


def parse_abc(items: list[str] | None) -> dict[str, Path]:
    out = {}
    for item in items or []:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k in ("A", "B", "C"):
            out[k] = Path(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5.1-A4 evaluation")
    ap.add_argument("--manifest", default=str(ROOT / "results/phase5_1_a4/dataset_manifest.json"))
    ap.add_argument("--predictions", default=None, help="C predictions JSON")
    ap.add_argument("--abc-predictions", action="append", default=[],
                    help="A=path / B=path / C=path")
    ap.add_argument("--static-images", default=None, help="Supplemental static image set dir (not accepted as segments)")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8081")
    ap.add_argument("--freeze-thresholds", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results/phase5_1_a4/eval_status.json"))
    ap.add_argument("--thresholds-out", default=str(ROOT / "results/phase5_1_a4/thresholds_frozen.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds_path = Path(args.thresholds_out)
    if args.freeze_thresholds:
        thresholds_path.parent.mkdir(parents=True, exist_ok=True)
        if thresholds_path.exists():
            existing = json.loads(thresholds_path.read_text(encoding="utf-8"))
            if existing != FROZEN_THRESHOLDS:
                print(f"ERROR: thresholds already frozen and differ: {thresholds_path}")
                return 2
        thresholds_path.write_text(json.dumps(FROZEN_THRESHOLDS, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        print(f"frozen thresholds -> {thresholds_path}")

    thresholds = FROZEN_THRESHOLDS
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))

    manifest = load_json(Path(args.manifest))
    manifest_check = check_manifest(manifest, thresholds)
    vlm_ok, vlm_detail = probe_vlm(args.vlm_url)
    static_dir = Path(args.static_images) if args.static_images else None
    static_count = 0
    if static_dir and static_dir.exists():
        static_count = sum(1 for p in static_dir.rglob("*")
                           if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    result = {
        "phase": "5.1-A4",
        "thresholds_file": str(thresholds_path),
        "thresholds": thresholds,
        "vlm_probe": {"url": args.vlm_url, "available": vlm_ok, "detail": vlm_detail},
        "manifest": {
            "path": args.manifest,
            "present": manifest is not None,
            **manifest_check,
        },
        "static_images": {
            "path": str(static_dir) if static_dir else None,
            "count": static_count,
            "supplemental_only": True,
            "accepted_as_segment_evidence": False,
        },
        "abc": {},
    }

    abc = parse_abc(args.abc_predictions)
    if args.predictions and "C" not in abc:
        abc["C"] = Path(args.predictions)
    if not abc:
        result["abc"] = {"status": "BLOCKED",
                         "reason": "no A/B/C predictions and no local VLM reachable" if not vlm_ok
                         else "no A/B/C predictions produced (no real segments processed)"}
        result["status"] = "BLOCKED"
        result["reasons"] = list(manifest_check["issues"])
        if not vlm_ok:
            result["reasons"].append(f"local VLM unreachable at {args.vlm_url}: {vlm_detail}")
        if not result["reasons"]:
            result["reasons"] = ["A/B/C predictions missing"]
    else:
        for cond in ("A", "B", "C"):
            path = abc.get(cond)
            if path is None:
                result["abc"][cond] = {"status": "BLOCKED", "reason": "condition prediction file missing"}
                continue
            preds = load_json(path)
            result["abc"][cond] = score_predictions(preds, thresholds, manifest)
        statuses = [result["abc"][c].get("status") for c in ("A", "B", "C")]
        if all(s == "PASS" for s in statuses):
            result["status"] = "PASS"
        elif any(s in ("PASS", "FAIL") for s in statuses):
            result["status"] = "FAIL"
        else:
            result["status"] = "BLOCKED"

    if result.get("status") != "PASS" and not result.get("reasons"):
        reasons = []
        if not manifest_check["ok"]:
            reasons.extend(manifest_check["issues"])
        if not vlm_ok:
            reasons.append(f"local VLM unreachable at {args.vlm_url}: {vlm_detail}")
        if not abc:
            reasons.append("A/B/C predictions missing")
        if not reasons:
            reasons.append("threshold gate not met")
        result["reasons"] = reasons

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"status={result['status']} -> {out_path}")
    for reason in result.get("reasons", []):
        print(f"  BLOCKED/FAIL: {reason}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
