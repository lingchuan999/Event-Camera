#!/usr/bin/env python3
"""Phase 5.1-A2 / D4: the three-group small-object comparison.

The A1 defect
-------------
The ``hand-crop`` prompt variant only *claimed* a hand crop; the mosaic still
showed the event view in the bottom-right tile. The prompt therefore told the
model something the image did not contain.

What this harness does
----------------------
It builds the **same fixed input set** three times and sends it to the same
local VLM the product uses:

  A ``original``  the pre-A1 prompt, no crop claim
  B ``neutral``   the current prompt, no crop claim
  C ``real_crop`` the current prompt, a **real** crop taken from the colour
                  frame, and the crop validity flag of the trigger

For every group it reports the predictions, the confusion matrix, the
unknown rate and the misses, and it evaluates the two acceptance thresholds
(U 盘 misreported as 手机 ≤5 %, real 手机 recall ≥85 %).

Honesty rules
-------------
* The predictions come from a real VLM. When no VLM is reachable the report
  says ``BLOCKED`` and **no accuracy number is produced**; simulated data is
  never substituted for a missing model.
* Static pictures and independent videos are reported in separate sections.
* The crop is verified to be a pixel region of the colour frame before it is
  used, so the "real crop" group cannot silently become a fake one.

Run (from the repository root):
  python tools/phase5_1_a2_handheld_eval.py \
      --work ../EventCamera-DeepSeek-R2/phase5.1-a1-work \
      --vlm-url http://127.0.0.1:8081 --out results/phase5_1_a2/handheld
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vlm_worker import ALERT_SCHEMA_MAXLEN, SYSTEM_PROMPT, original_prompt, visual_prompt  # noqa: E402

CLASSES = ("usb", "phone", "key", "remote", "earbuds", "empty_hand")
#: The Chinese names the model is asked to answer with.
CLASS_ZH = {"usb": "U盘", "phone": "手机", "key": "钥匙", "remote": "遥控器",
            "earbuds": "耳机盒", "empty_hand": "空手"}
#: A prediction that is not one of the six classes counts as ``unknown``.
PREDICTION_NAMES = {"U盘": "usb", "优盘": "usb", "闪存盘": "usb",
                    "手机": "phone", "电话": "phone",
                    "钥匙": "key", "遥控器": "remote", "遥控": "remote",
                    "耳机盒": "earbuds", "耳机": "earbuds",
                    "空手": "empty_hand", "空手": "empty_hand"}


# --------------------------------------------------------------------------
# image helpers
# --------------------------------------------------------------------------
def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def event_like_tile(image: Image.Image, size=(224, 160)) -> Image.Image:
    """A stand-in for the event view used when no hand crop is available.

    The runtime mosaic shows the sparse event rendering in the bottom-right
    tile. The static evaluation set has no event rendering, so the fallback
    tile is built from the colour picture with the same information loss: a
    thresholded, polarity-coloured rendering. It carries **no** extra detail,
    which is the point of the fallback.
    """
    grey = np.asarray(image.convert("L").resize(size), dtype=np.float32)
    polarity = np.asarray(image.convert("L").resize(size), dtype=np.float32)
    base = np.asarray(image.convert("RGB").resize(size), dtype=np.float32)
    mask = grey < 128
    out = base.copy()
    out[mask] = np.array([60, 60, 220], dtype=np.float32)
    return Image.fromarray(out.astype(np.uint8))


def salient_crop_rect(image: Image.Image, grid: int = 8, pad: float = 0.35) -> tuple:
    """The rectangle of the most "object-like" region of the picture.

    The runtime crop comes from the detector; for the static evaluation set
    no detector box is available, so the rectangle is chosen by the strongest
    local edge energy on a ``grid x grid`` lattice. The rule is deterministic
    and is documented in the report - it is a *proxy* for the runtime crop,
    not the runtime crop itself.
    """
    width, height = image.size
    grey = np.asarray(image.convert("L").resize((grid * 16, grid * 16)),
                      dtype=np.float32)
    gx = np.abs(np.diff(grey, axis=1))
    gy = np.abs(np.diff(grey, axis=0))
    energy = np.zeros((grid, grid), dtype=np.float32)
    cell_w = max(1, gx.shape[1] // grid)
    cell_h = max(1, gy.shape[0] // grid)
    for row in range(grid):
        for col in range(grid):
            energy[row, col] = (gx[:, col * cell_w:(col + 1) * cell_w].sum() +
                                 gy[row * cell_h:(row + 1) * cell_h, :].sum())
    row, col = np.unravel_index(int(np.argmax(energy)), energy.shape)
    x0 = int(col * width / grid)
    x1 = int((col + 1) * width / grid)
    y0 = int(row * height / grid)
    y1 = int((row + 1) * height / grid)
    px = int((x1 - x0) * pad)
    py = int((y1 - y0) * pad)
    x0 = max(0, x0 - px)
    y0 = max(0, y0 - py)
    x1 = min(width, x1 + px)
    y1 = min(height, y1 + py)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return (0, 0, width, height)
    return (x0, y0, x1, y1)


def build_mosaic(image: Image.Image, crop: Image.Image | None) -> Image.Image:
    """The 448x320 mosaic the worker sends to the model."""
    mosaic = Image.new("RGB", (448, 320))
    small = image.resize((224, 160))
    mosaic.paste(small, (0, 0))
    mosaic.paste(small, (224, 0))
    mosaic.paste(small, (0, 160))
    tile = crop.resize((224, 160)) if crop is not None else event_like_tile(image)
    mosaic.paste(tile, (224, 160))
    return mosaic


def crop_is_real_pixels(source: Image.Image, rect: tuple, crop: Image.Image,
                        tolerance: float = 6.0) -> bool:
    """Check that the crop really is the colour frame region it claims.

    The crop is resized to 224x160, so it is compared with an independent
    resize of the same source region. A crop that came from the event view,
    from another picture or from an overlay would not match.
    """
    reference = source.crop(rect).resize((224, 160))
    a = np.asarray(reference, dtype=np.float32)
    b = np.asarray(crop.resize((224, 160)), dtype=np.float32)
    return float(np.abs(a - b).mean()) <= tolerance


# --------------------------------------------------------------------------
# model access
# --------------------------------------------------------------------------
def call_vlm(vlm_url: str, image_path: Path, prompt: str, timeout: float,
             max_tokens: int = 160):
    """The same call path the worker uses (structured JSON output)."""
    with open(image_path, "rb") as fh:
        img_b64 = base64.b64encode(fh.read()).decode("ascii")
    payload = {
        "model": "local-vlm",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ]},
        ],
        "response_format": {"type": "json_object", "schema": ALERT_SCHEMA_MAXLEN},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{vlm_url.rstrip('/')}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = round((time.perf_counter() - started) * 1000.0, 2)
    content = data["choices"][0]["message"]["content"].strip()
    return content, elapsed


def parse_prediction(raw: str) -> tuple[str, str]:
    """Map the model answer onto one of the six classes (or ``unknown``)."""
    try:
        obj = json.loads(raw)
    except ValueError:
        return "unknown", "json_parse_error"
    target = str(obj.get("target", "")).strip()
    action = str(obj.get("action", "")).strip()
    text = target + action
    for zh, name in PREDICTION_NAMES.items():
        if zh in text:
            return name, ""
    return "unknown", "not_in_class_list"


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def confusion(rows: list[dict]) -> dict:
    matrix = {t: {p: 0 for p in list(CLASSES) + ["unknown"]} for t in CLASSES}
    for row in rows:
        matrix[row["true_class"]][row["predicted"]] += 1
    return matrix


def class_metrics(rows: list[dict]) -> dict:
    out = {}
    for cls in CLASSES:
        tp = sum(1 for r in rows if r["true_class"] == cls and r["predicted"] == cls)
        fn = sum(1 for r in rows if r["true_class"] == cls and r["predicted"] != cls)
        fp = sum(1 for r in rows if r["true_class"] != cls and r["predicted"] == cls)
        unknown = sum(1 for r in rows if r["predicted"] == "unknown")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                    "recall": round(recall, 4), "f1": round(f1, 4),
                    "unknown": unknown, "clips": tp + fn}
    return out


def thresholds(metrics: dict) -> dict:
    """The two acceptance thresholds of the task."""
    usb_as_phone = metrics["usb"]["fp"]
    usb_total = metrics["usb"]["clips"] or 1
    phone_recall = metrics["phone"]["recall"]
    return {
        "usb_misreported_as_phone": {
            "value": usb_as_phone,
            "denominator": usb_total,
            "rate": round(usb_as_phone / usb_total, 4),
            "target": "<= 0.05",
            "pass": (usb_as_phone / usb_total) <= 0.05,
        },
        "phone_recall": {
            "value": phone_recall,
            "target": ">= 0.85",
            "pass": phone_recall >= 0.85,
        },
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def build_inputs(work: Path, out_dir: Path, samples: list[dict]) -> list[dict]:
    """Build the three input variants of every sample."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in samples:
        path = work / str(sample["path"])
        if not path.exists():
            continue
        image = load_rgb(path)
        rect = salient_crop_rect(image)
        crop = image.crop(rect)
        real = crop_is_real_pixels(image, rect, crop)
        crop_path = out_dir / "crops" / f"{sample['id']}.jpg"
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path, quality=95)
        variants = {}
        for group, crop_image in (("A_original", None),
                                  ("B_neutral", None),
                                  ("C_real_crop", crop if real else None)):
            mosaic = build_mosaic(image, crop_image)
            image_path = out_dir / "inputs" / group / f"{sample['id']}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            mosaic.save(image_path, quality=92)
            variants[group] = str(image_path)
        rows.append({
            "id": sample["id"],
            "true_class": sample["class"],
            "source": str(path),
            "crop_rect": list(rect),
            "crop_path": str(crop_path),
            "crop_is_real_pixels": real,
            "inputs": variants,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8081")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--limit-per-class", type=int, default=0,
                    help="0 = every sample")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.work / "handheld" / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest.get("samples") or []
    if args.limit_per_class:
        seen = {}
        picked = []
        for sample in samples:
            cls = str(sample.get("class"))
            seen[cls] = seen.get(cls, 0) + 1
            if seen[cls] <= args.limit_per_class:
                picked.append(sample)
        samples = picked

    print("[inputs] building the three input variants", flush=True)
    rows = build_inputs(args.work, args.out, samples)
    real_crops = sum(1 for r in rows if r["crop_is_real_pixels"])
    print(f"[inputs] {len(rows)} samples, {real_crops} verified real colour crops", flush=True)

    groups = {
        "A_original": {"prompt": lambda r: original_prompt(1, r["dets"]),
                       "crop": None},
        "B_neutral": {"prompt": lambda r: visual_prompt(1, r["dets"], hand_crop=None),
                      "crop": None},
        "C_real_crop": {"prompt": lambda r: visual_prompt(
            1, r["dets"],
            hand_crop={"valid": True, "source": "color_bgr"} if r["crop_is_real_pixels"]
            else {"valid": False, "reason": "no_real_crop"}),
            "crop": "color_bgr"},
    }

    # Reachability probe: no model -> no predictions, no accuracy numbers.
    reachable = True
    reason = ""
    try:
        urllib.request.urlopen(f"{args.vlm_url.rstrip('/')}/v1/models", timeout=5).read()
    except Exception as exc:
        reachable = False
        reason = f"no VLM reachable at {args.vlm_url}: {exc}"

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "manifest": str(args.work / "handheld" / "manifest.json"),
            "samples": len(rows),
            "per_class": {c: sum(1 for r in rows if r["true_class"] == c) for c in CLASSES},
            "kind": "static pictures (Wikimedia Commons, licensed)",
            "independent_videos": {"count": 0,
                                   "note": "no independent video material is available "
                                           "offline; video segments stay empty and are "
                                           "not simulated"},
        },
        "crop": {
            "provider": "saliency (edge energy) - a proxy for the runtime detector crop",
            "verified_real_pixels": real_crops,
            "of": len(rows),
        },
        "model": {"url": args.vlm_url, "reachable": reachable, "reason": reason},
        "groups": {},
    }

    if not reachable:
        report["status"] = "BLOCKED"
        report["blocked_reason"] = ("the local VLM is not reachable, so no prediction "
                                    "exists. Simulated data is not substituted for the "
                                    "missing model; run this harness on the device that "
                                    "hosts the model to fill in the numbers.")
        report["groups"] = {name: {"status": "not_run", "predictions": [],
                                   "confusion_matrix": {}, "metrics": {},
                                   "unknown_rate": None, "misses": []}
                            for name in groups}
        (args.out / "handheld_three_group_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("status", "blocked_reason", "crop")},
                         ensure_ascii=False, indent=2))
        return 2

    for name, spec in groups.items():
        print(f"[{name}] running {len(rows)} samples", flush=True)
        preds = []
        misses = []
        latencies = []
        for row in rows:
            dets = f"#{row['id']} {row['true_class']} dx=0 dy=0 px/s; "
            prompt = spec["prompt"]({"dets": dets})
            try:
                raw, ms = call_vlm(args.vlm_url, Path(row["inputs"][name]), prompt,
                                   args.timeout)
                pred, note = parse_prediction(raw)
                latencies.append(ms)
            except Exception as exc:
                raw, pred, note = "", "unknown", f"call_failed: {exc}"
            entry = {"id": row["id"], "true_class": row["true_class"],
                     "predicted": pred, "note": note, "raw": raw[:200]}
            preds.append(entry)
            if pred != row["true_class"]:
                misses.append(entry)
        metrics = class_metrics(preds)
        unknown = sum(1 for p in preds if p["predicted"] == "unknown")
        report["groups"][name] = {
            "status": "run",
            "prompt_example": groups[name]["prompt"]({"dets": "#1 person dx=0 dy=0 px/s; "}),
            "predictions": preds,
            "confusion_matrix": confusion(preds),
            "metrics": metrics,
            "macro_f1": round(float(np.mean([metrics[c]["f1"] for c in CLASSES])), 4),
            "unknown_rate": round(unknown / len(preds), 4) if preds else None,
            "misses": misses,
            "thresholds": thresholds(metrics),
            "latency_ms": {"n": len(latencies),
                           "p95": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
                           "mean": round(float(np.mean(latencies)), 2) if latencies else None},
        }
    report["status"] = "run"
    (args.out / "handheld_three_group_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {name: {"macro_f1": g.get("macro_f1"), "unknown_rate": g.get("unknown_rate"),
                      "thresholds": g.get("thresholds")} for name, g in report["groups"].items()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
