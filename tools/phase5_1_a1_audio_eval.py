#!/usr/bin/env python3
"""Offline YAMNet evaluation for Phase 5.1-A1.

Uses only the public ESC-10 subset (CC BY) and the published YAMNet TFLite
model. No private recordings, no microphone, no training. The script writes
raw counts and per-clip decisions so Codex can recompute every metric.

Run (from the repository root):
  /path/to/venv/bin/python tools/phase5_1_a1_audio_eval.py \
      --assets .../phase5.1-a1-work/assets \
      --esc50 .../phase5.1-a1-work/esc50 \
      --out results/phase5_1_a1/audio
"""
import argparse
import csv
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import ai_edge_litert.interpreter as litert

WINDOW = 15600
HOP = 7680
SAMPLE_RATE = 16000
THRESHOLD = 0.1
TARGETS = {
    "dog": ("Dog",),
    "rain": ("Rain",),
    "rooster": ("Chicken, rooster",),
    "clock_tick": ("Clock",),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_wav_16k(path):
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1, path
        raw = wf.readframes(wf.getnframes())
        rate = wf.getframerate()
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if rate == SAMPLE_RATE:
        return data
    n = int(round(len(data) * SAMPLE_RATE / rate))
    x = np.linspace(0, len(data) - 1, n)
    return np.interp(x, np.arange(len(data)), data)


def normalise(data, peak=0.9):
    top = float(np.max(np.abs(data)))
    return data / top * peak if top > 0 else data


class YAMNet:
    def __init__(self, assets):
        with (assets / "classes.csv").open(encoding="utf-8") as f:
            self.labels = [row["display_name"] for row in csv.DictReader(f)]
        self.interp = litert.Interpreter(model_path=str(assets / "yamnet.tflite"), num_threads=1)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]["index"]
        self.out = self.interp.get_output_details()[0]["index"]

    def classify(self, mono):
        t0 = time.perf_counter()
        self.interp.set_tensor(self.inp, mono.astype(np.float32))
        self.interp.invoke()
        scores = self.interp.get_tensor(self.out)[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        top = np.argsort(scores)[::-1][:5]
        candidates = [{"index": int(i), "label": self.labels[i],
                       "score": round(float(scores[i]), 4)}
                      for i in top if scores[i] >= THRESHOLD]
        return candidates, elapsed_ms


def clip_windows(model, data):
    data = normalise(data)
    hits = []
    latencies = []
    for start in range(0, max(1, len(data) - WINDOW + 1), HOP):
        window = data[start:start + WINDOW]
        if len(window) < WINDOW:
            break
        candidates, ms = model.classify(window)
        latencies.append(ms)
        hits.append({"start_sample": start, "labels": [c["label"] for c in candidates],
                     "candidates": candidates})
    return hits, latencies


def hit_classes(hits, targets):
    wanted = set(targets)
    per_window = [sorted(wanted & set(item["labels"])) for item in hits]
    return {"clip_labels": sorted(set(sum(per_window, []))),
            "per_window": per_window,
            "same_window": any(len(x) > 1 for x in per_window)}


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--esc50", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = YAMNet(args.assets)
    rows = [r for r in csv.DictReader((args.esc50 / "esc50.csv").open(encoding="utf-8"))
            if r["esc10"] == "True" and r["category"] in TARGETS]

    results = {"asset_sha256": {"yamnet.tflite": sha256(args.assets / "yamnet.tflite"),
                                "classes.csv": sha256(args.assets / "classes.csv"),
                                "esc50.csv": sha256(args.esc50 / "esc50.csv")},
               "window_samples": WINDOW, "hop_samples": HOP,
               "sample_rate": SAMPLE_RATE, "score_threshold": THRESHOLD,
               "classes": {}, "dev": {}, "heldout": {}, "mixes": {},
               "silence_control": {}}

    by_fold = {}
    for row in rows:
        by_fold.setdefault(row["fold"], []).append(row)
    for split, folds in (("dev", ["1"]), ("heldout", ["2", "3", "4", "5"])):
        for category, labels in TARGETS.items():
            details, latencies = [], []
            for fold in folds:
                for row in by_fold.get(fold, []):
                    if row["category"] != category:
                        continue
                    hits, lat = clip_windows(model, read_wav_16k(args.esc50 / "audio" / row["filename"]))
                    info = hit_classes(hits, labels)
                    details.append({"filename": row["filename"], "fold": fold,
                                    "hit": labels[0] in info["clip_labels"],
                                    "labels": info["clip_labels"]})
                    latencies.extend(lat)
            tp = sum(1 for d in details if d["hit"])
            results[split][category] = {"metrics": prf(tp, 0, len(details) - tp),
                                        "clips": len(details), "details": details}
        results[split]["invoke_latency_ms"] = {
            "n": len(latencies),
            "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
            "max": round(float(max(latencies)), 3) if latencies else None,
        }

    # Dog + rain mixes, heldout folds only. Gain is relative to rain.
    heldout = [r for r in rows if r["fold"] in "2345"]
    dogs = [r for r in heldout if r["category"] == "dog"]
    rains = [r for r in heldout if r["category"] == "rain"]
    for db in (-5, 0, 5):
        details = []
        for dog, rain in zip(dogs, rains):
            a = normalise(read_wav_16k(args.esc50 / "audio" / dog["filename"]))
            b = normalise(read_wav_16k(args.esc50 / "audio" / rain["filename"]))
            a = a / (np.std(a) + 1e-9) * (10 ** (db / 20.0))
            b = b / (np.std(b) + 1e-9)
            n = min(len(a), len(b))
            data = normalise(a[:n] + b[:n])
            hits, _ = clip_windows(model, data)
            info = hit_classes(hits, ("Dog", "Rain"))
            details.append({"dog": dog["filename"], "rain": rain["filename"],
                            "dog_hit": "Dog" in info["clip_labels"],
                            "rain_hit": "Rain" in info["clip_labels"],
                            "same_window": info["same_window"]})
        results["mixes"][f"dog_at_{db:+d}dB"] = {
            "pairs": len(details),
            "both_clip": sum(1 for d in details if d["dog_hit"] and d["rain_hit"]),
            "dog_only": sum(1 for d in details if d["dog_hit"] and not d["rain_hit"]),
            "rain_only": sum(1 for d in details if not d["dog_hit"] and d["rain_hit"]),
            "neither": sum(1 for d in details if not d["dog_hit"] and not d["rain_hit"]),
            "same_window": sum(1 for d in details if d["same_window"]),
            "details": details,
        }

    silence = np.zeros(SAMPLE_RATE * 5, dtype=np.float64)
    hits, _ = clip_windows(model, silence)
    labels = sorted({c["label"] for item in hits for c in item["candidates"]})
    results["silence_control"] = {"windows": len(hits), "labels": labels,
                                   "target_hits": sorted(set(labels) & set(sum(TARGETS.values(), ())))}

    macro = np.mean([results["heldout"][c]["metrics"]["f1"] for c in TARGETS])
    results["macro_f1_heldout"] = round(float(macro), 4)
    (args.out / "audio_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in results.items()
               if k not in ("dev", "heldout", "mixes")}
    summary["heldout"] = {c: results["heldout"][c]["metrics"] for c in TARGETS}
    summary["mixes"] = {k: {kk: vv for kk, vv in v.items() if kk != "details"}
                        for k, v in results["mixes"].items()}
    (args.out / "audio_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
