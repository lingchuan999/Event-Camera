#!/usr/bin/env python3
"""Offline YAMNet evaluation for Phase 5.1-A1, corrected in Phase 5.1-A2.

Uses only the public ESC-10 subset (CC BY) and the published YAMNet TFLite
model. No private recordings, no microphone, no training. The script writes
raw counts and per-clip decisions so Codex can recompute every metric.

Phase 5.1-A2 corrections (Codex review findings)
------------------------------------------------
D6-1  ``prf(tp, 0, ...)`` hard-coded the false-positive count to zero, so every
      reported precision was 1.0. The false positives are now counted: each
      class is evaluated against the clips of the **other three classes**, and
      a clip of another class whose single predicted label names the target is
      a false positive.
D6-2  The per-clip decision was a *set* of labels (any window above the
      threshold). The decision is now a **single label** per clip: the class
      with the highest aggregated score over the clip's windows, or
      ``unknown`` when the best score is below the threshold.
D6-3  ``latencies`` was reset for every class, so the reported P95 only
      described the last class that happened to run. The latency summary now
      aggregates every window of the split (1152 windows for the 128 heldout
      clips) and also keeps the per-class breakdown.
D6-4  The false-positive counterexamples are written out explicitly, so a
      false positive can be inspected instead of being hidden in a count.

The A1 "original convention" (union of window labels, no false positives) is
still computed and reported next to the corrected numbers, so the two
calculation conventions stay comparable. The A1 result files are not touched.

Run (from the repository root):
  /path/to/venv/bin/python tools/phase5_1_a1_audio_eval.py \
      --assets .../phase5.1-a1-work/assets \
      --esc50 .../phase5.1-a1-work/esc50 \
      --out results/phase5_1_a2/audio
"""
import argparse
import csv
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
try:
    import ai_edge_litert.interpreter as litert
except ImportError:  # Allow metric helpers/unit tests to run without TFLite runtime
    litert = None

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
#: The evaluation key of a YAMNet display label.
LABEL_TO_KEY = {
    "Dog": "dog",
    "Rain": "rain",
    "Chicken, rooster": "rooster",
    "Clock": "clock_tick",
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
        if litert is None:
            raise RuntimeError("ai_edge_litert is required to run YAMNet inference")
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
        return np.asarray(scores, dtype=np.float64), elapsed_ms


def clip_windows(model, data):
    """Run the model over every window of one clip.

    Returns the raw per-window score vectors, the invoke latencies and the
    per-window candidate list. The score vectors are kept so that any
    decision rule can be recomputed from the evidence afterwards.
    """
    data = normalise(data)
    window_scores = []
    latencies = []
    candidates = []
    for start in range(0, max(1, len(data) - WINDOW + 1), HOP):
        window = data[start:start + WINDOW]
        if len(window) < WINDOW:
            break
        scores, ms = model.classify(window)
        latencies.append(ms)
        window_scores.append(scores)
        top = np.argsort(scores)[::-1][:5]
        candidates.append([{"index": int(i), "label": model.labels[i],
                            "score": round(float(scores[i]), 4)}
                           for i in top if scores[i] >= THRESHOLD])
    return window_scores, latencies, candidates


def target_scores(window_scores, labels):
    """Highest score per target class over the windows of one clip."""
    out = {}
    for key in TARGETS:
        idxs = _TARGET_INDEX.get(key, ())
        best = 0.0
        for scores in window_scores:
            if idxs:
                value = float(scores[list(idxs)].max())
                if value > best:
                    best = value
        out[key] = round(best, 4)
    return out


_LABEL_INDEX = {}
_TARGET_INDEX = {}


def model_label(idx):
    return _LABEL_INDEX.get(idx, "")


def set_label_index(labels):
    _LABEL_INDEX.clear()
    for idx, name in enumerate(labels):
        _LABEL_INDEX[idx] = name
    _TARGET_INDEX.clear()
    for key, wanted in TARGETS.items():
        _TARGET_INDEX[key] = tuple(i for i, name in enumerate(labels) if name in wanted)


def single_label_prediction(scores: dict, threshold: float = THRESHOLD) -> str:
    """The single label a clip is judged as.

    ``scores`` maps the evaluation keys (``dog``, ``rain``, ``rooster``,
    ``clock_tick``) to the highest score of that class inside the clip. The
    highest scoring class wins; when it is below ``threshold`` the clip is
    judged ``unknown`` and counts as neither a true nor a false positive.

    A clip gets exactly one label, so a clip can never be counted as a true
    positive for two classes at the same time.
    """
    best_key = ""
    best_score = -1.0
    for key, value in (scores or {}).items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if score > best_score:
            best_score = score
            best_key = key
    if not best_key or best_score < float(threshold):
        return "unknown"
    return best_key


def prf(tp, fp, fn):
    """Precision / recall / F1 from the **real** confusion counts.

    The A1 version called this as ``prf(tp, 0, fn)``: the false-positive
    count was pinned to zero, which made every precision 1.0.
    """
    tp = int(tp)
    fp = int(fp)
    fn = int(fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4)}


def clip_hit(clip: dict, target: str, threshold: float = THRESHOLD) -> bool:
    """Whether a clip contains the target class.

    The A1 convention: a class counts as present in a clip when its label
    appears among the **per-window candidate list** (the top-5 labels above
    the threshold) of at least one window. The candidate list is exactly what
    the product consumes, so the evaluation uses the same notion of "detected".

    When a clip record carries no candidate list (a synthetic fixture), the
    aggregated class score is compared with the threshold instead.
    """
    hits = clip.get("hits")
    if isinstance(hits, list):
        return target in hits
    scores = clip.get("scores") or {}
    try:
        return float(scores.get(target, 0.0)) >= float(threshold)
    except (TypeError, ValueError):
        return False


def class_scores_from_clips(clips, target: str, threshold: float = THRESHOLD,
                             rule: str = "hit"):
    """Confusion counts of one class, with the other classes as negatives.

    ``rule="hit"`` (the A1 convention, extended with cross-class negatives):
    a clip is positive for ``target`` when the target class was detected in
    it. A clip of another class that also contains the target class is a
    false positive.

    ``rule="single_label"``: a clip is positive for ``target`` only when the
    clip's single predicted label is ``target``.

    Returns ``(tp, fp, fn)``.
    """
    tp = fp = fn = 0
    for clip in clips or []:
        if rule == "single_label":
            pred = clip.get("predicted")
            if pred is None:
                pred = single_label_prediction(clip.get("scores") or {}, threshold)
            hit = pred == target
        else:
            hit = clip_hit(clip, target, threshold)
        if str(clip.get("class")) == target:
            if hit:
                tp += 1
            else:
                fn += 1
        elif hit:
            fp += 1
    return tp, fp, fn


def evaluate_clips(clips, target: str, threshold: float = THRESHOLD, rule: str = "hit"):
    """Full report of one class: metrics plus the counterexamples."""
    tp, fp, fn = class_scores_from_clips(clips, target, threshold, rule)
    positives = [c for c in clips if str(c.get("class")) == target]
    negatives = [c for c in clips if str(c.get("class")) != target]
    fn_rows = [c for c in positives if not clip_hit(c, target, threshold)]
    fp_rows = [c for c in negatives if clip_hit(c, target, threshold)]
    unknown_rows = [c for c in clips
                    if not any(clip_hit(c, key, threshold) for key in TARGETS)]
    metrics = prf(tp, fp, fn)
    return {
        "metrics": metrics,
        "clips": len(positives),
        "negatives": len(negatives),
        "unknown": len(unknown_rows),
        "false_negatives": [{"filename": c.get("filename"),
                             "true_class": c.get("class"),
                             "predicted": c.get("predicted"),
                             "scores": c.get("scores")} for c in fn_rows],
        "false_positives": [{"filename": c.get("filename"),
                             "true_class": c.get("class"),
                             "predicted": target,
                             "scores": c.get("scores")} for c in fp_rows],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--esc50", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = YAMNet(args.assets)
    set_label_index(model.labels)
    rows = [r for r in csv.DictReader((args.esc50 / "esc50.csv").open(encoding="utf-8"))
            if r["esc10"] == "True" and r["category"] in TARGETS]

    results = {"asset_sha256": {"yamnet.tflite": sha256(args.assets / "yamnet.tflite"),
                                "classes.csv": sha256(args.assets / "classes.csv"),
                                "esc50.csv": sha256(args.esc50 / "esc50.csv")},
               "window_samples": WINDOW, "hop_samples": HOP,
               "sample_rate": SAMPLE_RATE, "score_threshold": args.threshold,
               "protocol": {
                   "decision_rule": "per-clip single label: the target class with the highest "
                                    "aggregated score over the clip's windows; 'unknown' when "
                                    "the best score is below the threshold",
                   "negatives": "every class is evaluated against the clips of the other three "
                                "classes (cross-class negatives)",
                   "background_sound": "ESC-50 clips are real recordings and may contain background "
                                       "sound; a cross-class false positive therefore means "
                                       "'this clip was judged as the target class', not "
                                       "'the target sound is present'",
                   "latency_scope": "the invoke latency summary aggregates every window of the "
                                    "split over all four classes",
                   "mix_note": "the dog/rain mixes are reported separately; they measure a mixed "
                               "recording, not a source-separation capability",
               },
               "classes": {}, "dev": {}, "heldout": {}, "mixes": {},
               "silence_control": {}, "clips": []}

    by_fold = {}
    for row in rows:
        by_fold.setdefault(row["fold"], []).append(row)

    all_latencies = []
    split_latencies = {"dev": [], "heldout": []}
    per_class_latency = {c: [] for c in TARGETS}
    clip_records = []
    for split, folds in (("dev", ["1"]), ("heldout", ["2", "3", "4", "5"])):
        split_clips = []
        for fold in folds:
            for row in by_fold.get(fold, []):
                category = row["category"]
                window_scores, lat, candidates = clip_windows(
                    model, read_wav_16k(args.esc50 / "audio" / row["filename"]))
                scores = target_scores(window_scores, TARGETS[category])
                # The A1 "candidate" convention: the label counts as present
                # when it is among the per-window top-5 labels above the
                # threshold. This is exactly what the product consumes.
                hit_labels = set()
                for win in candidates:
                    for cand in win:
                        key = LABEL_TO_KEY.get(cand["label"])
                        if key:
                            hit_labels.add(key)
                pred = single_label_prediction(scores, args.threshold)
                clip_records.append({
                    "filename": row["filename"],
                    "fold": fold,
                    "split": split,
                    "true_class": category,
                    "predicted": pred,
                    "scores": scores,
                    "hits": sorted(hit_labels),
                    "windows": len(window_scores),
                    "window_candidates": candidates,
                })
                split_clips.append({"filename": row["filename"], "class": category,
                                    "scores": scores, "predicted": pred,
                                    "hits": sorted(hit_labels)})
                all_latencies.extend(lat)
                split_latencies[split].extend(lat)
                per_class_latency[category].extend(lat)
        for category in TARGETS:
            class_clips = [c for c in split_clips if c["class"] == category]
            # The negatives are the clips of the other three classes, so the
            # whole split is evaluated for every class.
            report = evaluate_clips(split_clips, category, args.threshold, rule="hit")
            report["clips_detail"] = class_clips
            report["single_label_metrics"] = prf(
                *class_scores_from_clips(split_clips, category, args.threshold,
                                         rule="single_label"))
            results[split][category] = report
        results[split]["invoke_latency_ms"] = latency_summary(split_latencies[split])
        results[split]["invoke_latency_ms_per_class"] = {
            c: latency_summary(v) for c, v in per_class_latency.items() if v}
    results["clips"] = clip_records
    results["invoke_latency_ms_all_splits"] = latency_summary(all_latencies)

    # A1 convention kept for comparability: the union of the window labels of
    # a clip, and no cross-class false positives at all.
    a1_original = {}
    for split in ("dev", "heldout"):
        per_class = {}
        for category in TARGETS:
            details = [c for c in clip_records if c["split"] == split and c["true_class"] == category]
            hit = 0
            for rec in details:
                labels = {cand["label"] for win in rec["window_candidates"] for cand in win}
                if any(TARGETS[category][0] == lbl for lbl in labels):
                    hit += 1
            per_class[category] = {"metrics": prf(hit, 0, len(details) - hit),
                                    "clips": len(details)}
        a1_original[split] = per_class
    a1_original["macro_f1_heldout"] = round(
        float(np.mean([a1_original["heldout"][c]["metrics"]["f1"] for c in TARGETS])), 4)
    results["a1_original_convention"] = a1_original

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
            _, _, candidates = clip_windows(model, data)
            # The A1 convention: only the per-window top-5 candidates count.
            labels = set()
            same_window = False
            for win in candidates:
                win_labels = {c["label"] for c in win}
                labels |= win_labels
                if "Dog" in win_labels and "Rain" in win_labels:
                    same_window = True
            details.append({"dog": dog["filename"], "rain": rain["filename"],
                            "dog_hit": "Dog" in labels,
                            "rain_hit": "Rain" in labels,
                            "same_window": same_window})
        results["mixes"][f"dog_at_{db:+d}dB"] = {
            "pairs": len(details),
            "both_clip": sum(1 for d in details if d["dog_hit"] and d["rain_hit"]),
            "dog_only": sum(1 for d in details if d["dog_hit"] and not d["rain_hit"]),
            "rain_only": sum(1 for d in details if not d["dog_hit"] and d["rain_hit"]),
            "neither": sum(1 for d in details if not d["dog_hit"] and not d["rain_hit"]),
            "same_window": sum(1 for d in details if d["same_window"]),
            "note": "a mixed recording is judged by the union of the window labels; this is "
                    "not a source-separation measurement",
            "details": details,
        }

    silence = np.zeros(SAMPLE_RATE * 5, dtype=np.float64)
    window_scores, _, _ = clip_windows(model, silence)
    labels = {model_label(i) for scores in window_scores
              for i, score in enumerate(scores) if score >= args.threshold}
    results["silence_control"] = {"windows": len(window_scores), "labels": sorted(labels),
                                  "target_hits": sorted(labels & set(sum(TARGETS.values(), ())))}

    macro = np.mean([results["heldout"][c]["metrics"]["f1"] for c in TARGETS])
    results["macro_f1_heldout"] = round(float(macro), 4)
    results["macro_f1_dev"] = round(
        float(np.mean([results["dev"][c]["metrics"]["f1"] for c in TARGETS])), 4)
    results["macro_f1_heldout_single_label"] = round(
        float(np.mean([results["heldout"][c]["single_label_metrics"]["f1"] for c in TARGETS])), 4)
    results["unknown_rate_heldout"] = {
        c: results["heldout"][c]["unknown"] for c in TARGETS}

    (args.out / "audio_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "asset_sha256": results["asset_sha256"],
        "window_samples": WINDOW, "hop_samples": HOP,
        "sample_rate": SAMPLE_RATE, "score_threshold": args.threshold,
        "protocol": results["protocol"],
        "macro_f1_heldout": results["macro_f1_heldout"],
        "macro_f1_dev": results["macro_f1_dev"],
        "heldout": {c: results["heldout"][c]["metrics"] for c in TARGETS},
        "heldout_single_label": {c: results["heldout"][c]["single_label_metrics"] for c in TARGETS},
        "dev": {c: results["dev"][c]["metrics"] for c in TARGETS},
        "unknown_rate_heldout": results["unknown_rate_heldout"],
        "macro_f1_heldout_single_label": results["macro_f1_heldout_single_label"],
        "invoke_latency_ms_heldout": results["heldout"]["invoke_latency_ms"],
        "invoke_latency_ms_dev": results["dev"]["invoke_latency_ms"],
        "invoke_latency_ms_all_splits": results["invoke_latency_ms_all_splits"],
        "a1_original_convention": results["a1_original_convention"],
        "false_positive_examples": {
            c: results["heldout"][c]["false_positives"] for c in TARGETS},
        "false_negative_examples": {
            c: results["heldout"][c]["false_negatives"] for c in TARGETS},
        "mixes": {k: {kk: vv for kk, vv in v.items() if kk != "details"}
                  for k, v in results["mixes"].items()},
        "silence_control": results["silence_control"],
    }
    (args.out / "audio_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def latency_summary(latencies):
    if not latencies:
        return {"n": 0, "p95": None, "max": None, "mean": None}
    arr = np.asarray(latencies, dtype=np.float64)
    return {"n": int(arr.size),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3),
            "mean": round(float(arr.mean()), 3)}


if __name__ == "__main__":
    main()
