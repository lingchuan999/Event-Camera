#!/usr/bin/env python3
"""Freeze the local UR Fall event inventory used by Phase 5.1-A1.

No images are copied and no private media is touched. Subject/event IDs are
kept disjoint between dev and heldout. The JSON manifest records file bytes
and a SHA-256 chain so the same input set can be replayed later.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/cuizhekai/datasets/EventCamera")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(part, split, label):
    base = ROOT / part
    if not base.exists():
        return []
    out = []
    for event in sorted(base.iterdir()):
        if not event.is_dir():
            continue
        frames = sorted(event.rglob("*.png")) or sorted(event.rglob("*.jpg"))
        chain = hashlib.sha256()
        for frame in frames:
            chain.update(str(frame.relative_to(ROOT)).encode())
            chain.update(file_sha(frame).encode())
        out.append({
            "event_id": event.name,
            "split": split,
            "label": label,
            "frame_count": len(frames),
            "frame_sha256_chain": chain.hexdigest(),
            "first_frame": str(frames[0]) if frames else "",
            "last_frame": str(frames[-1]) if frames else "",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = {
        "source": "UR Fall Detection Dataset (University of Rzeszow), local copy",
        "source_url": "http://fenix.ur.edu.pl/~mkepski/ds/uf.html",
        "license": "Academic research use; see source terms",
        "split_rule": "event/subject ID 01-15 = dev, 16-40 = heldout; no cross-split reuse",
        "note": "UP-Fall (~850 GB, access request) was not obtained in this session; "
                "these are real RGB events but only 30 fall events total, below the "
                "recommended 50 independent falls.",
        "events": (
            collect("alert", "dev", "fall") +
            collect("hard_negative", "dev", "hard_negative") +
            collect("heldout_urfall/alert", "heldout", "fall") +
            collect("heldout_urfall/hard_negative", "heldout", "hard_negative")
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for event in manifest["events"]:
        key = f"{event['split']}/{event['label']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
