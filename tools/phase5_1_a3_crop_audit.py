#!/usr/bin/env python3
"""Phase 5.1-A3: crop geometry audit for the hand-held comparison.

Reports the three numbers the task asks for:
  * original pixel dimensions of every source image and of every crop;
  * crop coverage = crop area / source area;
  * wrong-attribution rate = crops whose pixels do not belong to the sample.

The offline harness crops the same colour picture it was given, so a wrong
attribution is a bug in the harness and must be zero. The runtime guard lives
in src/event_sim.cpp (confirmed person box, >=2% overlap, colour frame only)
and is checked separately; the runtime wrong-attribution rate is BLOCKED
without real camera frames.
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from phase5_1_a2_handheld_eval import salient_crop_rect, crop_is_real_pixels  # noqa: E402


def main() -> int:
    work = Path("/home/cuizhekai/Projects/EventCamera-DeepSeek-R2/phase5.1-a1-work")
    out = ROOT / "results" / "phase5_1_a3" / "crop_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((work / "handheld" / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for sample in manifest.get("samples", []):
        path = work / sample["path"]
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        rect = salient_crop_rect(image)
        crop = image.crop(rect)
        sw, sh = image.size
        cw, ch = crop.size
        rows.append({
            "id": sample["id"],
            "class": sample["class"],
            "source_px": [sw, sh],
            "crop_px": [cw, ch],
            "rect": list(rect),
            "coverage": round((cw * ch) / (sw * sh), 4),
            "real_pixels": crop_is_real_pixels(image, rect, crop),
        })
    coverage = [r["coverage"] for r in rows]
    wrong = sum(1 for r in rows if not r["real_pixels"])
    report = {
        "samples": len(rows),
        "original_px": {
            "unique_sizes": sorted({tuple(r["source_px"]) for r in rows}),
            "min_width": min(r["source_px"][0] for r in rows),
            "min_height": min(r["source_px"][1] for r in rows),
        },
        "crop_px": {
            "min": [min(r["crop_px"][0] for r in rows), min(r["crop_px"][1] for r in rows)],
            "max": [max(r["crop_px"][0] for r in rows), max(r["crop_px"][1] for r in rows)],
        },
        "coverage": {
            "min": round(min(coverage), 4),
            "mean": round(sum(coverage) / len(coverage), 4),
            "max": round(max(coverage), 4),
        },
        "wrong_attribution": {"count": wrong, "total": len(rows),
                              "rate": round(wrong / len(rows), 4)},
        "runtime_guard": {
            "status": "source_checked",
            "person_required": True,
            "min_overlap_fraction_of_person_box": 0.02,
            "source": "color_bgr only; no overlay",
            "runtime_wrong_attribution_rate": "BLOCKED: no real camera frames offline",
        },
        "rows": rows,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
