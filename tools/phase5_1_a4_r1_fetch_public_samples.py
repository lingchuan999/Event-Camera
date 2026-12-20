#!/usr/bin/env python3
"""Fetch a small, attributed, publicly licensed image set for the A4-R1 real-model probe.

These images are a *supplemental* static-image probe. They are NOT independent
video segments and can never satisfy the frozen >=30 segments/class acceptance
gate. Every file is downloaded from Wikimedia Commons with its licence and
author recorded in the manifest; no private camera footage is used.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

# (Commons file title, ground-truth class) - chosen from public category pages.
FILES = [
    ("USB flash drive.JPG", "usb"),
    ("SanDisk Cruzer Titanium 01.jpg", "usb"),
    ("SanDisk Cruzer Force.jpg", "usb"),
    ("Samsung FIT Plus 128GB flash drive HS1.jpg", "usb"),
    ("Supertalent USB-Stick.jpg", "usb"),
    ("SanDisk Ultra Fair USB 3.0.jpg", "usb"),
    ("Blackview A60 Smartphone Android mobile phone front screen in standby mode.jpg", "phone"),
    ("20151029 115836 iPhone 5.jpg", "phone"),
    ("Motorola Moto G31 2021 model.jpg", "phone"),
    ("1001stories smartphone.jpg", "phone"),
    ("2016-10-19 mobile phones.jpg", "phone"),
    ("Galaxy S25 Black (front).png", "phone"),
]

UA = "EventCamera-A4-R1-public-probe/1.0 (offline acceptance check)"


def _get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean(value: str) -> str:
    value = re.sub(r"<[^>]+>", "", html.unescape(value or ""))
    return " ".join(value.split())[:200]


def metadata(title: str) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "extmetadata", "titles": "File:" + title,
    })
    data = json.loads(_get(url, 20.0).decode("utf-8"))
    page = next(iter(data["query"]["pages"].values()))
    info = page.get("imageinfo", [{}])[0]
    ext = info.get("extmetadata", {})
    return {
        "source_page": "https://commons.wikimedia.org/wiki/File:" + urllib.parse.quote(title.replace(" ", "_")),
        "license": _clean(ext.get("LicenseShortName", {}).get("value", "unknown")),
        "artist": _clean(ext.get("Artist", {}).get("value", "unknown")),
        "description_url": info.get("descriptionurl", ""),
    }


def fetch_one(title: str, cls: str, out_dir: Path, width: int = 640) -> dict:
    meta = metadata(title)
    url = ("https://commons.wikimedia.org/wiki/Special:FilePath/"
           + urllib.parse.quote(title) + f"?width={width}")
    raw = _get(url, 45.0)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    stem = hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]
    path = out_dir / f"{cls}_{stem}.jpg"
    img.save(path, format="JPEG", quality=88)
    return {
        "image_id": f"{cls}-{stem}",
        "object_class": cls,
        "title": title,
        "file": str(path.relative_to(ROOT)),
        "width": img.width, "height": img.height,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results/phase5_1_a4_r1/public_samples"))
    ap.add_argument("--manifest", default=str(ROOT / "results/phase5_1_a4_r1/public_samples_manifest.json"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for title, cls in FILES:
        try:
            rec = fetch_one(title, cls, out_dir)
            records.append(rec)
            print(f"OK {cls:6s} {rec['image_id']} {rec['license']} {rec['file']}")
        except Exception as exc:  # noqa: BLE001 - record failures, never fabricate
            print(f"FAIL {cls:6s} {title}: {type(exc).__name__}: {exc}")
    manifest = {
        "purpose": "supplemental static-image probe for real Qwen model call chain",
        "not_video_segments": True,
        "accepted_for_frozen_gate": False,
        "source": "Wikimedia Commons, attribution recorded per image",
        "records": records,
    }
    Path(args.manifest).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest -> {args.manifest} ({len(records)} images)")
    return 0 if len(records) == len(FILES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
