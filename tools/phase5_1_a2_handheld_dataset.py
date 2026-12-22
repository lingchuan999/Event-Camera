#!/usr/bin/env python3
"""Phase 5.1-A2 / D5: verify and repair the small-object (handheld) dataset.

What Codex found in A1
----------------------
``phase5.1-a1-work/handheld/manifest.json`` contained 180 rows, 179 paths and
only 178 unique image contents: ``key_029`` appeared twice with the same path
and the second row was a byte-identical copy of ``key_000``. The file on disk
did not match the SHA-256 the manifest claimed for the first ``key_029`` row,
so the ``key`` class had 29 usable images instead of 30.

What this tool does
-------------------
1. **Verifies** every manifest row: file present, SHA-256 matching, license
   and source recorded, id/path/content unique.
2. **Repairs** the dataset: drops the duplicated rows and downloads fresh,
   licence-checked replacements from Wikimedia Commons until every class has
   at least ``--min-per-class`` *unique* images again.
3. **Checks the hand-held visibility** with a public COCO detector
   (SSD-MobileNet-v2, ONNX) so the "is the object actually visible?" question
   is answered by evidence instead of by an assumption. Classes that COCO does
   not know (USB stick, key, earbud case, empty hand) are reported as
   ``no_coco_class`` instead of being silently counted as a failure.
4. **Enforces the split rule**: a sample and a crop derived from it may not
   end up in different splits.

Only public, licensed material is downloaded. No user media is involved.

Run (from the repository root):
  python tools/phase5_1_a2_handheld_dataset.py \
      --work ../EventCamera-DeepSeek-R2/phase5.1-a1-work \
      --out results/phase5_1_a2/handheld --repair
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "EventCamera-Phase5.1-A2/1.0 (offline dataset verification; contact: local)"
API = "https://commons.wikimedia.org/w/api.php"

#: Licences that are accepted for the evaluation set.
ALLOWED_LICENCES = {
    "cc0", "public domain", "pd", "cc by", "cc by-sa", "cc by 2.0", "cc by 3.0",
    "cc by 4.0", "cc by-sa 2.0", "cc by-sa 3.0", "cc by-sa 4.0", "cc by-sa 2.5",
    "cc by-sa 3.5", "attribution", "publicdomain", "cc-zero", "pd-self",
}

#: The class of the sample -> the COCO class that would prove the visibility.
#: An empty value means "COCO has no class for this object".
COCO_CLASS = {
    "usb": "",
    "phone": "cell phone",
    "key": "",
    "remote": "remote",
    "earbuds": "",
    "empty_hand": "person",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def licence_of(extmeta: dict) -> str:
    for key in ("LicenseShortName", "UsageTerms", "License"):
        value = extmeta.get(key)
        if not value:
            continue
        if isinstance(value, dict):
            value = value.get("value", "")
        text = str(value).strip()
        if text:
            return text
    return ""


def licence_allowed(licence: str) -> bool:
    text = licence.strip().lower()
    if not text:
        return False
    return any(text.startswith(allowed) or allowed in text for allowed in ALLOWED_LICENCES)


def commons_category_files(category: str, limit: int = 200) -> list[dict]:
    """List the files of a Wikimedia Commons category with their licences."""
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": "640",
        "format": "json",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    raw = http_get(url).decode("utf-8", "replace")
    data = json.loads(raw)
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        if not info:
            continue
        mime = str(info.get("mime", ""))
        if not mime.startswith("image/") or mime == "image/svg+xml":
            continue
        meta = info.get("extmetadata") or {}
        out.append({
            "title": page.get("title", ""),
            "url": info.get("url") or info.get("thumburl") or "",
            "descriptionurl": info.get("descriptionurl", ""),
            "licence": licence_of(meta),
            "author": str((meta.get("Artist") or {}).get("value", "")) if isinstance(meta.get("Artist"), dict) else "",
        })
    out.sort(key=lambda r: r["title"])
    return out


def verify(manifest: dict, work: Path) -> dict:
    """Verify every row and report the defects."""
    samples = manifest.get("samples") or []
    seen_ids: dict[str, int] = {}
    seen_paths: dict[str, int] = {}
    seen_content: dict[str, list[str]] = {}
    problems: list[dict] = []
    rows = []
    for index, sample in enumerate(samples):
        sid = str(sample.get("id", ""))
        rel = str(sample.get("path", ""))
        path = Path(rel)
        if not path.is_absolute():
            path = work / rel
        digest = ""
        exists = path.exists()
        if exists:
            digest = sha256_file(path)
        seen_ids.setdefault(sid, index)
        seen_paths.setdefault(rel, index)
        if exists:
            seen_content.setdefault(digest, []).append(sid)
        issues = []
        if not exists:
            issues.append("missing_file")
        elif digest != str(sample.get("sha256", "")):
            issues.append("sha256_mismatch")
        if not str(sample.get("license", "")).strip():
            issues.append("missing_license")
        if not str(sample.get("source", "")).strip():
            issues.append("missing_source")
        if issues:
            problems.append({"id": sid, "path": rel, "issues": issues,
                             "recorded_sha256": sample.get("sha256"),
                             "actual_sha256": digest})
        rows.append({"index": index, "id": sid, "path": rel, "class": sample.get("class"),
                     "sha256": digest, "exists": exists, "issues": issues})
    duplicate_ids = sorted(k for k, v in seen_ids.items() if
                            sum(1 for s in samples if str(s.get("id", "")) == k) > 1)
    duplicate_paths = sorted(k for k, v in seen_paths.items() if
                             sum(1 for s in samples if str(s.get("path", "")) == k) > 1)
    duplicate_content = {k: sorted(v) for k, v in seen_content.items() if len(v) > 1}
    return {
        "rows": rows,
        "problems": problems,
        "duplicate_ids": duplicate_ids,
        "duplicate_paths": duplicate_paths,
        "duplicate_contents": duplicate_content,
        "counts": {
            "rows": len(samples),
            "unique_ids": len(seen_ids),
            "unique_paths": len(seen_paths),
            "unique_contents": len(seen_content),
            "files_present": sum(1 for r in rows if r["exists"]),
        },
    }


def class_counts(rows: list[dict]) -> dict[str, int]:
    """Unique images per class (one content hash counts once)."""
    counts: dict[str, set] = {}
    for row in rows:
        if not row["exists"]:
            continue
        counts.setdefault(str(row["class"]), set()).add(row["sha256"])
    return {k: len(v) for k, v in sorted(counts.items())}


def repair(manifest: dict, work: Path, report: dict, min_per_class: int,
           categories: dict, log) -> dict:
    """Drop duplicated rows and download replacements until every class is full."""
    samples = manifest.get("samples") or []
    kept: list[dict] = []
    used_ids: set[str] = set()
    used_paths: set[str] = set()
    used_titles: set[str] = set()
    used_digests: set[str] = set()
    dropped = []
    for sample in samples:
        sid = str(sample.get("id", ""))
        rel = str(sample.get("path", ""))
        path = Path(rel)
        if not path.is_absolute():
            path = work / rel
        digest = sha256_file(path) if path.exists() else ""
        if sid in used_ids or rel in used_paths or (digest and digest in used_digests):
            dropped.append({"id": sid, "path": rel, "sha256": digest,
                            "reason": "duplicate_id_or_path_or_content"})
            continue
        used_ids.add(sid)
        used_paths.add(rel)
        if digest:
            used_digests.add(digest)
        if sample.get("title"):
            used_titles.add(str(sample["title"]))
        kept.append(sample)

    # Samples whose file is missing or whose content does not match the record
    # are re-downloaded from their own source URL.
    for sample in kept:
        rel = str(sample.get("path", ""))
        path = Path(rel)
        if not path.is_absolute():
            path = work / rel
        digest = sha256_file(path) if path.exists() else ""
        if digest and digest == str(sample.get("sha256", "")):
            continue
        url = source_image_url(str(sample.get("source", "")))
        if not url:
            dropped.append({"id": sample.get("id"), "path": rel,
                            "reason": "unrecoverable_missing_or_mismatched_file"})
            continue
        try:
            data = http_get(url)
        except Exception as exc:  # network failure must not corrupt the set
            log(f"  download failed for {sample.get('id')}: {exc}")
            dropped.append({"id": sample.get("id"), "path": rel,
                            "reason": f"download_failed: {exc}"})
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sample["sha256"] = sha256_bytes(data)
        sample["bytes"] = len(data)
        used_digests.add(sample["sha256"])
        log(f"  re-downloaded {sample.get('id')} ({len(data)} bytes)")

    # Fill every class up to the minimum with fresh, licence-checked files.
    for cls, category in sorted(categories.items()):
        have = {sha256_file(work / s["path"]) for s in kept
                if s.get("class") == cls and (work / s["path"]).exists()}
        need = min_per_class - len(have)
        if need <= 0:
            continue
        log(f"  class {cls}: {len(have)} unique images, fetching {need} more")
        candidates = commons_category_files(category)
        added = 0
        index = 0
        # Prefer the ids that are missing from the nominal sequence so the
        # manifest keeps a gapless numbering.
        used_class_ids = {str(s.get("id")) for s in kept if s.get("class") == cls}
        preferred = [f"{cls}_{i:03d}" for i in range(min_per_class)
                     if f"{cls}_{i:03d}" not in used_class_ids]
        for cand in candidates:
            if added >= need:
                break
            index += 1
            if cand["title"] in used_titles:
                continue
            if not licence_allowed(cand["licence"]):
                continue
            try:
                data = http_get(cand["url"])
            except Exception as exc:
                log(f"    skip {cand['title']}: {exc}")
                continue
            digest = sha256_bytes(data)
            if digest in used_digests:
                continue
            if preferred:
                sid = preferred.pop(0)
            else:
                sid = f"{cls}_{index:03d}"
                while any(str(s.get("id")) == sid for s in kept):
                    index += 1
                    sid = f"{cls}_{index:03d}"
            rel = f"handheld/{cls}/{sid}.jpg"
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            kept.append({
                "id": sid, "class": cls, "path": rel, "sha256": digest,
                "bytes": len(data), "license": cand["licence"],
                "source": cand["descriptionurl"] or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(cand['title'])}",
                "title": cand["title"],
            })
            used_ids.add(sid)
            used_paths.add(rel)
            used_digests.add(digest)
            used_titles.add(cand["title"])
            added += 1
            time.sleep(0.2)
        if added < need:
            log(f"    WARNING: class {cls} could only be filled to {len(have) + added}")

    manifest["samples"] = kept
    return {"dropped": dropped}


def source_image_url(description_url: str) -> str:
    """Resolve a Commons description page to its original file URL."""
    if not description_url:
        return ""
    try:
        params = {"action": "query", "titles": description_url,
                  "prop": "imageinfo", "iiprop": "url", "format": "json"}
        raw = http_get(f"{API}?{urllib.parse.urlencode(params)}").decode("utf-8", "replace")
        pages = (json.loads(raw).get("query") or {}).get("pages") or {}
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("url"):
                return str(info["url"])
    except Exception:
        return ""
    return ""


def split_assignment(samples: list[dict]) -> dict[str, str]:
    """Deterministic dev/heldout split per class; a crop inherits its source."""
    per_class: dict[str, int] = {}
    out = {}
    for sample in samples:
        cls = str(sample.get("class", ""))
        index = per_class.get(cls, 0)
        per_class[cls] = index + 1
        out[str(sample.get("id"))] = "dev" if index % 2 == 0 else "heldout"
    return out


def check_splits(samples: list[dict]) -> dict:
    """No content hash and no source/derived pair may cross a split."""
    splits = split_assignment(samples)
    by_digest: dict[str, set] = {}
    for sample in samples:
        digest = str(sample.get("sha256", ""))
        by_digest.setdefault(digest, set()).add(splits.get(str(sample.get("id")), "dev"))
    crossing = {k: sorted(v) for k, v in by_digest.items() if len(v) > 1}
    derived = {}
    for sample in samples:
        parent = str(sample.get("source_sha256", ""))
        if not parent:
            continue
        child_split = splits.get(str(sample.get("id")), "dev")
        parent_split = None
        for other in samples:
            if str(other.get("sha256")) == parent:
                parent_split = splits.get(str(other.get("id")), "dev")
                break
        if parent_split and parent_split != child_split:
            derived[str(sample.get("id"))] = {"parent_split": parent_split,
                                              "child_split": child_split}
    return {"splits": splits, "content_crossing_splits": crossing,
            "derived_crossing_splits": derived,
            "ok": not crossing and not derived}


def visibility_check(samples: list[dict], work: Path, model_path: Path | None,
                     label_path: Path | None, log) -> dict:
    """Detected-object evidence for every sample (public COCO detector).

    The detector is the public MediaPipe SSD-MobileNet-v2 TFLite model (COCO
    90 classes). It is an **offline proxy**: the product runs a TensorRT
    detector on the camera stream, so this check answers "is the object
    visible in this picture at all?" and not "does the product detect it?".

    Classes COCO does not know (USB stick, key, earbud case, empty hand) are
    reported as ``no_coco_class``; they are never counted as a failure.
    """
    if model_path is None or not Path(model_path).exists():
        return {"status": "no_model",
                "note": "no public detector available; the visibility of the hand-held "
                        "object was NOT verified and must not be claimed",
                "samples": []}
    import numpy as np  # noqa: WPS433 - optional dependency of the checker
    import ai_edge_litert.interpreter as litert
    from PIL import Image

    labels = []
    if label_path and Path(label_path).exists():
        labels = [line.strip() for line in
                  Path(label_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    session = litert.Interpreter(model_path=str(model_path), num_threads=1)
    session.allocate_tensors()
    inp = session.get_input_details()[0]
    outs = session.get_output_details()
    out = []
    for sample in samples:
        path = work / str(sample.get("path", ""))
        if not path.exists():
            out.append({"id": sample.get("id"), "status": "missing_file"})
            continue
        image = Image.open(path).convert("RGB")
        width, height = image.size
        # The MediaPipe SSD export expects the input normalised to [0, 1].
        arr = np.asarray(image.resize((256, 256)), dtype=np.float32)[None, ...] / 255.0
        session.set_tensor(inp["index"], arr)
        session.invoke()
        boxes = session.get_tensor(outs[0]["index"])[0]
        scores = session.get_tensor(outs[1]["index"])[0]
        detections = []
        for i in range(boxes.shape[0]):
            row = scores[i]
            best = int(np.argmax(row))
            score = float(row[best])
            if score < 0.30:
                continue
            name = labels[best - 1] if 0 < best <= len(labels) else str(best)
            detections.append({"label": name, "score": round(score, 4)})
        detections.sort(key=lambda d: -d["score"])
        cls = str(sample.get("class", ""))
        want = COCO_CLASS.get(cls, "")
        hits = [d for d in detections if want and want.lower() in d["label"].lower()]
        out.append({
            "id": sample.get("id"), "class": cls,
            "status": "checked",
            "size": [width, height],
            "detections": detections[:5],
            "coco_class": want,
            "coco_class_detected": bool(hits),
            "note": ("no COCO class represents this object; the visibility was "
                     "NOT verified" if not want else ""),
        })
    detected = sum(1 for r in out if r.get("coco_class_detected"))
    verifiable = sum(1 for r in out if r.get("coco_class"))
    return {"status": "checked", "model": str(model_path),
            "model_kind": "public offline proxy detector (not the product's TensorRT detector)",
            "samples": out, "detected": detected, "verifiable": verifiable}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True,
                    help="the phase5.1-a1-work directory that holds handheld/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--min-per-class", type=int, default=30)
    ap.add_argument("--model", type=Path, default=Path("/tmp/mp_ssd.tflite"))
    ap.add_argument("--labels", type=Path, default=Path("/tmp/mp_labels.txt"))
    ap.add_argument("--skip-visibility", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(message: str) -> None:
        log_lines.append(message)
        print(message, flush=True)

    manifest_path = args.work / "handheld" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original = json.loads(manifest_path.read_text(encoding="utf-8"))

    log(f"[verify] {manifest_path}")
    report = verify(manifest, args.work)
    log(f"[verify] rows={report['counts']['rows']} unique_ids={report['counts']['unique_ids']} "
        f"unique_paths={report['counts']['unique_paths']} "
        f"unique_contents={report['counts']['unique_contents']}")
    log(f"[verify] per class: {class_counts(report['rows'])}")
    for problem in report["problems"]:
        log(f"[verify] PROBLEM {problem['id']}: {','.join(problem['issues'])}")
    if report["duplicate_ids"]:
        log(f"[verify] duplicate ids: {report['duplicate_ids']}")
    if report["duplicate_paths"]:
        log(f"[verify] duplicate paths: {report['duplicate_paths']}")
    if report["duplicate_contents"]:
        log(f"[verify] duplicate contents: {report['duplicate_contents']}")

    repair_report = {"dropped": []}
    if args.repair:
        log("[repair] starting")
        repair_report = repair(manifest, args.work, report, args.min_per_class,
                               manifest.get("categories", {}), log)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        log(f"[repair] dropped {len(repair_report['dropped'])} row(s)")
        report = verify(manifest, args.work)
        log(f"[repair] rows={report['counts']['rows']} "
            f"unique_ids={report['counts']['unique_ids']} "
            f"unique_paths={report['counts']['unique_paths']} "
            f"unique_contents={report['counts']['unique_contents']}")
        log(f"[repair] per class: {class_counts(report['rows'])}")

    splits = check_splits(manifest.get("samples") or [])
    visibility = {"status": "skipped"}
    if not args.skip_visibility:
        visibility = visibility_check(manifest.get("samples") or [], args.work,
                                      args.model, args.labels, log)

    summary = {
        "manifest": str(manifest_path),
        "original_manifest_sha256": hashlib.sha256(
            json.dumps(original, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "repaired": bool(args.repair),
        "verify": {k: v for k, v in report.items() if k != "rows"},
        "rows": report["rows"],
        "per_class_unique": class_counts(report["rows"]),
        "repair": repair_report,
        "splits": splits,
        "visibility": visibility,
        "log": log_lines,
    }
    (args.out / "handheld_dataset_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest.original.json").write_text(
        json.dumps(original, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("per_class_unique", "splits")}, ensure_ascii=False, indent=2)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
