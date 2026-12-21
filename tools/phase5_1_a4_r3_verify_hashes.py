#!/usr/bin/env python3
"""Verify that an isolated source tree matches the recorded R3 file hashes.

Usage:
  python3 tools/phase5_1_a4_r3_verify_hashes.py \
      --root /tmp/ec_r3_build \
      --manifest results/phase5_1_a4_r3/version_manifest.json

The manifest is generated from the local working tree at the end of R3; the
Jetson build directory is populated by rsync from that tree. Any MISMATCH or
MISSING file is a hard failure: the acceptance session must not run on a
different version than the one that was reviewed locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="isolated source tree root")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--section", default="r3_working_tree",
                    help="manifest key mapping relative paths to SHA256")
    args = ap.parse_args()
    root = Path(args.root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    files = manifest.get(args.section)
    if not isinstance(files, dict) or not files:
        print(f"ERROR: manifest section '{args.section}' missing/empty",
              file=sys.stderr)
        return 2
    ok = 0
    bad = []
    for rel, expected in sorted(files.items()):
        path = root / rel
        if not path.is_file():
            bad.append(f"MISSING {rel}")
            continue
        actual = sha256(path)
        if actual != expected:
            bad.append(f"MISMATCH {rel} expected={expected} actual={actual}")
        else:
            ok += 1
    print(json.dumps({
        "root": str(root),
        "manifest": args.manifest,
        "section": args.section,
        "checked": len(files),
        "matched": ok,
        "status": "PASS" if not bad else "FAIL",
        "problems": bad,
    }, ensure_ascii=False, indent=2))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
