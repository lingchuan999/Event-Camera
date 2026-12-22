#!/usr/bin/env python3
"""Unit tests for unified runtime_config (no silent engine fallback, SHA-256 manifest)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import runtime_config as rc


class TestRuntimeConfig(unittest.TestCase):
    def test_missing_engine_fails_loudly_no_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                rc.resolve_engine_path("models/nonexistent_engine.engine", Path(td))

    def test_valid_engine_manifest_records_sha256_and_params(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "models" / "yolo11n_fp16.engine"
            eng.parent.mkdir(parents=True)
            eng.write_bytes(b"fake-trt-plan-bytes")
            resolved = rc.resolve_engine_path("models/yolo11n_fp16.engine", root)
            self.assertEqual(resolved, eng.resolve())
            mpath = root / "out" / "runtime_manifest.json"
            m = rc.write_runtime_manifest(
                mpath,
                root=root,
                entrypoint="scripts/run_jetson.py",
                source="c922",
                engine_path=resolved,
                trigger_pct=0.5,
            )
            loaded = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(loaded["engine_sha256"], rc.sha256_file(eng))
            self.assertEqual(loaded["input_size"], "640x640")
            self.assertEqual(loaded["cooldown_clock"], "steady_clock_monotonic")
            self.assertEqual(loaded["vlm_ctx"], 1024)
            self.assertEqual(loaded["vlm_max_tokens"], 160)
            self.assertEqual(m["engine_name"], "yolo11n_fp16.engine")


if __name__ == "__main__":
    unittest.main()
