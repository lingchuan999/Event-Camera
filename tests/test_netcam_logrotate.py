"""Log rotation tests: size trigger, compression, bounded generations, no data loss."""
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netcam.logrotate import RotatingJsonlLog, rotate_if_needed  # noqa: E402


class RotateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rotate-")
        self.dir = Path(self.tmp.name)
        self.log = self.dir / "access.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_rotation_below_limit(self):
        self.log.write_text("small\n", encoding="utf-8")
        self.assertFalse(rotate_if_needed(self.log, max_bytes=1024))
        self.assertTrue(self.log.is_file())

    def test_missing_file_is_not_an_error(self):
        self.assertFalse(rotate_if_needed(self.dir / "absent.jsonl", max_bytes=1))

    def test_rotation_creates_compressed_generation(self):
        self.log.write_text("x" * 4096, encoding="utf-8")
        self.assertTrue(rotate_if_needed(self.log, max_bytes=1024, keep=7))
        generations = list(self.dir.glob("access.jsonl.*.gz"))
        self.assertEqual(len(generations), 1)
        with gzip.open(generations[0], "rt", encoding="utf-8") as f:
            self.assertEqual(f.read(), "x" * 4096)

    def test_active_log_is_recreated_empty(self):
        self.log.write_text("x" * 4096, encoding="utf-8")
        rotate_if_needed(self.log, max_bytes=1024)
        # The active path must exist immediately after rotation, so a reader never sees
        # the log disappear, and it must start empty.
        self.assertTrue(self.log.is_file())
        self.assertEqual(self.log.read_text(encoding="utf-8"), "")

    def test_keep_limit_prunes_oldest(self):
        for i in range(5):
            self.log.write_text(f"gen{i}" + "x" * 2048, encoding="utf-8")
            rotate_if_needed(self.log, max_bytes=1024, keep=2)
        generations = list(self.dir.glob("access.jsonl.*.gz"))
        self.assertLessEqual(len(generations), 2)

    def test_rotating_log_emits_without_losing_lines(self):
        # keep is large here so pruning cannot remove generations: any shortfall in the
        # line count would mean a rotation overwrote an earlier generation.
        logger = RotatingJsonlLog(self.log, max_bytes=2048, keep=1000, check_every=5)
        for i in range(60):
            logger.emit("access", path=f"/api/v1/x{i}", status=200, pad="y" * 64)
        self.assertTrue(self.log.is_file())
        total = 0
        for gz in self.dir.glob("access.jsonl.*.gz"):
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                total += sum(1 for _ in f)
        with open(self.log, encoding="utf-8") as f:
            total += sum(1 for _ in f)
        self.assertEqual(total, 60)

    def test_rapid_rotations_do_not_collide(self):
        for i in range(6):
            self.log.write_text(f"gen{i}", encoding="utf-8")
            rotate_if_needed(self.log, max_bytes=1, keep=1000)
        generations = list(self.dir.glob("access.jsonl.*.gz"))
        self.assertEqual(len(generations), 6, "same-second rotations must not overwrite")
        contents = set()
        for gz in generations:
            with gzip.open(gz, "rt", encoding="utf-8") as f:
                contents.add(f.read())
        self.assertEqual(contents, {f"gen{i}" for i in range(6)})

    def test_rotating_log_emit_many_batch_atomic_lines(self):
        logger = RotatingJsonlLog(self.log, max_bytes=1024, keep=1000, check_every=10)
        entries = [("e2e_import_sample", {"batch_id": "imp_0000000000000001", "i": i})
                   for i in range(4)]
        entries.append(("e2e_import_batch", {"batch_id": "imp_0000000000000001",
                                             "samples": 4}))
        records = logger.emit_many(entries)
        self.assertEqual(len(records), 5)
        lines = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual([json.loads(l)["event"] for l in lines],
                         ["e2e_import_sample"] * 4 + ["e2e_import_batch"])


if __name__ == "__main__":
    unittest.main()
