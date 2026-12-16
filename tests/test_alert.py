import json
import unittest

from src.vlm_worker import parse_alert


class AlertTest(unittest.TestCase):
    def test_explicit_level_wins(self):
        for level in ("normal", "warn", "alert"):
            record = dict(level=level, target="人员", action="快速走动", description="无异常告警")
            self.assertEqual(parse_alert(json.dumps(record)), record)

    def test_malformed(self):
        for text in ("无异常告警", "{}", "[]", '{"level":'):
            with self.assertRaises(ValueError):
                parse_alert(text)
        for bad in (dict(level="unknown"), dict(target=None), dict(action=" "), dict(extra=True)):
            record = dict(level="normal", target="人员", action="走动", description="无异常")
            with self.assertRaises(ValueError):
                parse_alert(json.dumps({**record, **bad}))
