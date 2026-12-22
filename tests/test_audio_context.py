import json
import tempfile
import unittest
from pathlib import Path

from src.vlm_worker import audio_context, visual_prompt


class TestAudioContext(unittest.TestCase):
    def test_missing_and_stale(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            for data in (None, 'bad', '[]', '[{"end_ms":2000,"candidates":[]}]'):
                if data:
                    (path / 'audio_events.json').write_text(data)
                self.assertEqual(audio_context(path, 1000)['status'], 'unavailable')

    def test_nearest_not_latest(self):
        with tempfile.TemporaryDirectory() as name:
            rows = [{'end_ms': 980, 'candidates': [{'label': 'Rain'}]},
                    {'end_ms': 1490, 'candidates': []}]
            (Path(name) / 'audio_events.json').write_text(json.dumps(rows))
            result = audio_context(Path(name), 1000)
            self.assertEqual(result['end_delta_ms'], -20)
            self.assertEqual(result['candidates'][0]['label'], 'Rain')

    def test_phone_hint(self):
        prompt = visual_prompt(0, '#9 cell phone dx=2; #3 person')
        self.assertNotIn('cell phone', prompt)
        self.assertIn('person', prompt)
        self.assertIn('缺少历史', prompt)
