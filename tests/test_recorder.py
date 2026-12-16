import csv
import tempfile
import unittest
import zlib
from pathlib import Path

from src.recorder import Recorder


class ClipTest(unittest.TestCase):
    def test_pre_post_and_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = Recorder(0, folder)
            for t in range(20000):
                if t % 100:
                    continue
                if t == 9000:
                    recorder.request('trig_1', 7000)
                    recorder.request('trig_2', 8700)
                recorder.push(t, 1, 1, b'jpeg', 3, 1, t//100, zlib.compress(bytes([1, 0, 255])))
            for key in ['trig_1', 'trig_2']:
                with (Path(folder)/(key+'.csv')).open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([int(r['relative_ms']) for r in rows], list(range(-5000, 5001, 100)))
                video = (Path(folder)/(key+'.mjpg')).read_bytes()
                events = (Path(folder)/(key+'.events')).read_bytes()
                for row in rows:
                    pos = int(row['offset'])
                    self.assertEqual(video[pos:pos+int(row['size'])], b'jpeg')
                    start = int(row['event_offset'])
                    plane = zlib.decompress(events[start:start+int(row['event_size'])])
                    self.assertEqual(plane, bytes([1, 0, 255]))
            self.assertLessEqual(len(recorder.frames), 121)
