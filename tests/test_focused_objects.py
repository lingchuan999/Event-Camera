import json
import unittest
from pathlib import Path
from src.object_review import ReviewConfig, ObjectTrackManager

class FocusTest(unittest.TestCase):
    def setUp(self):
        cfg=ReviewConfig.from_dict(json.loads((Path(__file__).resolve().parents[1]/"config/focused_objects.json").read_text()))
        self.m=ObjectTrackManager(cfg.tracker)

    def feed(self,t,source,n=1,person=True):
        self.m.ingest_row(dict(camera_id="c",session_id="s",mono_ms=t,frame_w=1280,frame_h=720,
            persons=[dict(id=1,cx=.5,cy=.5,w=.9,h=.8)] if person else [],
            candidates=[dict(source=source,box=dict(x=100+i*150,y=250,w=70,h=48)) for i in range(n)]),
            present_keys=set(self.m.tracks))

    def test_clutter(self):
        self.feed(100,"motion_region",6)
        self.feed(300,"hand_motion",6,False)
        self.feed(500,"detector",6)
        self.assertEqual(len(self.m.tracks),0)
        self.feed(700,"hand_motion",6)
        self.assertEqual(len(self.m.tracks),3)
        self.assertFalse(self.m.snapshot(700)['tracks'])
        self.feed(1900,"hand_motion",0)
        self.assertFalse(self.m.tracks)

    def test_visible(self):
        self.feed(100,"hand_motion",5)
        for t in self.m.tracks.values():
            t.review.confirmed=True
            t.review.confirmed_label="U盘"
            t.state="confirmed"
        self.assertEqual(len(self.m.snapshot(100)['tracks']),2)
        for t in self.m.tracks.values():
            t.review.confirmed_label="其他"
        self.assertFalse(self.m.snapshot(100)['tracks'])
        t.user_selected=True
        self.assertEqual(len(self.m.snapshot(100)['tracks']),1)
