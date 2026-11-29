"""Isolated OBS setup and stale-frame checks, without GPU or live capture."""
import json
from pathlib import Path
import tempfile
import time
import unittest
import uuid

import cv2
import numpy as np

from handshake.frame_transport import FrameWriter
from handshake.obs_feeds import Feed
from handshake.obs_setup import prepare


class ObsTests(unittest.TestCase):
    def test_profile_preserves_credentials_and_existing_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            prepare(base)
            service = base / 'basic/profiles/G1_YouTube/service.json'
            service.write_text('private-local-auth')
            scenes = base / 'basic/scenes/G1_Live.json'
            data = json.loads(scenes.read_text())
            self.assertEqual(len(data['scene_order']), 3)
            self.assertTrue(all(s['id'] in ('scene', 'browser_source') for s in data['sources']))
            scenes.write_text('preserve-custom-layout')
            prepare(base)
            self.assertEqual(service.read_text(), 'private-local-auth')
            self.assertEqual(scenes.read_text(), 'preserve-custom-layout')
            self.assertIn('RecordWhenStreaming=false', (base / 'global.ini').read_text())
            ini = (base / 'basic/profiles/G1_YouTube/basic.ini').read_text()
            for setting in ('RecRB=false', 'VBitrate=2000', 'OutputCX=1280', 'DynamicBitrate=true'):
                self.assertIn(setting, ini)

    def test_rgb_encoding_and_stale_source_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            status = Path(directory) / 'status.json'
            status.write_text(json.dumps({'timestamp': time.monotonic()}))
            writer = FrameWriter(48, 64, 'obs_test_' + uuid.uuid4().hex)
            feed = Feed(writer.shm.name, 'Test', status, hold_last=True)
            feed.reader.untrack = False  # Test writer shares this process's tracker.
            feed.clients = 1
            try:
                writer.write(np.full((48, 64, 3), (230, 40, 20), dtype=np.uint8))
                feed.poll(time.monotonic())
                self.assertTrue(feed.online)
                image = cv2.imdecode(np.frombuffer(feed.jpeg, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (48, 64, 3))
                self.assertGreater(int(image[20, 20, 2]), 220)
                status.write_text(json.dumps({'timestamp': time.monotonic() - 10}))
                feed.poll(time.monotonic())
                self.assertFalse(feed.online)
                self.assertNotEqual(feed.jpeg, feed.placeholder)
                self.assertTrue(feed.has_frame)
            finally:
                feed.close()
                writer.close()


if __name__ == '__main__':
    unittest.main()
