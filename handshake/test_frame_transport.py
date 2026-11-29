import unittest
import uuid

import numpy as np

from .frame_transport import FrameReader, FrameWriter


class FrameTransportTest(unittest.TestCase):
    def test_round_trip_and_no_duplicate(self):
        name = "g1_handshake_test_" + uuid.uuid4().hex
        writer = FrameWriter(4, 5, name)
        # Writer and reader share one process in this unit test, so they share
        # one resource_tracker registration as well.
        reader = FrameReader(name, untrack=False)
        try:
            expected = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
            writer.write(expected)
            np.testing.assert_array_equal(reader.read(), expected)
            self.assertIsNone(reader.read())
        finally:
            reader.close()
            writer.close()


if __name__ == "__main__":
    unittest.main()
