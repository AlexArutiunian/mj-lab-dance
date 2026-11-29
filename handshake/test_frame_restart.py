import uuid
from unittest.mock import patch
import numpy as np
from .frame_transport import FrameReader,FrameWriter


def test_reader_reconnects_when_writer_recreates_the_same_name():
    name='g1_test_'+uuid.uuid4().hex
    first=FrameWriter(4,5,name);reader=FrameReader(name,untrack=False)
    second=None
    try:
        first.write(np.full((4,5,3),12,np.uint8))
        with patch('handshake.frame_transport.time.monotonic',return_value=1.):
            np.testing.assert_array_equal(reader.read(),12)
        first.close()
        second=FrameWriter(4,5,name);second.write(np.full((4,5,3),95,np.uint8))
        # Both writers start at sequence 2: sequence alone cannot detect restart.
        with patch('handshake.frame_transport.time.monotonic',return_value=2.):
            np.testing.assert_array_equal(reader.read(),95)
    finally:
        reader.close()
        if second is not None:second.close()

