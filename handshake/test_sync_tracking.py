import socket
import time
import unittest

from .quest_tracking import PACKET
from .sync_tracking import QuestBuffer


class SyncTest(unittest.TestCase):
    def test_real_udp_match_stale_and_inactive(self):
        buffer=QuestBuffer(port=0,max_skew_ms=50)
        sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        destination=('127.0.0.1',buffer.sock.getsockname()[1])
        try:
            self.assertIsNone(buffer.nearest(time.monotonic_ns()))
            sender.sendto(PACKET.pack(b'G1BT',1,1,1,*([0.]*177)),destination)
            deadline=time.monotonic()+1
            row=None
            while row is None and time.monotonic()<deadline:
                row=buffer.nearest(time.monotonic_ns());time.sleep(.001)
            self.assertIsNotNone(row)
            self.assertEqual(row[1],1)
            self.assertIsNone(buffer.nearest(row[0]+51_000_000))
            sender.sendto(PACKET.pack(b'G1BT',1,0,2,*([0.]*177)),destination)
            deadline=time.monotonic()+1
            while time.monotonic()<deadline:
                with buffer.lock:
                    received=len(buffer.rows)==2
                if received:break
                time.sleep(.001)
            self.assertTrue(received)
            self.assertIsNone(buffer.nearest(time.monotonic_ns()))
        finally:sender.close();buffer.close()


if __name__=='__main__':unittest.main()
