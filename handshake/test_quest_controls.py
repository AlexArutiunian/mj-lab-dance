import socket
import unittest
import numpy as np
from .quest_controls import Controls,Orbit,PACKET


class QuestControlsTest(unittest.TestCase):
    def test_udp_rejects_invalid_commands(self):
        control=Controls(0);sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        address=('127.0.0.1',control.socket.getsockname()[1])
        try:
            for packet in [b'bad',PACKET.pack(b'NOPE',0,1,0,0),PACKET.pack(b'G1VC',0,float('nan'),0,0),PACKET.pack(b'G1VC',2,1,0,0)]:
                sender.sendto(packet,address)
            self.assertEqual(control.read(),[(2,1.,0.,0.)])
        finally:control.close();sender.close()

    def test_independent_orbit_bounds_and_reset(self):
        orbit=Orbit();orbit.apply(0,30,0,0)
        self.assertEqual(orbit.yaw,[30.,180.])
        for _ in range(100):orbit.apply(1,0,20,-.3)
        self.assertEqual(orbit.pitch[1],35.)
        self.assertEqual(orbit.distance[1],1.)
        orbit.apply(3,0,0,0)
        self.assertEqual(orbit.yaw,[0.,180.]);np.testing.assert_allclose(orbit.distance,[2.2,2.2])


if __name__=='__main__':unittest.main()
