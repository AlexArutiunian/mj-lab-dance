import socket
import struct
import pytest
from .quest_usb_controls import receive_exact
from .quest_controls import PACKET
from .send_quest_video import read_video_ack


def test_usb_packet_boundaries_survive_tcp_coalescing():
    sender,receiver=socket.socketpair()
    first=PACKET.pack(b'G1VC',4,1,0,0);second=PACKET.pack(b'G1VC',5,.4,0,.3)
    try:
        sender.sendall(first+second)
        assert receive_exact(receiver,4)==b'G1VC'
        assert receive_exact(receiver,16)==first[4:]
        assert receive_exact(receiver,20)==second
        sender.close()
        with pytest.raises(EOFError):receive_exact(receiver,1)
    finally:sender.close();receiver.close()


def test_decoded_video_ack_does_not_mean_xr_texture_is_updating():
    sender,receiver=socket.socketpair()
    try:
        sender.sendall(struct.pack('<4sIIII',b'G1ST',100,0,0,0xffffffff))
        assert read_video_ack(receiver)==(100,0,0,None)
        sender.sendall(struct.pack('<4sIIII',b'G1ST',101,100,500,34))
        assert read_video_ack(receiver)==(101,100,500,.034)
        sender.sendall(struct.pack('<4sI',b'G1OK',102))
        assert read_video_ack(receiver)==(102,None,None,None)
    finally:sender.close();receiver.close()
