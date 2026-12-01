"""Single Quest G1BT receiver; fan out unchanged packets to camera and arm IK."""
import argparse
import socket
import time
import numpy as np
from .quest_tracking import PACKET


def valid_packet(raw):
    if len(raw)!=PACKET.size:return None
    magic,version,flags,seq,*values=PACKET.unpack(raw)
    if magic!=b'G1BT' or version!=1 or not np.isfinite(values).all():return None
    return seq


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=10081)
    parser.add_argument('--quest-host',required=True)
    args=parser.parse_args()
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0',args.port))
    last=-1;received=0.
    while True:
        raw,peer=sock.recvfrom(4096)
        if peer[0] not in ('127.0.0.1',args.quest_host):continue
        seq=valid_packet(raw);now=time.monotonic()
        if seq is None or (seq<=last and now-received<1):continue
        last=seq;received=now
        for port in (10087,15565):sock.sendto(raw,('127.0.0.1',port))


if __name__=='__main__':main()
