"""Receive and record Quest native G1BT tracking without an RGB-D camera."""
import argparse
from pathlib import Path
import socket
import struct
import time

import numpy as np

PACKET=struct.Struct('<4sHHQ'+'f'*177)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=10081)
    p.add_argument('--seconds',type=float,default=0)
    args=p.parse_args()
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0',args.port));sock.settimeout(1)
    rows=[];start=time.monotonic();last_report=start;count=0;last_seq=-1
    print(f'Waiting for Quest G1BT UDP :{args.port}; Ctrl-C saves tracking',flush=True)
    try:
        while not args.seconds or time.monotonic()-start<args.seconds:
            try:raw,peer=sock.recvfrom(4096)
            except socket.timeout:continue
            if len(raw)!=PACKET.size:continue
            magic,version,flags,seq,*values=PACKET.unpack(raw)
            if magic!=b'G1BT' or version!=1 or not np.isfinite(values).all():continue
            if seq<=last_seq:continue
            last_seq=seq;count+=1
            rows.append((time.monotonic_ns(),seq,flags,values))
            now=time.monotonic()
            if now-last_report>=1:
                print(f'{peer[0]} {count/(now-last_report):.1f} packets/s active={bool(flags&1)} '
                      f'right_elbow={values[10:13]} right_wrist={values[20:23]}',flush=True)
                count=0;last_report=now
    except KeyboardInterrupt:pass
    finally:
        sock.close()
        if rows:
            folder=Path('handshake_runs/quest');folder.mkdir(parents=True,exist_ok=True)
            path=folder/(time.strftime('%Y%m%d-%H%M%S')+'.npz')
            np.savez_compressed(path,timestamp_ns=[r[0] for r in rows],
                sequence=[r[1] for r in rows],flags=[r[2] for r in rows],
                values=np.asarray([r[3] for r in rows],np.float32),
                schema='G1BT v1: head7 elbows6 wrists14 hands150; OpenXR xyz/xyzw')
            print('Saved',path,flush=True)


if __name__=='__main__':main()
