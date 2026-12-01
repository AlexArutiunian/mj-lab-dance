"""Bounded Quest buffer on host monotonic receive time.

This aligns arrival times, not sensor exposure times: Wi-Fi latency remains
unknown until a moving-person temporal calibration is measured.
"""
from collections import deque
import os
import socket
import threading
import time

import numpy as np
from .quest_tracking import PACKET


class QuestBuffer:
    def __init__(self, port=None, max_skew_ms=50):
        if port is None:port=int(os.environ.get("G1_QUEST_BUFFER_PORT","10081"))
        self.rows=deque(maxlen=900)
        self.max_skew_ns=int(max_skew_ms*1e6)
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.bind(('0.0.0.0',port));self.sock.settimeout(.1)
        self.thread=threading.Thread(target=self._receive,daemon=True)
        self.thread.start()

    def _receive(self):
        last=-1;last_received=0
        while not self.stop.is_set():
            try:raw,_=self.sock.recvfrom(4096)
            except socket.timeout:continue
            except OSError:break
            received=time.monotonic_ns()
            if len(raw)!=PACKET.size:continue
            magic,version,flags,seq,*values=PACKET.unpack(raw)
            if magic!=b'G1BT' or version!=1 or not np.isfinite(values).all():continue
            # Permit a restarted sender after a gap; reject reordered packets.
            if seq<=last and received-last_received<1_000_000_000:continue
            last=seq;last_received=received
            with self.lock:self.rows.append((received,seq,flags,np.array(values,np.float32)))

    def nearest(self, timestamp_ns):
        with self.lock:
            if not self.rows:return None
            row=min(self.rows,key=lambda r:abs(r[0]-timestamp_ns))
        if abs(row[0]-timestamp_ns)>self.max_skew_ns or not row[2]&1:return None
        return row

    def close(self):
        self.stop.set();self.sock.close();self.thread.join(timeout=.5)
