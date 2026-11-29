"""Small local shared-memory transport for RGB frames sent to the XR process."""
from __future__ import annotations

from multiprocessing import shared_memory
from multiprocessing import resource_tracker
import struct
import os
import time

import numpy as np

HEADER = struct.Struct("<QIII")  # sequence, height, width, channels
DEFAULT_NAME = "g1_handshake_xr_rgb"


class FrameWriter:
    def __init__(self, height: int, width: int, name: str = DEFAULT_NAME):
        self.shape = (height, width, 3)
        size = HEADER.size + int(np.prod(self.shape))
        try:
            stale = shared_memory.SharedMemory(name=name, create=False)
            stale.close()
            stale.unlink()
        except FileNotFoundError:
            pass
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        self.seq = 0

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape != self.shape or rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB {self.shape}, got {rgb.dtype} {rgb.shape}")
        # Odd sequence means a write is in progress; readers only accept equal,
        # even sequence values before and after copying the payload.
        self.seq += 1
        HEADER.pack_into(self.shm.buf, 0, self.seq, *self.shape)
        np.ndarray(self.shape, dtype=np.uint8, buffer=self.shm.buf,
                   offset=HEADER.size)[:] = rgb
        self.seq += 1
        HEADER.pack_into(self.shm.buf, 0, self.seq, *self.shape)

    def close(self) -> None:
        self.shm.close()
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass


class FrameReader:
    def __init__(self, name: str = DEFAULT_NAME, untrack: bool = True):
        self.name = name
        self.untrack = untrack
        self.shm = None
        self.last_seq = -1
        self.inode = None
        self.check_at = 0.

    def read(self) -> np.ndarray | None:
        now=time.monotonic()
        if self.shm is not None and now>=self.check_at:
            self.check_at=now+.5
            try:inode=os.stat('/dev/shm/'+self.name.lstrip('/')).st_ino
            except FileNotFoundError:inode=None
            if inode!=self.inode:
                self.shm.close();self.shm=None;self.last_seq=-1
        if self.shm is None:
            try:
                self.shm = shared_memory.SharedMemory(name=self.name, create=False)
                self.inode=os.fstat(self.shm._fd).st_ino
                self.check_at=now+.5
                # The simulation process owns and unlinks this segment.  Python
                # <=3.12 otherwise lets a short-lived reader unlink it at exit.
                if self.untrack:
                    resource_tracker.unregister(self.shm._name, "shared_memory")
            except FileNotFoundError:
                return None
        seq1, h, w, c = HEADER.unpack_from(self.shm.buf, 0)
        if seq1 & 1 or seq1 == self.last_seq or c != 3:
            return None
        frame = np.ndarray((h, w, c), dtype=np.uint8, buffer=self.shm.buf,
                           offset=HEADER.size).copy()
        seq2, h2, w2, c2 = HEADER.unpack_from(self.shm.buf, 0)
        if seq1 != seq2 or seq2 & 1 or (h, w, c) != (h2, w2, c2):
            return None
        self.last_seq = seq2
        return frame

    def close(self) -> None:
        if self.shm is not None:
            self.shm.close()
            self.shm = None
