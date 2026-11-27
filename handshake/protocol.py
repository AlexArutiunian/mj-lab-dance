"""Vendor-neutral localhost teleoperation transport. Joint positions are radians."""
from dataclasses import dataclass
import json
import math
import socket
import time

JOINTS = (
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# Conservative *simulation* command envelope; not physical safety limits.
LIMITS = ((-1.3, .5), (-.8, .35), (-.8, .8), (.2, 1.4),
          (-.8, .8), (-.6, .6), (-.6, .6))


@dataclass(frozen=True)
class Packet:
    seq: int
    active: bool
    q: tuple[float, ...]


def decode(raw: bytes) -> Packet:
    if len(raw) > 2048:
        raise ValueError("packet too long")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != {"seq", "active", "q"}:
        raise ValueError("expected seq, active, q")
    seq, active, q = obj["seq"], obj["active"], obj["q"]
    if type(seq) is not int or seq < 0 or type(active) is not bool:
        raise ValueError("invalid sequence or active flag")
    if not isinstance(q, list) or len(q) != len(JOINTS):
        raise ValueError("expected seven joint targets")
    for x, (lo, hi) in zip(q, LIMITS):
        if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
            raise ValueError("invalid joint target")
    return Packet(seq, active, tuple(float(x) for x in q))


class Receiver:
    def __init__(self, port: int, timeout: float = .25):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.setblocking(False)
        self.timeout = timeout
        self.last = None
        self.last_at = -math.inf

    def poll(self):
        now = time.monotonic()
        if now - self.last_at > self.timeout:
            self.last = None
        # Bounded work per policy tick; discard malformed/out-of-order messages.
        for _ in range(64):
            try:
                raw, _ = self.socket.recvfrom(2049)
            except BlockingIOError:
                break
            try:
                packet = decode(raw)
            except (ValueError, TypeError, UnicodeError, OverflowError):
                continue
            if self.last is None or packet.seq > self.last.seq:
                self.last, self.last_at = packet, now
        return self.last if now - self.last_at <= self.timeout else None

    def close(self):
        self.socket.close()
