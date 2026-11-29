"""Loopback-only navigation goal protocol; monotonic nanoseconds prevent replay."""
import math
import struct
import time
GOAL=struct.Struct('<4sQff')
STOP=struct.Struct('<4sQ')


def goal_packet(x,y,stamp=None):
    if not all(math.isfinite(v) and abs(v)<=10000 for v in (x,y)):raise ValueError('Некорректная или слишком далёкая цель')
    return GOAL.pack(b'G1AG',time.monotonic_ns() if stamp is None else stamp,x,y)


def stop_packet(stamp=None):return STOP.pack(b'G1AS',time.monotonic_ns() if stamp is None else stamp)


def parse(raw,now,last_stamp):
    if len(raw)==GOAL.size and raw[:4]==b'G1AG':
        _,stamp,x,y=GOAL.unpack(raw)
        if not all(math.isfinite(v) and abs(v)<=10000 for v in (x,y)):return None
        goal=[x,y]
    elif len(raw)==STOP.size and raw[:4]==b'G1AS':
        _,stamp=STOP.unpack(raw);goal=None
    else:return None
    if stamp<=last_stamp or not -.05<now-stamp/1e9<2:return None
    return stamp,goal
