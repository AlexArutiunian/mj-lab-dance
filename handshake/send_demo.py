"""Synthetic suit-adapter sender; sends only to a local simulation."""
import argparse
import json
import math
import socket
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=15555)
    args = p.parse_args()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        t0 = time.monotonic()
        seq = 0
        try:
            while True:
                t = time.monotonic() - t0
                active = t % 8. < 5.
                q = [-.55 + .15 * math.sin(t), -.08, .10,
                     .72 + .15 * math.sin(t), 0., 0., 0.]
                if not active:
                    q = [.35, -.18, 0., .87, 0., 0., 0.]
                sock.sendto(json.dumps(dict(seq=seq, active=active, q=q)).encode(),
                            ("127.0.0.1", args.port))
                seq += 1
                time.sleep(.02)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
