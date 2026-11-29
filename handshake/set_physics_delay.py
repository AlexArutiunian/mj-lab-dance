"""Change minimum live reference delay without restarting capture or physics."""
import argparse,json,socket,struct,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('milliseconds',type=float)
    args=p.parse_args();value=args.milliseconds/1000
    if not 0<value<=1:raise ValueError('Delay must be between 0 and 1000 ms')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.sendto(struct.pack('<4sf',b'G1DL',value),('127.0.0.1',15562))
    start=time.monotonic()
    while time.monotonic()-start<3:
        try:
            state=json.loads(Path('/tmp/g1_physics_live.json').read_text())
            if state['timestamp']>=start and abs(state['buffer_delay_s']-value)<1e-5:
                print(json.dumps(state,indent=2));return
        except (OSError,ValueError,KeyError):pass
        time.sleep(.05)
    raise RuntimeError('No confirmation: requested delay may be below the policy horizon, or the worker is unavailable')


if __name__=='__main__':main()
