"""Show live G1 frames in Quest WebXR; never replay a recording or send actions."""
from pathlib import Path
import time
from .frame_transport import FrameReader
from .vr_adapter import _external_imports


def main():
    TeleVuerWrapper,_=_external_imports(Path('/home/al/xr_teleoperate'),Path(
        '/home/al/Github/icaas4neurohumanoid/experiments/g1_sorter_isaac/scripts'))
    xr=TeleVuerWrapper(use_hand_tracking=True,binocular=False,img_shape=(720,1280),
                      display_fps=30,display_mode='ego',zmq=True,webrtc=False)
    reader=FrameReader();count=0;report=time.monotonic()
    print('Quest: https://10.42.0.1:8012/?ws=wss://10.42.0.1:8012',flush=True)
    print('Live view only: native Quest body sender pauses while WebXR is active.',flush=True)
    try:
        while True:
            rgb=reader.read()
            if rgb is not None:xr.render_to_xr(rgb[...,::-1]);count+=1
            if time.monotonic()-report>5:
                print(f'Live frames forwarded: {count}',flush=True);report=time.monotonic()
            time.sleep(1/60)
    except KeyboardInterrupt:pass
    finally:reader.close();xr.close()


if __name__=='__main__':main()
