"""Desktop camera editor for the existing live physical robot; no second policy."""
import argparse,socket,time
import cv2
import numpy as np
from .frame_transport import FrameReader
from .quest_controls import PACKET


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shm',default='g1_physics_xr_rgb')
    args=parser.parse_args()
    reader=FrameReader(args.shm);sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    window='G1 walking - camera (drag: rotate, wheel: zoom, F: fullscreen)'
    cv2.namedWindow(window,cv2.WINDOW_NORMAL);cv2.resizeWindow(window,650,950)
    drag=None;full=False;frame=np.zeros((720,400,3),np.uint8);received=0.
    def command(yaw=0,pitch=0,zoom=0):
        sender.sendto(PACKET.pack(b'G1VC',1,yaw,pitch,zoom),('127.0.0.1',15563))
    def mouse(event,x,y,flags,param):
        nonlocal drag
        if event==cv2.EVENT_LBUTTONDOWN:drag=(x,y)
        elif event==cv2.EVENT_LBUTTONUP:drag=None
        elif event==cv2.EVENT_MOUSEMOVE and drag is not None:
            if not flags&cv2.EVENT_FLAG_LBUTTON:drag=None;return
            command((x-drag[0])*.35,(y-drag[1])*.25);drag=(x,y)
        elif event==cv2.EVENT_MOUSEWHEEL:command(zoom=-.15 if flags>0 else .15)
    cv2.setMouseCallback(window,mouse)
    print('Live physical view. Mouse changes the same camera shown in Quest. Closing this window leaves simulation running.',flush=True)
    try:
        while cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)>=1:
            incoming=reader.read()
            if incoming is not None:frame=cv2.cvtColor(incoming,cv2.COLOR_RGB2BGR);received=time.monotonic()
            view=frame.copy()
            if time.monotonic()-received>1:
                cv2.putText(view,'WAITING FOR LIVE FRAME',(15,140),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,200,255),1)
            cv2.imshow(window,view)
            key=cv2.waitKey(15)&255
            if key in (27,ord('q')):break
            if key==ord('f'):
                full=not full;cv2.setWindowProperty(window,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
    finally:reader.close();sender.close();cv2.destroyWindow(window)


if __name__=='__main__':main()
