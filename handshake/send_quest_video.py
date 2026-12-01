"""Forward latest live MuJoCo frame to native Quest's video panel."""
import argparse
import socket
import struct
import time
import cv2
import json
from pathlib import Path
from .frame_transport import FrameReader
from .quest_usb_controls import receive_exact


def read_video_ack(sock):
    magic=receive_exact(sock,4)
    if magic==b'G1ST':
        acknowledged,uploaded,ticks,age=struct.unpack('<IIII',receive_exact(sock,16))
        return acknowledged,uploaded,ticks,None if age==0xffffffff else age/1000
    if magic==b'G1OK':return struct.unpack('<I',receive_exact(sock,4))[0],None,None,None
    raise ConnectionError('Invalid Quest video acknowledgement')


def fit_frame(frame,width,height):
    """Preserve camera aspect ratio inside the native panel's fixed texture."""
    h,w=frame.shape[:2]
    scale=min(width/w,height/h)
    out_w=max(1,min(width,round(w*scale)));out_h=max(1,min(height,round(h*scale)))
    resized=cv2.resize(frame,(out_w,out_h)) if (out_w,out_h)!=(w,h) else frame
    left=(width-out_w)//2;top=(height-out_h)//2
    return cv2.copyMakeBorder(resized,top,height-out_h-top,left,width-out_w-left,
                              cv2.BORDER_CONSTANT,value=(12,16,20))


def main():
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser();parser.add_argument('--host',required=True)
    parser.add_argument('--port',type=int,default=10082)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    parser.add_argument('--status-file',default='/tmp/g1_quest_video_status.json')
    parser.add_argument('--fps',type=float,default=30)
    parser.add_argument('--quality',type=int,default=88)
    parser.add_argument('--shm',default='g1_handshake_xr_rgb')
    args=parser.parse_args();reader=FrameReader(name=args.shm);sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    sock.settimeout(3);sock.connect((args.host,args.port))
    seq=0;last=0.;report=time.monotonic();sent=0;confirmed=0;window_count=0
    encodings=[];roundtrips=[];sizes=[]
    try:
        while True:
            now=time.monotonic()
            if now-last<1/args.fps:time.sleep(.001);continue
            frame=reader.read()
            if frame is None:time.sleep(.005);continue
            last=now;seq+=1
            # VRMenu's image UVs already account for top-left image origin.
            tick=time.perf_counter()
            bgr=cv2.cvtColor(fit_frame(frame,args.width,args.height),cv2.COLOR_RGB2BGR)
            ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,args.quality])
            if not ok:continue
            raw=jpeg.tobytes();encodings.append((time.perf_counter()-tick)*1000);sizes.append(len(raw))
            network_start=time.perf_counter()
            sock.sendall(struct.pack('<4sIII',b'G1JP',seq,1,len(raw))+raw)
            acknowledged,uploaded,ticks,upload_age=read_video_ack(sock)
            if acknowledged==seq:confirmed+=1
            roundtrips.append((time.perf_counter()-network_start)*1000)
            sent+=1;window_count+=1
            if now-report>5:
                import numpy as np
                print(f'{args.width}x{args.height} live: {window_count/(now-report):.1f}FPS confirmed={confirmed}/{sent} '
                      f'encode={np.median(encodings):.1f}ms transfer+decode={np.median(roundtrips):.1f}ms '
                      f'JPEG={np.mean(sizes)/1024:.0f}KiB uploaded={uploaded} upload_age={upload_age} XR_ticks={ticks}',flush=True)
                Path(args.status_file).write_text(json.dumps(dict(timestamp=time.monotonic(),
                    sent_sequence=seq,uploaded_sequence=uploaded,upload_age_s=upload_age,xr_ticks=ticks,
                    fps=window_count/(now-report),decoded_ack=confirmed)))
                report=now;window_count=0;encodings.clear();roundtrips.clear();sizes.clear()
    except KeyboardInterrupt:pass
    finally:reader.close();sock.close()


if __name__=='__main__':main()
