"""Idempotent Quest recording commands and bounded camera orbit controls."""
import socket
import struct
import numpy as np

PACKET=struct.Struct('<4sIfff')


class Controls:
    def __init__(self,port):
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.socket.bind(('0.0.0.0',port));self.socket.setblocking(False)

    def read(self):
        result=[]
        while True:
            try:raw,_=self.socket.recvfrom(128)
            except BlockingIOError:break
            if len(raw)!=PACKET.size:continue
            magic,view,yaw,pitch,zoom=PACKET.unpack(raw)
            if magic!=b'G1VC' or not np.isfinite([yaw,pitch,zoom]).all():continue
            result.append((view,yaw,pitch,zoom))
        return result

    def close(self):self.socket.close()


class Orbit:
    def __init__(self):self.reset()
    def reset(self):
        self.yaw=[0.,180.];self.pitch=[-10.,-10.];self.distance=[2.2,2.2]
    def apply(self,view,yaw,pitch,zoom):
        if view==3:self.reset();return
        if view not in (0,1):return
        self.yaw[view]=(self.yaw[view]+np.clip(yaw,-45,45))%360
        self.pitch[view]=float(np.clip(self.pitch[view]+np.clip(pitch,-20,20),-75,35))
        self.distance[view]=float(np.clip(self.distance[view]+np.clip(zoom,-.3,.3),1.,4.))
