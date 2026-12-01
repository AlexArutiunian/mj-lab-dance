"""Camera-free Quest arm targets using the existing sorter IK; simulation only.

G1BT has no torso frame. Heading is calibrated at activation, shoulders use an
explicit anthropometric approximation. D415 fusion remains preferred when fresh.
"""
import argparse
import json
from pathlib import Path
import socket
import struct
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .quest_tracking import PACKET
from .replay_sorter_ik import XR_TO_ROBOT, hand_rotation

UPPER = struct.Struct('<4sQ38f')


def targets(values, body, model, neutral):
    result=[]
    head=XR_TO_ROBOT @ values[:3]
    for side,sign,eo,wo in [('left',1,7,13),('right',-1,10,20)]:
        shoulder_h=head + body @ np.array([0.,sign*.18,-.25])
        elbow_h=XR_TO_ROBOT @ values[eo:eo+3]
        wrist_h=XR_TO_ROBOT @ values[wo:wo+3]
        upper=body.T @ (elbow_h-shoulder_h)
        lower=body.T @ (wrist_h-elbow_h)
        if min(np.linalg.norm(upper),np.linalg.norm(lower))<.03:
            raise ValueError('Invalid arm tracking')
        shoulder,elbow,wrist=[neutral.oMf[model.getFrameId(side+n)].translation.copy()
            for n in ('_shoulder_pitch_link','_elbow_link','_wrist_yaw_link')]
        ep=np.eye(4);ep[:3,3]=shoulder+upper/np.linalg.norm(upper)*np.linalg.norm(elbow-shoulder)
        target=np.eye(4)
        # Missing hand landmarks must not silently produce a made-up finger pose.
        target[:3,:3]=body.T @ hand_rotation(values,side)
        target[:3,3]=ep[:3,3]+lower/np.linalg.norm(lower)*np.linalg.norm(wrist-elbow)+target[:3,:3] @ [.05,0,0]
        result.append((target,ep))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=15565)
    parser.add_argument('--output-port',type=int,default=15562)
    parser.add_argument('--status',default='/tmp/g1_physics_live.json')
    parser.add_argument('--sorter',default='/home/al/xr_teleoperate')
    args=parser.parse_args()
    from .replay_sorter_ik import create_engine,solve_arms
    from .inspire_retarget import InspireRetargeter
    engine,neutral=create_engine(args.sorter,workspace='fullbody')
    fingers=InspireRetargeter(args.sorter)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.bind(('127.0.0.1',args.port));sock.settimeout(.2)
    body=None;enabled=False;next_status=0.;last_packet=0.;last_solve=0.;last_report=0.
    print('Quest-only arms ready; waiting for X / CARRY and valid hand tracking',flush=True)
    while True:
        now=time.monotonic()
        if now>=next_status:
            try:
                state=json.loads(Path(args.status).read_text())
                fused_age=state.get('fullbody_reference_age_s')
                enabled=bool(state.get('carry_mode')) and not state.get('paused',True) and (fused_age is None or fused_age>.5)
                if now-state.get('wall_time_monotonic',0)>3:enabled=False
            except (OSError,ValueError):enabled=False
            next_status=now+.2
            if not enabled:body=None
        try:raw,_=sock.recvfrom(4096)
        except socket.timeout:continue
        # Consume backlog: command only the latest tracked pose.
        sock.setblocking(False)
        try:
            while True:raw,_=sock.recvfrom(4096)
        except BlockingIOError:pass
        finally:sock.settimeout(.2)
        if not enabled or len(raw)!=PACKET.size:continue
        magic,version,flags,seq,*row=PACKET.unpack(raw)
        if magic!=b'G1BT' or version!=1 or not flags&1:continue
        now=time.monotonic()
        if now-last_solve<1/35:continue
        values=np.asarray(row)
        if not np.isfinite(values).all():continue
        try:
            if body is None or now-last_packet>1:
                heading=(XR_TO_ROBOT @ Rotation.from_quat(values[3:7]).as_matrix() @ XR_TO_ROBOT.T)[:,0]
                body=Rotation.from_euler('z',np.arctan2(heading[1],heading[0])).as_matrix()
            last_packet=now
            (left,le),(right,re)=targets(values,body,engine.reduced_robot.model,neutral)
            q=solve_arms(engine,left,right,le,re)
            finger_q=fingers.step(values)
            if np.shape(q)!=(14,) or np.shape(finger_q)!=(24,):raise ValueError('Unexpected joint order')
            sock.sendto(UPPER.pack(b'G1UP',int(now*1e9),*q,*finger_q),('127.0.0.1',args.output_port))
            last_solve=now
        except ValueError as error:
            if now-last_report>2:print(str(error),flush=True);last_report=now


if __name__=='__main__':main()
