"""Simulation-only sorter IK worker. Camera/Quest input :15557 -> arms :15558.

Run with the sorter's tv environment; no robot communication is imported.
"""
import argparse
import json
from pathlib import Path
import socket
import struct
import time
import numpy as np
from .replay_sorter_ik import create_engine,proportional_targets,solve_arms

ARM_NAMES=[side+'_'+joint+'_joint' for side in ['left','right'] for joint in
           ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sorter',type=Path,default=Path('/home/al/xr_teleoperate'))
    p.add_argument('--calibration',type=Path,default=Path('handshake_runs/selected_demo/selection.json'))
    p.add_argument('--input-port',type=int,default=15557)
    p.add_argument('--output-port',type=int,default=15558)
    p.add_argument('--full-body',action='store_true',help='full torso frame, recenter alignment and Inspire fingers')
    p.add_argument('--stabilize',action='store_true')
    p.add_argument('--workspace',choices=['sorter','fullbody'],default='sorter')
    args=p.parse_args()
    engine,neutral=create_engine(args.sorter,workspace=args.workspace)
    from .retarget_stability import CameraPoseFilter,TrackingAlignment
    camera_filter=CameraPoseFilter() if args.stabilize else None
    alignment=TrackingAlignment() if args.stabilize else None
    model=engine.reduced_robot.model
    if list(model.names)[1:] != ARM_NAMES:raise ValueError('Unexpected sorter joint order')
    fingers=None
    if args.full_body:
        from .inspire_retarget import InspireRetargeter
        fingers=InspireRetargeter(args.sorter)
    calibration=json.loads(args.calibration.read_text());calibration=calibration.get('selected',calibration)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',args.input_port));sock.settimeout(1)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    count=0;timings=[];last=time.monotonic()
    print('Sorter IK ready: waiting for synchronized camera + Quest',flush=True)
    try:
        while True:
            try:packet=sock.recv(4096)
            except socket.timeout:continue
            # Drain backlog: old captures add latency without information.
            sock.setblocking(False)
            try:
                while True:packet=sock.recv(4096)
            except BlockingIOError:pass
            finally:sock.settimeout(1)
            if len(packet)!=8+387*4:continue
            stamp=struct.unpack_from('<Q',packet)[0]
            if time.monotonic_ns()-stamp>250_000_000:continue
            values=np.frombuffer(packet,dtype='<f4',offset=8).astype(float)
            if not np.isfinite(values).all():continue
            try:
                camera_points=values[177:].reshape(70,3)
                if camera_filter is not None:camera_points=camera_filter(camera_points,stamp/1e9)
                (left,le),(right,re)=proportional_targets(values[:177],camera_points,calibration,model,neutral,
                                                         full_torso=args.full_body,align_tracking=args.full_body,
                                                         alignment=alignment,timestamp=stamp/1e9)
                tick=time.perf_counter()
                q=solve_arms(engine,left,right,le,re)
                if fingers is not None:q=np.r_[q,fingers.step(values[:177]),values[177:]]
                timings.append(1000*(time.perf_counter()-tick))
                if not np.isfinite(q).all():continue
                sender.sendto(struct.pack('<Q',stamp)+np.asarray(q,dtype='<f4').tobytes(),('127.0.0.1',args.output_port))
                count+=1
            except (ValueError,RuntimeError) as error:
                print(f'Rejected capture: {error}',flush=True)
            now=time.monotonic()
            if now-last>=5:
                print(f'IK {count/(now-last):.1f} fps, median solve {np.median(timings) if timings else 0:.1f} ms',flush=True)
                last=now;count=0;timings=[]
    except KeyboardInterrupt:pass
    finally:sock.close();sender.close()


if __name__=='__main__':main()
