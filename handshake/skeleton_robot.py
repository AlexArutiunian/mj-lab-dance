"""Live MediaPipe skeleton -> custom GMR position mapping -> kinematic G1."""
import json
from pathlib import Path
import socket
import tempfile
import time
import argparse

import numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting, RobotMotionViewer
from general_motion_retargeting.params import IK_CONFIG_DICT
from .live_filter import JointFilter
from .frame_transport import FrameWriter, DEFAULT_NAME
from .retarget_core import Retargeter


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--vr',action='store_true',help='publish the live robot view to Quest')
    parser.add_argument('--legacy',action='store_true',help='diagnostic old uncalibrated adapter')
    parser.add_argument('--calibration',default='handshake_runs/selected_demo/selection.json')
    args=parser.parse_args()
    mapping = {'pelvis':'hips','torso_link':'chest',
        'left_elbow_link':'le','right_elbow_link':'re',
        'left_wrist_yaw_link':'lw','right_wrist_yaw_link':'rw',
        'left_knee_link':'lk','right_knee_link':'rk',
        'left_ankle_roll_link':'la','right_ankle_roll_link':'ra'}
    table = {body:[name, 20 if name not in ('hips','chest') else 50,
                    10 if name in ('hips','chest') else 0,
                    [0,0,0],[1,0,0,0]] for body,name in mapping.items()}
    table['left_ankle_roll_link'][2]=15
    table['right_ankle_roll_link'][2]=15
    config={'robot_root_name':'pelvis','human_root_name':'hips',
        'ground_height':0.,'human_height_assumption':1.7,
        'use_ik_match_table1':True,'use_ik_match_table2':False,
        'human_scale_table':{n:1. for n in mapping.values()},
        'ik_match_table1':table,'ik_match_table2':{}}
    with tempfile.TemporaryDirectory(prefix='g1-skeleton-') as folder:
        path=Path(folder)/'mapping.json'
        path.write_text(json.dumps(config))
        IK_CONFIG_DICT['rgbd_pose']={'unitree_g1':path}
        gmr=GeneralMotionRetargeting('rgbd_pose','unitree_g1',verbose=False)
        calibrated=None if args.legacy else Retargeter(args.calibration)
        import mujoco
        mujoco.mj_forward(gmr.model,gmr.configuration.data)
        reference={name:gmr.configuration.data.xpos[gmr.model.body(name).id].copy()
                   for name in ['pelvis','left_shoulder_pitch_link','right_shoulder_pitch_link',
                       'left_elbow_link','right_elbow_link','left_wrist_yaw_link',
                       'right_wrist_yaw_link','left_hip_pitch_link','right_hip_pitch_link',
                       'left_knee_link','right_knee_link','left_ankle_roll_link','right_ankle_roll_link']}
        viewer=RobotMotionViewer('unitree_g1',motion_fps=30)
        renderer=None;frame_writer=None;last_render=0.;last_desktop=0.
        if args.vr:
            viewer.model.vis.global_.offwidth=1280
            viewer.model.vis.global_.offheight=720
            viewer.model.vis.quality.offsamples=0
            renderer=mujoco.Renderer(viewer.model,height=720,width=1280)
            frame_writer=FrameWriter(720,1280,DEFAULT_NAME)
        sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        sock.bind(('127.0.0.1',15556)); sock.setblocking(False)
        print('Waiting for D415 skeleton on localhost:15556',flush=True)
        smooth=None
        joint_filter=JointFilter()
        diagnostics=Path('handshake_runs/live_diagnostics')
        diagnostics.mkdir(parents=True,exist_ok=True)
        log=(diagnostics/(time.strftime('%Y%m%d-%H%M%S')+'.jsonl')).open('w')
        perf=[];report_time=time.monotonic()
        try:
            while viewer.viewer.is_running():
                raw=None
                while True:
                    try: raw=sock.recv(4096)
                    except BlockingIOError: break
                if raw is None:
                    viewer.viewer.sync(); time.sleep(.01); continue
                if len(raw)!=33*5*4: continue
                frame=np.frombuffer(raw,dtype='<f4').reshape(33,5)
                required=[11,12,23,24]
                if not np.isfinite(frame).all() or np.min(frame[required,3:])<.3:
                    viewer.viewer.sync()
                    continue
                if calibrated is not None:
                    q,metrics=calibrated.step(frame[:,:3])
                    if not np.isfinite(q).all():continue
                    tick=time.perf_counter()
                    viewer.data.qpos[:]=q;mujoco.mj_forward(viewer.model,viewer.data)
                    viewer.viewer.cam.lookat[:]=q[:3]+[0,0,-.1]
                    yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
                    viewer.viewer.cam.distance=2.2;viewer.viewer.cam.elevation=-8;viewer.viewer.cam.azimuth=np.degrees(yaw)+25
                    if time.monotonic()-last_desktop>=1/15:
                        viewer.viewer.sync();last_desktop=time.monotonic()
                    display_ms=(time.perf_counter()-tick)*1000
                    render_ms=0.
                    if renderer is not None and time.monotonic()-last_render>=1/30:
                        tick=time.perf_counter();renderer.update_scene(viewer.data,camera=viewer.viewer.cam)
                        frame_writer.write(renderer.render());last_render=time.monotonic()
                        render_ms=(time.perf_counter()-tick)*1000
                    perf.append((metrics['solve_ms'],display_ms,render_ms))
                    if time.monotonic()-report_time>5:
                        print('LIVE solve/display/render median ms',np.median(perf,axis=0),
                              'frames/s',len(perf)/(time.monotonic()-report_time),flush=True)
                        perf.clear();report_time=time.monotonic()
                    continue
                # Camera: +X image-right, +Y down, +Z away. A person facing
                # the camera has anatomical left toward image-right.
                # World: forward=-camera Z, left=+camera X, up=-camera Y.
                # This is a proper rotation (det=+1); the previous -X left
                # axis reflected the skeleton and reversed torso vs arm reach.
                pts=frame[:,:3]@np.array([[0,1,0],[0,0,-1],[-1,0,0]])
                if smooth is None:
                    smooth=pts.copy()
                else:
                    valid=np.min(frame[:,3:],axis=1)>.3
                    smooth[valid]=.55*pts[valid]+.45*smooth[valid]
                pts=smooth.copy()
                # Do not drive pelvis height from the noisiest toe of each frame.
                # Height is reconstructed from the robot's leg lengths below.
                hips=(pts[23]+pts[24])/2
                chest=(pts[11]+pts[12])/2
                up=chest-hips; up/=np.linalg.norm(up)
                left=pts[11]-pts[12]; left-=up*np.dot(left,up)
                if np.linalg.norm(left)<1e-5: continue
                left/=np.linalg.norm(left)
                forward=np.cross(left,up)
                quat=Rotation.from_matrix(np.column_stack([forward,left,up])).as_quat()[[3,0,1,2]]
                torso_quat=quat.copy()
                hip_left=pts[23]-pts[24]
                hip_left[2]=0.
                if np.linalg.norm(hip_left)<1e-5: continue
                hip_left/=np.linalg.norm(hip_left)
                hip_rotation=np.column_stack([np.cross(hip_left,[0.,0.,1.]),hip_left,[0.,0.,1.]])
                pelvis_quat=Rotation.from_matrix(hip_rotation).as_quat()[[3,0,1,2]]
                positions={'hips':hips,'chest':chest,'le':pts[13],'re':pts[14],
                    'lw':pts[15],'rw':pts[16],'lk':pts[25],'rk':pts[26],
                    'la':pts[27],'ra':pts[28]}
                # Rebuild each limb at the robot's anchor with its own segment
                # lengths, preserving measured human directions rather than
                # fitting G1 to human shoulder width and arm length.
                rotation=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
                root=np.array([0.,0.,max(.35,hips[2]*.75)])
                positions['hips']=root
                positions['chest']=root+(chest-hips)*.75
                def segment(a,b,length):
                    delta=b-a
                    return delta/max(np.linalg.norm(delta),1e-6)*length
                for side,ids,labels in [('left',(11,13,15),('le','lw')),
                                        ('right',(12,14,16),('re','rw'))]:
                    shoulder=reference[side+'_shoulder_pitch_link']
                    elbow=reference[side+'_elbow_link']
                    wrist=reference[side+'_wrist_yaw_link']
                    anchor=root+rotation@(shoulder-reference['pelvis'])
                    positions[labels[0]]=anchor+segment(pts[ids[0]],pts[ids[1]],np.linalg.norm(elbow-shoulder))
                    positions[labels[1]]=positions[labels[0]]+segment(pts[ids[1]],pts[ids[2]],np.linalg.norm(wrist-elbow))
                for side,ids,labels in [('left',(23,25,27),('lk','la')),
                                        ('right',(24,26,28),('rk','ra'))]:
                    hip=reference[side+'_hip_pitch_link']
                    knee=reference[side+'_knee_link']
                    ankle=reference[side+'_ankle_roll_link']
                    anchor=root+hip_rotation@(hip-reference['pelvis'])
                    positions[labels[0]]=anchor+segment(pts[ids[0]],pts[ids[1]],np.linalg.norm(knee-hip))
                    positions[labels[1]]=positions[labels[0]]+segment(pts[ids[1]],pts[ids[2]],np.linalg.norm(ankle-knee))
                # Neutral standing height follows reconstructed ankle targets,
                # independent of human height or shoulder lean.
                z_offset=.08-min(positions['la'][2],positions['ra'][2])
                for value in positions.values(): value[2]+=z_offset
                pose={k:[v.copy(),torso_quat.copy()] for k,v in positions.items()}
                pose['hips'][1]=pelvis_quat
                for label,heel,toe in [('la',29,31),('ra',30,32)]:
                    direction=pts[toe]-pts[heel]
                    direction[2]=0.
                    if np.linalg.norm(direction)>.03:
                        direction/=np.linalg.norm(direction)
                        foot_rotation=np.column_stack([direction,np.cross([0.,0.,1.],direction),[0.,0.,1.]])
                        pose[label][1]=Rotation.from_matrix(foot_rotation).as_quat()[[3,0,1,2]]
                    else:
                        pose[label][1]=pelvis_quat.copy()
                q=gmr.retarget(pose,align_robot_to_ground=True)
                if np.isfinite(q).all():
                    q[7:]=joint_filter(q[7:],time.monotonic())
                    log.write(json.dumps({'t':time.monotonic(),'qpos':q.tolist(),
                        'landmarks':frame.tolist(),
                        'targets':{k:v[0].tolist() for k,v in pose.items()}})+'\n')
                    viewer.step(q[:3],q[3:7],q[7:],rate_limit=False)
                    if renderer is not None and time.monotonic()-last_render>=1/30:
                        renderer.update_scene(viewer.data,camera=viewer.viewer.cam)
                        frame_writer.write(renderer.render())
                        last_render=time.monotonic()
        finally:
            log.close()
            if renderer is not None:renderer.close()
            if frame_writer is not None:frame_writer.close()
            sock.close(); viewer.close()


if __name__=='__main__': main()
