"""Separate full-body simulation preview, leaving the arm-only run untouched."""
import argparse,socket,struct,time,json
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .inspire_model import build_model
from .inspire_retarget import FINGER_NAMES
from .sorter_live import ARM_NAMES
from .retarget_core import Retargeter,to_landmarks
from .frame_transport import FrameWriter,FrameReader
from .quest_controls import Controls,Orbit,PACKET


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-port',type=int,default=15561)
    p.add_argument('--calibration',default='handshake_runs/selected_demo/selection.json')
    p.add_argument('--shm',default='g1_fullbody_xr_rgb')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--stabilize',action='store_true');p.add_argument('--feet-orientation',action='store_true')
    p.add_argument('--physics',action='store_true',help='stream named G1 reference and show general policy in view 2')
    args=p.parse_args()
    model=build_model('handshake_runs/full_teleop/g1_inspire_live.xml')
    model.vis.global_.offwidth=1280;model.vis.global_.offheight=720;model.vis.quality.offsamples=0
    model.geom_group[model.geom_bodyid==0]=2
    visual_options=mujoco.MjvOption();visual_options.geomgroup[0]=0
    data=mujoco.MjData(model);engine=Retargeter(args.calibration,iterations=2,body_only=True,track_feet=args.feet_orientation)
    from .retarget_stability import CameraPoseFilter
    camera_filter=CameraPoseFilter() if args.stabilize else None
    source=engine.gmr.model
    mapping=[(source.jnt_qposadr[i],model.joint(source.joint(i).name).qposadr[0])
             for i in range(source.njnt) if source.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
    upper=[model.joint(name).qposadr[0] for name in ARM_NAMES+FINGER_NAMES]
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',args.input_port));sock.setblocking(False)
    renderer=mujoco.Renderer(model,height=720,width=400);writer=FrameWriter(720,1280,name=args.shm)
    preview=FrameReader(name='g1_d415_preview');controls=Controls(10083);orbit=Orbit()
    physics=FrameReader(name='g1_physics_xr_rgb') if args.physics else None
    physics_frame=None;physics_received=0.
    if args.physics:
        import yaml
        meta=yaml.safe_load(Path('/home/al/Github/ProtoMotions/data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.yaml').read_text())
        physical_addresses=[model.joint(name).qposadr[0] for name in meta['robot']['joint_names']]
    import cv2
    cv2.setNumThreads(1)
    source_frame=None;source_received=0.;heading=0.
    viewer=None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer=mj_viewer.launch_passive(model,data)
        viewer.opt.geomgroup[0]=0
    camera=viewer.cam if viewer else mujoco.MjvCamera()
    camera.lookat[:]=[0,0,.85];camera.distance=2.2;camera.azimuth=0;camera.elevation=-10
    begin=time.monotonic();last_sync=0;last_render=0;received=0;last_received=0;report=begin;timings=[]
    last_packet=0.;tracking_status='WAITING FOR QUEST TRACKING';video_frames=0;geometric_cache={}
    print(f'Full body ready on {args.input_port}; shared memory {args.shm}',flush=True)
    try:
        while (not viewer or viewer.is_running()) and (not args.seconds or time.monotonic()-begin<args.seconds):
            packet=None
            try:
                while True:packet=sock.recv(4096)
            except BlockingIOError:pass
            now=time.monotonic()
            if packet is not None and len(packet)==1000:
                stamp=struct.unpack_from('<Q',packet)[0]
                values=np.frombuffer(packet,dtype='<f4',offset=8).astype(float)
                if np.isfinite(values).all() and time.monotonic_ns()-stamp<250_000_000:
                    last_packet=now
                    tick=time.perf_counter()
                    camera_points=values[38:].reshape(70,3)
                    if camera_filter is not None:camera_points=camera_filter(camera_points,stamp/1e9)
                    try:
                        q,solve=engine.step(to_landmarks(camera_points),arm_positions=dict(zip(ARM_NAMES,values[:14])))
                    except (ValueError,FloatingPointError) as error:
                        tracking_status='INVALID CAMERA SKELETON'
                        print(f'Rejected camera frame: {error}',flush=True);solve={'rejected':True};q=None
                    if solve.get('rejected'):
                        tracking_status='IK TARGET REJECTED'
                        print('Rejected infeasible IK frame; keeping last valid target',solve.get('reason',''),flush=True)
                    else:
                        data.qpos[:]=model.qpos0;data.qpos[:7]=q[:7]
                        for src,dst in mapping:data.qpos[dst]=q[src]
                        data.qpos[upper]=values[:38];mujoco.mj_forward(model,data)
                        # GMR already grounds the actual foot geometry. A fixed
                        # ankle height would undo that when the sole rotates.
                        if args.physics:
                            reference=np.r_[data.qpos[:7],data.qpos[physical_addresses],values[14:38]].astype('<f4')
                            sock.sendto(struct.pack('<4sQ',b'G1RH',stamp)+reference.tobytes(),('127.0.0.1',15562))
                        yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
                        heading=np.degrees(yaw)
                        timings.append(1000*(time.perf_counter()-tick));received+=1;last_received=now
                        tracking_status='LIVE TRACKING'
            if now-last_render>=1/30:
                for command in controls.read():
                    if command[0]==14:
                        if command[1] in (0.,1.,2.,3.):sock.sendto(struct.pack('<4sI',b'G1MD',int(command[1])),('127.0.0.1',15564))
                        continue
                    orbit.apply(*command)
                    if args.physics:
                        sock.sendto(PACKET.pack(b'G1VC',*command),('127.0.0.1',15563))
                        if command[0]==3:sock.sendto(b'G1RS',('127.0.0.1',15562))
                incoming=preview.read()
                if incoming is not None:source_frame=incoming;source_received=now
                canvas=np.full((720,1280,3),22,np.uint8)
                if source_frame is not None:canvas[60:420,:480]=cv2.resize(source_frame,(480,360))
                if physics is not None:
                    incoming=physics.read()
                    if incoming is not None:physics_frame=incoming;physics_received=now
                for index in [0,1]:
                    if index==1 and args.physics:
                        if physics_frame is not None:canvas[:,880:1280]=physics_frame
                        else:cv2.putText(canvas,'PHYSICS STARTING...',(890,80),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,195,80),1,cv2.LINE_AA)
                        if physics_frame is not None and now-physics_received>1:
                            cv2.rectangle(canvas,(885,105),(1275,150),(65,20,25),-1)
                            cv2.putText(canvas,'PHYSICS STREAM LOST',(895,135),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,130,100),1,cv2.LINE_AA)
                        continue
                    shot=mujoco.MjvCamera();shot.lookat[:]=[0,0,.85]
                    shot.azimuth=heading+orbit.yaw[index];shot.elevation=orbit.pitch[index];shot.distance=orbit.distance[index]
                    key=(last_received,heading,orbit.yaw[index],orbit.pitch[index],orbit.distance[index])
                    cached=geometric_cache.get(index)
                    if cached is None or cached[0]!=key:
                        renderer.update_scene(data,camera=shot,scene_option=visual_options)
                        cached=(key,renderer.render().copy());geometric_cache[index]=cached
                    left=480+index*400;canvas[:,left:left+400]=cached[1]
                    cv2.rectangle(canvas,(left+5,8),(left+390,45),(22,22,22),-1)
                    cv2.putText(canvas,'GEOMETRIC TARGET' if args.physics else f'ROBOT VIEW {index+1}',(left+16,35),cv2.FONT_HERSHEY_SIMPLEX,.62,(235,235,235),2,cv2.LINE_AA)
                try:
                    state=json.loads(Path('/tmp/g1_d415_record_state.json').read_text())
                    if now-state['timestamp']>2:state={}
                except (OSError,ValueError,KeyError):state={}
                recording=state.get('recording',False);saving=state.get('saving',False)
                record_label=('RECORDING' if recording else 'SAVING...' if saving else
                              'SAVE ERROR' if state.get('error') else 'SAVED' if state.get('saved') else 'READY TO RECORD')
                accent=(255,85,100) if recording or state.get('error') else (245,195,80) if saving else (80,225,170)
                cv2.rectangle(canvas,(8,485),(470,530),(55,20,25) if recording else (25,35,40),-1)
                cv2.putText(canvas,record_label,(18,515),cv2.FONT_HERSHEY_SIMPLEX,.8,accent,2,cv2.LINE_AA)
                timer=f"{state.get('seconds',0):.1f}s  /  {state.get('frames',0)} frames"
                cv2.putText(canvas,timer,(18,560),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
                if state.get('saved') and not recording and not saving:
                    cv2.putText(canvas,Path(state['saved']).name,(14,690),cv2.FONT_HERSHEY_SIMPLEX,.45,(180,210,200),1,cv2.LINE_AA)
                for text,y,color in [('D415 / HUMAN SKELETON',35,(235,235,235)),
                     (tracking_status if now-last_packet<.5 else 'WAITING FOR QUEST TRACKING',470,
                      (80,225,170) if now-last_received<.3 else (245,195,80)),
                     ('Aim at a button and pinch',605,(235,235,235)),
                     ('V1 / V2: rotate | +/-: zoom',645,(190,190,190))]:
                    cv2.putText(canvas,text,(14,y),cv2.FONT_HERSHEY_SIMPLEX,.58,color,1,cv2.LINE_AA)
                if now-source_received>1:
                    cv2.putText(canvas,'CAMERA PREVIEW STALE',(14,445),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,170,60),1,cv2.LINE_AA)
                video_frames+=1
                cv2.rectangle(canvas,(0,696),(479,719),(22,22,22),-1)
                cv2.putText(canvas,f'VIDEO LIVE {time.strftime("%H:%M:%S")}  #{video_frames}',(14,714),
                            cv2.FONT_HERSHEY_SIMPLEX,.48,(80,225,170),1,cv2.LINE_AA)
                writer.write(canvas);last_render=now
            if viewer and now-last_sync>=1/15:
                viewer.set_texts((150,mujoco.mjtGridPos.mjGRID_TOPLEFT.value,'LIVE FULL BODY + INSPIRE',
                                  'TRACKING' if now-last_received<.3 else 'WAITING FOR TRACKING'))
                viewer.sync();last_sync=now
            if now-report>=5:
                print(f'Body {received/(now-report):.1f}fps solve median {np.median(timings) if timings else 0:.1f}ms',flush=True)
                received=0;timings=[];report=now
            time.sleep(.001)
    except KeyboardInterrupt:pass
    finally:
        sock.close();renderer.close();writer.close();preview.close();controls.close()
        if physics:physics.close()
        if viewer:viewer.close()


if __name__=='__main__':main()
