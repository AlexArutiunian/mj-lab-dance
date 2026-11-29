"""Render/view recorded sorter ArmIK with explicit MuJoCo joint mapping."""
import argparse
from pathlib import Path
import time
import numpy as np
import mujoco
from general_motion_retargeting.params import ROBOT_XML_DICT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion',type=Path,default=Path('handshake_runs/sorter_proportional/arms.npz'))
    p.add_argument('--source',type=Path,default=Path('handshake_runs/instanthmr/20261128-092046-655003.npz'))
    p.add_argument('--frames',type=Path,default=Path('handshake_runs/sorter_proportional/frames'))
    p.add_argument('--view',action='store_true')
    p.add_argument('--live',action='store_true',help='receive sorter IK on localhost:15558')
    p.add_argument('--vr',action='store_true',help='publish LIVE view to native Quest')
    args=p.parse_args()
    if args.live:
        from .sorter_live import ARM_NAMES
        names=ARM_NAMES
    else:
        with np.load(args.motion) as d:
            times=d['time_s'];source_times=d['source_time_s'];arms=d['arm_q'];names=d['joint_names']
    if args.vr and not args.live:raise ValueError('Quest output is restricted to LIVE mode')
    model=mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
    model.vis.global_.offwidth=640;model.vis.global_.offheight=720
    model.vis.quality.offsamples=0
    data=mujoco.MjData(model)
    q=np.array(model.qpos0);q[:3]=[0,0,.8];q[3:7]=[1,0,0,0]
    for side in ['left','right']:
        for joint,value in [('hip_pitch',-.15),('knee',.3),('ankle_pitch',-.15)]:
            q[model.joint(side+'_'+joint+'_joint').qposadr[0]]=value
    addresses=[model.joint(str(name)).qposadr[0] for name in names]
    def apply_pose(arm_q):
        q[addresses]=arm_q
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        height=min(data.xpos[model.body(side+'_ankle_roll_link').id,2] for side in ['left','right'])
        data.qpos[2]+=.07-height;mujoco.mj_forward(model,data)
    def pose(t):
        apply_pose([np.interp(t,times,arms[:,i]) for i in range(arms.shape[1])])
    if args.view or args.live:
        from mujoco import viewer as mj_viewer
        sock=None;renderer=None;writer=None
        if args.live:
            import socket,struct
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            sock.bind(('127.0.0.1',15558));sock.setblocking(False)
        if args.vr:
            from .frame_transport import FrameWriter
            model.vis.global_.offwidth=1280
            renderer=mujoco.Renderer(model,height=720,width=1280)
            writer=FrameWriter(720,1280)
        apply_pose(np.zeros(14))
        with mj_viewer.launch_passive(model,data) as viewer:
            viewer.cam.lookat[:]=[0,0,.85];viewer.cam.distance=2.2;viewer.cam.azimuth=25;viewer.cam.elevation=-10
            start=time.monotonic();last_received=0;last_render=0;last_sync=0
            try:
                while viewer.is_running():
                    now=time.monotonic()
                    if args.live:
                        latest=None
                        try:
                            while True:latest=sock.recv(4096)
                        except BlockingIOError:pass
                        if latest is not None and len(latest)==64:
                            stamp=struct.unpack_from('<Q',latest)[0]
                            arm_q=np.frombuffer(latest,dtype='<f4',offset=8)
                            if np.isfinite(arm_q).all() and time.monotonic_ns()-stamp<250_000_000:
                                apply_pose(arm_q);last_received=now
                        label='LIVE QUEST / SORTER IK'
                        status='TRACKING' if now-last_received<.3 else 'WAITING FOR TRACKING'
                    else:
                        phase=(now-start)%times[-1];pose(phase)
                        label='RECORDED QUEST / SORTER IK';status=f'{phase:.1f}/{times[-1]:.1f} s'
                    if now-last_sync>=1/(15 if args.vr else 60):
                        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150.value,mujoco.mjtGridPos.mjGRID_TOPLEFT.value,label,status))
                        viewer.sync();last_sync=now
                    if renderer and now-last_render>=1/30:
                        renderer.update_scene(data,camera=viewer.cam)
                        writer.write(renderer.render());last_render=now
                    time.sleep(.002)
            except KeyboardInterrupt:pass
            finally:
                if sock:sock.close()
                if renderer:renderer.close()
                if writer:writer.close()
        return
    import cv2
    with np.load(args.source) as d:
        rgb=d['rgb_bgr'];camera_times=(d['timestamp_ns']-d['timestamp_ns'][0])/1e9
    args.frames.mkdir(parents=True,exist_ok=True)
    renderer=mujoco.Renderer(model,height=720,width=640)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.85];camera.distance=2.2;camera.elevation=-10
    output_times=np.arange(0,times[-1],1/30)
    try:
        for index,t in enumerate(output_times):
            pose(t);pictures=[]
            for azimuth in [0,90]:
                camera.azimuth=azimuth;renderer.update_scene(data,camera=camera)
                pictures.append(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
            absolute=source_times[0]+t
            source_index=int(np.argmin(np.abs(camera_times-absolute)))
            original=cv2.resize(rgb[source_index],(640,480))
            original=cv2.copyMakeBorder(original,120,120,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
            canvas=np.concatenate([original,*pictures],axis=1)
            for x,label in [(20,'SOURCE CAMERA'),(660,'G1 FRONT'),(1300,'G1 SIDE')]:
                cv2.rectangle(canvas,(x-5,10),(x+260,48),(20,20,20),-1)
                cv2.putText(canvas,label,(x,37),cv2.FONT_HERSHEY_SIMPLEX,.7,(245,245,245),2,cv2.LINE_AA)
            cv2.putText(canvas,f'Recorded Quest + camera | t={absolute:.2f}s',(20,690),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv2.LINE_AA)
            cv2.imwrite(str(args.frames/f'frame_{index:04d}.png'),canvas)
    finally:
        renderer.close()
    print(f'Rendered {len(output_times)} frames at 30 fps into {args.frames}',flush=True)


if __name__=='__main__':main()
