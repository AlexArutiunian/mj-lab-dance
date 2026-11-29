"""Retarget a recorded human trajectory, measure errors and replay the baked result."""
import argparse,json,time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation,Slerp
from .retarget_core import Retargeter,to_landmarks
from .frame_transport import FrameWriter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--calibration',type=Path,default=Path('handshake_runs/selected_demo/selection.json'))
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--end',type=float,default=float('inf'))
    p.add_argument('--out',type=Path,default=Path('handshake_runs/retarget_v2'))
    p.add_argument('--view',action='store_true');p.add_argument('--vr',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    engine=Retargeter(args.calibration)
    with np.load(args.source) as d:
        t=(d['timestamp_ns']-d['timestamp_ns'][0])/1e9 if 'timestamp_ns' in d else d['time_s']
        mask=(t>=args.start)&(t<=args.end)
        points=d['joints_camera_m'][mask];t=t[mask]
    if len(t)<2:raise ValueError('Not enough frames in interval')
    t=t-t[0];qs=[];stats=[];target_tilts=[];actual_tilts=[]
    for frame in points:
        q,s=engine.step(to_landmarks(frame));qs.append(q);stats.append(s)
        target=Rotation.from_quat(engine.last_targets['chest'][1][[1,2,3,0]]).as_matrix()
        body=engine.gmr.model.body('torso_link').id
        actual=engine.gmr.configuration.data.xmat[body].reshape(3,3)
        target_tilts.append(np.degrees(np.arccos(np.clip(target[2,2],-1,1))))
        actual_tilts.append(np.degrees(np.arccos(np.clip(actual[2,2],-1,1))))
    qs=np.array(qs)
    report=dict(source=str(args.source),start=args.start,end=args.end if np.isfinite(args.end) else None,
        frames=len(qs),duration_s=float(t[-1]),finite=bool(np.isfinite(qs).all()),
        timing_ms={k:float(np.percentile([s['solve_ms'] for s in stats],v)) for k,v in [('p50',50),('p95',95),('max',100)]},
        relative_wrist_error_m={side:{'median':float(np.median([s[side] for s in stats])),
            'p95':float(np.percentile([s[side] for s in stats],95))} for side in ['lw','rw']},
        torso_tilt_deg=dict(target_median=float(np.median(target_tilts)),actual_median=float(np.median(actual_tilts)),
            tracking_p95=float(np.percentile(np.abs(np.array(target_tilts)-actual_tilts),95))),
        limitations='Kinematic IK. Camera extrinsics from selected calibration interval; no dynamic balance evaluation.')
    np.savez_compressed(args.out/'motion.npz',time_s=t,qpos=qs)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not args.view:return
    from general_motion_retargeting import RobotMotionViewer
    viewer=RobotMotionViewer('unitree_g1',motion_fps=60)
    renderer=None;writer=None
    if args.vr:
        viewer.model.vis.global_.offwidth=1280;viewer.model.vis.global_.offheight=720
        viewer.model.vis.quality.offsamples=0
        renderer=mujoco.Renderer(viewer.model,height=720,width=1280)
        writer=FrameWriter(720,1280)
    rotations=Slerp(t,Rotation.from_quat(qs[:,[4,5,6,3]]))
    origin=time.monotonic();last_render=0
    try:
        while viewer.viewer.is_running():
            now=time.monotonic();phase=(now-origin)%t[-1]
            q=np.array([np.interp(phase,t,qs[:,i]) for i in range(qs.shape[1])])
            q[3:7]=rotations(phase).as_quat()[[3,0,1,2]]
            viewer.step(q[:3],q[3:7],q[7:],rate_limit=False,follow_camera=False)
            viewer.viewer.cam.lookat[:]=q[:3]+[0,0,-.1]
            yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
            viewer.viewer.cam.distance=2.2;viewer.viewer.cam.elevation=-8;viewer.viewer.cam.azimuth=np.degrees(yaw)+25
            viewer.viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150.value,
                mujoco.mjtGridPos.mjGRID_TOPLEFT.value,'SAVED TRAJECTORY\nTime',
                f'{args.start:g}..{args.end:g} s\n{phase:.2f}/{t[-1]:.2f} s'))
            if renderer and now-last_render>=1/30:
                renderer.update_scene(viewer.data,camera=viewer.viewer.cam);writer.write(renderer.render());last_render=now
            time.sleep(.003)
    except KeyboardInterrupt:pass
    finally:
        if renderer:renderer.close()
        if writer:writer.close()
        viewer.close()


if __name__=='__main__':main()
