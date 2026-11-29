"""Compose camera legs/3-DOF waist with sorter arms and Inspire fingers."""
import argparse,json,time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation,Slerp
from .retarget_core import Retargeter,to_landmarks
from .inspire_model import build_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--calibration',type=Path,default=Path('handshake_runs/selected_demo/selection.json'))
    p.add_argument('--out',type=Path,default=Path('handshake_runs/full_teleop'))
    p.add_argument('--render',action='store_true');p.add_argument('--view',action='store_true')
    p.add_argument('--stabilize',action='store_true');p.add_argument('--feet-orientation',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    model=build_model(args.out/'g1_inspire.xml');data=mujoco.MjData(model)
    engine=Retargeter(args.calibration,iterations=2,body_only=True,track_feet=args.feet_orientation)
    from .retarget_stability import CameraPoseFilter
    camera_filter=CameraPoseFilter() if args.stabilize else None
    with np.load(args.out/'upper.npz') as d:
        upper=d['q'];names=d['joint_names'];indices=d['source_indices'];times=d['time_s'];source_times=d['source_time_s']
    with np.load(args.source) as d:
        points=d['joints_camera_m'][indices]
        if args.render:rgb=d['rgb_bgr'][indices]
    source_model=engine.gmr.model
    mapping=[(source_model.jnt_qposadr[i],model.joint(source_model.joint(i).name).qposadr[0])
             for i in range(source_model.njnt) if source_model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
    upper_addresses=[model.joint(str(n)).qposadr[0] for n in names]
    qs=[];timings=[]
    for camera,command,timestamp in zip(points,upper,source_times):
        if camera_filter is not None:camera=camera_filter(camera,timestamp)
        arms={str(name):float(value) for name,value in zip(names,command)
              if str(name).endswith('_joint') and any(part in str(name) for part in ['shoulder','elbow','wrist'])}
        tick=time.perf_counter();body,solve=engine.step(to_landmarks(camera),arm_positions=arms)
        if solve.get('rejected'):raise RuntimeError(f'Infeasible body IK at source time {timestamp:.3f}s')
        q=model.qpos0.copy();q[:7]=body[:7]
        for src,dst in mapping:q[dst]=body[src]
        q[upper_addresses]=command
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        # Preserve GMR's geometry-based ground alignment, including tilted feet.
        qs.append(q);timings.append(1000*(time.perf_counter()-tick))
    qs=np.asarray(qs)
    violations=[]
    for i in range(model.njnt):
        if model.jnt_limited[i]:
            address=model.jnt_qposadr[i];lo,hi=model.jnt_range[i]
            if np.any(qs[:,address]<lo-1e-5) or np.any(qs[:,address]>hi+1e-5):violations.append(model.joint(i).name)
    waist={axis:dict(min=float(np.min(qs[:,model.joint('waist_'+axis+'_joint').qposadr[0]])),
                    max=float(np.max(qs[:,model.joint('waist_'+axis+'_joint').qposadr[0]]))) for axis in ['yaw','roll','pitch']}
    report=dict(frames=len(qs),finite=bool(np.isfinite(qs).all()),joint_limit_violations=violations,
                stabilize=args.stabilize,feet_orientation=args.feet_orientation,
                waist_range_rad=waist,body_solve_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95))),
                limitation='Kinematic preview. No balance controller; root XY anchored. Five-finger hand masses/contact dynamics not validated.')
    np.savez_compressed(args.out/'motion.npz',time_s=times,source_time_s=source_times,qpos=qs)
    (args.out/'body_metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    if not report['finite'] or violations:raise ValueError('Invalid composed trajectory')
    root_rotations=Slerp(times,Rotation.from_quat(qs[:,[4,5,6,3]]))
    def pose(t):
        q=np.array([np.interp(t,times,qs[:,i]) for i in range(model.nq)])
        q[3:7]=root_rotations(t).as_quat()[[3,0,1,2]]
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        return Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
    if args.view:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model,data) as viewer:
            viewer.cam.lookat[:]=[0,0,.85];viewer.cam.distance=2.2;viewer.cam.elevation=-10
            origin=time.monotonic()
            try:
                while viewer.is_running():
                    phase=(time.monotonic()-origin)%times[-1];yaw=pose(phase)
                    viewer.cam.azimuth=np.degrees(yaw)+25
                    viewer.set_texts((150,mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                        'RECORDED FULL BODY + INSPIRE\nTime',f'{phase:.2f}/{times[-1]:.2f}s'))
                    viewer.sync();time.sleep(1/60)
            except KeyboardInterrupt:pass
    if args.render:
        import cv2
        model.vis.global_.offwidth=640;model.vis.global_.offheight=720;model.vis.quality.offsamples=0
        renderer=mujoco.Renderer(model,height=720,width=640)
        camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.85];camera.distance=2.2;camera.elevation=-10
        frames=args.out/'frames';frames.mkdir(exist_ok=True)
        try:
            for index,t in enumerate(np.arange(0,times[-1],1/30)):
                yaw=pose(t);pictures=[]
                for azimuth in [0,90]:
                    camera.azimuth=np.degrees(yaw)+azimuth;renderer.update_scene(data,camera=camera)
                    pictures.append(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
                source=int(np.argmin(np.abs(times-t)))
                original=cv2.resize(rgb[source],(640,480))
                original=cv2.copyMakeBorder(original,120,120,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
                canvas=np.concatenate([original,*pictures],axis=1)
                for x,label in [(20,'SOURCE CAMERA'),(660,'FULL BODY / FRONT'),(1300,'FULL BODY / SIDE')]:
                    cv2.rectangle(canvas,(x-5,10),(x+310,48),(20,20,20),-1)
                    cv2.putText(canvas,label,(x,37),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),2,cv2.LINE_AA)
                cv2.putText(canvas,f'Quest arms/fingers + camera legs/waist | t={source_times[0]+t:.2f}s',
                            (20,690),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv2.LINE_AA)
                cv2.imwrite(str(frames/f'frame_{index:04d}.png'),canvas)
        finally:renderer.close()


if __name__=='__main__':main()
