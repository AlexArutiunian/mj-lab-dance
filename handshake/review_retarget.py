"""Render source/current/proposed on identical timestamps and camera settings."""
import argparse
from pathlib import Path
import numpy as np
import mujoco
import cv2
from scipy.spatial.transform import Rotation,Slerp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True)
    p.add_argument('--frames',type=Path,default=Path('handshake_runs/retarget_audit/review_frames'))
    p.add_argument('--offset',type=int,default=0);p.add_argument('--label',default='Motion review')
    args=p.parse_args();args.frames.mkdir(parents=True,exist_ok=True)
    trajectories=[]
    for folder in [args.baseline,args.candidate]:
        with np.load(folder/'motion.npz') as data:
            times=data['source_time_s'];q=data['qpos']
        trajectories.append((times,q,Slerp(times,Rotation.from_quat(q[:,[4,5,6,3]]))))
    if args.start<max(item[0][0] for item in trajectories) or args.end>min(item[0][-1] for item in trajectories):
        raise ValueError('Requested interval has missing motion')
    with np.load(args.source) as data:
        source_times=(data['timestamp_ns']-data['timestamp_ns'][0])/1e9;rgb=data['rgb_bgr']
    model=mujoco.MjModel.from_xml_path(str(args.candidate/'g1_inspire.xml'))
    model.vis.global_.offwidth=640;model.vis.global_.offheight=720;model.vis.quality.offsamples=0
    data=mujoco.MjData(model);renderer=mujoco.Renderer(model,height=720,width=640)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.85];camera.distance=2.3;camera.elevation=-8
    baseline_times,baseline_q,_=trajectories[0]
    mask=(baseline_times>=args.start)&(baseline_times<=args.end)
    yaw=Rotation.from_quat(baseline_q[mask][:,[4,5,6,3]]).as_euler('xyz')[:,2]
    camera.azimuth=np.degrees(np.median(np.unwrap(yaw)))+25
    try:
        output_times=np.arange(args.start,args.end,1/30)
        for index,t in enumerate(output_times):
            source=int(np.argmin(abs(source_times-t)))
            original=cv2.copyMakeBorder(rgb[source],120,120,0,0,cv2.BORDER_CONSTANT,value=(22,22,22))
            pictures=[original]
            for times,qs,rotation in trajectories:
                q=np.array([np.interp(t,times,qs[:,i]) for i in range(model.nq)])
                q[3:7]=rotation(t).as_quat()[[3,0,1,2]]
                data.qpos[:]=q;mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera);pictures.append(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
            canvas=np.concatenate(pictures,axis=1)
            for x,text in [(20,'SOURCE'),(660,'CURRENT'),(1300,'PROPOSED')]:
                cv2.rectangle(canvas,(x-5,8),(x+260,48),(22,22,22),-1)
                cv2.putText(canvas,text,(x,38),cv2.FONT_HERSHEY_SIMPLEX,.8,(240,240,240),2,cv2.LINE_AA)
            cv2.putText(canvas,f'{args.label} | source t={t:.2f}s',(20,690),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
            cv2.imwrite(str(args.frames/f'frame_{args.offset+index:04d}.png'),canvas)
        print(f'{len(output_times)} frames; next offset {args.offset+len(output_times)}',flush=True)
    finally:renderer.close()


if __name__=='__main__':main()
