"""Render the recorded geometric target and measured physical rollout together."""
import argparse,sys
from pathlib import Path
import cv2,mujoco,numpy as np,yaml


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollout',type=Path,required=True);p.add_argument('--camera',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    proto=Path('/home/al/Github/ProtoMotions');sys.path.insert(0,str(proto))
    from deployment.test_tracker_mujoco import load_mujoco_model
    meta=yaml.safe_load((proto/'data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.yaml').read_text())
    model,data=load_mujoco_model(meta['robot']['mjcf_path'],meta['control']['stiffness'],meta['control']['damping'],.001)
    model.vis.global_.offwidth=640;model.vis.global_.offheight=720
    model.vis.quality.offsamples=0
    with np.load(args.rollout) as motion:
        times=motion['time_s'];source_times=motion['source_time_s'];actual=motion['actual_qpos'];reference=motion['reference_qpos']
    with np.load(args.camera) as source:
        ts=source['timestamp_ns'];camera_times=(ts-ts[0])/1e9
        sample_times=np.arange(0,times[-1],1/30)
        indices=[int(np.argmin(abs(times-t))) for t in sample_times]
        camera_indices=[int(np.argmin(abs(camera_times-source_times[i]))) for i in indices]
        rgb=source['rgb_bgr'][camera_indices]
    camera=mujoco.MjvCamera();camera.distance=2.4;camera.elevation=-12;camera.azimuth=35
    with mujoco.Renderer(model,height=720,width=640) as renderer:
        for frame,(i,image) in enumerate(zip(indices,rgb)):
            pictures=[cv2.copyMakeBorder(cv2.resize(image,(640,480)),120,120,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))]
            for q in [reference[i],actual[i]]:
                data.qpos[:]=q;mujoco.mj_forward(model,data)
                camera.lookat[:]=[q[0],q[1],.85]
                renderer.update_scene(data,camera=camera);pictures.append(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
            canvas=np.concatenate(pictures,axis=1)
            drift=np.linalg.norm(actual[i,:2]-actual[0,:2])
            for x,label in [(15,'RECORDED CAMERA'),(655,'GEOMETRIC REFERENCE'),(1295,'PHYSICS + RL POLICY')]:
                cv2.rectangle(canvas,(x-5,10),(x+330,46),(20,20,20),-1)
                cv2.putText(canvas,label,(x,36),cv2.FONT_HERSHEY_SIMPLEX,.7,(245,245,245),2,cv2.LINE_AA)
            cv2.putText(canvas,f'source {source_times[i]:.2f}s | measured root drift {drift:.2f}m | cameras follow separately',
                        (20,700),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1,cv2.LINE_AA)
            cv2.imwrite(str(args.out/f'frame_{frame:04d}.png'),canvas)


if __name__=='__main__':main()
