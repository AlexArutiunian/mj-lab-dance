"""Compare two baked kinematic trajectories; preserve limitations in metrics."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
from scipy.signal import savgol_filter


def audit(folder):
    folder=Path(folder);model=mujoco.MjModel.from_xml_path(str(folder/'candidate/g1_inspire.xml'));data=mujoco.MjData(model)
    torso={model.body(n).id for n in ['pelvis','waist_yaw_link','waist_roll_link','torso_link']}
    reports={}
    for variant in ['baseline','candidate']:
        path=folder/variant/'motion.npz'
        with np.load(path) as source:qs=source['qpos'];times=source['time_s']
        regular=np.arange(times[0],times[-1],1/30)
        q=np.array([np.interp(regular,times,qs[:,i]) for i in range(model.nq)]).T
        high=q[:,7:]-savgol_filter(q[:,7:],9,2,axis=0)
        def rms(joints):
            return {side:float(np.degrees(np.sqrt(np.mean(high[:,[model.joint(side+'_'+joint+'_joint').qposadr[0]-7 for joint in joints]]**2)))) for side in ['left','right']}
        count=Counter();worst={}
        for pose in qs:
            data.qpos[:]=pose;mujoco.mj_forward(model,data);seen=set()
            for c in data.contact[:data.ncon]:
                a,b=model.geom_bodyid[c.geom1],model.geom_bodyid[c.geom2]
                if c.dist>=-.001 or not ((a in torso)!=(b in torso)):continue
                body=model.body(b if a in torso else a).name
                if not any(word in body for word in ['shoulder_yaw','elbow','wrist','_hand_','L_','R_']):continue
                pair='/'.join(sorted([model.body(a).name,model.body(b).name]));seen.add(pair)
                worst[pair]=max(worst.get(pair,0),-float(c.dist))
            for pair in seen:count[pair]+=1
        reports[variant]=dict(frames=len(qs),finite=bool(np.isfinite(qs).all()),
            motion_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            high_frequency_arm_rms_deg=rms(['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow']),
            high_frequency_leg_rms_deg=rms(['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll']),
            torso_contact_frames=dict(count),max_torso_penetration_m=worst)
    reports['method']=dict(mujoco=mujoco.__version__,device='CPU',
        fluctuation='RMS residual after 9-sample quadratic Savitzky-Golay fit on linearly resampled 30Hz joints; motion proxy, not measured sensor noise.',
        contacts='Mesh contact penetration >1mm. Includes upper-arm yaw link; excludes shoulder motor links directly attached to torso.',
        limitations='Kinematic replay, not balance/contact-force validation. No claim of ground-truth motion accuracy.')
    (folder/'comparison_metrics.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    args=p.parse_args();print(json.dumps(audit(args.folder),indent=2),flush=True)


if __name__=='__main__':main()
