"""Run the existing sorter ArmIK on recorded native Quest tracking.

Use the sorter's tv Python environment. No DDS or robot controller is imported.
Output joint names are explicit; never assume MuJoCo and Pinocchio ordering.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation


XR_TO_ROBOT = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def hand_rotation(values, side):
    """Build the G1 wrist frame from tracked fingers, without FB quaternion offsets.

    G1 arm convention: x wrist->middle, z pinky->index; y completes SO(3).
    Hand arrays use OpenXR's 25-joint order, starting at WRIST.
    """
    start = 27 if side == 'left' else 102
    hand = values[start:start+75].reshape(25,3) @ XR_TO_ROBOT.T
    forward = hand[11]-hand[0]
    lateral = hand[6]-hand[21]
    if min(np.linalg.norm(forward),np.linalg.norm(lateral)) < .01:
        raise ValueError('Degenerate tracked hand')
    forward /= np.linalg.norm(forward)
    lateral -= forward*np.dot(lateral,forward)
    if np.linalg.norm(lateral)<.005:raise ValueError('Occluded or collinear hand landmarks')
    lateral /= np.linalg.norm(lateral)
    return np.column_stack([forward,np.cross(lateral,forward),lateral])


def wrist_target(values, offset, side):
    """Match sorter head_yaw reference and OpenXR wrist conventions."""
    target = np.eye(4)
    basis = XR_TO_ROBOT
    correction = Rotation.from_euler('x', 90 if side == 'left' else -90,
                                     degrees=True).as_matrix()
    target[:3, :3] = basis @ Rotation.from_quat(values[offset+3:offset+7]).as_matrix() @ basis.T @ correction
    forward = (basis @ Rotation.from_quat(values[3:7]).as_matrix() @ basis.T)[:, 0]
    yaw = np.arctan2(forward[1], forward[0])
    reference = Rotation.from_euler('z', -yaw).as_matrix()
    target[:3, :3] = reference @ target[:3, :3]
    target[:3, 3] = reference @ basis @ (values[offset:offset+3] - values[:3]) + [.15, 0., .45]
    return target


def proportional_targets(values, camera, calibration, model, neutral, full_torso=False, align_tracking=False,
                         alignment=None,timestamp=None):
    """Preserve arm directions with G1 segment lengths and a torso reference.

    Quest supplies elbows/wrists. Camera supplies shoulders and torso heading.
    Head rotation does not rotate the arm command in this mode.
    """
    # Calibration is Quest -> camera: camera = quest @ R.T + t.
    # Its inverse must subtract the camera translation before rotating.
    points = (camera - calibration['translation_m']) @ np.asarray(calibration['rotation'])
    points = points @ XR_TO_ROBOT.T
    if alignment is not None:
        points=alignment(points,values,timestamp)
    elif align_tracking:
        # Correct a Quest recenter in yaw/translation using same-frame limb
        # observations. Keep gravity from camera calibration; do not invent tilt.
        source=points[[7,8,62,41]]
        target=np.stack([values[7:10],values[10:13],values[13:16],values[20:23]]) @ XR_TO_ROBOT.T
        a=source-source.mean(0);b=target-target.mean(0)
        cross=np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])
        dot=np.sum(a[:,:2]*b[:,:2])
        if np.sum(a[:,:2]**2)<.005:raise ValueError('Insufficient spread for tracking alignment')
        correction=Rotation.from_euler('z',np.arctan2(cross,dot)).as_matrix()
        points=(points-source.mean(0)) @ correction.T + target.mean(0)
    left_axis = points[5] - points[6]
    if full_torso:
        up=(points[5]+points[6]-points[9]-points[10])*.5
        if np.linalg.norm(up)<.1:raise ValueError('Degenerate torso')
        up/=np.linalg.norm(up)
        left_axis-=up*np.dot(left_axis,up)
    else:
        up=np.array([0.,0.,1.]);left_axis[2]=0
    if np.linalg.norm(left_axis)<.03:raise ValueError('Degenerate shoulder axis')
    left_axis /= np.linalg.norm(left_axis)
    body = np.column_stack([np.cross(left_axis,up),left_axis,up])
    result = []
    for side, shoulder_id, elbow_offset, wrist_offset in [('left',5,7,13),('right',6,10,20)]:
        positions = [neutral.oMf[model.getFrameId(side+n)].translation.copy()
                     for n in ['_shoulder_pitch_link','_elbow_link','_wrist_yaw_link']]
        shoulder, elbow, wrist = positions
        human_elbow = XR_TO_ROBOT @ values[elbow_offset:elbow_offset+3]
        human_wrist = XR_TO_ROBOT @ values[wrist_offset:wrist_offset+3]
        upper = body.T @ (human_elbow-points[shoulder_id])
        lower = body.T @ (human_wrist-human_elbow)
        if min(np.linalg.norm(upper), np.linalg.norm(lower)) < .03:
            raise ValueError('Invalid tracked arm segment')
        target_elbow = elbow.copy()
        target_elbow[:] = shoulder + upper/np.linalg.norm(upper)*np.linalg.norm(elbow-shoulder)
        orientation = body.T @ hand_rotation(values,side)
        target = np.eye(4); target[:3,:3] = orientation
        target[:3,3] = target_elbow + lower/np.linalg.norm(lower)*np.linalg.norm(wrist-elbow) + orientation @ [.05,0.,0.]
        elbow_pose = np.eye(4); elbow_pose[:3,3] = target_elbow
        result.append((target, elbow_pose))
    return result


def create_engine(root, position_weight=200., orientation_weight=.1, workspace='sorter'):
    """Load the existing sorter implementation, leaving its source untouched."""
    root=Path(root).resolve()
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'teleop'))
    from teleop.robot_control.robot_arm_ik import G1_29_ArmIK
    import pinocchio as pin
    previous=Path.cwd()
    try:
        os.chdir(root/'teleop')
        engine=G1_29_ArmIK(Visualization=False)
    finally:
        os.chdir(previous)
    engine.opti.minimize(position_weight*engine.translational_cost
                        + engine.param_elbow_weight*engine.elbow_cost
                        + orientation_weight*engine.rotation_cost
                        + .02*engine.regularization_cost + .1*engine.smooth_cost)
    if workspace=='fullbody':
        # The sorter requires both hands >=19 cm in front of the pelvis and
        # elbows >=12 cm sideways. Those planes suppress valid whole-body poses.
        # Retain joint limits; test forearms against a conservative torso volume.
        import casadi
        engine.opti.subject_to()
        engine.opti.subject_to(engine.opti.bounded(engine.reduced_robot.model.lowerPositionLimit,
                                                  engine.var_q,engine.reduced_robot.model.upperPositionLimit))
        wrists=engine.translational_error(engine.var_q,casadi.DM.eye(4),casadi.DM.eye(4))
        elbows=engine.translational_error_elbow(engine.var_q,casadi.DM.eye(4),casadi.DM.eye(4))
        reference=engine.reduced_robot.model.createData()
        pin.framesForwardKinematics(engine.reduced_robot.model,reference,np.zeros(engine.reduced_robot.model.nq))
        shoulders={side:reference.oMf[engine.reduced_robot.model.getFrameId(side+'_shoulder_pitch_link')].translation.copy()
                   for side in ['left','right']}
        def safe(q):
            pin.framesForwardKinematics(engine.reduced_robot.model,engine.reduced_robot.data,np.asarray(q))
            for label in ['L','R']:
                e=engine.reduced_robot.data.oMf[engine.reduced_robot.model.getFrameId('left_elbow_link' if label=='L' else 'right_elbow_link')].translation
                w=engine.reduced_robot.data.oMf[engine.reduced_robot.model.getFrameId(label+'_ee')].translation
                if (e[1]<.038 if label=='L' else e[1]>-.038) or w[0]<-.052:return False
                for point in [e,(e+w)*.5,w]:
                    if np.sum(((point-[0,0,.18])/[.13,.14,.22])**2)<.98:return False
                shoulder=shoulders['left' if label=='L' else 'right']
                for weight in [.33,.66]:
                    point=shoulder*(1-weight)+e*weight
                    if np.sum(((point-[0,0,.16])/[.10,.13,.16])**2)<.98:return False
            return True
        for side,offset in [('left',0),('right',3)]:
            e=elbows[offset:offset+3];w=wrists[offset:offset+3]
            engine.opti.subject_to(e[1]>=.04 if side=='left' else e[1]<=-.04)
            engine.opti.subject_to(w[0]>=-.05)
            for point in [e,(e+w)*.5,w]:
                distance=(point[0]/.13)**2+(point[1]/.14)**2+((point[2]-.18)/.22)**2
                engine.opti.subject_to(distance>=1.)
            for weight in [.33,.66]:
                point=shoulders[side]*(1-weight)+e*weight
                distance=(point[0]/.10)**2+(point[1]/.13)**2+((point[2]-.16)/.16)**2
                engine.opti.subject_to(distance>=1.)
        engine._configuration_is_torso_safe=safe
    neutral=engine.reduced_robot.model.createData()
    pin.framesForwardKinematics(engine.reduced_robot.model,neutral,np.zeros(engine.reduced_robot.model.nq))
    return engine,neutral


def solve_arms(engine,left,right,left_elbow,right_elbow):
    """Keep a failed upstream solve from returning None or poisoning history."""
    previous=np.asarray(engine.init_data,dtype=float).copy()
    result,_=engine.solve_ik(left,right,current_lr_arm_motor_q=previous.copy(),
                             left_elbow=left_elbow,right_elbow=right_elbow)
    valid=result is not None and np.shape(result)==previous.shape and np.isfinite(result).all()
    model=engine.reduced_robot.model
    if valid:
        valid=(np.all(result>=model.lowerPositionLimit-1e-5) and
               np.all(result<=model.upperPositionLimit+1e-5) and engine._configuration_is_torso_safe(result))
    # Upstream's exception path updates init_data to a debug iterate but returns
    # the previous command. That debug state must never become the next seed.
    if not valid or not np.allclose(engine.init_data,result,atol=1e-8):
        engine.init_data=previous.copy();engine.smooth_filter._data_queue=[previous.copy()]
        engine.smooth_filter._filtered_data=previous.copy()
        engine.rejected_solves=getattr(engine,'rejected_solves',0)+1
        return previous
    return np.asarray(result).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--sorter', type=Path, default=Path('/home/al/xr_teleoperate'))
    parser.add_argument('--start', type=float, default=19.)
    parser.add_argument('--end', type=float, default=27.)
    parser.add_argument('--out', type=Path, default=Path('handshake_runs/sorter_ik'))
    parser.add_argument('--mapping', choices=['sorter','proportional'], default='proportional')
    parser.add_argument('--calibration',type=Path,default=Path('handshake_runs/selected_demo/selection.json'))
    parser.add_argument('--position-weight',type=float,default=200.)
    parser.add_argument('--orientation-weight',type=float,default=.1)
    args = parser.parse_args()
    source = args.source.resolve(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    root = args.sorter.resolve()
    import pinocchio as pin
    engine,neutral=create_engine(root,args.position_weight,args.orientation_weight)
    model = engine.reduced_robot.model
    calibration = json.loads(args.calibration.read_text())
    calibration = calibration.get('selected',calibration)
    with np.load(source) as data:
        times = (data['timestamp_ns'] - data['timestamp_ns'][0])/1e9
        valid = (times >= args.start) & (times <= args.end)
        valid &= data['quest_receive_ns'] >= 0
        values = data['quest_values'][valid]; times = times[valid]
        cameras = data['joints_camera_m'][valid]
    if len(times) < 2:
        raise ValueError('No usable Quest interval')
    qs = []; errors = []; timings = []; targets = []
    for row,camera in zip(values,cameras):
        if not np.isfinite(row).all():
            raise ValueError('Non-finite Quest sample')
        left = wrist_target(row, 13, 'left'); right = wrist_target(row, 20, 'right')
        elbows = {}
        if args.mapping == 'proportional':
            (left,le),(right,re) = proportional_targets(row,camera,calibration,model,neutral)
            elbows = dict(left_elbow=le,right_elbow=re)
        tick = time.perf_counter()
        q, _ = engine.solve_ik(left, right,**elbows)
        timings.append(1000*(time.perf_counter()-tick))
        pin.framesForwardKinematics(engine.reduced_robot.model, engine.reduced_robot.data, q)
        error = []
        for name, target in [('L_ee', left), ('R_ee', right)]:
            frame = engine.reduced_robot.model.getFrameId(name)
            actual = engine.reduced_robot.data.oMf[frame]
            error.append(float(np.linalg.norm(actual.translation-target[:3, 3])))
        qs.append(q.copy()); errors.append(error); targets.append([left, right])
    names = list(engine.reduced_robot.model.names)[1:]
    qs = np.asarray(qs); errors = np.asarray(errors)
    model = engine.reduced_robot.model
    limits_ok = bool(np.all(qs >= model.lowerPositionLimit-1e-6) and
                     np.all(qs <= model.upperPositionLimit+1e-6))
    np.savez_compressed(out/'arms.npz', time_s=times-times[0], source_time_s=times,
                        arm_q=qs, joint_names=names, wrist_targets=targets)
    report = dict(source=str(source), frames=len(qs), duration_s=float(times[-1]-times[0]),
                  solver='xr_teleoperate.G1_29_ArmIK', mapping=args.mapping,
                  reference='camera_torso' if args.mapping=='proportional' else 'head_yaw',
                  position_weight=args.position_weight,orientation_weight=args.orientation_weight,
                  solver_sha256=hashlib.sha256((root/'teleop/robot_control/robot_arm_ik.py').read_bytes()).hexdigest(),
                  finite=bool(np.isfinite(qs).all()), joint_limits_ok=limits_ok,
                  solve_ms=dict(p50=float(np.median(timings)), p95=float(np.percentile(timings,95))),
                  wrist_error_m={side:dict(median=float(np.median(errors[:,i])),
                                           p95=float(np.percentile(errors[:,i],95)))
                                 for i,side in enumerate(['left','right'])},
                  limitations='Kinematic arms only. Error includes upstream smoothing. Does not measure tracking input accuracy or dynamic balance.')
    (out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
