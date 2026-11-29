"""GMR adapter for camera skeletons with calibrated gravity and robot limb lengths."""
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting
from general_motion_retargeting.params import IK_CONFIG_DICT
from .retarget_stability import sole_orientation_blend

XR_TO_ROBOT=np.array([[0,-1,0],[0,0,1],[-1,0,0.]])
MAP={0:0,1:16,2:19,11:5,12:6,13:7,14:8,15:62,16:41,23:9,24:10,25:11,26:12,
     27:13,28:14,29:17,30:20,31:15,32:18}


def to_landmarks(joints):
    result=np.zeros((33,3))
    for dst,src in MAP.items():result[dst]=joints[src]
    return result


def unit(vector):
    norm=np.linalg.norm(vector)
    if norm<1e-6:raise ValueError('Degenerate skeleton segment')
    return vector/norm


class Retargeter:
    def __init__(self,calibration,iterations=1,body_only=False,track_feet=False,temporal_cost=20.):
        self.track_feet=track_feet
        self.body_only=body_only;self.arm_lock_added=False
        self.temporal_cost=temporal_cost if body_only else 0.
        calibration=json.loads(Path(calibration).read_text())
        calibration=calibration.get('selected',calibration)
        self.camera_to_world=np.asarray(calibration['rotation'])@XR_TO_ROBOT
        if abs(np.linalg.det(self.camera_to_world)-1)>.001:raise ValueError('Invalid camera rotation')
        self.mapping={'pelvis':'hips','torso_link':'chest',
            'left_elbow_link':'le','right_elbow_link':'re',
            'left_wrist_yaw_link':'lw','right_wrist_yaw_link':'rw',
            'left_knee_link':'lk','right_knee_link':'rk',
            'left_ankle_roll_link':'la','right_ankle_roll_link':'ra'}
        table={body:[name,60,0,[0,0,0],[1,0,0,0]] for body,name in self.mapping.items()}
        table['pelvis'][1:3]=[80,60]
        # Shoulder midpoint is NOT the torso_link origin. Track orientation only.
        table['torso_link'][1:3]=[0,80]
        for name in ['left_ankle_roll_link','right_ankle_roll_link']:table[name][2]=10
        if body_only:
            # Arms are solved separately in the moving torso frame by sorter IK.
            table={body:entry for body,entry in table.items() if entry[0] not in ('le','re','lw','rw')}
        self.active_names={entry[0] for entry in table.values()}
        config=dict(robot_root_name='pelvis',human_root_name='hips',ground_height=0.,
            human_height_assumption=1.7,use_ik_match_table1=True,use_ik_match_table2=False,
            human_scale_table={name:1. for name in self.mapping.values()},
            ik_match_table1=table,ik_match_table2={})
        with tempfile.TemporaryDirectory(prefix='rgbd-gmr-') as folder:
            path=Path(folder)/'mapping.json';path.write_text(json.dumps(config))
            IK_CONFIG_DICT['rgbd_calibrated']={'unitree_g1':path}
            self.gmr=GeneralMotionRetargeting('rgbd_calibrated','unitree_g1',verbose=False)
        if body_only:
            # The GMR fork narrows arm ranges for its own arm solver. Here the
            # sorter owns the arms, and those artificial bounds conflict with
            # the zero-velocity arm lock. Match the actual physical G1 limits.
            from .robot_contract import align_arm_model_limits
            import mink
            align_arm_model_limits(self.gmr.model)
            self.gmr.ik_limits=[mink.ConfigurationLimit(self.gmr.model) if isinstance(limit,mink.ConfigurationLimit)
                                else limit for limit in self.gmr.ik_limits]
        self.gmr.max_iter=iterations
        self.gmr.posture_task.set_cost(self.temporal_cost if self.temporal_cost else .08)
        model=self.gmr.model;data=self.gmr.configuration.data
        mujoco.mj_forward(model,data)
        self.reference={model.body(i).name:data.xpos[i].copy() for i in range(model.nbody)}
        self.last_targets=None

    def targets(self,camera_points):
        p=np.asarray(camera_points)@self.camera_to_world
        hips=(p[23]+p[24])/2;shoulders=(p[11]+p[12])/2
        up=unit(shoulders-hips)
        left=p[11]-p[12];left=unit(left-up*np.dot(left,up))
        torso=np.column_stack([np.cross(left,up),left,up])
        hip_left=p[23]-p[24];hip_left[2]=0.;hip_left=unit(hip_left)
        pelvis=np.column_stack([np.cross(hip_left,[0,0,1.]),hip_left,[0,0,1.]])
        root=np.zeros(3);ref=self.reference
        positions={'hips':root,'chest':root+torso@(ref['torso_link']-ref['pelvis'])}
        for side,ids,labels in [('left',(11,13,15),('le','lw')),('right',(12,14,16),('re','rw'))]:
            a,b,c=[ref[side+n] for n in ['_shoulder_pitch_link','_elbow_link','_wrist_yaw_link']]
            anchor=root+torso@(a-ref['pelvis'])
            positions[labels[0]]=anchor+unit(p[ids[1]]-p[ids[0]])*np.linalg.norm(b-a)
            positions[labels[1]]=positions[labels[0]]+unit(p[ids[2]]-p[ids[1]])*np.linalg.norm(c-b)
        for side,ids,labels in [('left',(23,25,27),('lk','la')),('right',(24,26,28),('rk','ra'))]:
            a,b,c=[ref[side+n] for n in ['_hip_pitch_link','_knee_link','_ankle_roll_link']]
            anchor=root+pelvis@(a-ref['pelvis'])
            positions[labels[0]]=anchor+unit(p[ids[1]]-p[ids[0]])*np.linalg.norm(b-a)
            positions[labels[1]]=positions[labels[0]]+unit(p[ids[2]]-p[ids[1]])*np.linalg.norm(c-b)
        height=.08-min(positions['la'][2],positions['ra'][2])
        for value in positions.values():value[2]+=height
        quaternion=lambda r:Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
        pose={name:[value.copy(),quaternion(torso)] for name,value in positions.items()}
        pose['hips'][1]=quaternion(pelvis)
        for label,heel,toe in [('la',29,31),('ra',30,32)]:
            direction=p[toe]-p[heel]
            if self.track_feet:
                forward=unit(direction)
                lateral=p[1]-p[toe] if label=='la' else p[toe]-p[2]
                lateral-=forward*np.dot(lateral,forward)
                if np.linalg.norm(lateral)<.005:
                    lateral=np.cross([0,0,1.],forward)
                lateral=unit(lateral)
                foot=np.column_stack([forward,lateral,np.cross(forward,lateral)])
                flat_forward=direction.copy();flat_forward[2]=0.;flat_forward=unit(flat_forward)
                grounded=np.column_stack([flat_forward,np.cross([0,0,1.],flat_forward),[0,0,1.]])
                # An ankle can remain the lower ankle while its heel lifts in
                # a squat. Only flatten a foot whose sole landmarks are near
                # the lowest sole point; toe support must retain foot pitch.
                # This is a kinematic estimate, not a measured contact force.
                small_toe=1 if label=='la' else 2
                blend=sole_orientation_blend(p[[heel,toe,small_toe],2],p[[29,30,31,32,1,2],2])
                delta=Rotation.from_matrix(grounded.T@foot).as_rotvec()
                foot=grounded@Rotation.from_rotvec(delta*blend).as_matrix()
            else:
                direction[2]=0.;forward=unit(direction)
                foot=np.column_stack([forward,np.cross([0,0,1.],forward),[0,0,1.]])
            pose[label][1]=quaternion(foot)
        return pose

    def step(self,camera_points,arm_positions=None):
        if arm_positions is not None:
            if not self.body_only:raise ValueError('External arms require body_only mode')
            expected={side+'_'+joint+'_joint' for side in ['left','right'] for joint in
                      ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']}
            if set(arm_positions)!=expected or not np.isfinite(list(arm_positions.values())).all():
                raise ValueError('Expected finite named positions for all 14 arm joints')
            # Collision limits must see the real sorter arms, not the untracked
            # nominal arms beside the thighs. Keep those externally solved DOFs
            # fixed throughout every body IK iteration.
            configuration=self.gmr.configuration
            current=configuration.data.qpos.copy()
            for name,value in arm_positions.items():current[self.gmr.model.joint(name).qposadr[0]]=value
            configuration.update(current)
            if not self.arm_lock_added:
                import mink
                # Frozen arms cannot resolve arm/arm or arm/torso collisions.
                # Those belong to sorter IK. Keep arm/thigh limits, which the
                # leg solver can actually influence, plus all joint limits.
                limits=[]
                for limit in self.gmr.ik_limits:
                    if isinstance(limit,mink.CollisionAvoidanceLimit):
                        leg_pair=any(any(any(word in self.gmr.model.body(int(self.gmr.model.geom_bodyid[int(g)])).name
                                            for word in ['hip_','knee_','ankle_']) for g in pair)
                                     for pair in limit.geom_id_pairs)
                        if not leg_pair:continue
                    limits.append(limit)
                self.gmr.ik_limits=limits
                self.gmr.ik_limits.append(mink.VelocityLimit(self.gmr.model,{name:0. for name in expected}))
                self.arm_lock_added=True
        if self.temporal_cost:
            self.gmr.posture_task.set_target_from_configuration(self.gmr.configuration)
        start=time.perf_counter();pose=self.targets(camera_points)
        previous=self.gmr.configuration.data.qpos.copy()
        import mink
        try:
            q=self.gmr.retarget({key:value for key,value in pose.items() if key in self.active_names},align_robot_to_ground=True)
        except mink.NoSolutionFound as error:
            self.gmr.configuration.update(previous)
            if time.monotonic()-getattr(self,'last_rejection_dump',0.)>2:
                temporary=Path('/tmp/g1_retarget_rejected.tmp.npz')
                np.savez(temporary,camera_points=camera_points,configuration=previous,
                         arm_names=list(arm_positions or {}),arm_values=list((arm_positions or {}).values()))
                temporary.replace('/tmp/g1_retarget_rejected.npz')
                self.last_rejection_dump=time.monotonic()
            return previous,dict(rejected=True,reason=str(error),solve_ms=(time.perf_counter()-start)*1000)
        self.last_targets=pose
        data=self.gmr.configuration.data
        pelvis_position=data.xpos[self.gmr.model.body('pelvis').id]
        errors={name:float(np.linalg.norm((data.xpos[self.gmr.model.body(body).id]-pelvis_position)
                                          -(pose[name][0]-pose['hips'][0])))
                for body,name in self.mapping.items() if name in ['le','re','lw','rw']}
        return q,dict(solve_ms=(time.perf_counter()-start)*1000,**errors)
