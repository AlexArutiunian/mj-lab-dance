"""Local trained PPO boxing actor in the shared physical world (no body forces)."""
from pathlib import Path
import json
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from .ort_runtime import session
CACHE=Path.home()/'.cache/g1-world/crowd'

class Boxing:
    def __init__(self,model,data,residents):
        self.model=model;self.data=data;self.config=json.loads((CACHE/'boxing.json').read_text())
        self.actor=session(CACHE/'boxing.onnx','cpu')
        with np.load(CACHE/'boxing.npz') as archive:self.motion={name:archive[name] for name in archive.files}
        self.fps=float(self.motion['fps'].item());self.rows=[]
        for name in ('default','scale','kp','kd','effort'):setattr(self,name,np.array(self.config[name]))
        for r in residents:
            prefix='npc_'+r.name+'_';root=model.joint(prefix+'floating_base_joint')
            qa=np.array([model.joint(prefix+n).qposadr[0] for n in self.config['joints']]);va=np.array([model.joint(prefix+n).dofadr[0] for n in self.config['joints']])
            aids=np.array([model.actuator(prefix+n.removesuffix('_joint')).id for n in self.config['joints']])
            yaw0=Rotation.from_quat(self.motion['body_quat_w'][0,0,[1,2,3,0]]).as_euler('xyz')[2]
            self.rows.append(dict(resident=r,root_q=int(root.qposadr[0]),root_v=int(root.dofadr[0]),qa=qa,va=va,aids=aids,
                                 torso=model.body(prefix+'torso_link').id,pelvis=model.body(prefix+'pelvis').id,
                                 rotation=Rotation.from_euler('z',r.yaw-yaw0),last=np.zeros(29),target=self.default.copy(),fallen=False))
        self.contact_steps=0;self.peak_contact_n=0.;self.reset()
    def reset(self):
        self.contact_steps=0;self.peak_contact_n=0.
        for row in self.rows:
            r=row['resident'];rot=row['rotation'];qa=row['root_q'];va=row['root_v']
            self.data.qpos[qa:qa+3]=[*r.xy,float(self.motion['body_pos_w'][0,0,2])]
            self.data.qpos[qa+3:qa+7]=(rot*Rotation.from_quat(self.motion['body_quat_w'][0,0,[1,2,3,0]])).as_quat()[[3,0,1,2]]
            self.data.qpos[row['qa']]=self.motion['joint_pos'][0];self.data.qvel[row['va']]=self.motion['joint_vel'][0]
            self.data.qvel[va:va+3]=rot.apply(self.motion['body_lin_vel_w'][0,0])
            rootrot=Rotation.from_quat(self.data.qpos[qa+np.array([4,5,6,3])])
            self.data.qvel[va+3:va+6]=rootrot.inv().apply(rot.apply(self.motion['body_ang_vel_w'][0,0]))
            row['last'][:]=0;row['fallen']=False
        mujoco.mj_forward(self.model,self.data)
    def prepare(self,t):
        # Same reference phase for both: each policy sees its own actual state.
        frame=int(t*self.fps)%len(self.motion['joint_pos']);observations=[]
        for row in self.rows:
            actual=Rotation.from_quat(self.data.xquat[row['torso'],[1,2,3,0]])
            desired=row['rotation']*Rotation.from_quat(self.motion['body_quat_w'][frame,15,[1,2,3,0]])
            relative=(actual.inv()*desired).as_matrix()[:,:2].reshape(-1)
            velocity=np.zeros(6);mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,row['pelvis'],velocity,1)
            observations.append(np.r_[self.motion['joint_pos'][frame],self.motion['joint_vel'][frame],relative,velocity[:3],
                                      self.data.qpos[row['qa']]-self.default,self.data.qvel[row['va']],row['last']])
            row['fallen']=bool(self.data.qpos[row['root_q']+2]<.5)
        actions=self.actor.run(None,{'obs':np.asarray(observations,np.float32)})[0]
        if not np.isfinite(actions).all():raise FloatingPointError('Nonfinite boxing actor')
        for row,action in zip(self.rows,actions):
            row['last']=np.clip(action,-100,100);row['target']=self.default+self.scale*row['last']
    def apply(self):
        for row in self.rows:
            self.data.ctrl[row['aids']]=np.clip(self.kp*(row['target']-self.data.qpos[row['qa']])-self.kd*self.data.qvel[row['va']],-self.effort,self.effort)
    def contacts(self):
        if len(self.rows)!=2:return
        roots=[r['pelvis'] for r in self.rows];total=0.
        pairs=self.model.body_rootid[self.model.geom_bodyid[self.data.contact.geom]]
        hits=np.flatnonzero(((pairs[:,0]==roots[0])&(pairs[:,1]==roots[1]))|((pairs[:,0]==roots[1])&(pairs[:,1]==roots[0])))
        for i in hits:
            force=np.zeros(6);mujoco.mj_contactForce(self.model,self.data,int(i),force);total+=abs(force[0])
        self.contact_steps+=int(total>0);self.peak_contact_n=max(self.peak_contact_n,total)
