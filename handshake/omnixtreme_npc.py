"""Optional OmniXtreme actor, pinned upstream observation/action implementation.

The native control step is extracted unchanged from the audited runner; its
physics/viewer loop is excluded. A small shadow MjData carries measured state
for that implementation, never integrates or drives the shared world itself.
"""
import ast,copy,importlib.util,os,sys,threading,time
from collections import deque
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco,numpy as np
from .prepare_omnixtreme import ROOT,verify,FILES
from .ort_runtime import session

PREFIX='npc_omni_'
ORIGIN=np.array([25.5,31.,0.])


def enabled():return os.environ.get('G1_OMNIXTREME_NPC','0')=='1'


@lru_cache(maxsize=1)
def source(device):
    import torch
    for name in FILES:verify(name)
    for name in ('isaac_utils','residual_policy'):
        if name in sys.modules and not str(getattr(sys.modules[name],'__file__','')).startswith(str(ROOT)):
            raise RuntimeError('Conflicting upstream module already imported: '+name)
    sys.path.insert(0,str(ROOT))
    try:
        spec=importlib.util.spec_from_file_location('world_omni_upstream',verify('deploy_mujoco.py'))
        u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    finally:sys.path.remove(str(ROOT))
    # CPU mode is explicit; do not change global torch.cuda or host providers.
    if device=='cpu':
        class TorchProxy:
            def __getattr__(self,key):return getattr(torch,key)
            class cuda:
                @staticmethod
                def is_available():return False
        u.torch=TorchProxy()
    u.print=lambda *a,**k:None
    u.BASE_ONNX=str(verify('policy/base_policy_trt.onnx'));u.RESIDUAL_ONNX=str(verify('policy/residual_policy.onnx'));u.FK_QUAT_ONNX=str(verify('policy/fk_trt.onnx'))
    u.VISUAL=False
    class Wrapper:
        def __init__(self,path,device=None):self.session=session(path,device or 'cpu');self.device=device
        def __call__(self,data):
            if isinstance(data,dict):
                feed={x.name:data[x.name].detach().cpu().numpy().reshape([v if isinstance(v,int) else -1 for v in x.shape]).astype(np.float32) for x in self.session.get_inputs()}
            else:feed={'obs':data.detach().cpu().numpy().astype(np.float32)}
            return torch.from_numpy(self.session.run(None,feed)[0]).to(self.device)
    u.OnnxBasePolicyWrapper=Wrapper;u.OnnxResidualPolicyWrapper=Wrapper
    u._make_fk_onnx_session=lambda path:session(path,'cpu')
    original_motion=u.get_npz_motion
    u.get_npz_motion=lambda path,device=None:original_motion(str(verify('policy/motion.npz')), 'cpu' if u.torch is not torch else 'cuda')
    original_motion_loader=u.OmegaConf.load
    u.OmegaConf=type('Configuration',(),{'load':staticmethod(lambda path:original_motion_loader(str(verify('configs/config.yaml'))))})
    def init_view(env,robot_xml):
        env.mj_model=mujoco.MjModel.from_xml_path(str(verify('robots/g1/no_hand.xml')))
        env.mj_data=mujoco.MjData(env.mj_model);env.mj_model.opt.timestep=.004
        env.viewer=type('NullViewer',(),{'sync':lambda self:None,'close':lambda self:None})()
    u.G1.init_mujoco_viewer=init_view
    # Keep upstream control math/observation ordering and envelope verbatim.
    tree=ast.parse(verify('deploy_mujoco.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DeployNode')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='main_loop')
    loop=next(n for n in method.body if isinstance(n,ast.While))
    block=next(n for n in loop.body if isinstance(n,ast.If)).body
    end=next(i for i,n in enumerate(block) if isinstance(n,ast.Assign) and any(isinstance(v,ast.Attribute) and v.attr=='angles' for v in n.targets))
    fn=ast.FunctionDef(name='control_step',args=copy.deepcopy(method.args),body=copy.deepcopy(block[:end+1]),decorator_list=[])
    code=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));exec(compile(code,str(ROOT/'deploy_mujoco.py')+':control_step','exec'),u.__dict__)
    u.DeployNode.control_step=u.control_step
    return u


def robot_spec():
    path=verify('robots/g1/no_hand.xml');root=ET.parse(path).getroot()
    meshdir=(path.parent/root.find('compiler').get('meshdir')).resolve();root.find('compiler').set('meshdir',str(meshdir))
    for mesh in root.findall('asset/mesh'):mesh.set('file',str(verify(str((meshdir/mesh.get('file')).relative_to(ROOT)))))
    for world in root.findall('worldbody'):
        for el in list(world):
            if el.tag!='body':world.remove(el)
    for key in root.findall('keyframe'):root.remove(key)
    child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    for g in child.geoms:
        if g.contype or g.conaffinity:g.group=0
        else:g.group=1
    return child


def attach(spec):
    spec.attach(robot_spec(),prefix=PREFIX,frame=spec.worldbody.add_frame(name='omni_frame'))
    return [dict(name='omni_acrobat',robot='omnixtreme',physical=True,xy=ORIGIN[:2].tolist(),role='acrobat',policy_device=os.environ.get('G1_OMNI_DEVICE','cpu'))]


class OmniCrowd:
    def __init__(self,m,d,device=None):
        import torch
        self.m=m;self.d=d;self.device=device or os.environ.get('G1_OMNI_DEVICE','cpu');self.u=source(self.device)
        # Upstream constructor initializes only a detached native reference model.
        self.node=self.u.DeployNode();native=self.node.env.mj_model;initial=self.node.env.mj_data
        self.initial_q=initial.qpos.copy();self.initial_v=initial.qvel.copy();self.total=self.node._ref_motion_length
        ids=[j for j in range(native.njnt) if native.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
        if native.nq!=36 or len(ids)!=29:raise ValueError('OmniXtreme G1 contract')
        self.qa=np.array([m.joint(PREFIX+native.joint(j).name).qposadr[0] for j in ids])
        self.va=np.array([m.joint(PREFIX+native.joint(j).name).dofadr[0] for j in ids])
        root=m.joint(PREFIX+native.joint(0).name);self.rq=int(root.qposadr[0]);self.rv=int(root.dofadr[0])
        self.aa=np.array([m.actuator(PREFIX+native.actuator(i).name).id for i in range(native.nu)])
        if not np.array_equal(native.jnt_qposadr[native.actuator_trnid[:,0]],np.arange(7,36)):raise ValueError('Upstream actuator ordering changed')
        self.dofs=np.r_[np.arange(self.rv,self.rv+6),self.va];self.bodies=m.body_rootid==m.jnt_bodyid[int(root.id)]
        self.reset_requested=threading.Event();self.timings=deque(maxlen=500)
        self.cpu_initial=torch.Generator(device='cpu').manual_seed(11).get_state()
        self.cuda_initial=torch.Generator(device='cuda').manual_seed(11).get_state() if self.device=='cuda' else None
        self.reset()
    def request_reset(self,clip,explicit_reset):
        if clip!='omni_public_149s' or explicit_reset is not True:raise ValueError('Explicit acrobat reset required')
        self.reset_requested.set()
        self.menu_state=dict(state='loading',npc='omni_acrobat',clip=clip)
    def reset(self):
        import torch
        n=self.node
        self.d.qpos[self.rq:self.rq+7]=self.initial_q[:7];self.d.qpos[self.rq:self.rq+3]+=ORIGIN
        self.d.qpos[self.qa]=self.initial_q[7:];self.d.qvel[self.rv:self.rv+6]=self.initial_v[:6];self.d.qvel[self.va]=self.initial_v[6:]
        self.d.qacc_warmstart[self.dofs]=0;self.d.qfrc_applied[self.dofs]=0;self.d.xfrc_applied[self.bodies]=0
        for key in ('prev_action','prev_prev_action','prev_base_action','_last_base_action_env','history_data'):getattr(n,key).zero_()
        n.episode_length_buf=torch.zeros(1,device=n.device,dtype=torch.long);n.update_initial_yaw=True;n.initial_yaw=0
        n.angles=np.zeros(29);self.cpu_rng=self.cpu_initial.clone();self.cuda_rng=self.cuda_initial.clone() if self.cuda_initial is not None else None
        self.start=float(self.d.time);self.completed=False;self.failed=False;self.reason='';self.reset_requested.clear()
        self.menu_state=dict(state='idle')
        self.apply();mujoco.mj_forward(self.m,self.d)
    def prepare(self,t):
        import torch
        if self.reset_requested.is_set():
            self.reset();self.menu_state=dict(state='started',npc='omni_acrobat',clip='omni_public_149s',looping=False)
        if self.failed or self.completed:return
        n=self.node;shadow=n.env.mj_data
        shadow.qpos[:7]=self.d.qpos[self.rq:self.rq+7];shadow.qpos[:3]-=ORIGIN
        shadow.qpos[7:]=self.d.qpos[self.qa];shadow.qvel[:6]=self.d.qvel[self.rv:self.rv+6];shadow.qvel[6:]=self.d.qvel[self.va]
        if int(n.episode_length_buf.item())+1>=self.total:self.completed=True;return
        begin=time.perf_counter()
        with torch.random.fork_rng(devices=[0] if self.device=='cuda' else []):
            torch.set_rng_state(self.cpu_rng)
            if self.device=='cuda':torch.cuda.set_rng_state(self.cuda_rng)
            with torch.no_grad():n.control_step()
            self.cpu_rng=torch.get_rng_state()
            if self.device=='cuda':self.cuda_rng=torch.cuda.get_rng_state()
        self.timings.append((time.perf_counter()-begin)*1000)
        if not np.isfinite(n.angles).all():raise FloatingPointError('OmniXtreme nonfinite target')
        # A low pelvis is valid for this reference. Guard actual departure from the stage separately.
        xy=self.d.qpos[self.rq:self.rq+2]
        if not (21.5<xy[0]<31.5 and 27.5<xy[1]<38.5):self.failed=True;self.reason='Stage boundary: holding last motor target'
    def apply(self):
        self.d.ctrl[self.aa]=self.u.pd_control_friction(self.node.angles,self.d.qpos[self.qa],self.u.P_GAINS,np.zeros(29),self.d.qvel[self.va],self.u.D_GAINS)
    def status(self):
        return [dict(name='omni_acrobat',robot='omnixtreme',physical=True,policy_device=self.device,skill='omni_public_149s',
                     xy=self.d.qpos[self.rq:self.rq+2].tolist(),completed=self.completed,failed=self.failed,reason=self.reason,
                     fallen=None,inference_p95_ms=float(np.percentile(self.timings,95)) if self.timings else None)]
