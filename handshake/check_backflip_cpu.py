"""Light CPU-only backflip evaluation; no renderer and no physical robot I/O."""
from pathlib import Path
import argparse,json,time
import xml.etree.ElementTree as ET
import mujoco,numpy as np
from .backflip_npc import robot_xml,BackflipPolicy,DEFAULT,POLICY_HASH


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dt',type=float,default=.004);p.add_argument('--attempts',type=int,default=1);p.add_argument('--out',type=Path,default=Path('handshake_runs/backflip_cpu.json'));a=p.parse_args()
    root=robot_xml();model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));model.opt.timestep=a.dt
    model.geom_friction[:]=[1,0,0]
    data=mujoco.MjData(model);controller=BackflipPolicy(model,data)
    data.qpos[controller.root_q:controller.root_q+7]=[0,0,.32,1,0,0,0];data.qpos[controller.qa]=DEFAULT;mujoco.mj_forward(model,data)
    rows=[];start=time.perf_counter()
    stride=round(.02/a.dt)
    if abs(stride*a.dt-.02)>1e-9:raise ValueError('dt must divide 20 ms')
    for attempt in range(a.attempts):
        if attempt==0:
            controller.started=data.time;controller.attempts=1
        elif not controller.trigger(data.time):raise RuntimeError('Not ready for another physical attempt')
        maximum_speed=0.
        for tick in range(round(5/a.dt)):
            if tick%stride==0:controller.prepare(data.time)
            controller.apply();mujoco.mj_step(model,data);maximum_speed=max(maximum_speed,float(np.abs(data.qvel[controller.va]).max()))
        row=dict(attempt=attempt+1,pitch_integral=controller.pitch_integral,apex=controller.apex,base_z=float(data.qpos[controller.root_q+2]),xy=data.qpos[controller.root_q:controller.root_q+2].tolist(),success=controller.success(),max_joint_speed=maximum_speed)
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(device='cpu',num_envs=1,seed=0,mujoco=mujoco.__version__,physics_dt=a.dt,control_dt=.02,policy_sha256=POLICY_HASH,physical_resets_between_attempts=0,wall_s=time.perf_counter()-start,warnings=int(data.warning.number.sum()),attempts=rows)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2))
    if result['warnings'] or not all(r['success'] for r in rows):raise SystemExit('Backflip simulation gate failed')
if __name__=='__main__':main()
