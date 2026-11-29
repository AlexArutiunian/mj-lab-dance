"""Render actual recorded crowd states; camera cuts only, no invented physics."""
from pathlib import Path
import argparse
import mujoco,numpy as np
from PIL import Image,ImageDraw,ImageFont
from .sonic_tracker import SonicTracker
from .crowd import Crowd

VIEWS=[('gym',[-14,-12,1],6.2,0,-18,'GYM / PPO SPARRING'),('dance',[-14,94,1],6.2,0,-18,'DANCE STUDIO / MOTION PLAYBACK'),('street',[0,18,.8],9,0,-16,'STREET / SONIC POLICIES'),('run',[0,51,.8],5,0,-12,'RUN / SONIC POLICY'),('cafe',[-17.2,3.4,1],4.3,180,-10,'CAFE / INTERACTIVE PROPS')]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trace',type=Path);p.add_argument('--out',type=Path,default=Path.home()/'Videos/g1_living_district');p.add_argument('--seconds',type=float,default=40);p.add_argument('--stills',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    x=SonicTracker(inspire=True,device='cpu',scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=True,physics_dt=.004)
    m=x.model;d=x.data;x.crowd=Crowd(x,asynchronous=False)
    m.vis.global_.offwidth=1280;m.vis.global_.offheight=720;m.vis.quality.offsamples=0
    r=mujoco.Renderer(m,height=720,width=1280);opt=mujoco.MjvOption();opt.geomgroup[:]=[0,1,1,0,0,0]
    cam=mujoco.MjvCamera();font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
    def draw(view):
        name,target,distance,az,el,title=view
        if name=='run':
            root=int(m.joint('npc_runner_green_floating_base_joint').qposadr[0]);target=[*d.qpos[root:root+2],.8]
        cam.lookat[:]=target;cam.distance=distance;cam.azimuth=az;cam.elevation=el
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_camlight(m,d)
        r.update_scene(d,camera=cam,scene_option=opt);im=Image.fromarray(r.render())
        dr=ImageDraw.Draw(im);bounds=dr.textbbox((24,22),title,font=font);dr.rectangle((14,12,bounds[2]+12,bounds[3]+12),fill=(18,26,34));dr.text((24,22),title,font=font,fill='white')
        return im
    try:
        if a.trace:
            with np.load(a.trace) as archive:trace={name:archive[name] for name in archive.files}
            dt=float(trace['dt']);d.qpos[:]=trace['qpos'][0];d.mocap_pos[:]=trace['mocap_pos'][0];d.mocap_quat[:]=trace['mocap_quat'][0]
        for view in VIEWS:
            draw(view).save(a.out/(view[0]+'.png'))
        sheet=Image.new('RGB',(1280,360*((len(VIEWS)+1)//2)))
        for i,view in enumerate(VIEWS):sheet.paste(Image.open(a.out/(view[0]+'.png')).resize((640,360)),(i%2*640,i//2*360))
        sheet.save(a.out/'overview.png');print('stills',a.out,flush=True)
        if a.stills:return
        if not a.trace:raise ValueError('Video requires a measured trace')
        import imageio.v2 as imageio
        fps=30;vel=np.zeros(m.nv);frames=len(trace['qpos']);seconds=min(a.seconds,(frames-1)*dt)
        with imageio.get_writer(a.out/'living_district.mp4',fps=fps,codec='libx264',quality=8,macro_block_size=1) as writer:
            for n in range(round(seconds*fps)):
                t=n/fps;f=min(int(t/dt),frames-2);u=t/dt-f
                mujoco.mj_differentiatePos(m,vel,1.,trace['qpos'][f],trace['qpos'][f+1]);d.qpos[:]=trace['qpos'][f];mujoco.mj_integratePos(m,d.qpos,vel,u)
                d.mocap_pos[:]=(1-u)*trace['mocap_pos'][f]+u*trace['mocap_pos'][f+1]
                qa=trace['mocap_quat'][f];qb=trace['mocap_quat'][f+1].copy();dot=np.sum(qa*qb,axis=1)
                qb[dot<0]*=-1;theta=np.arccos(np.clip(np.abs(dot),0,1));sine=np.sin(theta)
                safe=np.maximum(sine,1e-9)
                w0=np.where(sine>1e-6,np.sin((1-u)*theta)/safe,1-u)
                w1=np.where(sine>1e-6,np.sin(u*theta)/safe,u)
                d.mocap_quat[:]=qa*w0[:,None]+qb*w1[:,None]
                d.mocap_quat[:]/=np.linalg.norm(d.mocap_quat,axis=1)[:,None]
                view=VIEWS[min(len(VIEWS)-1,int(t/(seconds/len(VIEWS))))];writer.append_data(np.asarray(draw(view)))
                if n%150==0:print('frame',n,flush=True)
        print(a.out/'living_district.mp4',flush=True)
    finally:r.close();x.crowd.close()
if __name__=='__main__':main()
