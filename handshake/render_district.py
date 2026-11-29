"""Finite preview renders of the sourced district; no camera or personal frames."""
from pathlib import Path
import time
import mujoco
from PIL import Image,ImageDraw


def render_previews(m,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=mujoco.MjData(m);d.qpos[2]=.78;mujoco.mj_forward(m,d)
    m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
    r=mujoco.Renderer(m,height=720,width=1280)
    opt=mujoco.MjvOption();opt.geomgroup[:]=[0,1,1,0,0,0]
    original=m.geom_rgba.copy()
    views=[('district',[-1,35,0],100,145,-62),('cafe',[-14,4,1],13,125,-42),('entrance_hall',[-12,27,1],16,130,-35),('workshop',[-14,48,1],14,125,-40),('train',[-15,76,1.8],17,140,-25),('house1',[12,61,1],28,140,-65),('cafe_eye',[-16,4,1.4],6.5,0,-3),('doors_eye',[-8,27,1.3],10,0,-8)]
    for name,target,distance,az,el in views:
     roof=[i for i in range(m.ngeom) if 'ceiling_' in (m.geom(i).name or '')]
     m.geom_rgba[roof,3]=0 if name in ('district','house1') else 1
     cam=mujoco.MjvCamera();cam.lookat[:]=target;cam.distance=distance;cam.azimuth=az;cam.elevation=el
     start=time.monotonic();r.update_scene(d,camera=cam,scene_option=opt);im=Image.fromarray(r.render());im.save(out/(name+'.png'));print(name,time.monotonic()-start,flush=True)
    r.close()
    thumb=Image.new('RGB',(1280,1440))
    for i,(name,*_) in enumerate(views):
     im=Image.open(out/(name+'.png')).resize((640,360));ImageDraw.Draw(im).text((15,15),name,fill='white',stroke_width=1,stroke_fill='black');thumb.paste(im,(i%2*640,i//2*360))
    thumb.save(out/'overview.png')
    m.geom_rgba[:]=original
