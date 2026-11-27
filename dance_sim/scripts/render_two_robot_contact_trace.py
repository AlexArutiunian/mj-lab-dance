#!/usr/bin/env python3
import argparse
from pathlib import Path
import imageio.v2 as imageio
import mujoco, numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]; XML=ROOT/'external/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/scene_g1.xml'
def main():
 p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 tr=np.load(a.trace);q=tr['qpos'];fps=float(tr['fps'][0]);sep=float(tr['separation'][0])
 parent=mujoco.MjSpec();parent.attach(mujoco.MjSpec.from_file(str(XML)),frame=parent.worldbody.add_frame(),prefix='a_');parent.attach(mujoco.MjSpec.from_file(str(XML)),frame=parent.worldbody.add_frame(),prefix='b_')
 m=parent.compile();m.vis.global_.offwidth=1280;m.vis.global_.offheight=720;d=mujoco.MjData(m);r=mujoco.Renderer(m,height=720,width=1280)
 cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[0,0,.8];cam.distance=3;cam.azimuth=90;cam.elevation=-10
 w=imageio.get_writer(a.out,fps=fps,codec='libx264',quality=8,macro_block_size=1)
 try:
  for i,x in enumerate(q):
   d.qpos[:]=x;mujoco.mj_forward(m,d);r.update_scene(d,camera=cam);im=Image.fromarray(r.render());dr=ImageDraw.Draw(im,'RGBA');dr.rectangle((20,20,700,82),fill=(0,0,0,175));dr.text((38,38),f'TRUE SHARED CONTACT WORLD | separation={sep:.2f} m | t={i/fps:.2f}s',fill='white');w.append_data(np.asarray(im).copy())
 finally:w.close();r.close();tr.close()
if __name__=='__main__':main()
