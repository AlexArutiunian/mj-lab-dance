"""Readable street signs with textured planes on both faces; no physical contacts."""
from pathlib import Path
import textwrap
import mujoco
import numpy as np


def add_sign(spec,name,text,pos,cache,yaw=0,half=(2.4,.6)):
    from PIL import Image,ImageDraw,ImageFont
    directory=Path(cache);directory.mkdir(parents=True,exist_ok=True)
    path=directory/(name+'.png')
    image=Image.new('RGB',(1024,256),(13,26,34));draw=ImageDraw.Draw(image)
    lines=[]
    for paragraph in text.splitlines():lines.extend(textwrap.wrap(paragraph,width=24) or [''])
    font_size=80 if len(lines)==1 else 68
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    while True:
        font=ImageFont.truetype(font_path,font_size)
        box=draw.multiline_textbbox((0,0),'\n'.join(lines),font=font,spacing=4)
        if (box[2]-box[0]<=960 and box[3]-box[1]<=214) or font_size<=24:break
        font_size-=2
    draw.rounded_rectangle((4,4,1019,251),radius=12,outline=(116,205,208),width=5)
    draw.multiline_text((512,128),'\n'.join(lines),font=font,anchor='mm',align='center',spacing=4,fill=(250,247,232))
    image.save(path)
    spec.add_texture(name=name+'_tex',type=mujoco.mjtTexture.mjTEXTURE_2D,file=str(path))
    material=spec.add_material(name=name+'_mat');material.textures[1]=name+'_tex'
    material.emission=.65;material.specular=0
    w,h=half
    # A 2D texture belongs on a plane's XY face. Mapping it to the YZ face
    # of a thin box collapses the lettering. Two outward planes avoid that.
    from scipy.spatial.transform import Rotation
    heading=Rotation.from_euler('z',yaw)
    geometries=[]
    for side in (1,-1):
        rotation=heading*Rotation.from_matrix([[0,0,side],[side,0,0],[0,1,0]])
        quat=rotation.as_quat()[[3,0,1,2]]
        location=np.asarray(pos)+heading.apply([side*.03,0,0])
        geometries.append(spec.worldbody.add_geom(name=name+('_sign' if side==1 else '_sign_back'),
            type=mujoco.mjtGeom.mjGEOM_PLANE,material=name+'_mat',pos=location,
            quat=quat,size=[w,h,.001],group=2,contype=0,conaffinity=0))
    return geometries[0]
