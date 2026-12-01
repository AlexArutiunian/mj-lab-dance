"""An optional larger district assembled from downloaded, attributed assets."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from .district_assets import ROOT,box,numbers,convert,ASSET_REVISION
from .district_layout import SOURCE_VENUES as VENUES,HOUSE_PLACEMENTS,CAR_PARKS,ROAD_START,ROAD_END,SOURCE_CENTERS
FREIGHT=SOURCE_CENTERS['station']


def scaled_asset(slug,scale=(1,1,1)):
    path=ROOT/'mjcf'/slug/'model.xml'
    root=ET.parse(path).getroot()
    revision=root.find("custom/numeric[@name='g1_collision_revision']")
    if slug=='door' and (revision is None or int(revision.get('data','0'))<ASSET_REVISION):
        root=ET.parse(convert(slug)).getroot()
    s=np.asarray(scale)
    for mesh in root.findall('asset/mesh'):mesh.set('scale',numbers(s))
    for body in root.findall('.//body'):
        if body.get('pos'):body.set('pos',numbers(np.fromstring(body.get('pos'),sep=' ')*s))
    for geom in root.findall('.//geom'):
        if geom.get('pos'):geom.set('pos',numbers(np.fromstring(geom.get('pos'),sep=' ')*s))
        if geom.get('type')=='box':geom.set('size',numbers(np.fromstring(geom.get('size'),sep=' ')*s))
        elif geom.get('type')=='capsule' and geom.get('fromto'):
            geom.set('fromto',numbers((np.fromstring(geom.get('fromto'),sep=' ').reshape(2,3)*s).ravel()))
            geom.set('size',str(float(geom.get('size'))*max(s)))
    for joint in root.findall('.//joint'):
        if joint.get('type')=='slide':
            axis=np.fromstring(joint.get('axis'),sep=' ');factor=np.linalg.norm(axis*s)
            joint.set('range',numbers(np.fromstring(joint.get('range'),sep=' ')*factor))
    return mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))


def add_district(spec,scene_path):
    from .world_scene import house_spec
    base=Path(scene_path).parent
    info={'houses':[],'assets':[],'zones':{},'source_manifest':str(ROOT/'provenance.json')}
    def attach(slug,name,pos,yaw=0,scale=(1,1,1)):
        child=scaled_asset(slug,scale);frame=spec.worldbody.add_frame(name=name+'_frame',pos=pos,quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
        spec.attach(child,prefix=name+'_',frame=frame);info['assets'].append(dict(asset=slug,name=name,pos=pos));return name
    for _,index,house_x,y,house_yaw in HOUSE_PLACEMENTS[1:]:
        path=base/f'train_{index}_ceiling.xml';house,doors=house_spec(path)
        # Extra houses retain articulated fixtures; portable clutter is fixed to
        # avoid simulating hundreds of unobserved free objects in distant rooms.
        for joint in list(house.joints):
            if joint.type==mujoco.mjtJoint.mjJNT_FREE:house.delete(joint)
        frame=spec.worldbody.add_frame(name=f'district_house{index}',pos=[house_x,y,0],quat=[np.cos(house_yaw/2),0,0,np.sin(house_yaw/2)])
        spec.attach(house,prefix=f'district_house{index}_',frame=frame)
        info['houses'].append(dict(index=index,pos=[house_x,y,0],source=str(path),restored_hinges=doors))
    world=spec.worldbody
    textures=Path(scene_path).parent.parent.parent/'objects/thor/Textures'
    for key,file in [('wood','TexturesCom_WornWood2_albedo_S.png'),('tile','BlackMarbleTiles.png')]:
        spec.add_texture(name='district_'+key+'_tex',type=mujoco.mjtTexture.mjTEXTURE_2D,file=str(textures/file))
        material=spec.add_material(name='district_'+key);material.textures[1]='district_'+key+'_tex'
        material.texrepeat=[4,4];material.texuniform=True

    def solid(name,pos,size,color=(.72,.71,.66,1)):
        return world.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=pos,size=size,rgba=color,group=1,contype=1,conaffinity=15)
    def label(name,text,pos,yaw=0):
        from PIL import Image,ImageDraw,ImageFont
        p=ROOT/'signs';p.mkdir(exist_ok=True);path=p/(name+'.png')
        image=Image.new('RGB',(768,192),(25,39,44));draw=ImageDraw.Draw(image)
        font_size=52
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',font_size)
        while draw.textbbox((0,0),text,font=font)[2]>720 and font_size>22:
            font_size-=2; font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',font_size)
        draw.text((384,96),text,font=font,anchor='mm',fill=(240,225,187));image.save(path)
        spec.add_texture(name=name+'_tex',type=mujoco.mjtTexture.mjTEXTURE_2D,file=str(path))
        mat=spec.add_material(name=name+'_mat');mat.textures[1]=name+'_tex'
        # Front of a box sign faces +X; rotate to the requested street heading.
        g=world.add_geom(name=name+'_sign',type=mujoco.mjtGeom.mjGEOM_BOX,pos=pos,size=[.025,1.15,.29],material=name+'_mat',group=2,contype=0,conaffinity=0)
        g.quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    # Extend the existing street with unobstructed sidewalks and crosswalks.
    for name,x,width,color in [('road',0,2,(.12,.14,.16,1)),('walk_e',3.4,1.3,(.57,.56,.52,1)),('walk_w',-4,1.7,(.57,.56,.52,1))]:
        world.add_geom(name='district_'+name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=[x,(ROAD_START+ROAD_END)/2,.004],size=[width,(ROAD_END-ROAD_START)/2,.001],rgba=color,group=2,contype=0,conaffinity=0)
    for y in range(0,ROAD_END,4):
        world.add_geom(name=f'district_line{y}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[0,y,.007],size=[.04,.8,.001],rgba=[.95,.88,.64,1],group=2,contype=0,conaffinity=0)
    for y in [4,27,47,65]:
        for x in np.arange(-1.6,1.8,.55):
            world.add_geom(name=f'crosswalk{y}_{x}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[x,y,.008],size=[.17,1,.001],rgba=[.82,.82,.76,1],group=2,contype=0,conaffinity=0)
    # Open-roof rooms allow third-person inspection; their entrances face +X.
    def room(name,center,half,openings):
        x,y=center;hx,hy=half
        floor=solid(name+'_floor',[x,y,-.022],[hx,hy,.03],(.28,.29,.28,1))
        floor.contype=0;floor.conaffinity=0
        floor.material='district_wood' if name=='restaurant' else 'district_tile'
        floor.rgba=[1,1,1,1]
        solid(name+'_back',[x-hx,y,1.5],[.09,hy,1.5])
        for sign in [-1,1]:solid(name+f'_side{sign}',[x,y+sign*hy,1.5],[hx,.09,1.5])
        cursor=y-hy
        for middle,width in sorted(openings):
            left=middle-width/2
            if left>cursor:solid(name+f'_front{middle}',[x+hx,(cursor+left)/2,1.5],[.09,(left-cursor)/2,1.5])
            solid(name+f'_lintel{middle}',[x+hx,middle,2.78],[.09,width/2,.22]);cursor=middle+width/2
        if cursor<y+hy:solid(name+'_front_end',[x+hx,(cursor+y+hy)/2,1.5],[.09,(y+hy-cursor)/2,1.5])
        info['zones'][name]={'center':[x,y],'half':half}
    room('restaurant',VENUES['restaurant']['center'],VENUES['restaurant']['half'],VENUES['restaurant']['openings'])
    attach('door','restaurant_door',[-8,4,0],np.pi/2,scale=(1.4,1,1))
    next(j for j in spec.joints if j.name=='restaurant_door_leaf_joint').range=[-1.8,0]
    solid('restaurant_door_transom',[-8,4,2.32],[.09,.675,.247])
    label('restaurant_pull','PULL / НА СЕБЯ',[-7.85,4,2.33])
    label('restaurant_push','PUSH / ОТ СЕБЯ',[-8.15,4,2.33],np.pi)
    label('restaurant','CAFE / BAR',[-7.85,4,3.2])
    # Three sourced counter modules, lowered to a reachable 0.98m service height.
    for i,y in enumerate([1.8,3.4,5.]):attach('bar-counter',f'bar{i}',[-17.3,y,0],np.pi/2,scale=(1,1,.8))
    for i,y in enumerate([1.8,5.]):attach('bar-stool',f'stool{i}',[-15.7,y,0])
    for i,(x,y) in enumerate([(-11,0),(-11,8),(-16,8)]):
        attach('dining-table',f'dining{i}',[x,y,0])
        for j,dy in enumerate([-1.05,1.05]):attach('dining-chair',f'chair{i}_{j}',[x,y+dy,0],np.pi if dy<0 else 0)
    room('entrance_hall',VENUES['entrance_hall']['center'],VENUES['entrance_hall']['half'],VENUES['entrance_hall']['openings'])
    attach('sliding-door','hall_sliding',[-8,21,0],np.pi/2,scale=(2.1,1,1.1))
    attach('entrance-turnstile','hall_turnstile',[-8,27,0],np.pi/2,scale=(1.25,1,1))
    attach('revolving-door','hall_revolving',[-8,33,0],np.pi/2,scale=(1.4,1.4,1))
    label('hall','ACCESS / MECHANISMS',[-7.85,27,3.2])
    # Different handedness via a half-turn, both full inward/outward travel.
    for i,y in enumerate([23.5,30]):attach('door',f'hall_swing{i}',[-16,y,0],np.pi/2+i*np.pi,scale=(1.2,1,1.1))
    next(j for j in spec.joints if j.name=='hall_swing0_leaf_joint').range=[0,1.8]
    next(j for j in spec.joints if j.name=='hall_swing1_leaf_joint').range=[-1.8,0]
    attach('saloon-doors','hall_saloon',[-18,27,0],np.pi/2)
    room('workshop',VENUES['workshop']['center'],VENUES['workshop']['half'],VENUES['workshop']['openings'])
    attach('saloon-doors','workshop_entry',[-8,48,0],np.pi/2)
    label('workshop','WORKSHOP',[-7.85,48,3.2])
    for i,y in enumerate([45,48,51]):attach('workbench',f'bench{i}',[-18,y,0],np.pi/2)
    attach('industrial-control-panel','control_panel',[-15,52,0])
    attach('electrical-cabinet','electrical',[-18,52,0])
    for i,(x,y) in enumerate(CAR_PARKS):attach('1970s-sedan',f'parked_car{i}',[x,y,0])
    attach('train-wagon','freight_wagon',[*FREIGHT,0])
    solid('station_platform',[-12.8,76,.55],[1.5,7,.55],(.48,.47,.43,1))
    # Accessible 1:10 platform ramp. The walking policy is not claimed to handle it.
    ramp=solid('platform_ramp',[-12.8,63.5,.55],[1.5,5.53,.06],(.48,.47,.43,1));angle=np.arctan(.1)
    ramp.quat=[np.cos(angle/2),np.sin(angle/2),0,0]
    label('station','FREIGHT / SLIDING DOORS',[-11.1,76,3.2])
    # Continuous flat paths from the street to each venue.
    for i,y in enumerate([4,21,27,33,48]):
        world.add_geom(name=f'venue_path{i}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[-6,y,.006],size=[2,1,.001],rgba=[.56,.55,.5,1],group=2,contype=0,conaffinity=0)
    # Open-roof annexes share the existing sourced building materials.
    for key in ['gym','dance_studio']:
        z=VENUES[key];room(key,z['center'],z['half'],z['openings'])
        label(key,'BOXING / TRAINING' if key=='gym' else 'DANCE STUDIO',[-7.85,z['center'][1],3.2])
        solid(key+'_path',[-6,z['center'][1],-.015],[2,1.5,.015],(.56,.55,.5,1))
    # Ground-level ring: open east gate, no inaccessible raised stage.
    mat=solid('ring_mat',[-15,-12,.008],[2.5,2.5,.008],(.13,.22,.34,1));mat.contype=0;mat.conaffinity=0
    for x in [-17.5,-12.5]:
        for y in [-14.5,-9.5]:
            solid(f'ring_post_{x}_{y}',[x,y,.72],[.065,.065,.72],(.75,.19,.18,1))
    for i,z in enumerate([.45,.8,1.15]):
        color=(.88,.22,.2,1) if i!=1 else (.9,.91,.93,1)
        for name,a,b in [('west',[-17.5,-14.5,z],[-17.5,-9.5,z]),('north',[-17.5,-9.5,z],[-12.5,-9.5,z]),('south',[-17.5,-14.5,z],[-12.5,-14.5,z])]:
            world.add_geom(name=f'ring_rope_{name}{i}',type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=a+b,size=[.025,0,0],rgba=color,group=1,contype=1,conaffinity=15)
    attach('home-gym','gym_equipment',[-17,-16,-.14],scale=(.7,.7,.7))
    # A physical, damped training bag; contacts can swing it.
    bag=world.add_body(name='gym_bag',pos=[-10.5,-13.5,2.35])
    bag.add_joint(name='gym_bag_swing',type=mujoco.mjtJoint.mjJNT_BALL,damping=1.5)
    bag.add_geom(name='gym_bag_chain',type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[0,0,0,0,0,-.35],size=[.015,0,0],mass=.2,rgba=[.4,.4,.43,1],group=1)
    bag.add_geom(name='gym_bag_pad',type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[0,0,-.45,0,0,-1.25],size=[.18,0,0],mass=12,rgba=[.6,.16,.12,1],group=1,contype=1,conaffinity=15)
    solid('gym_bag_support',[-10.5,-13.5,2.45],[.6,.06,.06],(.3,.32,.34,1))
    # Studio wall panels and floor markings. These are coloured panels, not ray-traced mirrors.
    for y in [90,92,94,96,98]:
        solid('studio_panel_'+str(y),[-19.87,y,1.6],[.025,.85,.95],(.55,.7,.75,1))
    for y in [92.5,96]:
        g=solid('studio_mark_'+str(y),[-14,y,.012],[1.35,1.35,.002],(.29,.25,.22,1));g.contype=0;g.conaffinity=0
    zone=VENUES['warehouse'];room('warehouse',zone['center'],zone['half'],zone['openings'])
    warehouse_floor=next(g for g in spec.geoms if g.name=='warehouse_floor')
    warehouse_floor.material='';warehouse_floor.rgba=[.4,.43,.45,1]
    label('warehouse','WAREHOUSE / SORTING',[-7.85,119,3.2])
    label('warehouse_mode','SORTING OFF / СОРТИРОВКА ВЫКЛ',[-7.85,119,2.5])
    solid('warehouse_path',[-6,119,-.015],[2,1.5,.015],(.56,.55,.5,1))
    from .warehouse_scene import add_warehouse
    info['warehouse']=add_warehouse(spec)
    add_bar_items(spec)
    from .district_transform import relocate,add_reserves
    relocate(spec,info);add_reserves(spec)
    from .district_layout import DISTRICTS,RESERVES
    for key,z in DISTRICTS.items():
        y=z['bounds'][1]
        label('district_title_'+key,z['title'],[6.5,y,2.4],-np.pi/2)
        solid('district_post_'+key,[6.5,y,1.1],[.045,.045,1.1],(.3,.34,.36,1))
    for key,z in RESERVES.items():
        x,y=z['center'];side=1 if x<0 else -1
        label('planned_label_'+key,'ПЛАН / '+z['title'],[x+side*z['half'][0],y,1.2],0 if side==1 else np.pi)
    return info


def add_bar_items(spec):
    """Physical bottle and open compound cup; liquid is a separate visual effect."""
    w=spec.worldbody
    bottle=w.add_body(name='bar_bottle',pos=[-17.3,3.15,1.15]);bottle.add_freejoint(name='bar_bottle_free')
    bottle.add_geom(name='bar_bottle_body',type=mujoco.mjtGeom.mjGEOM_CYLINDER,pos=[0,0,-.04],size=[.044,.12,0],mass=.32,rgba=[.16,.36,.22,0],friction=[1,.005,.0001],contype=1,conaffinity=15,group=1)
    bottle.add_geom(name='bar_bottle_neck',type=mujoco.mjtGeom.mjGEOM_CYLINDER,pos=[0,0,.12],size=[.016,.045,0],mass=.03,rgba=[.16,.36,.22,0],contype=1,conaffinity=15,group=1)
    bottle.add_site(name='bar_bottle_mouth',pos=[0,0,.165],size=[.006,0,0],rgba=[0,0,0,0])
    add_bottle_visual(spec,bottle)
    cup=w.add_body(name='bar_glass',pos=[-17.3,3.7,1.025]);cup.add_freejoint(name='bar_glass_free')
    cup.add_geom(name='bar_glass_base',type=mujoco.mjtGeom.mjGEOM_CYLINDER,size=[.044,.005,0],mass=.08,rgba=[.65,.85,.92,.55],contype=1,conaffinity=15,group=1)
    for i,a in enumerate(np.linspace(0,2*np.pi,20,endpoint=False)):
        cup.add_geom(name=f'bar_glass_wall{i}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[.043*np.cos(a),.043*np.sin(a),.065],quat=[np.cos(a/2),0,0,np.sin(a/2)],size=[.003,.007,.065],mass=.004,rgba=[.65,.85,.92,.28],group=1,contype=1,conaffinity=15)
    cup.add_site(name='bar_glass_rim',pos=[0,0,.13],size=[.006,0,0],rgba=[0,0,0,0])


def add_bottle_visual(spec,bottle):
    source=Path.home()/'.cache/g1-world/assets/objects/thor/Kitchen Objects/WineBottle/Prefabs/Wine_Bottle_1/Wine_Bottle_1_mesh.xml'
    root=ET.parse(source).getroot()
    for element in root.findall('asset/*'):
        if element.get('file'):element.set('file',str((source.parent/element.get('file')).absolute()))
    for body in root.findall('.//body'):
        for element in list(body):
            if element.tag in ('joint','freejoint') or (element.tag=='geom' and element.get('class')!='__VISUAL_MJT__'):body.remove(element)
        for geom in body.findall('geom'):geom.set('group','1');geom.set('mass','0')
    child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    frame=bottle.add_frame(name='bottle_visual_frame',quat=[np.sqrt(.5),np.sqrt(.5),0,0])
    spec.attach(child,prefix='bar_source_',frame=frame)
