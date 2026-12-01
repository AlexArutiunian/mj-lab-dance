"""Move complete pre-authored venue assemblies with fixed MuJoCo frames."""
from math import sin,cos
from .district_layout import PLACEMENTS,SOURCE_CENTERS,transform_point,VENUES,RESERVES,DISTRICTS,ACROBAT_CENTER,ACROBAT_HALF
import mujoco


def category(name):
    if name.startswith(('restaurant','bar','stool','dining','chair')):return 'restaurant'
    if name.startswith(('entrance_hall','hall')):return 'entrance_hall'
    if name.startswith(('workshop','bench','control_panel','electrical')):return 'workshop'
    if name.startswith(('station','platform_ramp','freight_wagon')):return 'station'
    if name.startswith(('dance_studio','studio')):return 'dance_studio'
    if name.startswith(('gym','ring')):return 'gym'
    if name.startswith('warehouse'):return 'warehouse'
    return None


def relocate(spec,info):
    world=spec.worldbody
    for geom in list(world.geoms):
        if geom.name.startswith('venue_path') or geom.name in ('gym_path','dance_studio_path','warehouse_path'):spec.delete(geom)
    # Capture original roots before creating the new parent frames.
    objects=list(world.frames)+list(world.geoms)+list(world.bodies)+list(world.sites)+list(world.lights)
    frames={}
    for key,(center,yaw,_) in PLACEMENTS.items():
        ox,oy=SOURCE_CENTERS[key]
        frames[key]=world.add_frame(name='district_venue_'+key,pos=[center[0]-cos(yaw)*ox+sin(yaw)*oy,center[1]-sin(yaw)*ox-cos(yaw)*oy,0],quat=[cos(yaw/2),0,0,sin(yaw/2)])
    for obj in objects:
        key=category(obj.name)
        # Objects already under an authored frame move with that frame.
        if key and obj.frame is None:obj.set_frame(frames[key])
    for item in info['assets']:
        key=category(item['name'])
        if key:item['pos']=transform_point(key,item['pos'])
    info['zones']={key:dict(center=z['center'],half=z['half'],district_id=z['district_id'],yaw=z['yaw']) for key,z in VENUES.items()}
    if 'warehouse' in info:
        w=info['warehouse'];w['center']=VENUES['warehouse']['center']
        w['g1_station']['xy']=transform_point('warehouse',w['g1_station']['xy'])
        w['lerobot_mount']=transform_point('warehouse',w['lerobot_mount'])
        for item in w['placements']:item['pos']=transform_point('warehouse',item['pos'])
    for key,z in VENUES.items():
        x,y=z['center'];face=x+z['entrance_side']*z['half'][0];walk=z['entrance_side']*4
        for i,(cy,width) in enumerate(z['openings']):
            world.add_geom(name=f'district_access_{key}_{i}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[(face+walk)/2,cy,.006],size=[abs(face-walk)/2,max(width/2,.8),.002],rgba=[.56,.55,.5,1],group=1,contype=0,conaffinity=0)
    info['districts']=DISTRICTS;info['reserves']=RESERVES
    return info


def add_reserves(spec):
    world=spec.worldbody
    # Floor-only reservations do not become invisible obstacles or fake skills.
    for key,zone in RESERVES.items():
        x,y=zone['center'];hx,hy=zone['half'];color=DISTRICTS[zone['district_id']]['color']
        rgb=[int(color[i:i+2],16)/255 for i in (1,3,5)]
        world.add_geom(name='planned_'+key,type=mujoco.mjtGeom.mjGEOM_BOX,pos=[x,y,.009],size=[hx,hy,.002],rgba=rgb+[.32],contype=0,conaffinity=0,group=1)
        for k,(dx,dy,sx,sy) in enumerate(((-hx,0,.03,hy),(hx,0,.03,hy),(0,-hy,hx,.03),(0,hy,hx,.03))):
            world.add_geom(name=f'planned_{key}_edge{k}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[x+dx,y+dy,.012],size=[sx,sy,.002],rgba=rgb+[1],contype=0,conaffinity=0,group=1)
    x,y=ACROBAT_CENTER;hx,hy=ACROBAT_HALF
    world.add_geom(name='acrobat_court',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[x,y,.006],size=[hx,hy,.002],rgba=[.2,.25,.3,1],contype=0,conaffinity=0,group=1)
