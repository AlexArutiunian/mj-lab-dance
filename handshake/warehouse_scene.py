"""Light open-asset warehouse interior; no models/policies from the private sorter."""
from pathlib import Path
import json,xml.etree.ElementTree as ET
import mujoco,numpy as np
from .warehouse_assets import ROOT

CENTER=(-14.,119.)
HALF=(6.,11.)
OPENINGS=((119.,3.),)


def add_warehouse(spec):
    world=spec.worldbody;placements=[]
    def visual(slug,name,pos,scale=(1,1,1),yaw=0):
        root=ET.parse(ROOT/'mjcf'/slug/'model.xml').getroot();s=np.asarray(scale)
        for mesh in root.findall('asset/mesh'):mesh.set('scale',' '.join(map(str,s)))
        for body in root.findall('.//body'):
            if body.get('pos'):body.set('pos',' '.join(map(str,np.fromstring(body.get('pos'),sep=' ')*s)))
        frame=world.add_frame(name=name+'_frame',pos=pos,quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
        spec.attach(mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode')),prefix=name+'_',frame=frame)
        placements.append(dict(name=name,asset=slug,pos=pos,scale=scale,yaw=yaw))
    def box(name,pos,size,color=(.38,.42,.45,1),parent=None,mass=None):
        values=dict(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=pos,size=size,rgba=color,group=1,contype=1,conaffinity=15,friction=[.8,.005,.0001])
        if mass is not None:values['mass']=mass
        return (parent or world).add_geom(**values)
    # Three sourced straight belt modules. Belt is stationary until a future
    # explicit task controller is implemented; there is no hidden item motion.
    for i,y in enumerate((117.,119.,121.)):
        visual('conveyor-long-sides',f'warehouse_conveyor{i}',[-14,y,.45],yaw=np.pi/2)
        box(f'warehouse_belt_surface{i}',[-14,y,.835],[.45,1,.015],(.12,.15,.17,0))
        for sign in (-1,1):box(f'warehouse_belt_rail{i}_{sign}',[-14+sign*.48,y,.78],[.025,1,.055],(.18,.22,.25,0))
        for dx in (-.38,.38):
            for dy in (-.75,.75):box(f'warehouse_belt_leg{i}_{dx}_{dy}',[-14+dx,y+dy,.225],[.035,.035,.225])
    visual('scanner-high','warehouse_scanner',[-15.3,119,0],scale=(.7,.7,.7))
    box('warehouse_scanner_contact',[-15.3,119,.4445],[.1694,.6209,.4445],(.2,.25,.3,0))
    # Lightweight unshadowed industrial fill lights and floor work-cell outlines.
    for i,y in enumerate((113.,125.)):
        world.add_light(name=f'warehouse_fill{i}',pos=[-14,y,4.5],dir=[0,0,-1],diffuse=[1.2,1.2,1.15],ambient=[.08,.08,.08],castshadow=False)
    def outline(name,xy,half,color):
        x,y=xy;hx,hy=half
        for i,(pos,size) in enumerate([([x-hx,y,.013],[.025,hy,.002]),([x+hx,y,.013],[.025,hy,.002]),([x,y-hy,.013],[hx,.025,.002]),([x,y+hy,.013],[hx,.025,.002])]):
            g=box(name+str(i),pos,size,color);g.contype=0;g.conaffinity=0
    outline('warehouse_g1_cell',[-12.6,121],[.7,.8],(.88,.7,.15,1))
    outline('warehouse_lerobot_cell',[-15.2,117],[.75,1.1],(.28,.65,.78,1))
    # Compact table for a future small LeRobot arm, outside the human aisle.
    box('warehouse_lerobot_table',[-15.2,117,.69],[.55,.8,.03],(.62,.67,.67,1))
    for x in (-15.65,-14.75):
        for y in (116.35,117.65):box(f'warehouse_table_leg{x}_{y}',[x,y,.33],[.035,.035,.33])
    world.add_site(name='warehouse_lerobot_mount',pos=[-14.9,117,.72],size=[.07,.07,.002],type=mujoco.mjtGeom.mjGEOM_BOX,rgba=[.25,.7,.8,.7])
    world.add_site(name='warehouse_g1_station',pos=[-12.8,121,0],size=[.32,.32,.003],type=mujoco.mjtGeom.mjGEOM_BOX,rgba=[.3,.7,.45,.7])
    visual('screen-panel-small','warehouse_console',[-10,116,0])
    box('warehouse_console_contact',[-10,116,.495],[.3,.329,.495],(.2,.25,.3,0))
    visual('machine-window','warehouse_machine',[-10,127,0])
    box('warehouse_machine_contact',[-10,127,.645],[.6,.75,.645],(.2,.25,.3,0))
    # Three open receivers: compound walls, never a solid hull sealing the top.
    for i,x in enumerate((-18.,-16.,-14.)):
        visual('hopper-square',f'warehouse_bin{i}',[x,126,0],scale=(.75,.75,.75))
        box(f'warehouse_bin{i}_bottom',[x,126,.19],[.32,.32,.025],(.4,.45,.45,0))
        for sign in (-1,1):
            box(f'warehouse_bin{i}_x{sign}',[x+sign*.36,126,.46],[.035,.395,.27],(.4,.45,.45,0))
            box(f'warehouse_bin{i}_y{sign}',[x,126+sign*.36,.46],[.325,.035,.27],(.4,.45,.45,0))
        world.add_site(name=f'warehouse_bin{i}_target',pos=[x,126,.8],size=[.04,0,0],rgba=[.2,.7,.4,0])
    # Static inventory adds no DOFs; only these four small parcels are dynamic.
    for i,y in enumerate((110.5,112.,113.5)):
        for j in range(3):
            visual('box-large',f'warehouse_stock{i}_{j}',[-18.5,y,j*.33],scale=(.6,.6,.6))
        box(f'warehouse_stock_collision{i}',[-18.5,y,.495],[.33,.3,.495],(.45,.32,.18,0))
    for i,(dx,y) in enumerate(((-.16,117.),(.16,118.),(-.16,120.),(.16,121.))):
        name=f'warehouse_parcel{i}';body=world.add_body(name=name,pos=[-14+dx,y,.9125])
        body.add_freejoint(name=name+'_free')
        box(name+'_contact',[0,0,0],[.0655,.055,.0605],(.7,.47,.25,0),parent=body,mass=.08)
        root=ET.parse(ROOT/'mjcf/box-small/model.xml').getroot()
        for mesh in root.findall('asset/mesh'):mesh.set('scale','.22 .22 .22')
        frame=body.add_frame(name=name+'_visual',pos=[0,0,-.0605]);spec.attach(mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode')),prefix=name+'_',frame=frame)
    manifest=json.loads((ROOT/'provenance.json').read_text())
    return dict(center=CENTER,half=HALF,placements=placements,source_manifest=str(ROOT/'provenance.json'),
                source_triangles=sum(a['triangles'] for a in manifest['assets'].values()),
                dynamic_parcels=4,policy_inference=False,belt_speed_m_s=0,
                g1_station=dict(xy=[-12.8,121],yaw=np.pi),lerobot_mount=[-14.9,117,.72],
                belt_top_m=.85,parcel_mass_kg=.08,parcel_size_m=[.131,.11,.121],
                note='Open asset staging scene; ACT and conveyor transport not integrated')
