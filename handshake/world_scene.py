"""Compose a downloaded MolmoSpaces house with SONIC, without changing robot IDs.

Assets stay in the external cache. Door joints removed by the static scene
export are restored from the corresponding upstream object MJCF, not guessed
from the rendered mesh. All contacts run in the same MuJoCo model.
"""
from pathlib import Path
from copy import deepcopy
import json
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


def house_spec(path):
    path=Path(path).absolute()
    root=ET.parse(path).getroot()
    # Every source scene includes an infinite floor. Use exactly one shared
    # physical floor; duplicated coplanar planes multiply foot contacts.
    for world in root.findall('worldbody'):
        for geom in list(world.findall('geom')):
            if geom.get('type')=='plane':world.remove(geom)
    # Make file references independent of temporary XML and attachment location.
    for asset in root.findall('asset/*'):
        if asset.get('file'):asset.set('file',str((path.parent/asset.get('file')).absolute()))
    metadata=json.loads(path.with_name(path.stem.removesuffix('_ceiling')+'_metadata.json').read_text())
    objects_root=path.parent.parent.parent/'objects/thor'
    restored=[]
    # Keep the detailed visual scene. Only selected portable objects and
    # articulated fixtures stay dynamic; tiny decorative clutter is fixed.
    portable={'Mug','Cup','Bowl','Box','Apple','WineBottle','Kettle','Bread'}
    dynamic_names={name for name,info in metadata['objects'].items() if info.get('category') in portable}
    for body in root.findall('worldbody/body'):
        if body.get('name') not in dynamic_names:
            for joint in list(body.findall('joint')):
                if joint.get('type')=='free':body.remove(joint)
            for joint in list(body.findall('freejoint')):body.remove(joint)
    for info in metadata['objects'].values():
        if info.get('category')!='Doorway':continue
        asset=info['asset_id']
        source=objects_root/'ManipulaTHOR Objects/Doorways/Prefabs'/asset/(asset+'_mesh.xml')
        if not source.is_file():raise FileNotFoundError(source)
        upstream=ET.parse(source).getroot()
        body_map=info['name_map']['bodies']
        for body in root.findall('.//body'):
            source_name=body_map.get(body.get('name'))
            if source_name is None or body.find('joint') is not None:continue
            original=upstream.find(f'.//body[@name="{source_name}"]')
            if original is None:continue
            for joint in original.findall('joint'):
                if joint.get('type')=='free':continue
                # The static export bakes openness into the leaf quaternion. Restore
                # the closed local frame together with its original hinge axes.
                for key in ['pos','quat','euler','axisangle','xyaxes','zaxis']:
                    body.attrib.pop(key,None)
                    if original.get(key) is not None:body.set(key,original.get(key))
                new=deepcopy(joint);new.set('name',body.get('name')+'_restored_hinge')
                body.insert(0,new);restored.append(new.get('name'))
                for geom in body.findall('geom'):
                    if 'collision' in geom.get('name',''):
                        geom.set('contype','2');geom.set('conaffinity','15')
    spec=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    # Collision proxies live in groups 3/4; render only textured visual meshes.
    # Robot visual geoms use group 1 and collision geoms group 0.
    for geom in spec.geoms:
        if geom.group==0:geom.group=1
    # Keep the uncompiled child: compile/fuse before attach in MuJoCo 3.5
    # can corrupt mesh transforms on subsequent compilation.
    return spec,restored


def compose_world(robot_xml,scene_path,second_house=False,district=False,crowd=False,desktop_players=0):
    spec=mujoco.MjSpec.from_string(robot_xml)
    if desktop_players:
        from .desktop_players import attach_players
        attach_players(spec,desktop_players)
    house,doors=house_spec(scene_path)
    # Face the exterior entrance towards the street. Source houses use -Y
    # as their front normal; -90 degrees makes this -X in our world.
    from .district_layout import original_house_offset
    entry_x=original_house_offset(scene_path)
    from .district_layout import HOUSE_PLACEMENTS
    for index in range(2 if second_house and not district else 1):
        house_yaw=HOUSE_PLACEMENTS[0][4] if district else -np.pi/2
        frame=spec.worldbody.add_frame(name=f'house_frame_{index}',
            pos=([HOUSE_PLACEMENTS[0][2],HOUSE_PLACEMENTS[0][3],0.] if district else [5.,entry_x+index*18,0.]),quat=[np.cos(house_yaw/2),0,0,np.sin(house_yaw/2)])
        spec.attach(house.copy(),prefix=f'house{index}_',frame=frame)
    # Separate the invisible z=0 contact plane from an outdoor visual plane
    # below the house floors; coplanar planes otherwise cause z-fighting.
    spec.worldbody.add_geom(name='outdoor_visual',type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0,0,-.006],size=[0,0,.01],rgba=[.22,.31,.18,1],
        contype=0,conaffinity=0,group=2)
    # Flat walking surfaces: visual overlays have no second contact layer.
    for name,position,size,color in [
        ('street',[0,9,.002],[2,24,.001],[.12,.14,.16,1]),
        ('sidewalk',[3.4,9,.003],[1.3,24,.001],[.58,.56,.51,1]),
    ]:
        spec.worldbody.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=position,
            size=size,rgba=color,contype=0,conaffinity=0,group=2)
    for y in range(-12,32,4):
        spec.worldbody.add_geom(name=f'road_line_{y}',type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0,y,.004],size=[.045,.8,.001],rgba=[.9,.85,.55,1],contype=0,conaffinity=0,group=2)
    # A lightweight two-hand parcel provides an accessible first carry test.
    spec.worldbody.add_geom(name='pickup_table',type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[3.3,-1,.35],size=[.48,.36,.35],rgba=[.34,.22,.13,1],group=1,
        contype=1,conaffinity=15)
    parcel=spec.worldbody.add_body(name='carry_parcel',pos=[3.3,-1,.79])
    parcel.add_freejoint(name='carry_parcel_free')
    parcel.add_geom(name='carry_parcel_geom',type=mujoco.mjtGeom.mjGEOM_BOX,size=[.09,.07,.08],
        mass=.2,rgba=[.9,.55,.12,1],friction=[1,.005,.0001],group=1,contype=1,conaffinity=15)
    district_info=None
    if district:
        from .district_scene import add_district
        district_info=add_district(spec,scene_path)
    if crowd:
        from .crowd_scene import add_residents
        district_info["residents"]=add_residents(spec)
        from .extra_npcs import enabled,attach
        if enabled():district_info["residents"]+=attach(spec)
        from .husky_npc import enabled as husky_enabled
        if husky_enabled():
            from .husky_npc import attach as attach_husky,add_track
            district_info['residents']+=attach_husky(spec);add_track(spec)
        from .omnixtreme_npc import enabled as omni_enabled
        if omni_enabled():
            from .omnixtreme_npc import attach as attach_omni
            district_info['residents']+=attach_omni(spec)
    spec.visual.quality.shadowsize=2048
    spec.visual.map.znear=.01
    if district:spec.visual.map.zfar=300
    spec.visual.map.fogstart=100 if district else 20
    spec.visual.map.fogend=160 if district else 30
    # Keep simulation iteration/timestep/robot defaults from the original spec.
    from .scene_assets import deduplicate_meshes
    asset_optimization=deduplicate_meshes(spec)
    model=spec.compile()
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.light_diffuse[:]*=.25
    model.light_ambient[:]=.01
    return model,dict(source=str(Path(scene_path).absolute()),door_hinges=doors,houses=4 if district else (2 if second_house else 1),district=district_info,asset_optimization=asset_optimization)


def configure_fpv(model):
    """Wide forward camera: local robot +X forward, +Z up. Horizontal FOV 110°."""
    # Native G1 torso has +X forward. A camera looks down local -Z, +Y is up.
    body=model.body('torso_link').id
    return body


def fpv_camera(scene,model,data,width=960,height=540,look=None,body_name='torso_link'):
    """Set both GL cameras directly; no look-at orbit and no ambiguous Euler axes."""
    body=model.body(body_name).id
    rot=data.xmat[body].reshape(3,3)
    position=data.xpos[body]+rot@np.array([.13,0,.34])
    forward=rot[:,0];up=rot[:,2]
    if look is not None:
        yaw,pitch=look
        c,s=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(pitch),np.sin(pitch)
        forward=np.array([cp*c,cp*s,sp]);up=np.array([-sp*c,-sp*s,cp])
    near=.025
    horizontal=110.
    half_width=near*np.tan(np.deg2rad(horizontal)/2)
    half_height=half_width*height/width
    for camera in scene.camera:
        camera.pos[:]=position;camera.forward[:]=forward;camera.up[:]=up
        camera.frustum_center=0.;camera.frustum_width=2*half_width
        camera.frustum_bottom=-half_height;camera.frustum_top=half_height
        camera.frustum_near=near;camera.frustum_far=120.
    return position


def keep_camera_inside_room(model,data,camera,scene,root_name='pelvis'):
    """Keep the camera volume on the torso side of visible environment surfaces.

    District buildings use group 1, sourced house proxies groups 3/4. Query
    solid/robot groups (not decorative group 2), skipping the hero's whole body tree without modifying model
    masks shared with physics. Parallel probes also protect image edges.
    """
    position=np.mean([c.pos for c in scene.camera],axis=0)
    vector=position-camera.lookat;desired=float(np.linalg.norm(vector))
    if desired<1e-6:return False
    direction=vector/desired
    right=np.cross(direction,[0.,0.,1.])
    if np.linalg.norm(right)<1e-6:right=np.array([1.,0.,0.])
    right/=np.linalg.norm(right);up=np.cross(right,direction)
    try:hero=model.body(root_name).id
    except KeyError:hero=-1
    groups=np.array([1,1,0,1,1,1],np.uint8)
    limit=desired;hit=np.array([-1],np.int32)
    for offset in (np.zeros(3),.12*right,-.12*right,.12*up,-.12*up):
        start=np.asarray(camera.lookat)+offset;travel=0.
        for _ in range(32):
            distance=mujoco.mj_ray(model,data,start+direction*travel,direction,groups,1,-1,hit)
            if distance<0 or travel+distance>=limit:break
            body=int(model.geom_bodyid[int(hit[0])])
            if hero>0 and model.body_rootid[body]==hero:
                travel+=distance+1e-5
                continue
            limit=travel+distance
            break
        else:
            # Too many self intersections: prefer a close view over a wall view.
            limit=min(limit,travel)
    if limit<desired:
        camera.distance*=max(.03,limit-.12)/desired
        return True
    return False


def follow_torso_camera(camera,model,data):
    """Keep the orbit target on the physical torso, including terrain height."""
    camera.lookat[:]=data.xpos[model.body('torso_link').id]
