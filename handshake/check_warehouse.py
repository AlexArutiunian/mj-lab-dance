"""Small warehouse-only qualification. No NPC policies, camera or Quest process."""
from pathlib import Path
import argparse,json,hashlib,time
import mujoco,numpy as np
from .warehouse_scene import add_warehouse
from .scene_assets import deduplicate_meshes


def scene():
    s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004" integrator="implicitfast"/><visual><global offwidth="1280" offheight="720"/></visual><worldbody><light pos="-12 119 9" diffuse=".9 .9 .9"/><geom name="floor" type="plane" size="0 0 .1" rgba=".35 .39 .4 1"/></worldbody></mujoco>')
    # Same open-roof shell footprint and east entrance as the district room.
    for name,pos,size in [('back',[-20,119,1.5],[.09,11,1.5]),('south',[-14,108,1.5],[6,.09,1.5]),('north',[-14,130,1.5],[6,.09,1.5]),('front_s',[-8,112.75,1.5],[.09,4.75,1.5]),('front_n',[-8,125.25,1.5],[.09,4.75,1.5])]:
        s.worldbody.add_geom(name='warehouse_'+name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=pos,size=size,rgba=[.65,.69,.7,1])
    s.visual.headlight.ambient=[.35,.35,.35]
    metadata=add_warehouse(s);sharing=deduplicate_meshes(s)
    return s.compile(),metadata,sharing


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--render',action='store_true');p.add_argument('--district',action='store_true');p.add_argument('--out',type=Path,default=Path('handshake_runs/warehouse'));args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();m,metadata,sharing=scene();d=mujoco.MjData(m)
    mujoco.mj_forward(m,d);initial_penetration=min((c.dist for c in d.contact),default=0)
    if initial_penetration<-.002:raise RuntimeError('Initial overlap '+str(initial_penetration))
    for _ in range(1000):mujoco.mj_step(m,d)
    heights=[float(d.xpos[m.body(f'warehouse_parcel{i}').id,2]) for i in range(4)]
    assert all(.90<z<.92 for z in heights),heights
    assert not d.warning.number.sum()
    np.testing.assert_equal(m.nv,24)
    # Empty bin aperture: physically drop one parcel into each receiver.
    resting=[]
    for i,x in enumerate((-18.,-16.,-14.)):
        mujoco.mj_resetData(m,d);j=m.joint('warehouse_parcel0_free');d.qpos[j.qposadr[0]:j.qposadr[0]+3]=[x,126,1.1]
        for _ in range(750):mujoco.mj_step(m,d)
        z=float(d.qpos[j.qposadr[0]+2]);assert .24<z<.3,z;resting.append(z)
    mujoco.mj_resetData(m,d);mujoco.mj_forward(m,d)
    if args.render:
        renderer=mujoco.Renderer(m,height=720,width=1280)
        from PIL import Image
        for name,position,azimuth,elevation,distance in [('overview',[-14,119,.7],135,-50,20),('entry',[-14,119,.9],0,-8,4),('station',[-14,118,.8],-25,-35,7)]:
            c=mujoco.MjvCamera();c.lookat[:]=position;c.azimuth=azimuth;c.elevation=elevation;c.distance=distance
            opts=mujoco.MjvOption();opts.geomgroup[3]=0;renderer.update_scene(d,camera=c,scene_option=opts);Image.fromarray(renderer.render()).save(args.out/(name+'.png'))
        renderer.close()
    manifest=Path(metadata['source_manifest'])
    result=dict(device='cpu physics',num_envs=1,seed=0,mujoco=mujoco.__version__,physics_dt=.004,
                policy_inference=False,nq=m.nq,nv=m.nv,ngeom=m.ngeom,nmesh=m.nmesh,nmeshvert=m.nmeshvert,
                warnings=int(d.warning.number.sum()),initial_penetration_m=float(initial_penetration),parcel_resting_z=heights,
                bin_resting_z=resting,wall_s=time.perf_counter()-start,source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),metadata=metadata,sharing=sharing)
    if args.district:
        from .world_scene import compose_world
        from .navigation_costmap import SceneCostmap,plan_path
        from .map_features import build_features
        from .navigation_targets import targets
        xml='<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/><body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
        district,info=compose_world(xml,Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=False)
        state=mujoco.MjData(district);mujoco.mj_forward(district,state);geom=np.array([-1],dtype=np.int32)
        from .district_layout import venue_approach
        approach=list(venue_approach('warehouse'))
        ray=mujoco.mj_ray(district,state,np.array([*approach,1.]),np.array([-1.,0,0]),None,True,-1,geom)
        assert ray>3,ray
        builder=SceneCostmap(district,state,resolution=.2)
        costmap=builder.build(builder.snapshot(state),0,.38)
        route,details=plan_path(costmap,[0,0],approach)
        assert route is not None and len(route)>1,details
        navigation=targets(build_features());assert len(navigation)<=16
        result['district']=dict(entrance_ray_distance_m=ray,navigation_targets=len(navigation),planned_route=[list(p) for p in route],route_info=details,policies_loaded=False)
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
