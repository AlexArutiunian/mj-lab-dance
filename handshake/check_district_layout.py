"""CPU qualification of the shared three-district layout; optional static render."""
from pathlib import Path
import argparse,json,hashlib,time
import mujoco,numpy as np
from .district_layout import (DISTRICTS,VENUES,RESERVES,HOUSE_PLACEMENTS,PLACEMENTS,
 transform_point,venue_approach,house_point,ACROBAT_CENTER,ACROBAT_HALF,ACROBAT_LANES,WORLD_BOUNDS)
from .world_scene import compose_world
from .navigation_costmap import SceneCostmap,plan_path
from .map_features import build_features
from .navigation_targets import targets


def footprint(z):
    x,y=z['center'];hx,hy=z['half'];return (x-hx,y-hy,x+hx,y+hy)


def assert_plan():
    rectangles=[]
    for key,z in {**VENUES,**RESERVES,'acrobatics':dict(center=ACROBAT_CENTER,half=ACROBAT_HALF,district_id='entertainment')}.items():
        b=footprint(z);region=DISTRICTS[z['district_id']]['bounds']
        assert region[0]<=b[0] and region[1]<=b[1] and region[2]>=b[2] and region[3]>=b[3],key
        assert b[2]<-5.7 or b[0]>4.7,key
        rectangles.append((key,b))
    source=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train'
    for name,i,x,y,yaw in HOUSE_PLACEMENTS:
        data=json.loads((source/f'train_{i}.json').read_text());points=np.array([house_point(x,y,yaw,(v['x'],v['z'])) for room in data['rooms'] for v in room['floorPolygon']])
        b=(*tuple(points.min(0)-.3),*tuple(points.max(0)+.3));rectangles.append((name,b))
        region=DISTRICTS['services']['bounds'];assert region[0]<=b[0] and region[1]<=b[1] and region[2]>=b[2] and region[3]>=b[3]
    for i,(name,a) in enumerate(rectangles):
        for other,b in rectangles[i+1:]:assert a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1],(name,other)
    return rectangles


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--render',action='store_true');p.add_argument('--out',type=Path,default=Path('handshake_runs/layout'));args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rectangles=assert_plan()
    xml='<mujoco><option timestep=".004"/><visual><global offwidth="1280" offheight="900"/></visual><worldbody><light pos="0 120 40" diffuse="1 1 1"/><geom name="floor" type="plane" size="0 0 .1"/><body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
    m,info=compose_world(xml,Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=False)
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);checks={}
    for name,key,pos in [('ring_mat','gym',[-15,-12,.008]),('studio_panel_90','dance_studio',[-19.87,90,1.6]),('warehouse_belt_surface0','warehouse',[-14,117,.835])]:
        actual=d.geom_xpos[m.geom(name).id];np.testing.assert_allclose(actual,transform_point(key,pos),atol=1e-8);checks[name]=actual.tolist()
    np.testing.assert_allclose(d.xpos[m.body('bar_bottle').id],transform_point('restaurant',[-17.3,3.15,1.15]),atol=1e-8)
    # The scene contains four free warehouse parcels and two bar objects. Check
    # the relocated objects remain finite over a short physical rollout.
    for _ in range(500):mujoco.mj_step(m,d)
    assert np.isfinite(d.qpos).all() and not d.warning.number.sum()
    mujoco.mj_resetData(m,d);mujoco.mj_forward(m,d)
    features=build_features();navigation=targets(features)
    assert len(navigation)<=16 and len({t['index'] for t in navigation})==len(navigation)
    builder=SceneCostmap(m,d,resolution=.2);costmap=builder.build(builder.snapshot(d),time.monotonic(),.38)
    mujoco.mj_saveModel(m,str(args.out/'district.mjb'),None)
    routes={};rays={}
    for row in navigation:
        goal=row['goal']
        if not costmap.free(goal):raise RuntimeError('Occupied approach '+row['id']+' '+str(goal))
        print('Route',row['id'],goal,flush=True)
        try:route,details=plan_path(costmap,[0,0],goal)
        except ValueError as error:raise RuntimeError('Unreachable '+row['id']+' '+str(goal)) from error
        assert route is not None and len(route)>=1,(row['id'],details)
        assert all(costmap.free(p) for p in route),row['id']
        routes[row['id']]=dict(goal=goal,path=[list(p) for p in route],details=details)
    for key,z in VENUES.items():
        for i,(cy,_) in enumerate(z['openings']):
            x=z['center'][0]+z['entrance_side']*(z['half'][0]+1.5)
            result=np.array([-1],dtype=np.int32)
            distance=mujoco.mj_ray(m,d,np.array([x,cy,1.]),np.array([-z['entrance_side'],0.,0.]),None,True,-1,result)
            # Doors may be closed. The opening itself must not be a wall slab.
            hit=m.geom(int(result[0])).name if result[0]>=0 else ''
            assert not hit.startswith((key+'_front',key+'_lintel')),(key,hit)
            rays[f'{key}_{i}']=dict(distance=float(distance),geom=hit)
    if args.render:
        from PIL import Image
        renderer=mujoco.Renderer(m,height=900,width=1280);m.vis.headlight.ambient[:]=.3
        options=mujoco.MjvOption();options.geomgroup[3]=0
        for key,z in DISTRICTS.items():
            c=mujoco.MjvCamera();c.lookat[:]=[0,(z['bounds'][1]+z['bounds'][3])/2,0];c.azimuth=90;c.elevation=-80;c.distance=100
            renderer.update_scene(d,camera=c,scene_option=options);renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
            Image.fromarray(renderer.render()).save(args.out/(key+'.png'))
        renderer.close()
    result=dict(layout_id='three-districts-v1',device='cpu physics',num_envs=1,seed=0,mujoco=mujoco.__version__,physics_dt=m.opt.timestep,policies_loaded=False,npc_policies_tested=False,rectangles=rectangles,checks=checks,rays=rays,routes=routes,navigation_targets=len(navigation),warnings=int(d.warning.number.sum()),layout_sha256=hashlib.sha256(Path(__file__).with_name('district_layout.py').read_bytes()).hexdigest())
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(navigation_targets=len(navigation),routes=list(routes),warnings=result['warnings'],ngeom=m.ngeom)))
if __name__=='__main__':main()
