"""Small CPU-only mesh-sharing benchmark; no policies or renderer are loaded."""
import argparse,json,time
from pathlib import Path
import mujoco,numpy as np
from .crowd_scene import add_residents
from .crowd_layout import Resident
from .scene_assets import deduplicate_meshes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('handshake_runs/npc_mesh_sharing.json'));a=p.parse_args()
    spec=mujoco.MjSpec();add_residents(spec,[Resident('a','idle',(0,0)),Resident('b','idle',(0,3)),Resident('c','idle',(0,6))])
    tick=time.perf_counter();before=spec.compile();compile_before=time.perf_counter()-tick
    stats=deduplicate_meshes(spec);tick=time.perf_counter();after=spec.compile();compile_after=time.perf_counter()-tick
    for key in ('nq','nv','ngeom','nbody','nmocap'):assert getattr(before,key)==getattr(after,key)
    np.testing.assert_array_equal(before.body_mass,after.body_mass)
    result=dict(mujoco=mujoco.__version__,device='cpu',original_meshes=before.nmesh,shared_meshes=after.nmesh,original_vertices=before.nmeshvert,shared_vertices=after.nmeshvert,original_model_bytes=mujoco.mj_sizeModel(before),shared_model_bytes=mujoco.mj_sizeModel(after),compile_seconds_before=compile_before,compile_seconds_after=compile_after,**stats)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
