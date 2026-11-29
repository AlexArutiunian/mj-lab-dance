"""Bake sorter arms + Inspire DexPilot for full-body composition (tv env)."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .replay_sorter_ik import create_engine,proportional_targets,solve_arms
from .inspire_retarget import InspireRetargeter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--sorter',type=Path,default=Path('/home/al/xr_teleoperate'))
    p.add_argument('--calibration',type=Path,default=Path('handshake_runs/selected_demo/selection.json'))
    p.add_argument('--out',type=Path,default=Path('handshake_runs/full_teleop'))
    p.add_argument('--start',type=float,default=19.);p.add_argument('--end',type=float,default=27.)
    p.add_argument('--stabilize',action='store_true')
    p.add_argument('--workspace',choices=['sorter','fullbody'],default='sorter')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    engine,neutral=create_engine(args.sorter,workspace=args.workspace);fingers=InspireRetargeter(args.sorter)
    from .retarget_stability import CameraPoseFilter,TrackingAlignment
    camera_filter=CameraPoseFilter() if args.stabilize else None
    alignment=TrackingAlignment() if args.stabilize else None
    calibration=json.loads(args.calibration.read_text());calibration=calibration.get('selected',calibration)
    with np.load(args.source) as data:
        elapsed=(data['timestamp_ns']-data['timestamp_ns'][0])/1e9
        mask=(elapsed>=args.start)&(elapsed<=args.end)&(data['quest_receive_ns']>=0)
        indices=np.flatnonzero(mask);values=data['quest_values'][mask];camera=data['joints_camera_m'][mask];times=elapsed[mask]
    qs=[];timings=[]
    for row,points,timestamp in zip(values,camera,times):
        tick=time.perf_counter()
        if camera_filter is not None:points=camera_filter(points,timestamp)
        (left,le),(right,re)=proportional_targets(row,points,calibration,engine.reduced_robot.model,neutral,
                                                 full_torso=True,align_tracking=True,alignment=alignment,timestamp=timestamp)
        arms=solve_arms(engine,left,right,le,re)
        qs.append(np.r_[arms,fingers.step(row)])
        timings.append(1000*(time.perf_counter()-tick))
    names=list(engine.reduced_robot.model.names)[1:]+fingers.names
    np.savez_compressed(args.out/'upper.npz',source_indices=indices,source_time_s=times,time_s=times-times[0],joint_names=names,q=np.asarray(qs))
    report=dict(frames=len(qs),finite=bool(np.isfinite(qs).all()),names=names,stabilize=args.stabilize,workspace=args.workspace,
                rejected_solves=getattr(engine,'rejected_solves',0),
                solve_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95))))
    (args.out/'upper_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
