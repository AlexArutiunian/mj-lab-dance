"""Finite isolated physical turn + local speech-reference smoke; no Quest restart."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .npc_attention import turn_command
from .npc_gestures import LocalGestureReference
from .sonic_navigation import Navigation
from .sonic_tracker import SonicTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=15.)
    parser.add_argument('--out', type=Path, default=Path('handshake_runs/npc_conversation/metrics.json'))
    args = parser.parse_args()
    tracker = SonicTracker(device='cpu', physics_dt=.004)
    names = [tracker.model.joint(int(tracker.model.dof_jntid[v])).name for v in tracker.body_v]
    limits = [tracker.model.jnt_range[tracker.model.joint(n).id] for n in names]
    nav = Navigation(asynchronous=False)
    q = np.r_[tracker.data.qpos[:7], tracker.data.qpos[tracker.body_q]]
    nav.enter(q, 0.)
    reference = LocalGestureReference(nav, names, limits)
    times = []
    minimum = float('inf')
    max_torque = 0.
    initial_xy = tracker.data.qpos[:2].copy()
    target = np.array([3., 1.5, 0.])
    start = time.perf_counter()
    try:
        for i in range(round(args.seconds/.02)):
            t = float(tracker.data.time)
            q = np.r_[tracker.data.qpos[:7], tracker.data.qpos[tracker.body_q]]
            yaw = Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
            nav.set_command(turn_command(q, target, yaw), t)
            nav.tick(q, t, t, .02)
            reference.set_state(t >= 2. and int((t-2.)/1.2) % 2 == 0, t)
            tick = time.perf_counter()
            tracker.step(reference, t)
            times.append((time.perf_counter()-tick)*1000)
            minimum = min(minimum, float(tracker.data.qpos[2]))
            max_torque = max(max_torque, float(np.max(np.abs(tracker.data.actuator_force[tracker.body_a]))))
        q = tracker.data.qpos
        yaw = Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
        desired = np.arctan2(target[1]-q[1], target[0]-q[0])
        error = float(abs(np.arctan2(np.sin(yaw-desired), np.cos(yaw-desired))))
        warnings = sum(w.number for w in tracker.data.warning)
        result = dict(status='SIM_ONLY', test='isolated_turn_local_arm_reference', seed=11, num_envs=1,
            mujoco=mujoco.__version__, physics_dt=.004, control_dt=.02, device='cpu', seconds=args.seconds,
            wall_seconds=time.perf_counter()-start, fallen=bool(tracker.fallen), warning_count=warnings,
            minimum_root_z=minimum, yaw_error_rad=error, displacement_m=float(np.linalg.norm(q[:2]-initial_xy)),
            max_actuator_torque_nm=max_torque, control_ms_p50_p95=np.percentile(times,[50,95]).tolist(),
            fall_criterion='pelvis_z<0.35 AND torso_z<0.30 continuously >=0.50s',
            policy_sha256={f:hashlib.sha256((tracker.bundle/f).read_bytes()).hexdigest() for f in ('model_encoder.onnx','model_decoder.onnx')},
            source_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ('npc_gestures.py','npc_attention.py','sonic_navigation.py','sonic_tracker.py')})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        if tracker.fallen or warnings or error > .25:
            raise SystemExit('Physical attention qualification failed')
    finally:
        nav.close()


if __name__ == '__main__':
    main()
