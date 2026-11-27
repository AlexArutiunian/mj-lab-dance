"""Convert the ORIGINAL locally held boxing checkpoint/motion to browser JSON.

Run in the existing boxing environment. No hardware commands.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from mjlab.asset_zoo.robots import get_g1_robot_cfg

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--deploy", type=Path, default=ROOT / "dance_sim/assets/policies/mimic/dance1_subject2_16s_faststart/params/deploy.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "browser/public/boxing/policy.json")
    p.add_argument("--fps", type=int, choices=(25, 50), default=25)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
    def arr(key):
        a = state[key].detach().float().cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {key}")
        return a
    mean, std = arr("obs_normalizer._mean").reshape(-1), arr("obs_normalizer._std").reshape(-1)
    if mean.size != 154 or std.size != 154:
        raise ValueError("Expected 154-observation tracking actor")
    layers = []
    for i in (0, 2, 4, 6):
        w, b = arr(f"mlp.{i}.weight"), arr(f"mlp.{i}.bias")
        layers.append(dict(out=w.shape[0], w=w.ravel().tolist(), b=b.tolist()))
    if layers[-1]["out"] != 29:
        raise ValueError("Expected 29 actions")
    entity = get_g1_robot_cfg().build()
    names = list(entity.joint_names)
    torso_id = list(entity.body_names).index("torso_link")
    pelvis_id = list(entity.body_names).index("pelvis")
    cfg = yaml.safe_load(args.deploy.read_text())
    if cfg["joint_ids_map"] != list(range(29)) or len(names) != 29:
        raise ValueError("Verify training/deploy joint order")
    with np.load(args.motion, allow_pickle=False) as m:
        source_fps = float(np.asarray(m["fps"]).reshape(-1)[0])
        if source_fps != 50:
            raise ValueError("Expected original 50 Hz motion")
        stride = 50 // args.fps
        q, dq = m["joint_pos"][::stride], m["joint_vel"][::stride]
        pos, quat = m["body_pos_w"][::stride], m["body_quat_w"][::stride]
        if q.shape != dq.shape or q.shape[1] != 29:
            raise ValueError("Motion joint dimension")
        frames = [dict(q=a.tolist(), dq=b.tolist(), root=c[pelvis_id].tolist(),
                       quat=d[pelvis_id].tolist(), anchor=d[torso_id].tolist())
                  for a,b,c,d in zip(q,dq,pos,quat)]
    action = cfg["actions"]["JointPositionAction"]
    payload = dict(format="g1-boxing-v1", fps=args.fps, names=names,
                   mean=mean.tolist(), std=std.tolist(), layers=layers,
                   frames=frames, default=cfg["default_joint_pos"],
                   scale=action["scale"], kp=cfg["stiffness"], kd=cfg["damping"])
    if action["offset"] != cfg["default_joint_pos"]:
        raise ValueError("Action offset differs from default joint positions")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    print(args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
