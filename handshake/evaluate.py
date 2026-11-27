"""Deterministic held-out seeded simulation evaluation; no hardware commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from .task import make_env, make_agent, term, peak_force, contact_found, DT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("handshake_runs/eval.json"))
    args = parser.parse_args()
    n = args.num_envs
    if n < 1:
        parser.error("--num-envs must be positive")
    cfg = make_env(n)
    cfg.seed = args.seed
    cfg.observations["actor"].enable_corruption = False
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(raw, clip_actions=make_agent().clip_actions)
    try:
        session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        obs, _ = env.reset()
        c = term(raw)
        device = args.device
        finished = torch.zeros(n, device=device, dtype=torch.bool)
        early = finished.clone()
        steps = torch.zeros(n, device=device)
        best = torch.full((n,), float("inf"), device=device)
        contact_s = torch.zeros_like(steps)
        force = torch.zeros_like(steps)
        other = torch.zeros_like(steps)
        arm_error = torch.zeros_like(steps)
        last_contact = torch.zeros_like(steps)
        # Sample states before stepping, since MJLab auto-resets done environments.
        # Last terminating substep is not visible here; early termination fails proxy.
        for _ in range(raw.max_episode_length + 1):
            live = ~finished
            active = (c.active > .5) & live
            _, err, _, _ = c.geometry()
            best = torch.where(active, torch.minimum(best, err.norm(dim=-1)), best)
            found = contact_found(raw)
            contact_s += DT * found * active
            f = peak_force(raw)
            f_other = torch.maximum(peak_force(raw, "other_contact"),
                                    peak_force(raw, "hand_other"))
            force = torch.where(live, torch.maximum(force, f), force)
            other = torch.where(live, torch.maximum(other, f_other), other)
            d = c.robot.data
            error = (d.joint_pos - d.default_joint_pos)[:, c.arm_mask].abs().mean(-1)
            arm_error = torch.where(live, error, arm_error)
            last_contact = torch.where(live, found, last_contact)
            a = session.run(None, {input_name: obs["actor"].detach().cpu().numpy()})[0]
            if a.shape != (n, env.num_actions) or not np.isfinite(a).all():
                raise RuntimeError("invalid action tensor")
            obs, _, done, _ = env.step(torch.as_tensor(a, device=device))
            steps += live
            ended = live & done.bool()
            early |= ended & (steps < raw.max_episode_length)
            finished |= ended
            if bool(finished.all()):
                break
        if not bool(finished.all()):
            raise RuntimeError("some episodes did not finish")
        # Provisional simulator-only thresholds: tune after visual calibration.
        proxy = (~early & (contact_s >= .12) & (force <= 20.)
                 & (other <= 5.) & (arm_error <= .20) & (last_contact == 0))
        vals = dict(best_active_error_m=best, contact_duration_s=contact_s,
                    peak_observed_hand_force_n=force, peak_observed_other_force_n=other,
                    terminal_arm_mae_rad=arm_error, last_contact=last_contact,
                    early_termination=early, success_proxy=proxy, steps=steps)
        rows = []
        for i in range(n):
            row = {}
            for name, value in vals.items():
                v = value[i].item()
                row[name] = v if isinstance(v, bool) or np.isfinite(v) else None
            rows.append(row)
        result = {
            "seed": args.seed, "num_envs": n,
            "success_proxy_rate": proxy.float().mean().item(),
            "early_termination_rate": early.float().mean().item(),
            "mean_contact_duration_s": contact_s.mean().item(),
            "episodes": rows,
            "limitations": "Pre-step observed force only; terminating substep may be missed. "
                           "Same distribution, new seed. Not physical safety evidence.",
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
