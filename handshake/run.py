"""Train / smoke / export / interactive replay with the pinned MJLab stack."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.viewer import NativeMujocoViewer

from .task import make_env, make_agent, term, DT, OBS_DIM, PHASES
from .protocol import Receiver
from .frame_transport import DEFAULT_NAME


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "scene", "train", "export", "play"))
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--onnx", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--teleop-port", type=int)
    p.add_argument("--vr", action="store_true",
                   help="desktop viewer plus offscreen frames for Quest/WebXR")
    p.add_argument("--vr-frame-name", default=DEFAULT_NAME)
    args = p.parse_args()
    if args.teleop_port is not None and args.mode not in ("scene", "play"):
        p.error("--teleop-port is for scene/play only")
    if args.vr and (args.mode not in ("scene", "play") or args.teleop_port is None):
        p.error("--vr requires scene/play and --teleop-port")
    if args.onnx and args.mode != "play":
        p.error("--onnx is for play only")
    if args.mode == "export" and not args.checkpoint:
        p.error("export requires --checkpoint")
    if args.mode == "play" and bool(args.onnx) == bool(args.checkpoint):
        p.error("play requires exactly one of --checkpoint / --onnx")
    n = args.num_envs or (1024 if args.mode == "train" else 1)
    if n < 1 or args.iterations < 1 or args.steps < 1:
        p.error("positive counts required")
    if args.mode in ("scene", "play", "export") and n != 1:
        p.error("scene/play/export require one environment")
    if args.mode != "train" and args.out is None:
        args.out = Path("handshake_runs/export")
    out = args.out or Path("handshake_runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    cfg = make_env(n, teleop=args.teleop_port is not None)
    if args.vr:
        cfg.viewer.height = 720
        cfg.viewer.width = 1280
        cfg.viewer.lookat = (.38, 0., .85)
        cfg.viewer.distance = 2.4
        cfg.viewer.elevation = -8.
        cfg.viewer.azimuth = 90.
    cfg.seed = args.seed
    if args.mode != "train":
        cfg.observations["actor"].enable_corruption = False
    agent = make_agent()
    agent.seed = args.seed
    agent.max_iterations = args.iterations
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    receiver = None
    try:
        if args.teleop_port is not None:
            receiver = Receiver(args.teleop_port)
            term(raw).receiver = receiver
        obs, _ = env.reset()
        obs_dim = obs["actor"].shape[-1]
        assert obs_dim == OBS_DIM, obs["actor"].shape
        assert env.num_actions == 29, env.num_actions
        print(f"actor={obs_dim} actions={env.num_actions} dt={raw.step_dt}")
        assert abs(raw.step_dt - DT) < 1e-8
        if args.mode == "smoke":
            for i in range(args.steps):
                a = torch.zeros((n, env.num_actions), device=args.device)
                obs, reward, done, _ = env.step(a)
                if not torch.isfinite(obs["actor"]).all() or not torch.isfinite(reward).all():
                    raise RuntimeError(f"nonfinite state at step {i}")
                if i % 50 == 0:
                    print(f"step={i} reward={reward.mean().item():.4f} done={done.sum().item()}")
            print("Smoke passed (finite stepping only; not task success).")
            return
        if args.mode == "scene":
            def zero_policy(observations):
                return torch.zeros((n, env.num_actions), device=args.device)

            if args.vr:
                from .vr_viewer import VrMujocoViewer
                VrMujocoViewer(env, zero_policy, args.vr_frame_name).run()
            else:
                NativeMujocoViewer(env, zero_policy).run()
            return
        if args.mode == "play" and args.onnx:
            import onnxruntime as ort
            session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name

            def policy(observations):
                x = observations["actor"].detach().cpu().numpy()
                y = session.run(None, {input_name: x})[0]
                a = torch.as_tensor(y, device=args.device)
                if a.shape != (n, env.num_actions) or not torch.isfinite(a).all():
                    raise RuntimeError("invalid ONNX action")
                return a.clamp(-agent.clip_actions, agent.clip_actions)

            policy(obs)
            NativeMujocoViewer(env, policy).run()
            return
        log_dir = str(out) if args.mode == "train" else None
        runner = MjlabOnPolicyRunner(env, asdict(agent), log_dir, args.device)
        if args.checkpoint:
            runner.load(str(args.checkpoint), map_location=args.device)
        if args.mode == "train":
            out.mkdir(parents=True, exist_ok=True)
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
            runner.save(str(out / "model_final.pt"))
            print(f"Training complete: {out / 'model_final.pt'}")
            return
        elif args.mode == "play":
            policy = runner.get_inference_policy(device=args.device)
            if args.vr:
                from .vr_viewer import VrMujocoViewer
                VrMujocoViewer(env, policy, args.vr_frame_name).run()
            else:
                NativeMujocoViewer(env, policy).run()
            return
        out.mkdir(parents=True, exist_ok=True)
        runner.export_policy_to_onnx(str(out), "policy.onnx")
        # Export includes actor normalization; compare the actual live actor and ONNX.
        import numpy as np
        import onnxruntime as ort
        session = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
        policy = runner.get_inference_policy(device=args.device)
        with torch.inference_mode():
            for _ in range(16):
                expected = policy(obs).detach().cpu().numpy()[:1]
                actual = session.run(None, {
                    session.get_inputs()[0].name: obs["actor"][:1].detach().cpu().numpy()})[0]
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
                obs, *_ = env.step(torch.as_tensor(actual, device=args.device))
        contract = {
            "simulation_only": True, "step_dt": raw.step_dt, "obs_dim": obs_dim,
            "action_dim": env.num_actions, "action_clip": agent.clip_actions,
            "joint_names": list(raw.scene["robot"].joint_names),
            "actor_terms": ["base_ang_vel", "projected_gravity", "greeting",
                            "joint_pos", "joint_vel", "actions"],
            "greeting_terms": ["goal_xyz_base", "error_xyz_base",
                               "desired_hand_axis_base", "actual_hand_axis_base", "active",
                               "relative_palm_velocity_base", "scaled_hand_force",
                               *[f"phase_{name}" for name in PHASES]],
        }
        (out / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        print(f"Export and 16-step ONNX parity passed: {out}")
    finally:
        if receiver:
            receiver.close()
        env.close()


if __name__ == "__main__":
    main()
