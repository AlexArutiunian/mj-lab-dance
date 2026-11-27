#!/usr/bin/env python3
"""Two-player keyboard control over two boxing policies in one MuJoCo world."""
from __future__ import annotations

import argparse
import copy
import ctypes
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.viewer.native import NativeMujocoViewer
from mjlab.viewer.native import keys
from src.tasks.tracking.mdp import MotionCommandCfg
import src.tasks  # noqa: F401

from boxing_policy import Actor
from capture_two_robot_contact_mjlab import transformed_motion


class X11HeldKeys:
  """Poll physical key state, including release, without a GUI toolkit dependency."""
  def __init__(self):
    self.display = None
    self.codes: dict[int, int] = {}
    try:
      self.x11 = ctypes.CDLL("libX11.so.6")
      self.x11.XOpenDisplay.restype = ctypes.c_void_p
      self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
      self.x11.XStringToKeysym.restype = ctypes.c_ulong
      self.x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
      self.x11.XKeysymToKeycode.restype = ctypes.c_uint
      self.x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
      self.x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
      self.display = self.x11.XOpenDisplay(None)
      if not self.display:
        return
      names = {
        keys.KEY_W: b"w", keys.KEY_A: b"a", keys.KEY_S: b"s", keys.KEY_D: b"d",
        keys.KEY_UP: b"Up", keys.KEY_DOWN: b"Down", keys.KEY_LEFT: b"Left", keys.KEY_RIGHT: b"Right",
      }
      for key, name in names.items():
        symbol = self.x11.XStringToKeysym(name)
        self.codes[key] = self.x11.XKeysymToKeycode(self.display, symbol)
    except (OSError, AttributeError):
      self.display = None

  @property
  def available(self) -> bool:
    return self.display is not None and bool(self.codes)

  def pressed(self) -> set[int]:
    if not self.available:
      return set()
    state = ctypes.create_string_buffer(32)
    self.x11.XQueryKeymap(self.display, state)
    raw = state.raw
    return {key for key, code in self.codes.items() if raw[code >> 3] & (1 << (code & 7))}


def set_asset(term, entity: str) -> None:
  term.params["asset_cfg"] = SceneEntityCfg(entity)


class KeyboardBoxingPolicy:
  def __init__(self, env: ManagerBasedRlEnv, checkpoint: Path, move_force: float,
               turn_torque: float):
    self.env = env
    self.actor = Actor(checkpoint)
    self.actor.mean = self.actor.mean.to(env.device)
    self.actor.std = self.actor.std.to(env.device)
    self.actor.layers = [(weight.to(env.device), bias.to(env.device))
                         for weight, bias in self.actor.layers]
    self.move_force = move_force
    self.turn_torque = turn_torque
    self.held_keys = X11HeldKeys()
    self.robot_a = env.unwrapped.scene["robot_a"]
    self.robot_b = env.unwrapped.scene["robot_b"]
    self.torso_a = self.robot_a.body_names.index("torso_link")
    self.torso_b = self.robot_b.body_names.index("torso_link")
    self.zero_torque = torch.zeros((1, 1, 3), device=env.device)
    # [forward/backward, left/right yaw]
    self.commands = {"a": torch.zeros(2, device=env.device), "b": torch.zeros(2, device=env.device)}
    self.active_steps = {"a": 0, "b": 0}
    self.script_commands: dict[str, tuple[float, float]] | None = None

  def on_key(self, key: int) -> None:
    mapping = {
      keys.KEY_W: ("a", (1.0, 0.0)), keys.KEY_S: ("a", (-1.0, 0.0)),
      keys.KEY_A: ("a", (0.0, 1.0)), keys.KEY_D: ("a", (0.0, -1.0)),
      keys.KEY_UP: ("b", (1.0, 0.0)), keys.KEY_DOWN: ("b", (-1.0, 0.0)),
      keys.KEY_LEFT: ("b", (0.0, 1.0)), keys.KEY_RIGHT: ("b", (0.0, -1.0)),
    }
    if self.held_keys.available and key in mapping:
      return
    if key in mapping:
      player, direction = mapping[key]
      self.commands[player] = torch.tensor(direction, device=self.env.device)
      is_turn = direction[1] != 0.0
      self.active_steps[player] = 16 if is_turn else 14

  def _actor_batch(self, obs: torch.Tensor) -> torch.Tensor:
    x = (obs - self.actor.mean) / (self.actor.std + 1e-8)
    for i, (weight, bias) in enumerate(self.actor.layers):
      x = F.linear(x, weight, bias)
      if i + 1 < len(self.actor.layers):
        x = F.elu(x)
    return x

  @staticmethod
  def _forward_xy(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)), dim=-1)

  def _forces(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if self.script_commands is not None:
      for player in ("a", "b"):
        self.commands[player] = torch.tensor(self.script_commands[player], device=self.env.device)
        self.active_steps[player] = int(self.script_commands[player] != (0.0, 0.0))
    elif self.held_keys.available:
      pressed = self.held_keys.pressed()
      a_forward = float(keys.KEY_W in pressed) - float(keys.KEY_S in pressed)
      a_turn = float(keys.KEY_A in pressed) - float(keys.KEY_D in pressed)
      b_forward = float(keys.KEY_UP in pressed) - float(keys.KEY_DOWN in pressed)
      b_turn = float(keys.KEY_LEFT in pressed) - float(keys.KEY_RIGHT in pressed)
      self.commands["a"] = torch.tensor((a_forward, a_turn), device=self.env.device)
      self.commands["b"] = torch.tensor((b_forward, b_turn), device=self.env.device)
      self.active_steps["a"] = int(a_forward != 0.0 or a_turn != 0.0)
      self.active_steps["b"] = int(b_forward != 0.0 or b_turn != 0.0)
    fa = torch.zeros((1, 1, 3), device=self.env.device)
    fb = torch.zeros((1, 1, 3), device=self.env.device)
    ta = torch.zeros((1, 1, 3), device=self.env.device)
    tb = torch.zeros((1, 1, 3), device=self.env.device)
    if self.active_steps["a"] > 0:
      fa[0, 0, :2] += self._forward_xy(self.robot_a.data.root_link_quat_w)[0] * self.commands["a"][0] * self.move_force
      ta[0, 0, 2] += self.commands["a"][1] * self.turn_torque
      self.active_steps["a"] -= 1
    if self.active_steps["b"] > 0:
      fb[0, 0, :2] += self._forward_xy(self.robot_b.data.root_link_quat_w)[0] * self.commands["b"][0] * self.move_force
      tb[0, 0, 2] += self.commands["b"][1] * self.turn_torque
      self.active_steps["b"] -= 1

    # Weak safety tether only when the fighters drift far apart.
    delta = self.robot_b.data.root_link_pos_w[:, :2] - self.robot_a.data.root_link_pos_w[:, :2]
    distance = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    direction = delta / torch.clamp(distance, min=1e-6)
    tether = torch.clamp((distance - 0.9) * 20.0, min=0.0, max=10.0)
    fa[0, 0, :2] += (direction * tether)[0]
    fb[0, 0, :2] -= (direction * tether)[0]
    return fa, fb, ta, tb

  def __call__(self, obs) -> torch.Tensor:
    fa, fb, ta, tb = self._forces()
    self.robot_a.write_external_wrench_to_sim(fa, ta, body_ids=[self.torso_a])
    self.robot_b.write_external_wrench_to_sim(fb, tb, body_ids=[self.torso_b])
    batch = torch.stack((obs["actor_a"][0], obs["actor_b"][0]))
    action = self._actor_batch(batch)
    return torch.cat((action[0], action[1])).unsqueeze(0)


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--motion", type=Path, required=True)
  p.add_argument("--separation", type=float, default=0.85)
  p.add_argument("--move-force", type=float, default=15.0)
  p.add_argument("--turn-torque", type=float, default=8.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--control-hz", type=int, choices=(25, 50), default=25)
  p.add_argument("--opponent-phase-offset-s", type=float, default=0.0,
                 help="Start player two this many seconds later in the motion cycle")
  p.add_argument("--autotest", action="store_true")
  p.add_argument("--scripted-test", action="store_true",
                 help="Run a deterministic 30 s two-player control stability test without a viewer")
  a = p.parse_args()

  work = Path("/tmp/two_player_boxing")
  work.mkdir(parents=True, exist_ok=True)
  ma, mb = work / "motion_a.npz", work / "motion_b.npz"
  motion_source = a.motion
  if a.control_hz == 25:
    motion_source = work / "motion_25hz.npz"
    with np.load(a.motion) as data:
      frame_count = data["joint_pos"].shape[0]
      out = {key: (value[::2].copy() if value.ndim and value.shape[0] == frame_count else value.copy())
             for key, value in data.items()}
    out["fps"] = np.array([25.0])
    np.savez_compressed(motion_source, **out)
  opponent_source = motion_source
  offset_frames = round(a.opponent_phase_offset_s * a.control_hz)
  if offset_frames:
    opponent_source = work / "motion_opponent_shifted.npz"
    with np.load(motion_source) as data:
      frame_count = data["joint_pos"].shape[0]
      shifted = {
        key: (np.roll(value, -offset_frames, axis=0)
              if value.ndim and value.shape[0] == frame_count else value.copy())
        for key, value in data.items()
      }
    np.savez_compressed(opponent_source, **shifted)
  transformed_motion(motion_source, ma, -a.separation / 2, False)
  transformed_motion(opponent_source, mb, a.separation / 2, True)

  cfg = load_env_cfg("Unitree-G1-Tracking-No-State-Estimation", play=True)
  robot_cfg = cfg.scene.entities["robot"]
  cfg.scene.entities = {"robot_a": copy.deepcopy(robot_cfg), "robot_b": copy.deepcopy(robot_cfg)}
  cfg.scene.num_envs = 1
  cfg.scene.sensors = ()
  cfg.events, cfg.rewards, cfg.terminations = {}, {}, {}
  cfg.sim.nconmax, cfg.sim.njmax = 512, 4096
  if a.control_hz == 25:
    cfg.sim.mujoco.timestep = 0.01
  cfg.actions, cfg.commands, cfg.observations = {}, {}, {}
  for tag, motion in (("a", ma), ("b", mb)):
    entity, action_name, command_name = f"robot_{tag}", f"action_{tag}", f"motion_{tag}"
    act = copy.deepcopy(load_env_cfg("Unitree-G1-Tracking-No-State-Estimation").actions["joint_pos"])
    assert isinstance(act, JointPositionActionCfg)
    act.entity_name = entity
    cfg.actions[action_name] = act
    cmd = copy.deepcopy(load_env_cfg("Unitree-G1-Tracking-No-State-Estimation", play=True).commands["motion"])
    cmd.entity_name, cmd.motion_file = entity, str(motion)
    cmd.sampling_mode, cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = "start", {}, {}, (0.0, 0.0)
    cfg.commands[command_name] = cmd
    terms = copy.deepcopy(load_env_cfg("Unitree-G1-Tracking-No-State-Estimation", play=True).observations["actor"].terms)
    terms["command"].params["command_name"] = command_name
    terms["motion_anchor_ori_b"].params["command_name"] = command_name
    terms["base_ang_vel"].params["sensor_name"] = f"{entity}/imu_ang_vel"
    for key in ("joint_pos", "joint_vel"):
      set_asset(terms[key], entity)
    terms["actions"].params["action_name"] = action_name
    cfg.observations[f"actor_{tag}"] = ObservationGroupCfg(terms=terms, concatenate_terms=True, enable_corruption=False)
  cfg.viewer.entity_name, cfg.viewer.body_name = "robot_a", "torso_link"

  env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
  env.obs_buf = env.observation_manager.compute(update_history=True)
  # NativeMujocoViewer also supports wrappers exposing this method; the bare env keeps
  # the current observation in obs_buf instead.
  env.get_observations = lambda: env.obs_buf  # type: ignore[attr-defined,method-assign]
  policy = KeyboardBoxingPolicy(env, a.checkpoint, a.move_force, a.turn_torque)
  print(f"Held-key polling: {'X11 active' if policy.held_keys.available else 'timer fallback'}")
  print(f"Opponent phase offset: {a.opponent_phase_offset_s:.2f} s ({offset_frames} frames)")
  if a.autotest:
    for force in (40.0, 50.0, 60.0, 70.0, 80.0):
      env.reset()
      env.obs_buf = env.observation_manager.compute(update_history=True)
      policy.move_force = force
      start_a = policy.robot_a.data.root_link_pos_w[0, :2].clone()
      start_b = policy.robot_b.data.root_link_pos_w[0, :2].clone()
      min_z = [10.0, 10.0]
      max_shift = [0.0, 0.0]
      for step in range(500):
        # Emulate keyboard auto-repeat: hold forward for 5 s, then backward for 5 s.
        if step < 250 and step % 5 == 0:
          policy.on_key(keys.KEY_W); policy.on_key(keys.KEY_UP)
        elif step >= 250 and step % 5 == 0:
          policy.on_key(keys.KEY_S); policy.on_key(keys.KEY_DOWN)
        with torch.no_grad():
          env.step(policy(env.obs_buf))
        pa = policy.robot_a.data.root_link_pos_w[0]
        pb = policy.robot_b.data.root_link_pos_w[0]
        min_z[0] = min(min_z[0], float(pa[2])); min_z[1] = min(min_z[1], float(pb[2]))
        max_shift[0] = max(max_shift[0], float(torch.linalg.vector_norm(pa[:2] - start_a)))
        max_shift[1] = max(max_shift[1], float(torch.linalg.vector_norm(pb[:2] - start_b)))
      print(f"AUTOTEST force={force:.0f}N min_z={min_z} max_shift={max_shift}")
    env.close()
    return
  if a.scripted_test:
    policy.script_commands = {"a": (0.0, 0.0), "b": (0.0, 0.0)}
    torso_a = policy.robot_a.body_names.index("torso_link")
    torso_b = policy.robot_b.body_names.index("torso_link")
    min_pelvis = [10.0, 10.0]
    min_torso = [10.0, 10.0]
    fall_hold = [0, 0]
    fall_step: list[int | None] = [None, None]
    total_steps = 30 * a.control_hz
    for step in range(total_steps):
      if step < 3 * a.control_hz:
        commands = {"a": (0.0, 0.0), "b": (0.0, 0.0)}
      else:
        phase = (step - 3 * a.control_hz) % (7 * a.control_hz)
        if phase < 2 * a.control_hz:
          commands = {"a": (1.0, 0.0), "b": (1.0, 0.0)}
        elif phase < 3 * a.control_hz:
          commands = {"a": (0.0, 1.0), "b": (0.0, -1.0)}
        elif phase < 5 * a.control_hz:
          commands = {"a": (-1.0, 0.0), "b": (-1.0, 0.0)}
        else:
          commands = {"a": (0.0, 0.0), "b": (0.0, 0.0)}
      policy.script_commands = commands
      with torch.no_grad():
        env.step(policy(env.obs_buf))
      pelvis = [float(policy.robot_a.data.root_link_pos_w[0, 2]),
                float(policy.robot_b.data.root_link_pos_w[0, 2])]
      torso = [float(policy.robot_a.data.body_link_pos_w[0, torso_a, 2]),
               float(policy.robot_b.data.body_link_pos_w[0, torso_b, 2])]
      for i in range(2):
        min_pelvis[i] = min(min_pelvis[i], pelvis[i]); min_torso[i] = min(min_torso[i], torso[i])
        fall_hold[i] = fall_hold[i] + 1 if pelvis[i] < 0.35 and torso[i] < 0.30 else 0
        if fall_step[i] is None and fall_hold[i] >= round(0.5 * a.control_hz):
          fall_step[i] = step
    print({"test_s": 30, "control_hz": a.control_hz, "move_force_n": a.move_force,
           "turn_torque_nm": a.turn_torque, "min_pelvis_z": min_pelvis,
           "min_torso_z": min_torso, "fall_time_s":
           [None if step is None else step / a.control_hz for step in fall_step],
           "passed": all(step is None for step in fall_step)})
    env.close()
    return
  print("P1: W/A/S/D | P2: arrow keys | Space: pause | Enter: reset")
  viewer = NativeMujocoViewer(env, policy, frame_rate=30.0, key_callback=policy.on_key,
                              enable_perturbations=False, verbosity=2)
  viewer._show_debug_vis = False
  viewer.run()


if __name__ == "__main__":
  main()
