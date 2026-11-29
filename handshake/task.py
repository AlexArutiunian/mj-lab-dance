"""Two G1s, one floating-base learner and one fixed-base articulated partner."""
from dataclasses import dataclass, replace
import math

import torch
import torch.nn.functional as F
from mjlab.envs import mdp as base_mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg, ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from src.assets.robots.unitree_g1.g1_constants import get_g1_robot_cfg, get_spec
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from .protocol import JOINTS, LIMITS

DT = .02
EPISODE_S = 7.
# Nominal handshake-like palm contact, not a finger grasp.
PALM_GAP = .14
PHASES = ("idle", "reach", "align", "contact", "shake", "release", "return")
OBS_DIM = 3 + 3 + (13 + 3 + 1 + len(PHASES)) + 29 + 29 + 29


def fixed_partner_spec():
    spec = get_spec()
    spec.delete(spec.joint("floating_base_joint"))
    return spec


def unit_x(q):
    axis = torch.zeros_like(q[..., :3])
    axis[..., 0] = 1.
    return quat_apply(q, axis)


@dataclass(kw_only=True)
class GreetingCommandCfg(CommandTermCfg):
    teleop: bool = False

    def build(self, env):
        return GreetingCommand(self, env)


class GreetingCommand(CommandTerm):
    """Samples partner motion, then exposes observed palm pose in learner base frame.

    Observation is computed on demand so reset does not expose a stale pose.
    The partner controller is independent of the learned action vector.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.partner = env.scene["partner"]
        self.palm = self.robot.find_sites("right_palm")[0][0]
        self.other_palm = self.partner.find_sites("right_palm")[0][0]
        self.ids = self.partner.find_joints(JOINTS, preserve_order=True)[0]
        self.ids = torch.tensor(self.ids, device=self.device, dtype=torch.long)
        self.nominal = self.partner.data.default_joint_pos.clone()
        self.goal = self.nominal[:, self.ids].clone()
        self.phase_offset = torch.zeros(self.num_envs, device=self.device)
        self.active = torch.zeros(self.num_envs, device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.receiver = None
        self.last_q = self.nominal[:, self.ids].clone()
        self.bounds = torch.tensor(LIMITS, device=self.device)
        self.arm_mask = torch.tensor([name.startswith("right_") and any(
            k in name for k in ("shoulder", "elbow", "wrist"))
            for name in self.robot.joint_names], device=self.device)
        self.metrics["mean_palm_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["contact_fraction"] = torch.zeros_like(self.active)

    def geometry(self):
        r, p = self.robot.data, self.partner.data
        origin, rot = r.root_link_pos_w, r.root_link_quat_w
        own = r.site_pos_w[:, self.palm]
        other = p.site_pos_w[:, self.other_palm]
        other_axis = unit_x(p.site_quat_w[:, self.other_palm])
        own_axis = unit_x(r.site_quat_w[:, self.palm])
        # Opposing palm axes and a distal approach offset avoid aiming for
        # coincident hand collision volumes.
        goal = other + PALM_GAP * other_axis
        to_base = lambda v: quat_apply_inverse(rot, v)
        return (to_base(goal - origin), to_base(goal - own),
                to_base(-other_axis), to_base(own_axis))

    @property
    def command(self):
        r, p = self.robot.data, self.partner.data
        rel_vel = quat_apply_inverse(
            r.root_link_quat_w,
            p.site_lin_vel_w[:, self.other_palm] - r.site_lin_vel_w[:, self.palm])
        force = (peak_force(self._env) / 20.).clamp(0., 3.)[:, None]
        phase = F.one_hot(self.phase, num_classes=len(PHASES)).float()
        return torch.cat((*self.geometry(), self.active[:, None], rel_vel, force, phase), dim=-1)

    def _resample_command(self, env_ids):
        n = len(env_ids)
        center = torch.tensor([-.55, -.08, .10, .72, 0., 0., 0.],
                              device=self.device)
        # Start from natural, reachable partner gestures.  Wider motion belongs
        # to a later curriculum after contact has actually been learned.
        spread = torch.tensor([.10, .07, .08, .10, .08, .05, .05],
                              device=self.device)
        self.goal[env_ids] = center + spread * (
            2 * torch.rand(n, 7, device=self.device) - 1)
        self.phase_offset[env_ids] = torch.rand(n, device=self.device) * 2 * math.pi
        self.active[env_ids] = 0.
        self.phase[env_ids] = 0
        self.last_q[env_ids] = self.nominal[env_ids][:, self.ids]
        self.partner.set_joint_position_target(self.nominal[env_ids], env_ids=env_ids)

    def _update_command(self):
        if self.cfg.teleop:
            packet = self.receiver.poll() if self.receiver is not None else None
            self.active.fill_(float(packet is not None and packet.active))
            target = self.nominal[:, self.ids] if packet is None else torch.tensor(
                packet.q, device=self.device).expand(self.num_envs, -1)
            _, err, _, _ = self.geometry()
            touching = contact_found(self._env) > .5
            self.phase[:] = torch.where(
                self.active < .5, torch.full_like(self.phase, 6),
                torch.where(touching, torch.full_like(self.phase, 4),
                            torch.where(err.norm(dim=-1) < .18,
                                        torch.full_like(self.phase, 2),
                                        torch.full_like(self.phase, 1))))
        else:
            t = self._env.episode_length_buf.float() * self._env.step_dt
            # Recognizable greeting: idle -> reach -> align -> contact -> shake
            # -> release -> return.  Phase is observable by the policy.
            self.phase[:] = torch.where(t < .5, 0,
                torch.where(t < 2., 1,
                torch.where(t < 2.6, 2,
                torch.where(t < 3.3, 3,
                torch.where(t < 5., 4,
                torch.where(t < 5.7, 5, 6)))))).long()
            rise = ((t - .5) / 1.5).clamp(0, 1)
            fall = ((6.4 - t) / .7).clamp(0, 1)
            blend = torch.minimum(rise, fall)
            blend = blend.square() * (3 - 2 * blend)
            self.active.copy_(((t >= .5) & (t < 5.7)).float())
            target = torch.lerp(self.nominal[:, self.ids], self.goal, blend[:, None])
            shake = (self.phase == 4).float()
            wave = torch.sin(2 * math.pi * 1.5 * t + self.phase_offset) * shake
            target[:, 0] += .035 * wave
            target[:, 3] += .050 * wave
        target = torch.clamp(target, min=self.bounds[:, 0], max=self.bounds[:, 1])
        # Rate limiting is for simulation consistency only.
        self.last_q += (target - self.last_q).clamp(-1.5 * DT, 1.5 * DT)
        q = self.nominal.clone()
        q[:, self.ids] = self.last_q
        self.partner.set_joint_position_target(q)

    def _update_metrics(self):
        # Metrics are episode-normalized sums, not task success rates.
        _, err, _, _ = self.geometry()
        denom = max(1., EPISODE_S / DT)
        self.metrics["mean_palm_error"] += err.norm(dim=-1) * self.active / denom
        self.metrics["contact_fraction"] += contact_found(self._env) * self.active / denom


def term(env):
    return env.command_manager.get_term("greeting")


def goal_obs(env):
    return term(env).command


def contact_found(env):
    return (env.scene["hand_contact"].data.found > 0).flatten(1).any(1).float()


def peak_force(env, sensor="hand_contact"):
    d = env.scene[sensor].data
    f = d.force_history if d.force_history is not None else d.force
    return f.norm(dim=-1).flatten(1).amax(dim=1)


def reach(env):
    c = term(env)
    _, err, _, _ = c.geometry()
    mask = ((c.phase >= 1) & (c.phase <= 4)).float()
    # A broad rational kernel supplies a gradient even before either arm is
    # extended; the previous narrow Gaussian was effectively zero at reset.
    distance = err.norm(dim=-1)
    return mask / (1. + (distance / .30).square())


def align(env):
    c = term(env)
    _, err, desired, actual = c.geometry()
    mask = ((c.phase >= 2) & (c.phase <= 4)).float()
    distance_score = 1. / (1. + (err.norm(dim=-1) / .35).square())
    return mask * distance_score * (
        (desired * actual).sum(-1).clamp(-1, 1) + 1) / 2


def gentle_contact(env):
    c = term(env)
    f = peak_force(env)
    mask = ((c.phase == 3) | (c.phase == 4)).float()
    # Illustrative simulated target, not a physical G1 safety limit.
    return mask * contact_found(env) * torch.exp(-((f - 5.) / 5.).square())


def controlled_approach(env):
    c = term(env)
    _, err, _, _ = c.geometry()
    r, p = c.robot.data, c.partner.data
    rel = p.site_lin_vel_w[:, c.other_palm] - r.site_lin_vel_w[:, c.palm]
    close = (err.norm(dim=-1) < .25).float()
    phase = ((c.phase >= 1) & (c.phase <= 3)).float()
    return close * phase * rel.square().sum(-1)


def release_contact(env):
    c = term(env)
    return (c.phase == 5).float() * contact_found(env)


def return_pose(env):
    c = term(env)
    error = (c.robot.data.joint_pos - c.robot.data.default_joint_pos)[:, c.arm_mask]
    return (c.phase == 6).float() * torch.exp(-error.square().sum(-1) / .20)


def excessive_force(env):
    return (peak_force(env) / 20.).square().clamp(max=25.)


def unwanted_contact(env):
    return ((peak_force(env, "other_contact") + peak_force(env, "hand_other"))
            / 10.).square().clamp(max=25.)


def posture(env):
    c = term(env)
    d = c.robot.data
    mask = ~c.arm_mask
    error = (d.joint_pos - d.default_joint_pos).square()
    weights = torch.where(mask[None, :], 1., (1. - c.active[:, None]) * 2.)
    return torch.exp(-(error * weights).sum(-1) / .35)


def palm_speed(env):
    c = term(env)
    return c.robot.data.site_lin_vel_w[:, c.palm].square().sum(-1)


def unsafe_sim(env):
    c = term(env)
    return ((c.robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < .48)
            | (peak_force(env) > 60.)
            | (peak_force(env, "other_contact") > 30.)
            | (peak_force(env, "hand_other") > 30.))


def contact_sensor(name, primary, secondary):
    return ContactSensorCfg(
        name=name, primary=primary, secondary=secondary,
        fields=("found", "force"), reduce="maxforce", num_slots=1,
        secondary_policy="error", history_length=4)


def make_env(num_envs=1, teleop=False):
    if teleop and num_envs != 1:
        raise ValueError("teleoperation requires exactly one environment")
    cfg = unitree_g1_flat_env_cfg()
    partner = get_g1_robot_cfg()
    partner.spec_fn = fixed_partner_spec
    partner.init_state = replace(partner.init_state,
        # Removing the free joint makes the entity pose a fixed world transform.
        # Adding the floating-base spawn height here would lift the partner twice.
        # Both sagittal planes share y=0: the robots are exactly face-to-face.
        pos=(.76, 0., 0.), rot=(0., 0., 0., 1.))
    cfg.scene.entities["partner"] = partner
    cfg.scene.num_envs = num_envs
    cfg.scene.extent = 3.
    cfg.sim.njmax = 1200
    cfg.sim.contact_sensor_maxmatch = 128
    cfg.sim.nconmax = 128
    hand = lambda entity: ContactMatch(mode="geom", pattern="right_hand_collision",
                                       entity=entity)
    others = lambda entity: ContactMatch(mode="geom", pattern=".*_collision",
                         entity=entity, exclude=("right_hand_collision",))
    whole = lambda entity: ContactMatch(mode="subtree", pattern="pelvis", entity=entity)
    cfg.scene.sensors = (
        contact_sensor("hand_contact", hand("robot"), hand("partner")),
        contact_sensor("other_contact", others("robot"), whole("partner")),
        contact_sensor("hand_other", others("partner"), hand("robot")),
    )
    old = cfg.observations["actor"].terms
    actor = {k: old[k] for k in ("base_ang_vel", "projected_gravity")}
    actor["greeting"] = ObservationTermCfg(func=goal_obs)
    actor.update({k: old[k] for k in ("joint_pos", "joint_vel", "actions")})
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True,
                    enable_corruption=not teleop, history_length=1),
        "critic": ObservationGroupCfg(terms=dict(actor), concatenate_terms=True,
                    enable_corruption=False, history_length=1),
    }
    cfg.commands = {"greeting": GreetingCommandCfg(
        resampling_time_range=(3601., 3601.) if teleop else
        (EPISODE_S + 1., EPISODE_S + 1.), teleop=teleop)}
    cfg.events = {"reset_scene": EventTermCfg(
        func=base_mdp.reset_scene_to_default, mode="reset")}
    cfg.curriculum = {}
    cfg.metrics = {}
    old_rewards = cfg.rewards
    cfg.rewards = {
        "reach": RewardTermCfg(func=reach, weight=4.),
        "align": RewardTermCfg(func=align, weight=1.),
        "contact": RewardTermCfg(func=gentle_contact, weight=2.),
        "approach_speed": RewardTermCfg(func=controlled_approach, weight=-.35),
        "release_contact": RewardTermCfg(func=release_contact, weight=-2.),
        "return_pose": RewardTermCfg(func=return_pose, weight=2.),
        "force": RewardTermCfg(func=excessive_force, weight=-2.),
        "unwanted": RewardTermCfg(func=unwanted_contact, weight=-3.),
        "posture": RewardTermCfg(func=posture, weight=1.5),
        "palm_speed": RewardTermCfg(func=palm_speed, weight=-.15),
        **{k: old_rewards[k] for k in ("is_terminated", "joint_pos_limits",
                                       "action_rate_l2", "joint_acc_l2")},
    }
    cfg.terminations["unsafe_sim"] = TerminationTermCfg(func=unsafe_sim)
    cfg.episode_length_s = 3600. if teleop else EPISODE_S
    cfg.viewer.distance = 3.
    return cfg


def make_agent():
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = "g1_handshake"
    # Keep this experiment self-contained.  The pinned RSL-RL release calls a
    # WandB setting removed by newer WandB/Pydantic, while TensorBoard needs no
    # network service and does not affect the training algorithm.
    cfg.logger = "tensorboard"
    cfg.actor.distribution_cfg["init_std"] = .15
    cfg.algorithm.entropy_coef = .002
    cfg.algorithm.learning_rate = 3e-4
    cfg.clip_actions = 1.
    cfg.save_interval = 100
    return cfg
