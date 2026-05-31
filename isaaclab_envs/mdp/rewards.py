"""Custom reward functions for CRANE Spot+Arm tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_to_target_distance(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    std: float = 0.3,
) -> torch.Tensor:
    """Gaussian reward for box being close to target (peaks at 0 distance)."""
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(obj.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1)
    return torch.exp(-dist / std)


def object_moving_toward_target(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
) -> torch.Tensor:
    """Positive reward when box velocity is aligned with box→target direction."""
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    to_target = target.data.root_pos_w[:, :2] - obj.data.root_pos_w[:, :2]
    to_target_unit = torch.nn.functional.normalize(to_target, dim=-1)
    vel_xy = obj.data.root_lin_vel_w[:, :2]
    return torch.clamp((vel_xy * to_target_unit).sum(dim=-1), min=0.0)


def robot_behind_object(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    std: float = 0.5,
) -> torch.Tensor:
    """Reward for robot being positioned behind the box (opposite side from target)."""
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    # ideal robot pos = obj_pos + unit_vector(obj→target) * -push_offset
    to_target = target.data.root_pos_w[:, :2] - obj.data.root_pos_w[:, :2]
    push_offset = 0.6  # robot body radius + box radius
    to_target_unit = torch.nn.functional.normalize(to_target + 1e-8, dim=-1)
    ideal_pos = obj.data.root_pos_w[:, :2] - to_target_unit * push_offset
    robot_pos = robot.data.root_pos_w[:, :2]
    dist = torch.norm(robot_pos - ideal_pos, dim=-1)
    return torch.exp(-dist / std)


def object_lifted(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_height: float = 0.1,
) -> torch.Tensor:
    """Binary reward when object is lifted above min_height."""
    obj: RigidObject = env.scene[object_cfg.name]
    return (obj.data.root_pos_w[:, 2] > min_height).float()


def object_placed_at_target(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    threshold: float = 0.15,
) -> torch.Tensor:
    """Sparse reward when box is placed within threshold of target (on ground)."""
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist_xy = torch.norm(obj.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1)
    on_ground = obj.data.root_pos_w[:, 2] < 0.15
    return ((dist_xy < threshold) & on_ground).float()


def feet_air_time_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    mode_time: float = 0.3,
    velocity_threshold: float = 0.5,
) -> torch.Tensor:
    """Reward regular foot air time for walking gaits — no velocity command required.

    Rewards each foot that has been in air or contact for less than mode_time, encouraging
    alternating gait. Active only when body speed exceeds velocity_threshold.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene["robot"]
    current_air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    current_contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    t_max = torch.max(current_air_time, current_contact_time)
    t_min = torch.clip(t_max, max=mode_time)
    reward = torch.sum(torch.where(t_max < mode_time, t_min, torch.zeros_like(t_min)), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    return torch.where(body_vel > velocity_threshold, reward, torch.zeros_like(reward))


def gait_trot_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    std: float = 0.1,
    max_err: float = 0.2,
    velocity_threshold: float = 0.5,
    synced_feet_pair_names: tuple = (("fl_lleg", "hr_lleg"), ("fr_lleg", "hl_lleg")),
) -> torch.Tensor:
    """Reward trotting gait using body velocity instead of velocity commands.

    Enforces diagonal foot pair synchronization when body speed > velocity_threshold.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene["robot"]

    def _sync(f0: int, f1: int) -> torch.Tensor:
        air = contact_sensor.data.current_air_time
        ct = contact_sensor.data.current_contact_time
        se_air = torch.clip(torch.square(air[:, f0] - air[:, f1]), max=max_err**2)
        se_ct = torch.clip(torch.square(ct[:, f0] - ct[:, f1]), max=max_err**2)
        return torch.exp(-(se_air + se_ct) / std)

    def _async(f0: int, f1: int) -> torch.Tensor:
        air = contact_sensor.data.current_air_time
        ct = contact_sensor.data.current_contact_time
        se0 = torch.clip(torch.square(air[:, f0] - ct[:, f1]), max=max_err**2)
        se1 = torch.clip(torch.square(ct[:, f0] - air[:, f1]), max=max_err**2)
        return torch.exp(-(se0 + se1) / std)

    pair0_ids = contact_sensor.find_bodies(synced_feet_pair_names[0])[0]
    pair1_ids = contact_sensor.find_bodies(synced_feet_pair_names[1])[0]

    sync_r = _sync(pair0_ids[0], pair0_ids[1]) * _sync(pair1_ids[0], pair1_ids[1])
    async_r = (
        _async(pair0_ids[0], pair1_ids[0])
        * _async(pair0_ids[1], pair1_ids[1])
        * _async(pair0_ids[0], pair1_ids[1])
        * _async(pair1_ids[0], pair0_ids[1])
    )
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    return torch.where(body_vel > velocity_threshold, sync_r * async_r, torch.zeros_like(body_vel))


def coop_object_to_target_distance(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    std: float = 0.4,
) -> torch.Tensor:
    """Shared reward for two-robot coop push (same formula, available to both)."""
    return object_to_target_distance(env, object_cfg, target_cfg, std)


def both_robots_in_position(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    partner_cfg: SceneEntityCfg = SceneEntityCfg("partner"),
    proximity: float = 1.5,
) -> torch.Tensor:
    """Binary reward when both robots are close to the object simultaneously.

    Encourages the ego robot to wait at the approach position until the
    partner has also arrived before committing to the push.
    """
    obj_pos = env.scene[object_cfg.name].data.root_pos_w[:, :2]
    rob_pos = env.scene[robot_cfg.name].data.root_pos_w[:, :2]
    par_pos = env.scene[partner_cfg.name].data.root_pos_w[:, :2]
    d_rob = torch.linalg.norm(rob_pos - obj_pos, dim=1)
    d_par = torch.linalg.norm(par_pos - obj_pos, dim=1)
    return ((d_rob < proximity) & (d_par < proximity)).float()


def synchronized_box_push(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    partner_cfg: SceneEntityCfg = SceneEntityCfg("partner"),
    proximity: float = 1.5,
) -> torch.Tensor:
    """Box movement toward target reward, only when both robots are engaged.

    Gates the box-velocity reward behind a proximity check for both agents
    so the policy never gains signal from solo pushing — forcing cooperation.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    partner: Articulation = env.scene[partner_cfg.name]

    obj_pos = obj.data.root_pos_w[:, :2]
    d_rob = torch.linalg.norm(robot.data.root_pos_w[:, :2] - obj_pos, dim=1)
    d_par = torch.linalg.norm(partner.data.root_pos_w[:, :2] - obj_pos, dim=1)
    both_near = (d_rob < proximity) & (d_par < proximity)

    to_target = target.data.root_pos_w[:, :2] - obj_pos
    to_target_unit = torch.nn.functional.normalize(to_target + 1e-8, dim=-1)
    vel_reward = torch.clamp((obj.data.root_lin_vel_w[:, :2] * to_target_unit).sum(dim=-1), min=0.0)
    return torch.where(both_near, vel_reward, torch.zeros_like(vel_reward))


def partner_behind_object(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("partner"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    std: float = 0.5,
) -> torch.Tensor:
    """Reward for the partner robot being behind the box from its push side."""
    return robot_behind_object(env, robot_cfg, object_cfg, target_cfg, std)
