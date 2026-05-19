"""Custom reward functions for CRANE Spot+Arm tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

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


def coop_object_to_target_distance(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    std: float = 0.4,
) -> torch.Tensor:
    """Shared reward for two-robot coop push (same formula, available to both)."""
    return object_to_target_distance(env, object_cfg, target_cfg, std)
