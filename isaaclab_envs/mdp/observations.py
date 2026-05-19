"""Custom observation functions for CRANE Spot+Arm tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Position of the object relative to the robot root frame (3-dim)."""
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    obj_pos_w = obj.data.root_pos_w
    robot_pos_w = robot.data.root_pos_w
    robot_quat_w = robot.data.root_quat_w  # (w, x, y, z)
    rel = obj_pos_w - robot_pos_w
    # rotate into robot frame
    from isaaclab.utils.math import quat_rotate_inverse
    return quat_rotate_inverse(robot_quat_w, rel)


def target_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
) -> torch.Tensor:
    """Position of the target marker relative to the robot root frame (3-dim)."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    target_pos_w = target.data.root_pos_w
    robot_pos_w = robot.data.root_pos_w
    robot_quat_w = robot.data.root_quat_w
    rel = target_pos_w - robot_pos_w
    from isaaclab.utils.math import quat_rotate_inverse
    return quat_rotate_inverse(robot_quat_w, rel)


def object_velocity_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Linear velocity of the object in the robot root frame (3-dim)."""
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    obj_vel_w = obj.data.root_lin_vel_w
    robot_quat_w = robot.data.root_quat_w
    from isaaclab.utils.math import quat_rotate_inverse
    return quat_rotate_inverse(robot_quat_w, obj_vel_w)


def partner_robot_state(
    env: ManagerBasedRLEnv,
    ego_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    partner_cfg: SceneEntityCfg = SceneEntityCfg("partner"),
) -> torch.Tensor:
    """Position and velocity of the partner robot relative to ego (6-dim)."""
    ego: Articulation = env.scene[ego_cfg.name]
    partner: Articulation = env.scene[partner_cfg.name]
    rel_pos = partner.data.root_pos_w - ego.data.root_pos_w
    rel_vel = partner.data.root_lin_vel_w - ego.data.root_lin_vel_w
    from isaaclab.utils.math import quat_rotate_inverse
    rel_pos_body = quat_rotate_inverse(ego.data.root_quat_w, rel_pos)
    rel_vel_body = quat_rotate_inverse(ego.data.root_quat_w, rel_vel)
    return torch.cat([rel_pos_body, rel_vel_body], dim=-1)
