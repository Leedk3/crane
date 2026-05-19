"""Custom termination functions for CRANE Spot+Arm tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_too_far_from_target(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    max_dist: float = 5.0,
) -> torch.Tensor:
    """Terminate if box drifts impossibly far from target (prevents runaway episodes)."""
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(obj.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1)
    return dist > max_dist


def object_placed_successfully(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target_marker"),
    threshold: float = 0.15,
) -> torch.Tensor:
    """Terminate with success when box is placed at target on the ground."""
    obj: RigidObject = env.scene[object_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist_xy = torch.norm(obj.data.root_pos_w[:, :2] - target.data.root_pos_w[:, :2], dim=-1)
    on_ground = obj.data.root_pos_w[:, 2] < 0.15
    return (dist_xy < threshold) & on_ground
