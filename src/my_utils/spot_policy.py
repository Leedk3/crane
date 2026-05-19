"""Spot policy helpers for Codex CRANE validation.

This module wraps Isaac Sim's learned SpotFlatTerrainPolicy with a small
waypoint controller. The policy still owns the articulated Spot gait; this code
only converts world-frame targets into base velocity commands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from isaacsim.core.utils.rotations import quat_to_rot_matrix


@dataclass
class TargetResult:
    reached: bool
    distance: float
    command: np.ndarray


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def yaw_from_quat(quat) -> float:
    rot = quat_to_rot_matrix(quat)
    return math.atan2(rot[1, 0], rot[0, 0])


class SpotPolicyWaypointController:
    """Convert waypoint targets into SpotFlatTerrainPolicy commands."""

    def __init__(
        self,
        policy,
        name: str,
        max_vx: float = 0.55,
        max_vy: float = 0.0,
        max_wz: float = 0.8,
        stop_distance: float = 0.28,
    ):
        self.policy = policy
        self.name = name
        self.max_vx = max_vx
        self.max_vy = max_vy
        self.max_wz = max_wz
        self.stop_distance = stop_distance
        self.command = np.zeros(3, dtype=np.float32)

    def initialize(self):
        self.policy.initialize()

    def pose(self):
        return self.policy.robot.get_world_pose()

    def position(self) -> np.ndarray:
        return np.asarray(self.pose()[0], dtype=np.float64)

    def set_command(self, command) -> np.ndarray:
        self.command = np.asarray(command, dtype=np.float32)
        return self.command

    def stop(self) -> np.ndarray:
        return self.set_command(np.zeros(3, dtype=np.float32))

    def reset_pose(self, position, orientation=None):
        if orientation is None:
            orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.policy.robot.set_world_pose(
            position=np.asarray(position, dtype=np.float64),
            orientation=np.asarray(orientation, dtype=np.float64),
        )
        self.policy.robot.set_linear_velocity(np.zeros(3, dtype=np.float64))
        self.policy.robot.set_angular_velocity(np.zeros(3, dtype=np.float64))
        self.stop()

    def command_to(self, target_xy, stop_distance: float | None = None) -> TargetResult:
        stop_distance = self.stop_distance if stop_distance is None else stop_distance
        pos, quat = self.pose()
        pos = np.asarray(pos, dtype=np.float64)
        target = np.asarray([target_xy[0], target_xy[1], pos[2]], dtype=np.float64)
        delta_w = target - pos
        delta_w[2] = 0.0
        dist = float(np.linalg.norm(delta_w[:2]))
        if dist <= stop_distance:
            return TargetResult(True, dist, self.stop())

        rot = quat_to_rot_matrix(quat)
        delta_b = rot.T @ delta_w
        yaw_error = math.atan2(float(delta_b[1]), float(delta_b[0]))

        # Blend rotation and forward motion so Spot approaches smoothly:
        # - allow forward motion whenever yaw error < 0.5 rad (~28°)
        # - speed scales with distance so Spot decelerates near the goal
        # - yaw gain increased to 2.0 for faster heading corrections
        align = max(0.0, math.cos(yaw_error))   # 1 when aligned, 0 when perpendicular
        vx = clamp(align * min(dist * 0.6, self.max_vx), 0.0, self.max_vx)
        if abs(yaw_error) > 0.5:
            vx = 0.0   # pure rotate when very misaligned
        vy = 0.0
        wz = clamp(2.0 * yaw_error, -self.max_wz, self.max_wz)
        return TargetResult(False, dist, self.set_command([vx, vy, wz]))

    def command_heading(self, target_yaw: float, threshold: float = 0.16) -> TargetResult:
        _pos, quat = self.pose()
        cur_yaw = yaw_from_quat(quat)
        err = math.atan2(math.sin(target_yaw - cur_yaw), math.cos(target_yaw - cur_yaw))
        if abs(err) <= threshold:
            return TargetResult(True, abs(err), self.stop())
        wz = clamp(1.25 * err, -self.max_wz, self.max_wz)
        return TargetResult(False, abs(err), self.set_command([0.0, 0.0, wz]))

    def set_world_velocity(self, velocity_xy, yaw_gain: float = 0.8) -> np.ndarray:
        """Command a conservative world-frame push velocity.

        The Spot policy expects body-frame [vx, vy, wz]. This helper projects a
        desired world-frame planar velocity into the robot frame and adds a
        small yaw correction toward the velocity direction.
        """
        _pos, quat = self.pose()
        vel_w = np.asarray([velocity_xy[0], velocity_xy[1], 0.0], dtype=np.float64)
        speed = float(np.linalg.norm(vel_w[:2]))
        if speed < 1e-6:
            return self.stop()
        rot = quat_to_rot_matrix(quat)
        vel_b = rot.T @ vel_w
        target_yaw = math.atan2(float(vel_w[1]), float(vel_w[0]))
        cur_yaw = yaw_from_quat(quat)
        yaw_err = math.atan2(math.sin(target_yaw - cur_yaw), math.cos(target_yaw - cur_yaw))
        vx = clamp(float(vel_b[0]), -0.05, self.max_vx)
        vy = clamp(float(vel_b[1]), -self.max_vy, self.max_vy)
        wz = clamp(yaw_gain * yaw_err, -self.max_wz, self.max_wz)
        return self.set_command([vx, vy, wz])

    def forward(self, dt: float):
        self.policy.forward(dt, self.command)
