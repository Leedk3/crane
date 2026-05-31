"""CRANE execution demo — trained RL policy + A* waypoint navigation.

Loads a trained push policy checkpoint and drives the environment using
the TaskExecutor: A* plans an obstacle-aware path, WaypointManager feeds
next_waypoint as target_pos to the policy at each step.

Usage:
    ./isaaclab.sh -p /root/crane/isaaclab_envs/play.py \\
        --task Isaac-CRANE-SpotArm-Push-v0 \\
        --checkpoint logs/rsl_rl/crane_spot_push/<run>/model_<iter>.pt \\
        --num_envs 1

Key difference from plain policy rollout:
  - target_pos in obs is replaced by next A* waypoint (not the raw goal)
  - Obstacles from the scene are fed to A* at episode reset
  - WaypointManager advances the target as the box moves along the path
"""

from __future__ import annotations

import argparse
import sys
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play CRANE RL policy with A* navigation.")
parser.add_argument("--task",       type=str,  required=True)
parser.add_argument("--checkpoint", type=str,  default=None)
parser.add_argument("--num_envs",   type=int,  default=1)
parser.add_argument("--num_steps",  type=int,  default=2000)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── post-launch imports ────────────────────────────────────────────────────────
import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

import sys as _sys
_sys.path.insert(0, "/root/crane")
import isaaclab_envs  # noqa: F401

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
import importlib, importlib.metadata as metadata

from isaaclab_envs.execution import TaskExecutor

RSL_RL_VERSION = metadata.version("rsl-rl-lib")

torch.backends.cuda.matmul.allow_tf32 = True


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_obstacle_circles(env_unwrapped, env_idx: int = 0):
    """Extract obstacle circles (cx, cy, radius) from the Isaac Lab scene.

    For the push task the only moving object is the target box (which we're
    pushing) — we treat all OTHER rigid objects as static obstacles.
    Returns a list of (cx, cy, radius) tuples.
    """
    obstacles = []
    scene = env_unwrapped.scene
    # Collect rigid objects that are NOT the push target
    for name, obj in scene._rigid_objects.items():
        if name in ("object", "target_marker"):
            continue  # skip the box we're pushing and the goal marker
        pos = obj.data.root_pos_w[env_idx].cpu().numpy()
        obstacles.append((float(pos[0]), float(pos[1]), 0.2))  # 0.2m radius estimate
    return obstacles


def _build_obs_with_waypoint(
    raw_obs: torch.Tensor,
    waypoint_xy: "np.ndarray",
    robot_pos_w: torch.Tensor,
    robot_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Replace the last 2 elements of obs (target_pos xy) with the A* waypoint.

    The push policy obs layout (from push_env_cfg.py):
      [base_lin_vel(3) | base_ang_vel(3) | projected_gravity(3) |
       joint_pos(12) | joint_vel(12) | last_action(12) |
       object_pos(3) | object_vel(3) | target_pos(3)]
    Total = 54.  target_pos is obs[-3:].

    We overwrite target_pos xy with the next A* waypoint projected into the
    robot root frame (same convention as crane_mdp.target_position_in_robot_root_frame).
    """
    import numpy as np
    from isaaclab.utils.math import quat_rotate_inverse

    wp_world = torch.tensor([waypoint_xy[0], waypoint_xy[1], 0.0],
                             dtype=torch.float32, device=device).unsqueeze(0)
    # transform to robot frame
    wp_robot = quat_rotate_inverse(robot_quat_w, wp_world - robot_pos_w)

    obs = raw_obs.clone()
    obs[0, -3] = wp_robot[0, 0]
    obs[0, -2] = wp_robot[0, 1]
    obs[0, -1] = wp_robot[0, 2]
    return obs


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import numpy as np

    # ── build env ──────────────────────────────────────────────────────────────
    env_spec   = gym.spec(args_cli.task)
    env_ep_str = env_spec.kwargs["env_cfg_entry_point"]
    agent_str  = env_spec.kwargs["rsl_rl_cfg_entry_point"]

    mod, cls = env_ep_str.rsplit(":", 1)
    EnvCfg = getattr(importlib.import_module(mod), cls)
    env_cfg = EnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs

    mod2, cls2 = agent_str.rsplit(":", 1)
    AgentCfg = getattr(importlib.import_module(mod2), cls2)
    agent_cfg = AgentCfg()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, RSL_RL_VERSION)

    device = args_cli.device if args_cli.device else "cuda:0"
    env_cfg.sim.device = device

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # ── load policy ────────────────────────────────────────────────────────────
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    if args_cli.checkpoint:
        print(f"[play] Loading checkpoint: {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint)
    else:
        print("[play] No checkpoint provided — using random policy.")

    policy = runner.get_inference_policy(device=device)

    # ── task executor ──────────────────────────────────────────────────────────
    executor = TaskExecutor(
        grid_resolution=0.25,
        robot_radius=0.55,
        approach_offset=0.9,
        waypoint_threshold=0.4,
        push_waypoint_threshold=0.3,
    )

    # ── rollout ────────────────────────────────────────────────────────────────
    obs, _ = env.reset()
    env_raw = env.unwrapped

    use_astar = True
    ctx = None

    for step in range(args_cli.num_steps):
        # ── (re)build execution context at episode start ───────────────────────
        robot_pos  = env_raw.scene["robot"].data.root_pos_w[0].cpu().numpy()
        robot_quat = env_raw.scene["robot"].data.root_quat_w[0].cpu().unsqueeze(0)
        obj_pos    = env_raw.scene["object"].data.root_pos_w[0].cpu().numpy()
        tgt_pos    = env_raw.scene["target_marker"].data.root_pos_w[0].cpu().numpy()

        if use_astar and (ctx is None or ctx.is_done(robot_pos, obj_pos)):
            obstacles = _get_obstacle_circles(env_raw, env_idx=0)
            ctx = executor.plan_push(robot_pos, obj_pos, tgt_pos, obstacles)
            print(f"[step {step:4d}] new plan  "
                  f"approach={len(ctx.approach_waypoints)} pts  "
                  f"push={len(ctx.push_waypoints)} pts  "
                  f"obstacles={len(obstacles)}")

        # ── replace target_pos in obs with A* waypoint ────────────────────────
        if use_astar and ctx is not None:
            wp_xy = ctx.get_target(robot_pos, obj_pos)
            if wp_xy is not None:
                robot_pos_t  = env_raw.scene["robot"].data.root_pos_w[0:1].to(device)
                robot_quat_t = env_raw.scene["robot"].data.root_quat_w[0:1].to(device)
                obs = _build_obs_with_waypoint(obs, wp_xy, robot_pos_t, robot_quat_t, device)

        # ── policy step ───────────────────────────────────────────────────────
        with torch.no_grad():
            action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        done = (terminated | truncated).any()
        if done:
            ctx = None  # force re-plan on next step

    env.close()
    print("[play] Done.")


if __name__ == "__main__":
    main()
    simulation_app.close()
