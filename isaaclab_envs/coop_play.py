"""CRANE cooperative-push demo — two Spot robots + A* navigation.

Both robots share one trained policy.  At each step the CoopPushContext
feeds each robot's A* waypoint as its target_pos observation.  Both robot
and partner actions are produced from the same policy network and applied
in a single env.step call.

Usage:
    ./isaaclab.sh -p /root/crane/isaaclab_envs/coop_play.py \\
        --task Isaac-CRANE-SpotArm-CoopPush-Play-v0 \\
        --checkpoint logs/rsl_rl/crane_spot_coop_push/<run>/model_<iter>.pt \\
        --num_envs 1

Execution pipeline (per env step):
    A* plan  →  CoopPushContext  →  waypoint xy (robot + partner)
    →  obs injection (quat_rotate_inverse to robot frame)
    →  policy forward  →  action[:12] to robot, action[12:24] to partner
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play CRANE cooperative push policy.")
parser.add_argument("--task",       type=str,  required=True)
parser.add_argument("--checkpoint", type=str,  default=None)
parser.add_argument("--num_envs",   type=int,  default=1)
parser.add_argument("--num_steps",  type=int,  default=3000)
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
    """Extract static obstacle circles from the scene (skip box + markers)."""
    obstacles = []
    scene = env_unwrapped.scene
    for name, obj in scene._rigid_objects.items():
        if name in ("object", "target_marker"):
            continue
        pos = obj.data.root_pos_w[env_idx].cpu().numpy()
        obstacles.append((float(pos[0]), float(pos[1]), 0.2))
    return obstacles


def _inject_waypoint(
    obs: torch.Tensor,
    wp_xy,
    robot_pos_w: torch.Tensor,
    robot_quat_w: torch.Tensor,
    obs_target_slice: slice,
    device: str,
) -> torch.Tensor:
    """Overwrite the target_pos slice of an obs tensor with an A* waypoint.

    The coop obs layout (from coop_push_env_cfg.py) ends with:
      ... | object_pos(3) | object_vel(3) | target_pos(3) | partner_state(6)
          | partner_joint_pos(12) | partner_joint_vel(12)

    We only replace the target_pos portion at obs_target_slice.
    """
    import numpy as np
    from isaaclab.utils.math import quat_rotate_inverse

    wp_world = torch.tensor([wp_xy[0], wp_xy[1], 0.0],
                             dtype=torch.float32, device=device).unsqueeze(0)
    wp_robot = quat_rotate_inverse(robot_quat_w, wp_world - robot_pos_w)

    obs = obs.clone()
    obs[0, obs_target_slice] = wp_robot[0]
    return obs


def _build_coop_obs(
    raw_obs: torch.Tensor,
    wp_robot_xy,          # waypoint for ego robot
    wp_partner_xy,        # waypoint for partner robot (used if we rebuild partner obs)
    env_raw,
    device: str,
) -> torch.Tensor:
    """Replace target_pos in the combined coop obs with A* waypoints.

    Coop obs layout (dims):
      [base_lin_vel(3) | base_ang_vel(3) | projected_gravity(3) |
       joint_pos(12)   | joint_vel(12)   | actions(12)          |  = 45
       object_pos(3)   | object_vel(3)   | target_pos(3)        |  = 54
       partner_state(6)| partner_jpos(12)| partner_jvel(12)]       = 84

    target_pos lives at indices 51:54.
    """
    from isaaclab.utils.math import quat_rotate_inverse

    robot_pos_w  = env_raw.scene["robot"].data.root_pos_w[0:1].to(device)
    robot_quat_w = env_raw.scene["robot"].data.root_quat_w[0:1].to(device)

    # replace ego target_pos (indices 51:54)
    if wp_robot_xy is not None:
        wp_world = torch.tensor([wp_robot_xy[0], wp_robot_xy[1], 0.0],
                                 dtype=torch.float32, device=device).unsqueeze(0)
        wp_robot_frame = quat_rotate_inverse(robot_quat_w, wp_world - robot_pos_w)
        raw_obs = raw_obs.clone()
        raw_obs[0, 51:54] = wp_robot_frame[0]

    return raw_obs


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import numpy as np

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
        print(f"[coop_play] Loading checkpoint: {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint)
    else:
        print("[coop_play] No checkpoint — using random policy.")
    policy = runner.get_inference_policy(device=device)

    # ── task executor (one per env, replanned on episode reset) ───────────────
    executor = TaskExecutor(
        grid_resolution=0.25,
        robot_radius=0.55,
        approach_offset=0.9,
        waypoint_threshold=0.4,
        push_waypoint_threshold=0.3,
    )

    obs, _ = env.reset()
    env_raw = env.unwrapped
    ctx = None

    for step in range(args_cli.num_steps):
        robot_pos   = env_raw.scene["robot"].data.root_pos_w[0].cpu().numpy()
        partner_pos = env_raw.scene["partner"].data.root_pos_w[0].cpu().numpy()
        obj_pos     = env_raw.scene["object"].data.root_pos_w[0].cpu().numpy()
        tgt_pos     = env_raw.scene["target_marker"].data.root_pos_w[0].cpu().numpy()

        # ── replan on episode start or task completion ─────────────────────
        if ctx is None or ctx.is_done(robot_pos, partner_pos, obj_pos):
            obstacles = _get_obstacle_circles(env_raw, env_idx=0)
            ctx = executor.plan_coop_push(robot_pos, partner_pos, obj_pos, tgt_pos, obstacles)
            print(f"[step {step:4d}] coop replan  "
                  f"ap1={len(ctx.approach_waypoints1)}  "
                  f"ap2={len(ctx.approach_waypoints2)}  "
                  f"push={len(ctx.push_waypoints)} pts  "
                  f"obs={len(obstacles)}")

        # ── get per-robot waypoints ────────────────────────────────────────
        t1, t2 = ctx.get_targets(robot_pos, partner_pos, obj_pos)

        # ── inject robot waypoint into obs ────────────────────────────────
        obs = _build_coop_obs(obs, t1, t2, env_raw, device)

        # ── policy forward (24-dim: first 12 = robot, last 12 = partner) ──
        with torch.no_grad():
            action = policy(obs)

        obs, reward, terminated, truncated, info = env.step(action)

        if (terminated | truncated).any():
            ctx = None  # force replan next step

    env.close()
    print("[coop_play] Done.")


if __name__ == "__main__":
    main()
    simulation_app.close()
