"""CRANE Isaac Lab training entry point (RSL-RL PPO).

Usage (run from IsaacLab root or any directory with isaaclab on the PYTHONPATH):

  # Push task — 4096 envs on GPU
  ./isaaclab.sh -p /home/leedk/crane/isaaclab_envs/train.py \
      --task Isaac-CRANE-SpotArm-Push-v0 --num_envs 4096 --headless

  # Pick and Place
  ./isaaclab.sh -p /home/leedk/crane/isaaclab_envs/train.py \
      --task Isaac-CRANE-SpotArm-PickPlace-v0 --num_envs 2048 --headless

  # Cooperative Push
  ./isaaclab.sh -p /home/leedk/crane/isaaclab_envs/train.py \
      --task Isaac-CRANE-SpotArm-CoopPush-v0 --num_envs 2048 --headless

  # Play a trained policy
  ./isaaclab.sh -p /home/leedk/crane/isaaclab_envs/train.py \
      --task Isaac-CRANE-SpotArm-Push-Play-v0 --num_envs 16 \
      --checkpoint logs/rsl_rl/crane_spot_push/<run>/model_<iter>.pt

Logs are saved to: logs/rsl_rl/<experiment_name>/
"""

import argparse
import sys
import os

# ---- must launch Isaac Sim BEFORE any omni/isaacsim imports ----
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train CRANE Spot+Arm RL tasks.")
parser.add_argument("--task", type=str, required=True, help="Gym task ID.")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint to resume from.")
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_length", type=int, default=300)
parser.add_argument("--video_interval", type=int, default=2000)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- post-launch imports ----
import logging
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
import importlib.metadata as metadata
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

# register CRANE envs (package installed via: ./isaaclab.sh -p -m pip install -e /root/crane)
import sys as _sys
_sys.path.insert(0, "/root/crane")
import isaaclab_envs  # noqa: F401 — triggers gym.register() for all CRANE tasks

RSL_RL_VERSION = metadata.version("rsl-rl-lib")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    env_cfg: ManagerBasedRLEnvCfg = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"]
    agent_cfg_entry = gym.spec(args_cli.task).kwargs["rsl_rl_cfg_entry_point"]

    # load configs from entry points
    import importlib
    module_path, cls_name = env_cfg.rsplit(":", 1)
    env_module = importlib.import_module(module_path)
    EnvCfg = getattr(env_module, cls_name)
    env_cfg_obj = EnvCfg()

    module_path2, cls_name2 = agent_cfg_entry.rsplit(":", 1)
    agent_module = importlib.import_module(module_path2)
    AgentCfg = getattr(agent_module, cls_name2)
    agent_cfg = AgentCfg()

    # CLI overrides
    if args_cli.num_envs is not None:
        env_cfg_obj.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
        env_cfg_obj.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    env_cfg_obj.sim.device = args_cli.device if args_cli.device else "cuda:0"

    # logging
    log_root = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    os.makedirs(log_root, exist_ok=True)
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    print(f"[CRANE] Logging to: {log_dir}")

    # normalize config across rsl-rl versions
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, RSL_RL_VERSION)

    # build env
    env = gym.make(args_cli.task, cfg=env_cfg_obj, render_mode="rgb_array" if args_cli.video else None)
    env = RslRlVecEnvWrapper(env)

    # runner
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=env_cfg_obj.sim.device)
    dump_yaml(os.path.join(log_dir, "env_cfg.yaml"), env_cfg_obj)
    dump_yaml(os.path.join(log_dir, "agent_cfg.yaml"), agent_cfg)

    if args_cli.checkpoint:
        print(f"[CRANE] Resuming from checkpoint: {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
