"""Train TQC (Truncated Quantile Critics) agent for CRANE Isaac Lab tasks.

Usage:
    ./isaaclab.sh -p /root/crane/isaaclab_envs/train_tqc.py \
        --task Isaac-CRANE-SpotArm-Push-v0 \
        --num_envs 128 --headless --device cuda:0
"""
from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train TQC agent for CRANE tasks.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--total_timesteps", type=int, default=50_000_000)
parser.add_argument("--checkpoint", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)  # adds --device, --headless, etc.
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ───────────────────────────────────────────────
import os
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from isaaclab_rl.sb3 import Sb3VecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab.utils.dict import print_dict

# load CRANE env registrations
sys.path.insert(0, "/root/crane")
import isaaclab_envs  # noqa: F401

# import task-specific env cfg classes
from isaaclab_envs.push.push_env_cfg import SpotArmPushEnvCfg_TQC
from isaaclab_envs.coop_push.coop_push_env_cfg import SpotArmCoopPushEnvCfg

# TQC uses soft-termination variants: hard robot_fall/tipped removed to avoid
# ep_len=1 from physics init artifacts that poison the replay buffer.
TASK_CFG_MAP = {
    "Isaac-CRANE-SpotArm-Push-v0": SpotArmPushEnvCfg_TQC,
    "Isaac-CRANE-SpotArm-CoopPush-v0": SpotArmCoopPushEnvCfg,
}


def main():
    device = args_cli.device if hasattr(args_cli, "device") and args_cli.device else "cuda:0"
    log_dir = os.path.join(
        "/root/crane/logs/tqc",
        args_cli.task.replace(":", "_").replace("-", "_"),
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    )
    os.makedirs(log_dir, exist_ok=True)
    print(f"[TQC] Logging to {log_dir}")

    # ── environment ─────────────────────────────────────────────────────────
    EnvCfgClass = TASK_CFG_MAP.get(args_cli.task, SpotArmPushEnvCfg_TQC)
    env_cfg = EnvCfgClass()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = device

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = Sb3VecEnvWrapper(env)
    env = VecNormalize(
        env,
        training=True,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
        clip_reward=np.inf,
    )

    # ── TQC agent ────────────────────────────────────────────────────────────
    policy_kwargs = dict(
        net_arch=[512, 256, 128],
        n_quantiles=25,
        n_critics=2,
    )
    if args_cli.checkpoint is not None:
        print(f"[TQC] Resuming from {args_cli.checkpoint}")
        model = TQC.load(args_cli.checkpoint, env=env, device=device)
        model.learning_starts = 0  # skip warm-up when resuming
    else:
        model = TQC(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            buffer_size=500_000,
            batch_size=2048,
            # v5: fixed ent_coef prevents entropy collapse to ~0 (v4 failure at 43.6M steps)
            # "auto" decayed to 0.000186 once robot found standing local min → no recovery
            ent_coef=0.01,
            tau=0.005,
            gamma=0.99,
            train_freq=8,
            # v5: reduced from 8 → less over-optimization per batch, slower critic overfit
            gradient_steps=4,
            # v5: reduced from 2 → less pessimistic, preserves value diversity
            top_quantiles_to_drop_per_net=1,
            # Sb3VecEnvWrapper maps unbounded Isaac Lab action space to Box(-100,100).
            # learning_starts>0 uses action_space.sample()=Uniform(-100,100) → ±20 rad
            # joint displacement → robot dies in 1 step.  Set to 1 so TQC uses its
            # tanh-squashed policy (≈ near-zero actions → default joint pose) from step 1.
            learning_starts=1,
            policy_kwargs=policy_kwargs,
            tensorboard_log=log_dir,
            device=device,
        )

    # ── callbacks ────────────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=log_dir,
        name_prefix="tqc_model",
        verbose=1,
    )

    print(f"[TQC] Starting training: {args_cli.total_timesteps:,} timesteps, {args_cli.num_envs} envs")

    try:
        model.learn(
            total_timesteps=args_cli.total_timesteps,
            callback=checkpoint_cb,
            progress_bar=True,
            log_interval=1,
            reset_num_timesteps=args_cli.checkpoint is None,
        )
    except KeyboardInterrupt:
        print("[TQC] Training interrupted.")

    model.save(os.path.join(log_dir, "tqc_final"))
    env.save(os.path.join(log_dir, "vecnormalize.pkl"))
    print(f"[TQC] Saved model to {log_dir}/tqc_final.zip")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
