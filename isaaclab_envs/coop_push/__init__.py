import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-CRANE-SpotArm-CoopPush-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.coop_push_env_cfg:SpotArmCoopPushEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotArmCoopPushPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-CRANE-SpotArm-CoopPush-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.coop_push_env_cfg:SpotArmCoopPushEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotArmCoopPushPPORunnerCfg",
    },
)
