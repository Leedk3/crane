import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-CRANE-SpotArm-PickPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pick_place_env_cfg:SpotArmPickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotArmPickPlacePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-CRANE-SpotArm-PickPlace-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pick_place_env_cfg:SpotArmPickPlaceEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SpotArmPickPlacePPORunnerCfg",
    },
)
