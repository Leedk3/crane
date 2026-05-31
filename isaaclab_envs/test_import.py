"""Quick import test for CRANE Isaac Lab envs — run via:
  ./isaaclab.sh -p /root/crane/isaaclab_envs/test_import.py
"""
import isaacsim
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import sys
sys.path.insert(0, "/root/crane")

_log = open("/tmp/crane_import_result.txt", "w")

def out(msg):
    _log.write(msg + "\n")
    _log.flush()

try:
    import isaaclab_envs
    out("[OK] isaaclab_envs imported")
except Exception as e:
    out(f"[FAIL] isaaclab_envs import: {e}")
    app.close()
    exit(1)

import gymnasium as gym
crane_envs = sorted(k for k in gym.envs.registry.keys() if "CRANE" in k)
out(f"[OK] Registered {len(crane_envs)} CRANE envs:")
for e in crane_envs:
    out(f"     {e}")

for name, cls_path in [
    ("SpotArmPushEnvCfg", "isaaclab_envs.push.push_env_cfg"),
    ("SpotArmPickPlaceEnvCfg", "isaaclab_envs.pick_place.pick_place_env_cfg"),
    ("SpotArmCoopPushEnvCfg", "isaaclab_envs.coop_push.coop_push_env_cfg"),
]:
    try:
        import importlib
        mod = importlib.import_module(cls_path)
        cls = getattr(mod, name)
        cfg = cls()
        out(f"[OK] {name}: num_envs={cfg.scene.num_envs}, dt={cfg.sim.dt}")
    except Exception as e:
        import traceback
        out(f"[FAIL] {name}: {e}")
        out(traceback.format_exc())

app.close()
out("[DONE]")
