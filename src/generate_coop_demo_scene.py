"""
Generate the 'coop_demo' Isaac Sim USD scene for CRANE side-by-side cooperative push.

Layout (side-by-side, both robots at y = U+drift, box at y = 0):

  x = -X_OFF, y = U+drift  ← Forklift_0 (r1)  dirIsDown
  x = +X_OFF, y = U+drift  ← Forklift_1 (r2)  dirIsDown
  x = 0,      y = 0        ← IndustrialBox_0 (ExtraLarge, 200 kg, wide in X)
  x = 0,      y = −1·U     ← (dest: where box will be pushed to)

Both robots face −Y (down) and push the wide ExtraLarge box simultaneously.
A single robot cannot contact both sides, so cooperative action is required.

Goal marker:
  Goal_0 at (0, −U) — visual indicator of box destination

Output: assets/coop_demo.usd

Usage:
    /isaac-sim/python.sh src/generate_coop_demo_scene.py
"""

import os, math, sys
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

from isaacsim import SimulationApp

simulation_app = SimulationApp(launch_config={
    "renderer": "RayTracedLighting",
    "headless": True,
})

from isaacsim.core.utils import prims
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import save_stage, create_new_stage, get_current_stage
from isaacsim.core.api.objects.ground_plane import GroundPlane
from isaacsim.core.prims import SingleRigidPrim
from pxr import Gf, UsdPhysics, UsdLux

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from my_utils import config, assets_root_path
from my_utils.isaacsim_utils import UNIT_SIZE

U = UNIT_SIZE      # 1.7 m
X_OFF = 0.5 * U   # 0.85 m — lateral offset of each robot from centre

OUT_USD = os.path.join(assets_root_path, "coop_demo.usd")


def _setup_forklift_joints(stage, prim_path: str):
    p = stage.GetPrimAtPath(prim_path)

    back_wheel_swivel = p.GetChild("back_wheel_joints").GetChild("back_wheel_swivel")
    rev = UsdPhysics.RevoluteJoint.Get(stage, back_wheel_swivel.GetPrimPath())
    rev.GetLowerLimitAttr().Set(-90)
    rev.GetUpperLimitAttr().Set(90)

    lift_joint = p.GetChild("lift_joint")
    lift_api = UsdPhysics.DriveAPI.Get(lift_joint, "linear")
    lift_api.GetTargetPositionAttr().Set(1.0)
    lift_api.GetStiffnessAttr().Set(10000)

    for roller_name in ("front_right_roller", "back_right_roller",
                        "front_left_roller", "back_left_roller"):
        roller = p.GetChild("roller_joints").GetChild(roller_name)
        api = UsdPhysics.DriveAPI.Apply(roller, "angular")
        api.GetDampingAttr().Set(10000)
        api.GetStiffnessAttr().Set(100)


def main():
    create_new_stage()
    stage = get_current_stage()
    GroundPlane(prim_path="/World/GroundPlane", z_position=0, visible=True)

    # ── Lighting (required for RTX headless rendering) ────────────────────────
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.GetIntensityAttr().Set(1000.0)
    dome.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    distant = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    distant.GetIntensityAttr().Set(3000.0)
    distant.GetAngleAttr().Set(0.53)

    # ── IndustrialBox_0 (ExtraLarge, 200 kg) at (0, 0, 0) ────────────────────
    # Wider scale in X so both robots can contact from the sides simultaneously
    prims.create_prim(
        prim_path="/World/IndustrialBox_0",
        position=(0.0, 0.0, 0.0),
        orientation=euler_angles_to_quat([0, 0, 0]),
        scale=(0.08, 0.036, 0.036),
        usd_path=config["plastic_box"]["url"],
        semantic_label="IndustrialBox",
    )
    box_prim = SingleRigidPrim("/World/IndustrialBox_0",
                               name="IndustrialBox_0", mass=200.0)
    UsdPhysics.CollisionAPI.Apply(box_prim.prim)
    print(f"IndustrialBox_0 (ExtraLarge) at (0, 0, 0)  mass=200 kg  scale_x=0.08")

    # ── Goal_0: visual marker at box destination (0, -U) ─────────────────────
    prims.create_prim(
        prim_path="/World/Goal_0",
        position=(0.0, -U, 0.0),
        orientation=euler_angles_to_quat([0, 0, 0]),
        scale=(0.005, 0.005, 0.005),
        usd_path=config["goal"]["url"],
        semantic_label="Goal",
    )

    # ── Forklift_0 (r1): left side, x = -X_OFF, y = U+drift, dirIsDown ───────
    orient_down = euler_angles_to_quat([0, 0, math.pi / 2])
    drift_y     = 0.3 * U
    robot_y     = U + drift_y

    prims.create_prim(
        prim_path="/World/Forklift_0",
        position=(-X_OFF, robot_y, 0.0),
        orientation=orient_down,
        scale=(0.7, 0.7, 0.7),
        usd_path=config["forklift"]["url"],
        semantic_label="Forklift",
    )
    _setup_forklift_joints(stage, "/World/Forklift_0")
    print(f"Forklift_0 (r1) at ({-X_OFF:.3f}, {robot_y:.3f}, 0)  dirIsDown  [LEFT side]")

    # ── Forklift_1 (r2): right side, x = +X_OFF, y = U+drift, dirIsDown ──────
    prims.create_prim(
        prim_path="/World/Forklift_1",
        position=(+X_OFF, robot_y, 0.0),
        orientation=orient_down,
        scale=(0.7, 0.7, 0.7),
        usd_path=config["forklift"]["url"],
        semantic_label="Forklift",
    )
    _setup_forklift_joints(stage, "/World/Forklift_1")
    print(f"Forklift_1 (r2) at (+{X_OFF:.3f}, {robot_y:.3f}, 0)  dirIsDown  [RIGHT side]")

    print(f"\nSide-by-side layout: X_OFF={X_OFF:.3f}m, robot_y={robot_y:.3f}m")
    print(f"Box destination: (0, {-U:.3f}, 0)")
    print(f"\nSaving USD: {OUT_USD}")
    save_stage(OUT_USD)
    print("Done.")
    simulation_app.close()


if __name__ == "__main__":
    main()
