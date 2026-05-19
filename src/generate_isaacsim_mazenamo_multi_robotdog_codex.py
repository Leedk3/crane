"""Generate a CRANE Isaac Sim scene with two robot dogs.

This Codex-only generator keeps the successful CRANE/PDDL problem setup intact
and changes only the Isaac Sim robot embodiment:

  - Spot_0 / Spot_1 or ANYmal_0 / ANYmal_1 replace Forklift_0 / Forklift_1
  - obstacles, goals, walls, masses, and PDDL-derived grid layout stay aligned
    with generate_isaacsim_mazenamo_multi_from_gridmap.py

The companion executor solve_isaacsim_mazenamo_multi_crane_codex.py aliases the
robot-dog prims back to r1/r2 for PDDL conversion, so the symbolic CRANE layer
is unchanged.

Usage:
    /isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_robotdog_codex.py \
        --size 12 --problem_idx 0 --mode hard --robot spot
"""

import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import argparse
import math
import pickle
import re

import numpy as np

from isaacsim import SimulationApp
from my_utils import WAREHOUSE_SIZE, assets_root_path, config

simulation_app = SimulationApp(launch_config=config["launch_config"])

from isaacsim.core.api.objects.ground_plane import GroundPlane
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils import prims
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import create_new_stage, get_current_stage, save_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdPhysics

from my_utils.isaacsim_utils import UNIT_SIZE


EMPTY = 0
WALL = 1
HEAVY = 2
LIGHT = 3
ROBOT1 = 4
GOAL1 = 5
EXTRA_HEAVY = 6
ROBOT2 = 7
GOAL2 = 8


def _parse_pddl_to_grid(pddl_path: str):
    content = open(pddl_path).read()

    pos_indices = [int(m) for m in re.findall(r"p(\d+)\s*-\s*pos", content)]
    if not pos_indices:
        raise ValueError(f"No position objects found in {pddl_path}")
    size = int(math.isqrt(max(pos_indices) + 1))
    assert size * size == max(pos_indices) + 1, "Non-square grid"

    grid = np.ones((size, size), dtype=int) * WALL
    init_start = content.find("(:init")
    goal_start = content.find("(:goal")
    init_str = content[init_start:goal_start] if goal_start > init_start else content[init_start:]
    goal_str = content[goal_start:] if goal_start != -1 else ""

    for m in re.findall(r"\(posEmpty p(\d+)\)", init_str):
        idx = int(m)
        grid[idx // size][idx % size] = EMPTY

    obj_type = {}
    for m in re.findall(r"\(isHeavy\s+([A-Za-z0-9_]+)\)", init_str):
        obj_type[m] = HEAVY
    for m in re.findall(r"\(isLight\s+([A-Za-z0-9_]+)\)", init_str):
        obj_type[m] = LIGHT
    for m in re.findall(r"\(isExtraHeavy\s+([A-Za-z0-9_]+)\)", init_str):
        obj_type[m] = EXTRA_HEAVY

    for name, pos_str in re.findall(r"\(oAt\s+([A-Za-z0-9_]+)\s+p(\d+)\)", init_str):
        idx = int(pos_str)
        grid[idx // size][idx % size] = obj_type.get(name, HEAVY)

    r1_idx = int(re.search(r"\(rAt r1 p(\d+)\)", init_str).group(1))
    r2_idx = int(re.search(r"\(rAt r2 p(\d+)\)", init_str).group(1))
    r1_pos = (r1_idx // size, r1_idx % size)
    r2_pos = (r2_idx // size, r2_idx % size)
    grid[r1_pos[0]][r1_pos[1]] = ROBOT1
    grid[r2_pos[0]][r2_pos[1]] = ROBOT2

    r1_dir_m = re.search(r"\((dirIs\w+)\s+r1\)", init_str)
    r2_dir_m = re.search(r"\((dirIs\w+)\s+r2\)", init_str)
    r1_dir = r1_dir_m.group(1) if r1_dir_m else "dirIsDown"
    r2_dir = r2_dir_m.group(1) if r2_dir_m else "dirIsDown"

    goal1_pos = goal2_pos = None
    for robot, pos_str in re.findall(r"\(rAt\s+(r[12])\s+p(\d+)\)", goal_str):
        idx = int(pos_str)
        row, col = idx // size, idx % size
        if robot == "r1":
            goal1_pos = (row, col)
            grid[row][col] = GOAL1
        else:
            goal2_pos = (row, col)
            grid[row][col] = GOAL2

    return grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos, size


def _load_pkl_grid(pkl_path: str):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    grid = d["grid"]
    goal1_pos = tuple(int(x) for x in np.argwhere(grid == GOAL1)[0])
    goal2_pos = tuple(int(x) for x in np.argwhere(grid == GOAL2)[0])
    return (
        grid,
        tuple(int(x) for x in d["r1_pos"]),
        d["r1_dir"],
        tuple(int(x) for x in d["r2_pos"]),
        d["r2_dir"],
        goal1_pos,
        goal2_pos,
        grid.shape[0],
    )


def _yaw_from_pddl_dir(direction: str) -> float:
    if direction == "dirIsLeft":
        return math.pi
    if direction == "dirIsDown":
        return math.pi / 2
    if direction == "dirIsRight":
        return 0.0
    return -math.pi / 2


def _robot_asset_url(robot: str) -> tuple[str, str, float]:
    root = get_assets_root_path()
    if root is None:
        root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
    if robot == "anymal":
        return root + "/Isaac/Robots/ANYbotics/anymal_c/anymal_c.usd", "ANYmal", 0.62
    return root + "/Isaac/Robots/BostonDynamics/spot/spot.usd", "Spot", 0.58


def _place_robot_dog(prim_path: str, position, direction: str, robot: str):
    url, label, z = _robot_asset_url(robot)
    yaw = _yaw_from_pddl_dir(direction)
    robot_prim = prims.create_prim(
        prim_path=prim_path,
        position=(position[0], position[1], z),
        orientation=euler_angles_to_quat([0, 0, yaw]),
        scale=(1.0, 1.0, 1.0),
        usd_path=url,
        semantic_label=label,
    )
    _add_face_manipulator_visual(prim_path, robot)
    return robot_prim


def _set_cube_visual(stage, path: str, translate, scale, color):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xform = UsdGeom.XformCommonAPI(cube.GetPrim())
    xform.SetTranslate(Gf.Vec3d(*translate))
    xform.SetScale(Gf.Vec3f(*scale))
    return cube.GetPrim()


def _add_face_manipulator_visual(robot_path: str, robot: str):
    """Attach a simple front-mounted manipulator concept to the robot root.

    This is intentionally visual/kinematic. It communicates the intended CRANE
    embodiment: robot dogs use a face-mounted manipulator/pusher to clear
    blocked cells, relocate obstacles, and cooperatively move ExtraHeavy
    obstacles rather than pretending to lift heavy cargo with full physical
    fidelity.
    """
    stage = get_current_stage()
    root_path = f"{robot_path}/CodexFaceManipulator"
    root = UsdGeom.Xform.Define(stage, root_path)

    # Local +X is the robot's forward direction before the root yaw is applied.
    if robot == "anymal":
        base_x, base_z = 0.50, 0.34
    else:
        base_x, base_z = 0.58, 0.38

    xform = UsdGeom.XformCommonAPI(root.GetPrim())
    xform.SetTranslate(Gf.Vec3d(base_x, 0.0, base_z))

    dark = (0.05, 0.055, 0.06)
    metal = (0.55, 0.58, 0.60)
    accent = (0.95, 0.78, 0.22)
    contact = (0.10, 0.22, 0.95)

    _set_cube_visual(
        stage, f"{root_path}/Mount",
        translate=(0.00, 0.0, 0.00),
        scale=(0.10, 0.30, 0.16),
        color=dark,
    )
    _set_cube_visual(
        stage, f"{root_path}/Boom",
        translate=(0.22, 0.0, 0.02),
        scale=(0.34, 0.055, 0.055),
        color=metal,
    )
    _set_cube_visual(
        stage, f"{root_path}/Wrist",
        translate=(0.43, 0.0, -0.02),
        scale=(0.08, 0.18, 0.10),
        color=accent,
    )
    _set_cube_visual(
        stage, f"{root_path}/PushPad",
        translate=(0.51, 0.0, -0.03),
        scale=(0.055, 0.42, 0.26),
        color=contact,
    )
    _set_cube_visual(
        stage, f"{root_path}/LeftGuide",
        translate=(0.48, 0.25, -0.07),
        scale=(0.12, 0.045, 0.12),
        color=contact,
    )
    _set_cube_visual(
        stage, f"{root_path}/RightGuide",
        translate=(0.48, -0.25, -0.07),
        scale=(0.12, 0.045, 0.12),
        color=contact,
    )


def build_scene(grid, r1_dir, r2_dir, size, out_usd_path: str, robot: str):
    cone_idx = heavy_idx = light_idx = eh_idx = 0
    robot_prefix = "ANYmal" if robot == "anymal" else "Spot"

    for row in range(size):
        for col in range(size):
            x_3d = (col - size / 2 + 0.5) * UNIT_SIZE
            y_3d = (-row + size / 2 - 0.5) * UNIT_SIZE
            pos_3d = (x_3d, y_3d, 0.0)
            v = int(grid[row][col])

            if v == WALL:
                prims.create_prim(
                    prim_path=f"/World/TrafficCone_{cone_idx}",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.02, 0.02, 0.02),
                    usd_path=config["traffic_cone"]["url"],
                    semantic_label=config["traffic_cone"]["class"],
                )
                prim = SingleRigidPrim(
                    prim_path=f"/World/TrafficCone_{cone_idx}",
                    name=f"TrafficCone_{cone_idx}",
                    mass=500.0,
                )
                UsdPhysics.CollisionAPI.Apply(prim.prim)
                cone_idx += 1

            elif v == HEAVY:
                prims.create_prim(
                    prim_path=f"/World/PlasticBox_{heavy_idx}",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.024, 0.024, 0.024),
                    usd_path=config["plastic_box"]["url"],
                    semantic_label=config["plastic_box"]["class"],
                )
                prim = SingleRigidPrim(
                    prim_path=f"/World/PlasticBox_{heavy_idx}",
                    name=f"PlasticBox_{heavy_idx}",
                    mass=100.0,
                )
                UsdPhysics.CollisionAPI.Apply(prim.prim)
                heavy_idx += 1

            elif v == LIGHT:
                pos_cardbox = (x_3d, y_3d, 0.1 * UNIT_SIZE)
                prims.create_prim(
                    prim_path=f"/World/Cardbox_{light_idx}",
                    position=pos_cardbox,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.012, 0.012, 0.012),
                    usd_path=config["cardbox"]["url"],
                    semantic_label=config["cardbox"]["class"],
                )
                cb_prim = SingleRigidPrim(
                    prim_path=f"/World/Cardbox_{light_idx}",
                    name=f"Cardbox_{light_idx}",
                    mass=20.0,
                )
                UsdPhysics.CollisionAPI.Apply(cb_prim.prim)

                prims.create_prim(
                    prim_path=f"/World/Pallet_{light_idx}",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.009, 0.009, 0.009),
                    usd_path=config["pallet"]["url"],
                    semantic_label=config["pallet"]["class"],
                )
                pal_prim = SingleRigidPrim(
                    prim_path=f"/World/Pallet_{light_idx}",
                    name=f"Pallet_{light_idx}",
                    mass=40.0,
                )
                pal_child = pal_prim.prim.GetChild("SM_ExportPallet_A04_01")
                UsdPhysics.CollisionAPI.Apply(pal_child)
                mc_api = UsdPhysics.MeshCollisionAPI.Apply(pal_child)
                mc_api.GetApproximationAttr().Set("convexDecomposition")
                light_idx += 1

            elif v == EXTRA_HEAVY:
                prims.create_prim(
                    prim_path=f"/World/IndustrialBox_{eh_idx}",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.036, 0.036, 0.036),
                    usd_path=config["plastic_box"]["url"],
                    semantic_label="IndustrialBox",
                )
                prim = SingleRigidPrim(
                    prim_path=f"/World/IndustrialBox_{eh_idx}",
                    name=f"IndustrialBox_{eh_idx}",
                    mass=200.0,
                )
                UsdPhysics.CollisionAPI.Apply(prim.prim)
                eh_idx += 1

            elif v == GOAL1:
                prims.create_prim(
                    prim_path="/World/Goal_0",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.005, 0.005, 0.005),
                    usd_path=config["goal"]["url"],
                    semantic_label="Goal",
                )

            elif v == GOAL2:
                prims.create_prim(
                    prim_path="/World/Goal_1",
                    position=pos_3d,
                    orientation=euler_angles_to_quat([0, 0, 0]),
                    scale=(0.005, 0.005, 0.005),
                    usd_path=config["goal"]["url"],
                    semantic_label="Goal",
                )

            elif v == ROBOT1:
                _place_robot_dog(f"/World/{robot_prefix}_0", pos_3d, r1_dir, robot)
                print(f"{robot_prefix}_0 (r1) placed at row={row}, col={col}, dir={r1_dir}")

            elif v == ROBOT2:
                _place_robot_dog(f"/World/{robot_prefix}_1", pos_3d, r2_dir, robot)
                print(f"{robot_prefix}_1 (r2) placed at row={row}, col={col}, dir={r2_dir}")

    print(f"Robot embodiment: {robot_prefix}")
    print(f"Scene: {heavy_idx} heavy, {light_idx} light, {eh_idx} extra-heavy, {cone_idx} walls")
    print(f"Saving to {out_usd_path} ...")
    save_stage(out_usd_path)
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Generate CRANE robot-dog Isaac Sim scene")
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--problem_idx", type=int, default=0)
    parser.add_argument("--mode", type=str, default="hard")
    parser.add_argument("--robot", type=str, default="spot", choices=["spot", "anymal"])
    parser.add_argument("--no-eh", action="store_true", dest="no_eh",
                        help="Downgrade EXTRA_HEAVY boxes to HEAVY (PlasticBox instead of IndustrialBox)")
    args, _ = parser.parse_known_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    size_tag = f"{args.size}x{args.size}{args.mode}"
    pkl_path = os.path.join(
        root, f"mazenamo_multi_problems_{size_tag}", "map",
        f"multi_map_{args.problem_idx}.pkl",
    )
    pddl_path = os.path.join(
        root, "pddlgym", "pddl", f"mazenamo_multi_{args.size}x{args.size}",
        f"multi_problem_{args.problem_idx}.pddl",
    )

    if os.path.exists(pkl_path):
        print(f"Loading PKL: {pkl_path}")
        grid, _r1_pos, r1_dir, _r2_pos, r2_dir, _g1, _g2, sz = _load_pkl_grid(pkl_path)
    elif os.path.exists(pddl_path):
        print(f"Loading PDDL: {pddl_path}")
        grid, _r1_pos, r1_dir, _r2_pos, r2_dir, _g1, _g2, sz = _parse_pddl_to_grid(pddl_path)
    else:
        raise FileNotFoundError(f"Neither PKL ({pkl_path}) nor PDDL ({pddl_path}) found")

    if args.no_eh:
        eh_count = sum(1 for row in grid for v in row if int(v) == EXTRA_HEAVY)
        grid = [[HEAVY if int(v) == EXTRA_HEAVY else v for v in row] for row in grid]
        print(f"--no-eh: downgraded {eh_count} EXTRA_HEAVY cells → HEAVY (PlasticBox)")

    suffix = "spot" if args.robot == "spot" else "anymal"
    out_usd = os.path.join(
        assets_root_path,
        f"{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_namo_multi_robotdog_{suffix}_{args.size}_{args.problem_idx}.usd",
    )

    create_new_stage()
    GroundPlane(prim_path="/World/GroundPlane", z_position=0, visible=True)
    build_scene(grid, r1_dir, r2_dir, sz, out_usd, args.robot)
    simulation_app.close()


if __name__ == "__main__":
    main()
