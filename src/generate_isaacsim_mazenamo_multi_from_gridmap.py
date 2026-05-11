"""
Generate an Isaac Sim USD scene for a multi-robot MazeNamo problem.

Reads a PDDL file from pddlgym/pddl/mazenamo_multi_{size}x{size}/multi_problem_N.pddl
(or a PKL grid map from mazenamo_multi_problems_{size}x{size}/map/multi_map_N.pkl),
reconstructs the grid, and places:
  - Two forklifts  (Forklift_0 = r1, Forklift_1 = r2)
  - ExtraHeavy obstacles  (IndustrialBox, 200 kg, scale 0.036)
  - Heavy obstacles        (PlasticBox,   100 kg, scale 0.024)
  - Light obstacles        (Cardbox+Pallet, 60 kg)
  - Two goal markers       (Goal_0 for r1, Goal_1 for r2)
  - Walls                  (TrafficCone)

Usage:
    conda run -n isaac python src/generate_isaacsim_mazenamo_multi_from_gridmap.py \\
        --size 12 --problem_idx 0

Output:
    assets/{W}x{W}_namo_multi_{size}_{problem_idx}.usd
"""

import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import argparse
import math
import pickle
import re

import numpy as np

from isaacsim import SimulationApp
from my_utils import *

simulation_app = SimulationApp(launch_config=config["launch_config"])

from isaacsim.core.utils import prims
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.stage import save_stage, open_stage, get_current_stage, create_new_stage
from isaacsim.core.api.objects.ground_plane import GroundPlane
from isaacsim.core.prims import SingleRigidPrim
from pxr import UsdPhysics
from my_utils.isaacsim_utils import remove_previous_semantics, UNIT_SIZE

# ── Grid constants (must match generate_mazenamo_multi_problems.py) ───────────
EMPTY       = 0
WALL        = 1
HEAVY       = 2
LIGHT       = 3
ROBOT1      = 4
GOAL1       = 5
EXTRA_HEAVY = 6
ROBOT2      = 7
GOAL2       = 8


# ── PDDL parser ───────────────────────────────────────────────────────────────

def _parse_pddl_to_grid(pddl_path: str):
    """Reconstruct numpy grid + robot/goal info from a mazenamo_multi PDDL file.

    Position index convention: pos_idx = row * size + col,  row 0 = top.
    """
    content = open(pddl_path).read()

    # Determine grid size from max position index
    pos_indices = [int(m) for m in re.findall(r'p(\d+)\s*-\s*pos', content)]
    if not pos_indices:
        raise ValueError(f"No position objects found in {pddl_path}")
    size = int(math.isqrt(max(pos_indices) + 1))
    assert size * size == max(pos_indices) + 1, "Non-square grid"

    grid = np.ones((size, size), dtype=int) * WALL  # default: wall

    # Split init and goal sections (rough split on keyword markers)
    init_start = content.find('(:init')
    goal_start = content.find('(:goal')
    init_str = content[init_start:goal_start] if goal_start > init_start else content[init_start:]
    goal_str = content[goal_start:] if goal_start != -1 else ""

    # posEmpty in init → navigable (EMPTY initially; may be overwritten)
    for m in re.findall(r'\(posEmpty p(\d+)\)', init_str):
        idx = int(m)
        grid[idx // size][idx % size] = EMPTY

    # Obstacle types
    obj_type = {}
    for m in re.findall(r'\(isHeavy\s+(o\d+)\)', init_str):
        obj_type[m] = HEAVY
    for m in re.findall(r'\(isLight\s+(o\d+)\)', init_str):
        obj_type[m] = LIGHT
    for m in re.findall(r'\(isExtraHeavy\s+(o\d+)\)', init_str):
        obj_type[m] = EXTRA_HEAVY

    # Obstacle positions
    for name, pos_str in re.findall(r'\(oAt\s+(o\d+)\s+p(\d+)\)', init_str):
        idx = int(pos_str)
        grid[idx // size][idx % size] = obj_type.get(name, HEAVY)

    # Robot positions and directions in init
    r1_match = re.search(r'\(rAt r1 p(\d+)\)', init_str)
    r2_match = re.search(r'\(rAt r2 p(\d+)\)', init_str)
    r1_idx = int(r1_match.group(1))
    r2_idx = int(r2_match.group(1))
    r1_pos = (r1_idx // size, r1_idx % size)
    r2_pos = (r2_idx // size, r2_idx % size)
    grid[r1_pos[0]][r1_pos[1]] = ROBOT1
    grid[r2_pos[0]][r2_pos[1]] = ROBOT2

    r1_dir_m = re.search(r'\((dirIs\w+)\s+r1\)', init_str)
    r2_dir_m = re.search(r'\((dirIs\w+)\s+r2\)', init_str)
    r1_dir = r1_dir_m.group(1) if r1_dir_m else "dirIsDown"
    r2_dir = r2_dir_m.group(1) if r2_dir_m else "dirIsDown"

    # Goal positions
    goal1_pos = goal2_pos = None
    for robot, pos_str in re.findall(r'\(rAt\s+(r[12])\s+p(\d+)\)', goal_str):
        idx = int(pos_str)
        row, col = idx // size, idx % size
        if robot == 'r1':
            goal1_pos = (row, col)
            grid[row][col] = GOAL1
        else:
            goal2_pos = (row, col)
            grid[row][col] = GOAL2

    return grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos, size


def _load_pkl_grid(pkl_path: str):
    """Load grid from PKL saved by generate_mazenamo_multi_problems.py."""
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    grid = d["grid"]
    size = grid.shape[0]

    # Find goal positions from grid values
    goal1_pos = tuple(int(x) for x in np.argwhere(grid == GOAL1)[0])
    goal2_pos = tuple(int(x) for x in np.argwhere(grid == GOAL2)[0])

    return (grid, tuple(int(x) for x in d["r1_pos"]), d["r1_dir"],
            tuple(int(x) for x in d["r2_pos"]), d["r2_dir"],
            goal1_pos, goal2_pos, size)


# ── Forklift orientation helper ───────────────────────────────────────────────

def _forklift_orientation_and_drift(direction: str):
    """Return (quaternion, (dx, dy)) for a given PDDL direction string."""
    if direction == "dirIsLeft":
        return euler_angles_to_quat([0, 0, math.pi]), (0.3 * UNIT_SIZE, 0)
    if direction == "dirIsDown":
        return euler_angles_to_quat([0, 0, math.pi / 2]), (0, 0.3 * UNIT_SIZE)
    if direction == "dirIsRight":
        return euler_angles_to_quat([0, 0, 0]), (-0.3 * UNIT_SIZE, 0)
    # dirIsUp
    return euler_angles_to_quat([0, 0, -math.pi / 2]), (0, -0.3 * UNIT_SIZE)


def _place_forklift(stage, prim_path: str, position, orientation, forklift_url):
    """Place a forklift and configure its drive joints."""
    p = prims.create_prim(
        prim_path=prim_path,
        position=position,
        orientation=orientation,
        scale=(0.7, 0.7, 0.7),
        usd_path=forklift_url,
        semantic_label="Forklift",
    )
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

    return p


# ── Main scene builder ────────────────────────────────────────────────────────

def build_scene(grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos,
                size, stage, out_usd_path: str):
    cone_idx = 0
    heavy_idx = 0
    light_idx = 0
    eh_idx = 0

    for row in range(size):
        for col in range(size):
            # Isaac Sim 3-D coordinates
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
                mat = UsdPhysics.MaterialAPI.Apply(cb_prim.prim)
                mat.CreateDynamicFrictionAttr(100.0)
                mat.CreateStaticFrictionAttr(100.0)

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
                mat2 = UsdPhysics.MaterialAPI.Apply(pal_child)
                mat2.CreateDynamicFrictionAttr(100.0)
                mat2.CreateStaticFrictionAttr(100.0)
                light_idx += 1

            elif v == EXTRA_HEAVY:
                # Larger PlasticBox at 200 kg to represent ExtraHeavy obstacle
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
                orientation, drift = _forklift_orientation_and_drift(r1_dir)
                _place_forklift(
                    stage, "/World/Forklift_0",
                    (x_3d + drift[0], y_3d + drift[1], 0.0),
                    orientation, config["forklift"]["url"],
                )
                print(f"Forklift_0 (r1) placed at row={row}, col={col}, dir={r1_dir}")

            elif v == ROBOT2:
                orientation, drift = _forklift_orientation_and_drift(r2_dir)
                _place_forklift(
                    stage, "/World/Forklift_1",
                    (x_3d + drift[0], y_3d + drift[1], 0.0),
                    orientation, config["forklift"]["url"],
                )
                print(f"Forklift_1 (r2) placed at row={row}, col={col}, dir={r2_dir}")

    print(f"Scene: {heavy_idx} heavy, {light_idx} light, {eh_idx} extra-heavy, "
          f"{cone_idx} walls")
    print(f"Saving to {out_usd_path} ...")
    save_stage(out_usd_path)
    print("Done.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate multi-robot Isaac Sim USD scene")
    parser.add_argument("--size",        type=int, default=12,
                        help="Grid size (default 12 for 12×12 problems)")
    parser.add_argument("--problem_idx", type=int, default=0,
                        help="Problem index in pddlgym/pddl/mazenamo_multi_{size}x{size}/")
    parser.add_argument("--mode",        type=str, default="hard",
                        help="Problem mode suffix in directory name (e.g. 'hard')")
    args, _ = parser.parse_known_args()  # ignore --headless passed to SimulationApp

    size        = args.size
    prob_idx    = args.problem_idx
    mode        = args.mode

    # ── Try PKL first, fall back to PDDL ──────────────────────────────────────
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    pkl_path = os.path.join(
        _root, f"mazenamo_multi_problems_{size}x{size}{mode}", "map",
        f"multi_map_{prob_idx}.pkl")
    pddl_path = os.path.join(
        _root, "pddlgym", "pddl", f"mazenamo_multi_{size}x{size}",
        f"multi_problem_{prob_idx}.pddl")

    if os.path.exists(pkl_path):
        print(f"Loading PKL: {pkl_path}")
        grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos, sz = \
            _load_pkl_grid(pkl_path)
    elif os.path.exists(pddl_path):
        print(f"Loading PDDL: {pddl_path}")
        grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos, sz = \
            _parse_pddl_to_grid(pddl_path)
    else:
        raise FileNotFoundError(
            f"Neither PKL ({pkl_path}) nor PDDL ({pddl_path}) found. "
            f"Run generate_mazenamo_multi_problems.py first.")

    out_usd = os.path.join(
        assets_root_path,
        f"{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_namo_multi_{size}_{prob_idx}.usd")

    # Create a fresh stage with a ground plane (no pre-built warehouse background needed)
    create_new_stage()
    stage = get_current_stage()
    GroundPlane(prim_path="/World/GroundPlane", z_position=0, visible=True)

    build_scene(grid, r1_pos, r1_dir, r2_pos, r2_dir, goal1_pos, goal2_pos,
                sz, stage, out_usd)

    simulation_app.close()


if __name__ == "__main__":
    main()
