import os
import re
import shutil
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
# from isaacsim import SimulationApp

# # Create the SimulationApp instance
# simulation_app = SimulationApp({"headless": True})

import random, math, time
import numpy as np
import imageio

from isaacsim.core.utils.semantics import remove_all_semantics
import omni.usd
from isaacsim.util.debug_draw import _debug_draw
from pxr import Gf, Usd, UsdPhysics, UsdGeom

import pddlgym
from pddlgym.structs import LiteralConjunction
from planning import PlanningTimeout, PlanningFailure, \
    validate_strips_plan, IncrementalPlanner, ComplementaryPlanner, PureRelaxationPlanner, FlaxPlanner
from my_utils.pddl_utils import *
from my_utils import *


DIRECTIONS = ['dirIsRight', 'dirIsDown', 'dirIsLeft', 'dirIsUp']
UNIT_SIZE = 1.7
SPEED_ROLLER = 2000
SPEED_BACK_WHEEL_MOVE = 200
SPEED_BACK_WHEEL_TURNING = 10
H_PLACEONGROUND = -0.1
H_PLACEONOBJECT = 0.6
H_MOVE = 1.4
KINEMATIC_ARRIVAL   = 0.15   # m    — arrival distance threshold (navigation)
PHYSICS_ANGLE_THRESH = 8.0   # deg  — rotate-in-place until heading error < this


def remove_previous_semantics(stage, recursive: bool = False):
    # Clear any previous semantic data in the stage
    prims = stage.Traverse()
    for prim in prims:
        remove_all_semantics(prim, recursive)

def get_object_positions(stage):
    pos_dict = {} # mapping from position name to 2D center point
    obj2pos = {} # mapping from object name to position name
    
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    for prim in stage.Traverse():
        prim_path = prim.GetPath().pathString
        prim_path_parts = prim_path.split("/")
        if len(prim_path_parts) != 3:
            continue
        prim_name = prim_path_parts[2]
        if prim.IsA(UsdGeom.Imageable) and len(prim_name.split('_')) == 2:
            # print(prim_name)
            # Compute the world-space bounding box:
            bound = bbox_cache.ComputeWorldBound(prim)
            aligned_box = bound.ComputeAlignedBox()
            min_pt = aligned_box.GetMin()
            max_pt = aligned_box.GetMax()
            # Compute center point
            center = (min_pt + max_pt) * 0.5

            if "RackLongEmpty" in prim_name:
                world_matrix = xform_cache.GetLocalToWorldTransform(prim)
                rot_angle = world_matrix.GetOrthonormalized().ExtractRotation().GetAngle()
                if abs(rot_angle) < 0.01:
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0], center[1]-UNIT_SIZE)
                    obj2pos[f"{prim_name}_0"] = pos_name
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0], center[1])
                    obj2pos[f"{prim_name}_1"] = pos_name
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0], center[1]+UNIT_SIZE)
                    obj2pos[f"{prim_name}_2"] = pos_name
                elif abs(rot_angle - 90) < 0.01:
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0]-UNIT_SIZE, center[1])
                    obj2pos[f"{prim_name}_0"] = pos_name
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0], center[1])
                    obj2pos[f"{prim_name}_1"] = pos_name
                    pos_name = f"p{len(pos_dict)}"
                    pos_dict[pos_name] = (center[0]+UNIT_SIZE, center[1])
                    obj2pos[f"{prim_name}_2"] = pos_name
            elif "Pallet" in prim_name:
                continue
            else:
                pos_name = f"p{len(pos_dict)}"
                pos_dict[pos_name] = (center[0], center[1])
                obj2pos[prim_name] = pos_name

    return pos_dict, obj2pos

def draw_circle(center, radius, num_segments=1024, line_width=5.0):
    # Compute points along the circle in the XY plane (z=0)
    draw = _debug_draw.acquire_debug_draw_interface()
    points = []
    for i in range(num_segments):
        angle = 2 * math.pi * i / num_segments
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append((x, y, 0.0))

    colors = [(1, 1, 1, 1) for _ in range(num_segments)]
    sizes = [line_width for _ in range(num_segments)]
    draw.draw_points(points, colors, sizes)

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def is_valid_candidate(candidate, circles, r, tol):
    # The candidate must not overlap any circle and must be tangent to at least one.
    tangent_found = False
    for center in circles:
        d = distance(candidate, center)
        if d < 2 * r - tol:
            # Overlap detected.
            return False
        # Check for tangency (within tolerance)
        if abs(d - 2 * r) < tol:
            tangent_found = True
    return tangent_found

def sample_additional_positions(init_pos_dict, r, xmin=-10, xmax=10, ymin=-10, ymax=10):
    tmp_pos_dict = init_pos_dict.copy()
    # Randomly sample additional circles
    max_failures = 100000
    failures = 0

    while failures < max_failures:
        # Sample a random candidate within the region.
        candidate = (random.uniform(xmin, xmax), random.uniform(ymin, ymax))
        if is_valid_candidate(candidate, tmp_pos_dict.values(), r, tol=r/2):
            tmp_pos_dict[f"p{len(tmp_pos_dict)}"] = candidate
            # draw_circle(candidate, r) 
            failures = 0  # reset failure counter after a success
        else:
            failures += 1
    
    return tmp_pos_dict

def isaacsim_to_pddl(obj2pos, pos_dict, radius, robot_direction="dirIsDown", tmp_pddl_path = "assets/namo_problem.pddl"):
    objects = ["r - robot"]
    goal = [f"(rAt r {obj2pos['Goal_0']})"]
    init_state = [f"(rAt r {obj2pos['Forklift_0']})", "(handempty)", f"({robot_direction} r)"]
    pos_occupied = []
    for obj, pos in obj2pos.items():
        if obj != "Goal_0" and obj != "Forklift_0":
            objects.append(f"{obj} - object")
            init_state.append(f"(oAt {obj} {pos})")
            if "PlasticBox" in obj:
                init_state.append(f"(clear {obj})")
                init_state.append(f"(isHeavy {obj})")
                init_state.append(f"(isMoveable {obj})")
                init_state.append(f"(onGround {obj})")
            elif "Cardbox" in obj:
                init_state.append(f"(clear {obj})")
                init_state.append(f"(isLight {obj})")
                init_state.append(f"(isMoveable {obj})")
                init_state.append(f"(onGround {obj})")
            pos_occupied.append(pos)

    for pos, coord in pos_dict.items():
        objects.append(f"{pos} - pos")
        if pos not in pos_occupied:
            init_state.append(f"(posEmpty {pos})")

    for pos_1, coord_1 in pos_dict.items():
        for pos_2, coord_2 in pos_dict.items():
            if pos_1 == pos_2:
                continue
            dis = distance(coord_1, coord_2)
            x1, y1 = coord_1
            x2, y2 = coord_2
            if dis < 2.1*radius:
                if y1 > y2 and abs(x1 - x2) <= abs(y1 - y2):
                    init_state.append(f"(upTo {pos_1} {pos_2})")
                elif y1 < y2 and abs(x1 - x2) <= abs(y1 - y2):
                    init_state.append(f"(downTo {pos_1} {pos_2})")
                elif x1 < x2 and abs(y1 - y2) <= abs(x1 - x2):
                    init_state.append(f"(leftTo {pos_1} {pos_2})")
                elif x1 > x2 and abs(y1 - y2) <= abs(x1 - x2):
                    init_state.append(f"(rightTo {pos_1} {pos_2})")
            elif dis < 2.2*radius:
                if y1 > y2 and abs(x1 - x2)*2 <= abs(y1 - y2):
                    init_state.append(f"(upTo {pos_1} {pos_2})")
                elif y1 < y2 and abs(x1 - x2)*2 <= abs(y1 - y2):
                    init_state.append(f"(downTo {pos_1} {pos_2})")
                elif x1 < x2 and abs(y1 - y2)*2 <= abs(x1 - x2):
                    init_state.append(f"(leftTo {pos_1} {pos_2})")
                elif x1 > x2 and abs(y1 - y2)*2 <= abs(x1 - x2):
                    init_state.append(f"(rightTo {pos_1} {pos_2})")

    objects = "\n\t\t".join(objects)
    goal = "\n\t\t".join(goal)
    init_state = "\n\t\t".join(init_state)

    pddl_str = \
    """(define (problem mazenamo_problem)
    (:domain mazenamo)
    (:objects\n\t\t{}
    )
    (:init\n\t\t{}
    )
    (:goal\n\t\t{}
    )
    )""".format(objects, init_state, goal)

    with open(tmp_pddl_path, "w") as f:
        f.write(pddl_str)
    # print("pddl_str", pddl_str)
    return pddl_str

def link_single_pddl_file_to_pddlgym(tmp_pddl_path):
    # Create a symbolic link to the PDDL file in the pddlgym pddl directory
    mazenamo_test_dir = f"{os.getcwd()}/pddlgym/pddl/mazenamo_test"
    if not os.path.exists(namo_test_dir):
        os.makedirs(namo_test_dir)
    else:
        # if this path is a symbolic link, unlink it
        if os.path.islink(namo_test_dir):
            os.unlink(namo_test_dir)
        # if this path is a dir, remove it
        elif os.path.isdir(namo_test_dir):
            shutil.rmtree(namo_test_dir)
        os.makedirs(namo_test_dir)
    # link the pddl file to the pddlgym pddl directory
    os.symlink(tmp_pddl_path, f"{namo_test_dir}/namo_problem_0.pddl")

def get_solution(planner_type, test_planner_name, domain_name, seed, guider_name, train_planner_name, cmpl_rules, relx_rules, timeout):
    assert planner_type in ["pure", "ploi", "cmpl", "relx", "flax"], "Unknown planner type!"

    planner = create_planner(test_planner_name)
    pddlgym_env_names = {"Mazenamo": "Mazenamo"}
    assert domain_name in pddlgym_env_names
    domain_name = pddlgym_env_names[domain_name]
    is_strips_domain = True

    print(f"Solving mazenamo problem from Isaac Sim with {planner_type} planner...", flush=True)

    print("Starting seed {}".format(seed), flush=True)

    guider = create_guider(guider_name, train_planner_name,
                            1, is_strips_domain, 1, seed)
    guider.seed(seed)
    guider.train(domain_name)

    if planner_type == "pure":
        planner_to_test = planner
    elif planner_type == "ploi":
        planner_to_test = IncrementalPlanner(
            is_strips_domain=is_strips_domain,
            base_planner=planner, search_guider=guider, seed=seed)
    elif planner_type == "cmpl":
        planner_to_test = ComplementaryPlanner(
            is_strips_domain=is_strips_domain,
            base_planner=planner, search_guider=guider, seed=seed, 
            complementary_rules=cmpl_rules)
    elif planner_type == "flax":
        planner_to_test = FlaxPlanner(
            is_strips_domain=is_strips_domain,
            base_planner=planner, search_guider=guider, seed=seed, 
            complementary_rules=cmpl_rules, relaxation_rules=relx_rules)

    print("Running testing...")
    env = pddlgym.make("PDDLEnv{}-v0".format(domain_name+"Test"))
    _idx = None
    problem_idx = 0
    for i, prob in enumerate(env.problems):
        if f"namo_problem_{problem_idx}.pddl" in prob.problem_fname:
            _idx = i
            env.fix_problem_index(_idx)
            break
    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))
    start = time.time()
    try:
        if planner_type == "pure":
            plan = planner_to_test(env.domain, state, timeout=timeout)
            vis_info = {}
        else:
            plan, vis_info = planner_to_test(env.domain, state, timeout=timeout)
    except (PlanningTimeout, PlanningFailure) as e:
        print("\t\tPlanning failed with error: {}".format(e), flush=True)
        plan = []
    # Validate plan on the full test problem.
    if not validate_strips_plan(
            domain_file=env.domain.domain_fname,
            problem_file=env.problems[_idx].problem_fname,
            plan=plan):
        print("\t\tPlanning returned an invalid plan")

    print("Get plan of length {} in {:.5f} seconds".format(
        len(plan), time.time()-start), flush=True)

    return plan

def get_isaacsim_action_list(plan, pos_dict):
    isaacsim_action_list = []
    for action in plan:
        action_str = action.__str__()
        print(action_str)
        vars = re.findall(r'\(([^)]+)', action_str)[0].split(',')
        if "turn" in action_str:
            isaacsim_action_list.append({
                "action_name": "turn",
                "dir": re.search(r'turn(.*?)when', action_str).group(1),
            })
        elif "move" in action_str:
            x1, y1 = pos_dict[vars[1].split(':')[0]]
            x2, y2 = pos_dict[vars[2].split(':')[0]]
            isaacsim_action_list.append({
                "action_name": "move",
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })
        elif "push" in action_str:
            x1, y1 = pos_dict[vars[2].split(':')[0]]
            x2, y2 = pos_dict[vars[3].split(':')[0]]
            x3, y3 = pos_dict[vars[4].split(':')[0]]
            isaacsim_action_list.append({
                "action_name": "push",
                "o": vars[1].split(':')[0],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
                "p3": Gf.Vec3d(x3, y3, 0.0),
            })
        elif "pickup" in action_str:
            x1, y1 = pos_dict[vars[2].split(':')[0]]
            x2, y2 = pos_dict[vars[3].split(':')[0]]
            isaacsim_action_list.append({
                "action_name": "pickup",
                "o": vars[1].split(':')[0],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })
        elif "placeonground" in action_str:
            x1, y1 = pos_dict[vars[2].split(':')[0]]
            x2, y2 = pos_dict[vars[3].split(':')[0]]
            isaacsim_action_list.append({
                "action_name": "placeonground",
                "o": vars[1].split(':')[0],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })
        elif "placeonobstacle" in action_str:
            x1, y1 = pos_dict[vars[3].split(':')[0]]
            x2, y2 = pos_dict[vars[4].split(':')[0]]
            isaacsim_action_list.append({
                "action_name": "placeonobstacle",
                "o1": vars[1].split(':')[0],
                "o2": vars[2].split(':')[0],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })
    return isaacsim_action_list

def draw_positions(pos_dict, r, draw_path=False, plan=None):
    # Draw the positions as circles
    for pt in pos_dict.values():
        draw_circle(pt, r)

    # Draw the rough plan path
    if draw_path and plan is not None:
        draw = _debug_draw.acquire_debug_draw_interface()
        src_pos_list = []
        tgt_pos_list = []
        for action in plan:
            action_str = action.__str__()
            # print(action_str)
            vars = re.findall(r'\(([^)]+)', action_str)[0].split(',')
            if "move" in action_str:
                x1, y1 = pos_dict[vars[1].split(':')[0]]
                x2, y2 = pos_dict[vars[2].split(':')[0]]
                src_pos_list.append((x1, y1, 0.0))
                tgt_pos_list.append((x2, y2, 0.0))
            elif "push" in action_str:
                x1, y1 = pos_dict[vars[2].split(':')[0]]
                x2, y2 = pos_dict[vars[3].split(':')[0]]
                src_pos_list.append((x1, y1, 0.0))
                tgt_pos_list.append((x2, y2, 0.0))
        colors = [(1, 1, 1, 1) for _ in range(len(src_pos_list))]
        sizes = [5.0 for _ in range(len(src_pos_list))]
        draw.draw_lines(src_pos_list, tgt_pos_list, colors, sizes)

class ForkliftController:
    def __init__(self, stage, forklift_prim, speed_roller=2000, speed_back_wheel_move=200,
                 speed_back_wheel_turning=10, h_placeonground=-0.1, h_placeonobject=0.6,
                 h_move=1.0, ref_vec=Gf.Vec3d(-1, 0, 0), perp_vec=Gf.Vec3d(0, -1, 0),
                 _robot_body_path=None):
        self.forklift_prim = forklift_prim
        body_path = _robot_body_path or "/World/Forklift_0/body"
        self.forklift_body_prim = stage.GetPrimAtPath(body_path)
        self.lift_joint_prim = forklift_prim.GetChild("lift_joint")
        self.back_wheel_drive_prim = forklift_prim.GetChild("back_wheel_joints").GetChild("back_wheel_drive")
        self.back_wheel_swivel_prim = forklift_prim.GetChild("back_wheel_joints").GetChild("back_wheel_swivel")
        self.front_right_roller_prim = forklift_prim.GetChild("roller_joints").GetChild("front_right_roller")
        self.back_right_roller_prim = forklift_prim.GetChild("roller_joints").GetChild("back_right_roller")
        self.front_left_roller_prim = forklift_prim.GetChild("roller_joints").GetChild("front_left_roller")
        self.back_left_roller_prim = forklift_prim.GetChild("roller_joints").GetChild("back_left_roller")
        
        self.SPEED_ROLLER = speed_roller
        self.SPEED_BACK_WHEEL_MOVE = speed_back_wheel_move
        self.SPEED_BACK_WHEEL_TURNING = speed_back_wheel_turning
        self.H_PLACEONGROUND = h_placeonground
        self.H_PLACEONOBJECT = h_placeonobject
        self.H_MOVE = h_move
        self.REF_VEC = ref_vec
        self.PERP_VEC = perp_vec
        self.ANGLE_THRESHOLD = 0.5

        self.lift_joint_drive_api = UsdPhysics.DriveAPI.Get(self.lift_joint_prim, "linear")
        self.back_wheel_drive_drive_api = UsdPhysics.DriveAPI.Get(self.back_wheel_drive_prim, "angular")
        self.back_wheel_swivel_drive_api = UsdPhysics.DriveAPI.Get(self.back_wheel_swivel_prim, "angular")
        self.front_right_roller_drive_api = UsdPhysics.DriveAPI.Apply(self.front_right_roller_prim, "angular")
        self.back_right_roller_drive_api = UsdPhysics.DriveAPI.Apply(self.back_right_roller_prim, "angular")
        self.front_left_roller_drive_api = UsdPhysics.DriveAPI.Apply(self.front_left_roller_prim, "angular")
        self.back_left_roller_drive_api = UsdPhysics.DriveAPI.Apply(self.back_left_roller_prim, "angular")

        self.stage = stage
        self.action_idx = 0
        self.direction_adjusted = False
        self.pre_push_done = False
        self.driving_back_done = False
        self.start_lifting = False
        self.end_lifting = False
        self.start_placing = False
        self.end_placing = False
        self.distance = None
        self.last_action_name = None
        self.tgt_rot_angle = None
        self.translation = Gf.Vec3d(0, 0, 0)
        self.rotation = Gf.Rotation()
        self.rot_angle = 0.0
        self._cargo_o_name      = None  # object name currently being carried
        self._cargo_body_offset = None  # Gf.Vec3d XY offset in robot body frame
        self._cargo_ground_z    = None  # box Z at attachment time
        self._cargo_attach_fork = None  # fork drive target at attachment time
        self._kin_xy    = None  # (x, y) set by _set_kinematic_pose; used for convergence
        self._kin_angle = None  # degrees set by _set_kinematic_pose; used for convergence

    def _reset_action_state(self):
        """Reset all per-action state variables and stop motors. Called on timeout."""
        self.pre_push_done = False
        self.direction_adjusted = False
        self.driving_back_done = False
        self.start_lifting = False
        self.end_lifting = False
        self.start_placing = False
        self.end_placing = False
        if hasattr(self, '_place_settle_count'):
            del self._place_settle_count
        if hasattr(self, '_push_attached'):
            del self._push_attached
        self._kin_xy    = None
        self._kin_angle = None
        self._detach_cargo()
        self._turning_end()

    def _attach_cargo(self, o_name: str):
        """Make cargo kinematic and record body-frame offset + ground Z for lift tracking.

        Offset is stored in robot body frame so the box correctly follows forks
        during turns (world-frame offset would drift as the robot rotates).
        Uses kinematic position trackers when available so the offset is accurate
        even when physics body transform lags behind the kinematic XformOp.
        """
        from pxr import UsdPhysics
        box_prim = self.stage.GetPrimAtPath(f"/World/{o_name}")
        if not box_prim.IsValid():
            return
        rb = UsdPhysics.RigidBodyAPI.Get(box_prim)
        if rb:
            rb.GetKinematicEnabledAttr().Set(True)
        box_pos = _get_prim_world_position(self.stage, f"/World/{o_name}")
        self._cargo_o_name = o_name
        # Use kinematic position/angle if available, else fall back to physics body
        if self._kin_xy is not None:
            tx, ty = self._kin_xy
            rot    = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), self._kin_angle)
        else:
            tx, ty = self.translation[0], self.translation[1]
            rot    = self.rotation
        world_offset = Gf.Vec3d(box_pos[0] - tx, box_pos[1] - ty, 0.0)
        self._cargo_body_offset = rot.GetInverse().TransformDir(world_offset)
        # Record box ground Z and fork target at attachment (fork should be at ground)
        self._cargo_ground_z    = float(box_pos[2])
        self._cargo_attach_fork = self.lift_joint_drive_api.GetTargetPositionAttr().Get()

    def _detach_cargo(self):
        """Restore cargo to dynamic mode so physics takes over on placement."""
        if self._cargo_o_name:
            from pxr import UsdPhysics
            box_prim = self.stage.GetPrimAtPath(f"/World/{self._cargo_o_name}")
            if box_prim.IsValid():
                rb = UsdPhysics.RigidBodyAPI.Get(box_prim)
                if rb:
                    rb.GetKinematicEnabledAttr().Set(False)
            self._cargo_o_name       = None
            self._cargo_body_offset  = None
            self._cargo_ground_z     = None
            self._cargo_attach_fork  = None

    def update_cargo(self):
        """Call every simulation step while carrying — keeps cargo glued to forks.

        XY uses body-frame offset rotated by current heading, so the box follows
        forks correctly even during turns. Z tracks fork-target delta from attach.
        Uses kinematic trackers when available for accurate position during teleport.
        """
        if not self._cargo_o_name:
            return
        from pxr import UsdGeom
        box_prim = self.stage.GetPrimAtPath(f"/World/{self._cargo_o_name}")
        if not box_prim.IsValid():
            return
        # Use kinematic position/angle if available, else fall back to physics body
        if self._kin_xy is not None:
            tx, ty = self._kin_xy
            rot    = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), self._kin_angle)
        else:
            tx, ty = self.translation[0], self.translation[1]
            rot    = self.rotation
        world_xy = rot.TransformDir(self._cargo_body_offset)
        current_fork = self.lift_joint_drive_api.GetTargetPositionAttr().Get()
        fork_delta   = current_fork - self._cargo_attach_fork
        new_pos = Gf.Vec3d(
            tx + world_xy[0],
            ty + world_xy[1],
            self._cargo_ground_z + fork_delta,
        )
        for op in UsdGeom.Xformable(box_prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(new_pos)
                return

    def _update_transform(self):
        forklift_world_transform_matrix = omni.usd.get_world_transform_matrix(self.forklift_body_prim)
        transform = Gf.Transform(forklift_world_transform_matrix)
        self.translation = transform.GetTranslation()
        self.rotation = transform.GetRotation()
        if self.rotation.GetAxis()[2] > 0:
            self.rot_angle = transform.GetRotation().GetAngle()
        else:
            self.rot_angle = 360 - transform.GetRotation().GetAngle()

    # ── LLM motion step executors ─────────────────────────────────────────────

    def exec_step(self, step: dict) -> bool:
        """Execute one LLM-generated motion step. Returns True when done."""
        t = step.get("type", "")
        if t == "move_to":
            target = Gf.Vec3d(float(step["x"]), float(step["y"]), 0.0)
            return self.move(target, target)
        elif t == "set_fork_height":
            return self._exec_set_fork_height(float(step["height"]))
        elif t == "drive_forward":
            return self._exec_drive_distance(float(step["distance"]), forward=True)
        elif t == "drive_backward":
            return self._exec_drive_distance(float(step["distance"]), forward=False)
        elif t == "attach_cargo":
            self._attach_cargo(step.get("object", ""))
            return True
        elif t == "detach_cargo":
            self._detach_cargo()
            return True
        else:
            print(f"[ForkliftController] Unknown step type '{t}' — skipping",
                  flush=True)
            return True

    def _exec_set_fork_height(self, target_h: float) -> bool:
        """Drive lift joint to target_h and return True when close enough."""
        self.lift_joint_drive_api.GetTargetPositionAttr().Set(target_h)
        try:
            from pxr import UsdPhysics
            current = UsdPhysics.DriveAPI.Get(
                self.lift_joint_prim, "linear"
            ).GetTargetPositionAttr().Get()
        except Exception:
            current = target_h
        # Settle check: use a small step counter instead of position readback
        if not hasattr(self, "_fork_settle_steps"):
            self._fork_settle_steps = 0
        self._fork_settle_steps += 1
        if self._fork_settle_steps >= 60:   # ~1 s at 60 fps
            self._fork_settle_steps = 0
            return True
        return False

    def _exec_drive_distance(self, distance: float, forward: bool) -> bool:
        """Drive straight for `distance` metres. Uses step counter."""
        if not hasattr(self, "_drive_dist_steps"):
            self._drive_dist_steps = 0
            self._drive_dist_start = Gf.Vec3d(
                self.translation[0], self.translation[1], 0.0)
        vel = -self.SPEED_BACK_WHEEL_MOVE if forward else self.SPEED_BACK_WHEEL_MOVE
        self.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(0)
        self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(vel)
        travelled = (Gf.Vec3d(self.translation[0], self.translation[1], 0.0)
                     - self._drive_dist_start).GetLength()
        if travelled >= distance:
            self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(0)
            del self._drive_dist_steps, self._drive_dist_start
            return True
        self._drive_dist_steps += 1
        if self._drive_dist_steps > 1200:   # 20 s safety timeout
            self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(0)
            del self._drive_dist_steps, self._drive_dist_start
            return True
        return False

    def step(self, isaacsim_action_list):
        forklift_world_transform_matrix = omni.usd.get_world_transform_matrix(self.forklift_body_prim)
        transform = Gf.Transform(forklift_world_transform_matrix)
        self.translation = transform.GetTranslation()
        self.rotation = transform.GetRotation()
        if self.rotation.GetAxis()[2] > 0:
            self.rot_angle = transform.GetRotation().GetAngle()
        else:
            self.rot_angle = 360 - transform.GetRotation().GetAngle()

        isaacsim_action = isaacsim_action_list[self.action_idx]
        done = False
        
        if isaacsim_action["action_name"] == "turn":
            done = True
        elif isaacsim_action["action_name"] == "move":
            done = self.move(isaacsim_action["p1"], isaacsim_action["p2"])
        elif isaacsim_action["action_name"] == "push":
            done = self.push(isaacsim_action["o"], isaacsim_action["p1"], isaacsim_action["p2"], isaacsim_action["p3"])
        elif isaacsim_action["action_name"] == "pickup":
            done = self.pickup(isaacsim_action["o"], isaacsim_action["p1"], isaacsim_action["p2"])
        elif isaacsim_action["action_name"] == "placeonground":
            done = self.place(isaacsim_action["o"], None, isaacsim_action["p1"], isaacsim_action["p2"], mode="placeonground")
        elif isaacsim_action["action_name"] == "placeonobstacle":
            done = self.place(isaacsim_action["o1"], isaacsim_action["o2"], isaacsim_action["p1"], isaacsim_action["p2"], mode="placeonobstacle")
        if done:
            self.action_idx += 1
        self.last_action_name = isaacsim_action["action_name"]

    def _turning_left(self):
        self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_BACK_WHEEL_TURNING)
        self.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(90)
        self.front_right_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
        self.back_right_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
        self.front_left_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
        self.back_left_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)

    def _turning_right(self):
        self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_BACK_WHEEL_TURNING)
        self.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(-90)
        self.front_right_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
        self.back_right_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
        self.front_left_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
        self.back_left_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)

    def _turning_end(self):
        self.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(0)
        self.front_right_roller_drive_api.GetTargetVelocityAttr().Set(0)
        self.back_right_roller_drive_api.GetTargetVelocityAttr().Set(0)
        self.front_left_roller_drive_api.GetTargetVelocityAttr().Set(0)
        self.back_left_roller_drive_api.GetTargetVelocityAttr().Set(0)

    def _get_tgt_rot_angle(self, position_diff):
        a = position_diff.GetDot(self.REF_VEC)
        b = position_diff.GetDot(self.PERP_VEC)
        tgt_rot_angle_rad = math.atan2(b, a)
        tgt_rot_angle = math.degrees(tgt_rot_angle_rad)
        if tgt_rot_angle < 0:
            tgt_rot_angle += 360
        return tgt_rot_angle

    def _set_kinematic_pose(self, pos: Gf.Vec3d, angle_deg: float):
        """Teleport robot to pos.xy (preserving root Z) with the given Z-rotation.

        Sets XformOps on the articulation root prim directly — Isaac Sim will
        reposition the whole articulation next physics step without motor forces.
        Supports TypeTranslate + TypeRotateXYZ or TypeOrient root ops.
        """
        for op in UsdGeom.Xformable(self.forklift_prim).GetOrderedXformOps():
            t = op.GetOpType()
            if t == UsdGeom.XformOp.TypeTranslate:
                cur = op.Get()
                z = float(cur[2]) if cur else 0.0
                op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), z))
            elif t == UsdGeom.XformOp.TypeRotateXYZ:
                cur = op.Get()
                rx = float(cur[0]) if cur else 0.0
                ry = float(cur[1]) if cur else 0.0
                op.Set(Gf.Vec3f(rx, ry, float(angle_deg)))
            elif t == UsdGeom.XformOp.TypeOrient:
                hr = math.radians(float(angle_deg)) / 2.0
                op.Set(Gf.Quatd(math.cos(hr), 0.0, 0.0, math.sin(hr)))
        self._kin_xy    = (float(pos[0]), float(pos[1]))
        self._kin_angle = float(angle_deg)

    def move(self, p1, p2):
        """Two-phase physics navigation: rotate in place, then drive forward.

        Phase 1 — |heading_error| > PHYSICS_ANGLE_THRESH:
            In-place rotation via rollers only (back wheel stopped).
        Phase 2 — |heading_error| ≤ PHYSICS_ANGLE_THRESH:
            Straight drive via back wheel (rollers stopped).
        Arrival — dist < KINEMATIC_ARRIVAL: all motors off, return True.

        Separating rotation from translation eliminates the steering
        oscillation that plagued the original combined controller.
        p1 is unused (kept for API compatibility).
        """
        diff = Gf.Vec3d(p2[0] - self.translation[0],
                        p2[1] - self.translation[1], 0.0)
        dist = diff.GetLength()
        if dist < KINEMATIC_ARRIVAL:
            self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(0)
            self._turning_end()
            return True

        tgt_angle = self._get_tgt_rot_angle(diff)
        da = tgt_angle - self.rot_angle
        if da >  180: da -= 360
        if da < -180: da += 360

        if abs(da) > PHYSICS_ANGLE_THRESH:
            # Phase 1: rotate in place — rollers only, back wheel stopped
            self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(0)
            self.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(0)
            if da > 0:
                self.front_right_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
                self.back_right_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
                self.front_left_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
                self.back_left_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
            else:
                self.front_right_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
                self.back_right_roller_drive_api.GetTargetVelocityAttr().Set(-self.SPEED_ROLLER)
                self.front_left_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
                self.back_left_roller_drive_api.GetTargetVelocityAttr().Set(self.SPEED_ROLLER)
        else:
            # Phase 2: drive straight — back wheel only, rollers stopped
            self._turning_end()
            self.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(
                -self.SPEED_BACK_WHEEL_MOVE)
        return False

    def push(self, o, p1, p2, p3):
        """Kinematic push: navigate behind box, attach it, carry to p3, detach.

        Phase 1: kinematic move to pre-push position (1.2 m behind box)
        Phase 2: attach box kinematically, carry robot+box to dest, detach
        """
        push_unit = (p3 - p2).GetNormalized()
        pre_pos   = p2 - push_unit * 1.2
        dest      = p3 - push_unit * 1.2   # robot offset so box lands at p3

        if not self.pre_push_done:
            done = self.move(pre_pos, pre_pos)
            if done:
                self.pre_push_done = True
            return False

        if not hasattr(self, '_push_attached'):
            self.lift_joint_drive_api.GetTargetPositionAttr().Set(
                self.H_PLACEONGROUND)
            self._attach_cargo(o)
            self._push_attached = True

        done = self.move(dest, dest)
        if done:
            self._detach_cargo()
            del self._push_attached
            self.pre_push_done = False
            return True
        return False

    def pickup(self, o, p1, p2):
        """Kinematic pickup: approach → forks at box → attach+lift → return to p1.

        Phase 1: kinematic move to approach_pos (1.5 m before box, cardinal axis)
        Phase 2: kinematic move to box position (fork at ground level)
        Phase 3: attach cargo, raise fork to carry height
        Phase 4: kinematic move back to p1 carrying box
        """
        snap_dir     = _snap_to_cardinal(p2 - p1)
        approach_pos = p2 - snap_dir * 1.5

        if self.end_lifting:                              # Phase 4: return to p1
            done = self.move(p1, p1)
            if done:
                self.driving_back_done = False
                self.start_lifting     = False
                self.end_lifting       = False
            return done

        if not self.driving_back_done:                    # Phase 1: approach
            self.lift_joint_drive_api.GetTargetPositionAttr().Set(
                self.H_PLACEONGROUND)
            done = self.move(approach_pos, approach_pos)
            if done:
                self.driving_back_done = True
            return False

        if not self.start_lifting:                        # Phase 2: move to box
            done = self.move(p2, p2)
            if done:
                self.start_lifting = True
            return False

        if not self.end_lifting:                          # Phase 3: attach + lift
            self._attach_cargo(o)
            self.lift_joint_drive_api.GetTargetPositionAttr().Set(self.H_MOVE)
            self.end_lifting = True
            return False

        return False

    def place(self, o1, o2, p1, p2, mode):
        """Kinematic place: approach → move to dest → lower+detach → return to p1.

        Phase 1: kinematic move to approach_pos (1.5 m before dest, cardinal axis)
        Phase 2: kinematic move to destination (still carrying box)
        Phase 3: lower fork, 30-frame settle, detach cargo
        Phase 4: raise fork, kinematic move back to p1
        """
        snap_dir     = _snap_to_cardinal(p2 - p1)
        approach_pos = p2 - snap_dir * 1.5
        target_h = (self.H_PLACEONGROUND if mode == "placeonground"
                    else self.H_PLACEONOBJECT)

        if self.end_placing:                              # Phase 4: return to p1
            done = self.move(p1, p1)
            if done:
                self.lift_joint_drive_api.GetTargetPositionAttr().Set(self.H_MOVE)
                self.driving_back_done = False
                self.start_placing     = False
                self.end_placing       = False
            return done

        if not self.driving_back_done:                    # Phase 1: approach
            done = self.move(approach_pos, approach_pos)
            if done:
                self.driving_back_done = True
            return False

        if not self.start_placing:                        # Phase 2: move to dest
            done = self.move(p2, p2)
            if done:
                self.start_placing = True
            return False

        if not self.end_placing:                          # Phase 3: lower + detach
            self.lift_joint_drive_api.GetTargetPositionAttr().Set(target_h)
            if not hasattr(self, '_place_settle_count'):
                self._place_settle_count = 0
            self._place_settle_count += 1
            if self._place_settle_count >= 30:
                del self._place_settle_count
                self._detach_cargo()
                self.end_placing = True

        return False


# =============================================================================
# Multi-robot utilities (mazenamo_multi domain)
# =============================================================================

# Grid constants (mirror generate_mazenamo_multi_problems.py)
EMPTY_CELL  = 0
WALL_CELL   = 1
HEAVY_CELL  = 2
LIGHT_CELL  = 3
ROBOT1_CELL = 4
GOAL1_CELL  = 5
EH_CELL     = 6
ROBOT2_CELL = 7
GOAL2_CELL  = 8


def isaacsim_to_pddl_multi(obj2pos, pos_dict, radius,
                            r1_direction="dirIsDown", r2_direction="dirIsDown",
                            tmp_pddl_path="assets/namo_multi_problem.pddl"):
    """Build a mazenamo_multi PDDL problem from Isaac Sim object positions.

    obj2pos maps object names to position names:
      - 'Forklift_0' → robot r1
      - 'Forklift_1' → robot r2
      - 'Goal_0'     → r1 goal
      - 'Goal_1'     → r2 goal (if present)
      - 'IndustrialBox_N' → ExtraHeavy obstacle
      - 'PlasticBox_N'    → Heavy obstacle
      - 'Cardbox_N'       → Light obstacle
    """
    objects    = ["r1 r2 - robot"]
    init_state = [
        f"(rAt r1 {obj2pos['Forklift_0']})",
        f"(rAt r2 {obj2pos['Forklift_1']})",
        "(handempty r1)", "(handempty r2)",
        f"({r1_direction} r1)", f"({r2_direction} r2)",
    ]
    goal = [
        f"(rAt r1 {obj2pos['Goal_0']})",
        f"(rAt r2 {obj2pos.get('Goal_1', obj2pos['Goal_0'])})",
    ]
    pos_occupied = []

    for obj, pos in obj2pos.items():
        if obj in ("Goal_0", "Goal_1", "Forklift_0", "Forklift_1"):
            continue
        if obj.startswith("Pallet_"):
            continue  # Pallet is paired with Cardbox; skip as separate object

        if obj.startswith("IndustrialBox_"):
            obj_label = obj  # keep original name
            objects.append(f"{obj_label} - obstacle")
            init_state += [
                f"(oAt {obj_label} {pos})",
                f"(isExtraHeavy {obj_label})",
                f"(isMoveable {obj_label})",
                f"(onGround {obj_label})",
                f"(clear {obj_label})",
            ]
            pos_occupied.append(pos)
        elif obj.startswith("PlasticBox_"):
            obj_label = obj
            objects.append(f"{obj_label} - obstacle")
            init_state += [
                f"(oAt {obj_label} {pos})",
                f"(isHeavy {obj_label})",
                f"(isMoveable {obj_label})",
                f"(onGround {obj_label})",
                f"(clear {obj_label})",
            ]
            pos_occupied.append(pos)
        elif obj.startswith("Cardbox_"):
            obj_label = obj
            objects.append(f"{obj_label} - obstacle")
            init_state += [
                f"(oAt {obj_label} {pos})",
                f"(isLight {obj_label})",
                f"(isMoveable {obj_label})",
                f"(onGround {obj_label})",
                f"(clear {obj_label})",
            ]
            pos_occupied.append(pos)

    for pos, coord in pos_dict.items():
        objects.append(f"{pos} - pos")
        if pos not in pos_occupied:
            init_state.append(f"(posEmpty {pos})")

    for pos_1, coord_1 in pos_dict.items():
        for pos_2, coord_2 in pos_dict.items():
            if pos_1 == pos_2:
                continue
            dis = distance(coord_1, coord_2)
            x1, y1 = coord_1
            x2, y2 = coord_2
            if dis < 2.1 * radius:
                if y1 > y2 and abs(x1 - x2) <= abs(y1 - y2):
                    init_state.append(f"(upTo {pos_1} {pos_2})")
                elif y1 < y2 and abs(x1 - x2) <= abs(y1 - y2):
                    init_state.append(f"(downTo {pos_1} {pos_2})")
                elif x1 < x2 and abs(y1 - y2) <= abs(x1 - x2):
                    init_state.append(f"(leftTo {pos_1} {pos_2})")
                elif x1 > x2 and abs(y1 - y2) <= abs(x1 - x2):
                    init_state.append(f"(rightTo {pos_1} {pos_2})")
            elif dis < 2.2 * radius:
                if y1 > y2 and abs(x1 - x2) * 2 <= abs(y1 - y2):
                    init_state.append(f"(upTo {pos_1} {pos_2})")
                elif y1 < y2 and abs(x1 - x2) * 2 <= abs(y1 - y2):
                    init_state.append(f"(downTo {pos_1} {pos_2})")
                elif x1 < x2 and abs(y1 - y2) * 2 <= abs(x1 - x2):
                    init_state.append(f"(leftTo {pos_1} {pos_2})")
                elif x1 > x2 and abs(y1 - y2) * 2 <= abs(x1 - x2):
                    init_state.append(f"(rightTo {pos_1} {pos_2})")

    pddl_str = (
        "(define (problem mazenamo_multi_problem)\n"
        "    (:domain mazenamo_multi)\n"
        "    (:objects\n\t\t{}\n    )\n"
        "    (:init\n\t\t{}\n    )\n"
        "    (:goal (and\n\t\t{}\n    ))\n"
        ")"
    ).format(
        "\n\t\t".join(objects),
        "\n\t\t".join(init_state),
        "\n\t\t".join(goal),
    )

    with open(tmp_pddl_path, "w") as f:
        f.write(pddl_str)
    return pddl_str


def link_multi_pddl_file_to_pddlgym(tmp_pddl_path):
    """Symlink a single-problem PDDL into the pddlgym mazenamo_multi_test dir."""
    import shutil
    test_dir = f"{os.getcwd()}/pddlgym/pddl/mazenamo_multi_test"
    if os.path.islink(test_dir):
        os.unlink(test_dir)
    elif os.path.isdir(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir, exist_ok=True)
    dest = f"{test_dir}/multi_problem_0.pddl"
    if os.path.exists(dest):
        os.remove(dest)
    os.symlink(os.path.abspath(tmp_pddl_path), dest)


def get_isaacsim_action_list_multi(plan, pos_dict, obj2pos=None):
    """Convert a mazenamo_multi PDDL plan to Isaac Sim action dicts.

    Handles all single-robot actions (turn/move/push/pickup/place) plus
    cooperative actions (coopp, coopcarry).

    obj2pos: optional dict mapping USD prim names → PDDL pos names.
             Used to resolve obstacle PDDL names (e.g. 'o8') to USD prim
             paths (e.g. '/World/IndustrialBox_0') for coop position tracking.

    Each action dict has:
      'action_name': str
      'robot': 'r1' | 'r2' | 'both'
      + action-specific position keys
    """
    # Build reverse map: PDDL pos_name → USD prim path for obstacles
    pos_to_prim = {}
    if obj2pos:
        for prim_name, pos_name in obj2pos.items():
            if prim_name.startswith(("IndustrialBox_", "PlasticBox_", "Cardbox_")):
                pos_to_prim[pos_name] = f"/World/{prim_name}"

    isaacsim_action_list = []

    for action in plan:
        action_str = action.__str__().lower()
        raw_vars   = re.findall(r'\(([^)]+)', action.__str__())[0].split(',')
        # Strip type annotations: "r1:robot" → "r1"
        vars = [v.strip().split(':')[0] for v in raw_vars]

        # ── Turn ──────────────────────────────────────────────────────────────
        if "turnleft" in action_str or "turnright" in action_str:
            isaacsim_action_list.append({
                "action_name": "turn",
                "robot": vars[0],
            })

        # ── Move ──────────────────────────────────────────────────────────────
        elif "moveforward" in action_str:
            x1, y1 = pos_dict[vars[1]]
            x2, y2 = pos_dict[vars[2]]
            isaacsim_action_list.append({
                "action_name": "move",
                "robot": vars[0],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })

        # ── Push (single robot, non-EH) ───────────────────────────────────────
        elif "pushobstacle" in action_str:
            x1, y1 = pos_dict[vars[2]]
            x2, y2 = pos_dict[vars[3]]
            x3, y3 = pos_dict[vars[4]]
            # vars[3] is the box's initial PDDL position → resolve to USD prim path
            o_prim_path = pos_to_prim.get(vars[3], f"/World/{vars[1]}")
            isaacsim_action_list.append({
                "action_name": "push",
                "robot": vars[0],
                "o": vars[1],
                "o_prim": o_prim_path,
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
                "p3": Gf.Vec3d(x3, y3, 0.0),
            })

        # ── CoopPushTrain ─────────────────────────────────────────────────────
        elif "cooppushtrain" in action_str:
            # vars: r1, r2, o, p_r2, p_r1, p_box, p_dest
            xr2, yr2 = pos_dict[vars[3]]
            xr1, yr1 = pos_dict[vars[4]]
            xb,  yb  = pos_dict[vars[5]]
            xd,  yd  = pos_dict[vars[6]]
            o_prim_path = pos_to_prim.get(vars[5], f"/World/{vars[2]}")
            isaacsim_action_list.append({
                "action_name": "coopp",
                "robot": "both",
                "r1": vars[0], "r2": vars[1],
                "o": vars[2],
                "o_prim": o_prim_path,
                "p_r2":  Gf.Vec3d(xr2, yr2, 0.0),
                "p_r1":  Gf.Vec3d(xr1, yr1, 0.0),
                "p_box": Gf.Vec3d(xb,  yb,  0.0),
                "p_dest":Gf.Vec3d(xd,  yd,  0.0),
            })

        # ── CoopCarrySandwich ─────────────────────────────────────────────────
        elif "coopcarrysandwich" in action_str:
            # vars: r1_front, r2_back, o, p_dest, p_r1, p_box, p_r2
            xd,  yd  = pos_dict[vars[3]]
            xr1, yr1 = pos_dict[vars[4]]
            xb,  yb  = pos_dict[vars[5]]
            xr2, yr2 = pos_dict[vars[6]]
            o_prim_path = pos_to_prim.get(vars[5], f"/World/{vars[2]}")
            isaacsim_action_list.append({
                "action_name": "coopcarry",
                "robot": "both",
                "r1_front": vars[0], "r2_back": vars[1],
                "o": vars[2],
                "o_prim": o_prim_path,
                "p_dest": Gf.Vec3d(xd,  yd,  0.0),
                "p_r1":   Gf.Vec3d(xr1, yr1, 0.0),
                "p_box":  Gf.Vec3d(xb,  yb,  0.0),
                "p_r2":   Gf.Vec3d(xr2, yr2, 0.0),
            })

        # ── Pickup ────────────────────────────────────────────────────────────
        elif "pickupfromground" in action_str:
            x1, y1 = pos_dict[vars[2]]
            x2, y2 = pos_dict[vars[3]]
            # p2 (vars[3]) is where the robot approaches the box → box prim is there
            o_prim_path = pos_to_prim.get(vars[3], f"/World/{vars[1]}")
            isaacsim_action_list.append({
                "action_name": "pickup",
                "robot": vars[0],
                "o": vars[1],
                "o_prim": o_prim_path,
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })

        elif "pickupfromobstacle" in action_str:
            x1, y1 = pos_dict[vars[3]]
            x2, y2 = pos_dict[vars[4]]
            # p2 (vars[4]) is the approach/box position
            o_prim_path = pos_to_prim.get(vars[4], f"/World/{vars[1]}")
            isaacsim_action_list.append({
                "action_name": "pickup",
                "robot": vars[0],
                "o": vars[1],
                "o_prim": o_prim_path,
                "support": vars[2],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })

        # ── Place ─────────────────────────────────────────────────────────────
        elif "placeonground" in action_str:
            x1, y1 = pos_dict[vars[2]]
            x2, y2 = pos_dict[vars[3]]
            isaacsim_action_list.append({
                "action_name": "placeonground",
                "robot": vars[0],
                "o": vars[1],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })

        elif "placeonobstacle" in action_str:
            x1, y1 = pos_dict[vars[3]]
            x2, y2 = pos_dict[vars[4]]
            isaacsim_action_list.append({
                "action_name": "placeonobstacle",
                "robot": vars[0],
                "o1": vars[1], "o2": vars[2],
                "p1": Gf.Vec3d(x1, y1, 0.0),
                "p2": Gf.Vec3d(x2, y2, 0.0),
            })

    return isaacsim_action_list


def _snap_to_cardinal(diff: Gf.Vec3d) -> Gf.Vec3d:
    """Return a unit vector in the nearest cardinal direction (±X or ±Y).

    Used to force pickup/place approaches along grid axes so forks enter the
    box straight-on rather than diagonally.
    """
    dx, dy = float(diff[0]), float(diff[1])
    if abs(dx) >= abs(dy):
        return Gf.Vec3d(1.0 if dx >= 0 else -1.0, 0.0, 0.0)
    return Gf.Vec3d(0.0, 1.0 if dy >= 0 else -1.0, 0.0)


def _get_prim_world_position(stage, prim_path: str):
    """Return the world-space (x, y) center of a prim."""
    from pxr import UsdGeom, Usd
    bbox_cache  = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    prim        = stage.GetPrimAtPath(prim_path)
    bound       = bbox_cache.ComputeWorldBound(prim)
    aligned_box = bound.ComputeAlignedBox()
    center      = (aligned_box.GetMin() + aligned_box.GetMax()) * 0.5
    return Gf.Vec3d(center[0], center[1], center[2])


class MultiRobotController:
    """Coordinates two ForkliftControllers for single-robot and coop actions.

    Action list comes from get_isaacsim_action_list_multi().
    """

    COOP_ARRIVAL_THRESHOLD = 0.3   # metres — box close enough to dest

    def __init__(self, stage, r1_prim, r2_prim, motion_planner=None, **kwargs):
        self.stage = stage
        self.r1 = ForkliftController(stage, r1_prim, **kwargs,
                                      _robot_body_path="/World/Forklift_0/body")
        self.r2 = ForkliftController(stage, r2_prim, **kwargs,
                                      _robot_body_path="/World/Forklift_1/body")

        self.action_idx    = 0
        self._coop_done    = False
        self._coop_steps   = 0
        self._action_steps = 0
        self.MAX_ACTION_STEPS = 8000

        # LLM motion planner (None → use hardcoded primitives as fallback)
        self.motion_planner = motion_planner
        # Per-action LLM step queue: list of step dicts, index into it
        self._llm_steps     = None   # None = not yet planned for this action
        self._llm_step_idx  = 0

    def step(self, action_list):
        if self.action_idx >= len(action_list):
            return

        action = action_list[self.action_idx]
        name   = action["action_name"]
        robot  = action.get("robot", "r1")

        self._action_steps += 1

        # ── Refresh transforms first so cargo tracking uses current pose ──────
        self.r1._update_transform()
        self.r2._update_transform()

        # ── Keep kinematic cargo glued to forks every frame ───────────────────
        self.r1.update_cargo()
        self.r2.update_cargo()

        # ── LLM motion planner path ───────────────────────────────────────────
        if (self.motion_planner is not None
                and name not in ("turn", "coopp", "coopp_side", "coopcarry")):
            done = self._step_llm(action)
        # ── Hardcoded fallback / cooperative dispatch ─────────────────────────
        elif name == "turn":
            done = True
        elif robot in ("r1", action.get("r1", "")):
            done = self._step_single(self.r1, action)
        elif robot == "r2":
            done = self._step_single(self.r2, action)
        elif robot == "both":
            if name == "coopp":
                done = self._coopp_step(action)
            elif name == "coopcarry":
                done = self._coopcarry_step(action)
            elif name == "coopp_side":
                done = self._coopp_step(action)
            else:
                done = True
        else:
            done = True

        if not done and self._action_steps >= self.MAX_ACTION_STEPS:
            print(f"[WARN] Action '{name}' idx={self.action_idx} timed out after "
                  f"{self._action_steps} steps — skipping", flush=True)
            ctrl = self.r2 if robot == "r2" else self.r1
            ctrl._reset_action_state()
            done = True

        if done:
            self.action_idx += 1
            self._action_steps = 0
            self._coop_done   = False
            self._coop_steps  = 0
            self._llm_steps   = None
            self._llm_step_idx = 0

    def _step_llm(self, action: dict) -> bool:
        """Execute action via LLM-generated step sequence."""
        robot = action.get("robot", "r1")
        ctrl  = self.r2 if robot == "r2" else self.r1

        # First call for this action: ask LLM to plan it
        if self._llm_steps is None:
            r1_pos = (self.r1.translation[0], self.r1.translation[1])
            r2_pos = (self.r2.translation[0], self.r2.translation[1])
            steps  = self.motion_planner.plan_action(action, r1_pos, r2_pos)
            # False sentinel = fallback mode; non-empty list = LLM steps to execute
            self._llm_steps = steps if steps else False

        # Fallback mode: delegate to hardcoded controller every frame
        if self._llm_steps is False:
            return self._step_single(ctrl, action)

        # All LLM steps done
        if self._llm_step_idx >= len(self._llm_steps):
            return True

        # Execute current LLM step
        ctrl._update_transform()
        step = self._llm_steps[self._llm_step_idx]
        done = ctrl.exec_step(step)
        if done:
            self._llm_step_idx += 1
        return self._llm_step_idx >= len(self._llm_steps)

    def _step_single(self, ctrl: ForkliftController, action):
        name = action["action_name"]
        if name == "move":
            return ctrl.move(action["p1"], action["p2"])
        elif name == "push":
            return ctrl.push(action["o"], action["p1"], action["p2"], action["p3"])
        elif name == "pickup":
            return ctrl.pickup(action["o"], action["p1"], action["p2"])
        elif name == "placeonground":
            return ctrl.place(action["o"], None, action["p1"], action["p2"],
                              mode="placeonground")
        elif name == "placeonobstacle":
            return ctrl.place(action["o1"], action["o2"], action["p1"], action["p2"],
                              mode="placeonobstacle")
        return True

    # Steps to complete one coop action when position-based tracking is unavailable
    COOP_MAX_STEPS = 600

    def _coopp_step(self, action):
        """CoopPushTrain: both robots drive forward simultaneously."""
        done = self._coop_reached_dest(action["o_prim"], action["p_dest"])
        if done:
            self._stop_robot(self.r1)
            self._stop_robot(self.r2)
            return True
        self._drive_forward(self.r1)
        self._drive_forward(self.r2)
        self._coop_steps += 1
        return False

    def _coopcarry_step(self, action):
        """CoopCarrySandwich: r1_front retreats, r2_back advances — box sandwiched."""
        done = self._coop_reached_dest(action["o_prim"], action["p_dest"])
        if done:
            self._stop_robot(self.r1)
            self._stop_robot(self.r2)
            return True
        self._drive_forward(self.r1)
        self._drive_forward(self.r2)
        self._coop_steps += 1
        return False

    def _coop_reached_dest(self, o_prim_path: str, dest: "Gf.Vec3d") -> bool:
        """Return True when the obstacle is near dest, or max steps elapsed."""
        if self._coop_steps >= self.COOP_MAX_STEPS:
            return True
        try:
            box_pos = _get_prim_world_position(self.stage, o_prim_path)
            dist = (Gf.Vec3d(box_pos[0], box_pos[1], 0) - dest).GetLength()
            return dist < self.COOP_ARRIVAL_THRESHOLD
        except Exception:
            # Prim not found — rely on step counter only
            return False

    @staticmethod
    def _drive_forward(ctrl: ForkliftController):
        ctrl.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(0)
        ctrl.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(
            -ctrl.SPEED_BACK_WHEEL_MOVE)

    @staticmethod
    def _stop_robot(ctrl: ForkliftController):
        ctrl.back_wheel_drive_drive_api.GetTargetVelocityAttr().Set(0)
        ctrl.back_wheel_swivel_drive_api.GetTargetPositionAttr().Set(0)


class ObstacleClassifier:
    """Force-based EH / Heavy / Light obstacle classifier for Isaac Sim.

    The robot approaches an obstacle and applies a fixed push force for
    PROBE_STEPS simulation steps.  Obstacle displacement is measured and
    compared against thresholds to classify difficulty.

    Classification result:
        'ExtraHeavy'  — single robot cannot move it  (needs cooperative action)
        'Heavy'       — single robot can push slowly
        'Light'       — single robot pushes easily

    Usage inside the simulation loop (state machine):
        result = classifier.probe(stage, o_name, approach_3d_pos, obstacle_3d_pos)
        if result is not None:     # classification complete
            label = result         # 'ExtraHeavy' | 'Heavy' | 'Light'
    """

    EH_THRESHOLD   = 0.05   # metres displacement → ExtraHeavy
    H_THRESHOLD    = 0.20   # metres displacement → Heavy (else Light)
    PROBE_STEPS    = 120    # sim steps to probe

    STATE_IDLE       = "idle"
    STATE_APPROACH   = "approach"
    STATE_PROBING    = "probing"
    STATE_DONE       = "done"

    def __init__(self, robot_ctrl: ForkliftController, stage):
        self.ctrl  = robot_ctrl
        self.stage = stage
        self._state        = self.STATE_IDLE
        self._probe_count  = 0
        self._initial_pos  = None
        self._result       = None

    def reset(self):
        self._state       = self.STATE_IDLE
        self._probe_count = 0
        self._initial_pos = None
        self._result      = None

    def probe(self, o_name: str, approach_pos: Gf.Vec3d, obstacle_pos: Gf.Vec3d):
        """Call every simulation step. Returns classification string when done, else None."""
        if self._state == self.STATE_DONE:
            return self._result

        if self._state == self.STATE_IDLE:
            self._state = self.STATE_APPROACH
            self._result = None

        if self._state == self.STATE_APPROACH:
            self.ctrl._update_transform()
            done = self.ctrl.move(self.ctrl.translation, approach_pos)
            if done:
                self._state       = self.STATE_PROBING
                self._probe_count = 0
                o_pos             = _get_prim_world_position(
                    self.stage, f"/World/{o_name}")
                self._initial_pos = Gf.Vec3d(o_pos[0], o_pos[1], 0)

        if self._state == self.STATE_PROBING:
            # Apply forward push for PROBE_STEPS steps
            if self._probe_count < self.PROBE_STEPS:
                MultiRobotController._drive_forward(self.ctrl)
                self._probe_count += 1
            else:
                # Measure displacement
                MultiRobotController._stop_robot(self.ctrl)
                o_pos = _get_prim_world_position(
                    self.stage, f"/World/{o_name}")
                curr_pos = Gf.Vec3d(o_pos[0], o_pos[1], 0)
                displacement = (curr_pos - self._initial_pos).GetLength()

                if displacement < self.EH_THRESHOLD:
                    self._result = "ExtraHeavy"
                elif displacement < self.H_THRESHOLD:
                    self._result = "Heavy"
                else:
                    self._result = "Light"

                self._state = self.STATE_DONE
                return self._result

        return None


def classify_obstacle_by_mass(stage, obj_name: str) -> str:
    """Classify an obstacle by reading its rigid body mass from the USD physics scene.

    Thresholds (kg):
        mass >= 150  → 'ExtraHeavy'   (IndustrialBox, set to 200 kg)
        mass >= 50   → 'Heavy'         (PlasticBox,    set to 100 kg)
        else         → 'Light'         (Cardbox,       set to 20  kg)
    """
    prim_path = f"/World/{obj_name}"
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return "Unknown"
    mass_api = UsdPhysics.MassAPI(prim)
    if not mass_api:
        return "Unknown"
    mass = mass_api.GetMassAttr().Get()
    if mass is None:
        return "Unknown"
    if mass >= 150.0:
        return "ExtraHeavy"
    if mass >= 50.0:
        return "Heavy"
    return "Light"
