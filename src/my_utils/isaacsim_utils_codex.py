"""Codex-side Isaac Sim execution helpers for CRANE.

This module intentionally does not modify the existing forklift controller.
It provides a USD-pose kinematic executor for concept validation only. It does
not command Spot joints, gait, balance, or contact forces. A physics-valid Spot
path should wrap Isaac Sim's official SpotFlatTerrainPolicy and use this module
only as the symbolic-to-primitive reference.
"""

from __future__ import annotations

import math

import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics


ROBOT_PREFIX_CANDIDATES = (
    "RobotDog",
    "UnitreeGo2",
    "Go2",
    "Spot",
    "ANYmal",
    "Anymal",
    "Forklift",
)


def find_robot_prim(stage, index: int):
    """Find a robot prim without assuming a specific robot asset."""
    for prefix in ROBOT_PREFIX_CANDIDATES:
        prim = stage.GetPrimAtPath(f"/World/{prefix}_{index}")
        if prim.IsValid():
            return prim
    return None


def normalize_robot_object_names(obj2pos: dict) -> dict:
    """Expose robot-dog prim positions under Forklift_0/Forklift_1 aliases.

    Existing PDDL conversion code uses Forklift_0/Forklift_1 as the simulator
    object names for r1/r2. The aliases keep that code unchanged while allowing
    Codex scenes to use RobotDog_0/RobotDog_1 or similar prim names.
    """
    out = dict(obj2pos)
    for idx in (0, 1):
        legacy = f"Forklift_{idx}"
        if legacy in out:
            continue
        for prefix in ROBOT_PREFIX_CANDIDATES:
            candidate = f"{prefix}_{idx}"
            if candidate in out:
                out[legacy] = out[candidate]
                break
    return out


def set_prim_kinematic(stage, prim_path: str, enabled: bool):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rb = UsdPhysics.RigidBodyAPI(prim)
    else:
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    attr = rb.GetKinematicEnabledAttr()
    if not attr:
        attr = rb.CreateKinematicEnabledAttr()
    attr.Set(enabled)


def get_prim_world_position(stage, prim_path: str) -> Gf.Vec3d:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Invalid prim path: {prim_path}")
    matrix = omni.usd.get_world_transform_matrix(prim)
    return Gf.Transform(matrix).GetTranslation()


def set_prim_world_pose(stage, prim_path: str, position: Gf.Vec3d, yaw_rad=None):
    """Set pose for root-level /World prims used by the generated scenes."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    xform = UsdGeom.Xformable(prim)
    matrix = Gf.Matrix4d(1.0)
    if yaw_rad is not None:
        matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0),
                                     math.degrees(yaw_rad)))
    matrix.SetTranslate(Gf.Vec3d(position[0], position[1], position[2]))

    # Referenced robot assets such as Spot may arrive with an xform op stack
    # that XformCommonAPI cannot normalize. Use a single matrix op instead.
    transform_op = None
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
            transform_op = op
            break
    if transform_op is None:
        xform.ClearXformOpOrder()
        transform_op = xform.AddTransformOp()
    transform_op.Set(matrix)


def _xy(vec) -> Gf.Vec3d:
    return Gf.Vec3d(float(vec[0]), float(vec[1]), 0.0)


def _object_prim_path(action: dict) -> str:
    if "o_prim" in action:
        return action["o_prim"]
    name = action.get("o", action.get("o1", ""))
    return f"/World/{name}" if name else ""


class KinematicRobotDogController:
    """Small primitive executor for robot-dog obstacle-clearing experiments.

    The controller moves the robot root prim directly and, for clearing or
    relocation actions, temporarily marks the obstacle kinematic and moves it
    with the robot/front manipulator concept.
    This gives a deterministic physical-execution baseline while richer gait,
    contact, arm, and head controllers are still being developed.
    """

    ARRIVAL_THRESHOLD = 0.08

    def __init__(self, stage, robot_prim, name: str, speed_mps=2.2,
                 manage_physics=True):
        if robot_prim is None or not robot_prim.IsValid():
            raise ValueError(f"Invalid robot prim for {name}")
        self.stage = stage
        self.prim = robot_prim
        self.name = name
        self.prim_path = robot_prim.GetPath().pathString
        self.speed_mps = speed_mps
        self.manage_physics = manage_physics
        self.dt = 1.0 / 60.0
        self._phase = None
        self._cargo_path = None
        self._cargo_offset = Gf.Vec3d(0.0, 0.0, 0.0)

    @property
    def translation(self) -> Gf.Vec3d:
        return get_prim_world_position(self.stage, self.prim_path)

    def reset_action(self):
        self._phase = None
        self._release_cargo()

    def update_cargo(self):
        if not self._cargo_path:
            return
        pos = self.translation + self._cargo_offset
        set_prim_world_pose(self.stage, self._cargo_path, pos)

    def _move_toward(self, target: Gf.Vec3d) -> bool:
        cur = self.translation
        diff = _xy(target) - _xy(cur)
        dist = diff.GetLength()
        if dist <= self.ARRIVAL_THRESHOLD:
            set_prim_world_pose(
                self.stage, self.prim_path,
                Gf.Vec3d(target[0], target[1], cur[2]),
            )
            self.update_cargo()
            return True
        step = min(dist, self.speed_mps * self.dt)
        direction = diff / max(dist, 1e-9)
        nxt = Gf.Vec3d(cur[0] + direction[0] * step,
                       cur[1] + direction[1] * step,
                       cur[2])
        yaw = math.atan2(direction[1], direction[0])
        set_prim_world_pose(self.stage, self.prim_path, nxt, yaw_rad=yaw)
        self.update_cargo()
        return False

    def _attach_cargo(self, prim_path: str):
        if not prim_path:
            return
        try:
            cargo_pos = get_prim_world_position(self.stage, prim_path)
        except ValueError:
            return
        if self.manage_physics:
            set_prim_kinematic(self.stage, prim_path, True)
        self._cargo_path = prim_path
        self._cargo_offset = cargo_pos - self.translation

    def _release_cargo(self):
        if self._cargo_path:
            if self.manage_physics:
                set_prim_kinematic(self.stage, self._cargo_path, False)
        self._cargo_path = None
        self._cargo_offset = Gf.Vec3d(0.0, 0.0, 0.0)

    def move(self, _p1, p2) -> bool:
        return self._move_toward(p2)

    def push(self, action: dict) -> bool:
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"

        if self._phase == "approach":
            if not self._move_toward(action["p1"]):
                return False
            self._attach_cargo(obj_path)
            self._phase = "push"

        if self._phase == "push":
            done = self._move_toward(action["p3"])
            if done:
                self._release_cargo()
                self._phase = None
            return done
        return False

    def pickup(self, action: dict) -> bool:
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"

        if self._phase == "approach":
            if not self._move_toward(action["p2"]):
                return False
            self._attach_cargo(obj_path)
            self._phase = "carry"

        if self._phase == "carry":
            return self._move_toward(action["p1"])
        return False

    def place(self, action: dict) -> bool:
        if self._phase is None:
            self._phase = "place"
        done = self._move_toward(action["p2"])
        if done:
            self._release_cargo()
            self._phase = None
        return done


class CodexMultiRobotDogController:
    """Coordinates two kinematic robot-dog obstacle-clearing controllers."""

    COOP_THRESHOLD = 0.12

    def __init__(self, stage, r1_prim, r2_prim, speed_mps=2.2,
                 max_action_steps=2400, manage_physics=True):
        self.stage = stage
        self.manage_physics = manage_physics
        self.r1 = KinematicRobotDogController(
            stage, r1_prim, "r1", speed_mps, manage_physics=manage_physics,
        )
        self.r2 = KinematicRobotDogController(
            stage, r2_prim, "r2", speed_mps, manage_physics=manage_physics,
        )
        self.action_idx = 0
        self._action_steps = 0
        self._phase = None
        self._coop_object = None
        self._coop_object_kinematic = False
        self.max_action_steps = max_action_steps

    def step(self, action_list):
        if self.action_idx >= len(action_list):
            return
        action = action_list[self.action_idx]
        self._action_steps += 1

        name = action["action_name"]
        robot = action.get("robot", "r1")
        if name == "turn":
            done = True
        elif robot == "both":
            done = self._step_coop(action)
        else:
            ctrl = self.r2 if robot == "r2" else self.r1
            done = self._step_single(ctrl, action)

        self.r1.update_cargo()
        self.r2.update_cargo()

        if not done and self._action_steps >= self.max_action_steps:
            print(f"[CodexDog] action timeout; skipping {name}", flush=True)
            done = True

        if done:
            self.action_idx += 1
            self._action_steps = 0
            self._phase = None
            if self._coop_object:
                if self.manage_physics:
                    set_prim_kinematic(self.stage, self._coop_object, False)
            self._coop_object = None
            self._coop_object_kinematic = False
            self.r1.reset_action()
            self.r2.reset_action()

    def _step_single(self, ctrl: KinematicRobotDogController, action: dict) -> bool:
        name = action["action_name"]
        if name == "move":
            return ctrl.move(action["p1"], action["p2"])
        if name == "push":
            return ctrl.push(action)
        if name == "pickup":
            return ctrl.pickup(action)
        if name in ("placeonground", "placeonobstacle"):
            return ctrl.place(action)
        return True

    def _step_coop(self, action: dict) -> bool:
        if self._phase is None:
            self._phase = "formation"

        if self._phase == "formation":
            r1_done = self.r1.move(None, action["p_r1"])
            r2_target = action.get("p_r2", action["p_r1"])
            r2_done = self.r2.move(None, r2_target)
            if not (r1_done and r2_done):
                return False
            self._coop_object = _object_prim_path(action)
            if self.manage_physics:
                set_prim_kinematic(self.stage, self._coop_object, True)
            self._coop_object_kinematic = True
            self._phase = "transport"

        dest = action["p_dest"]
        try:
            box_pos = get_prim_world_position(self.stage, self._coop_object)
            diff = _xy(dest) - _xy(box_pos)
            dist = diff.GetLength()
        except Exception:
            return True

        if dist < self.COOP_THRESHOLD:
            set_prim_world_pose(
                self.stage, self._coop_object,
                Gf.Vec3d(dest[0], dest[1], box_pos[2]),
            )
            if self.manage_physics:
                set_prim_kinematic(self.stage, self._coop_object, False)
            self._coop_object_kinematic = False
            return True

        step = min(dist, self.r1.speed_mps * self.r1.dt)
        direction = diff / max(dist, 1e-9)
        delta = Gf.Vec3d(direction[0] * step, direction[1] * step, 0.0)
        set_prim_world_pose(self.stage, self._coop_object, box_pos + delta)

        for ctrl in (self.r1, self.r2):
            cur = ctrl.translation
            yaw = math.atan2(direction[1], direction[0])
            set_prim_world_pose(
                self.stage, ctrl.prim_path,
                Gf.Vec3d(cur[0] + delta[0], cur[1] + delta[1], cur[2]),
                yaw_rad=yaw,
            )
        return False
