"""Codex-side Isaac Sim execution helpers for CRANE.

Two controller tiers:
  - KinematicRobotDogController: USD-pose teleport (fast baseline, no physics fidelity)
  - RLRobotDogController: RSL-RL pre-trained locomotion policy via Isaac Sim articulation
    (physics-valid walking using official Isaac Lab ANYmal C / Spot checkpoints)

The RL controller uses the pre-trained flat-terrain velocity-tracking policies from:
  Isaac-Velocity-Flat-Anymal-C-v0 / Isaac-Velocity-Flat-Spot-v0
  https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/...
  /PretrainedCheckpoints/2.0.0/rsl_rl/{task}/checkpoint.pt
"""

from __future__ import annotations

import math

import numpy as np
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
    """Freeze/unfreeze a rigid body for kinematic USD-pose control.

    Uses physics:rigidBodyEnabled = False (freeze) instead of kinematicEnabled
    because mesh-collider bodies without SDF cannot be set kinematic in PhysX,
    causing 'PxRigidBody::setRigidBodyFlag: dynamic meshes not supported' errors.
    With rigidBodyEnabled=False, PhysX ignores the body entirely so USD xform
    updates from set_prim_world_pose take effect immediately.
    """
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(prim)
    # enabled=True  → freeze body (disable physics, allow USD-pose override)
    # enabled=False → unfreeze body (re-enable physics simulation)
    prim.GetAttribute("physics:rigidBodyEnabled").Set(not enabled)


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
    """Kinematic executor for robot-dog obstacle-clearing experiments.

    Three interaction modes match the CRANE obstacle tiers:
      - Light (Cardbox)        → pickup/place via face manipulator (ARM_REACH offset)
      - Heavy (PlasticBox)     → single-robot push (PUSH_CONTACT offset)
      - ExtraHeavy (IndustrialBox) → handled by CodexMultiRobotDogController._step_coop

    Cargo is tracked in robot body-frame so the carried object stays in front of
    the robot face correctly even during turns (world-frame tracking would drift).
    """

    ARRIVAL_THRESHOLD = 0.08   # m — position arrival tolerance
    ARM_REACH   = 0.60         # m — face manipulator tip distance from robot centre
    PUSH_CONTACT = 0.55        # m — front contact pad distance from robot centre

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
        self._cargo_body_offset = (0.0, 0.0, 0.0)  # (bx, by, bz) in robot body frame
        self._yaw = 0.0                              # current heading (radians)

    @property
    def translation(self) -> Gf.Vec3d:
        return get_prim_world_position(self.stage, self.prim_path)

    def reset_action(self):
        self._phase = None
        self._release_cargo()

    def update_cargo(self):
        """Reposition attached cargo using body-frame offset rotated by current yaw."""
        if not self._cargo_path:
            return
        bx, by, bz = self._cargo_body_offset
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        wx = cy * bx - sy * by
        wy = sy * bx + cy * by
        pos = Gf.Vec3d(
            self.translation[0] + wx,
            self.translation[1] + wy,
            self.translation[2] + bz,
        )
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
        self._yaw = math.atan2(float(direction[1]), float(direction[0]))
        set_prim_world_pose(self.stage, self.prim_path, nxt, yaw_rad=self._yaw)
        self.update_cargo()
        return False

    def _attach_cargo(self, prim_path: str, body_x: float = None):
        """Attach cargo kinematically.

        body_x: fixed forward body-frame offset (ARM_REACH or PUSH_CONTACT).
                If None, use current world-to-body offset (preserves exact position).
        """
        if not prim_path:
            return
        try:
            cargo_pos = get_prim_world_position(self.stage, prim_path)
        except ValueError:
            return
        if self.manage_physics:
            set_prim_kinematic(self.stage, prim_path, True)
        self._cargo_path = prim_path

        robot_pos = self.translation
        if body_x is not None:
            # Fixed arm/contact offset: item appears body_x metres in front
            self._cargo_body_offset = (body_x, 0.0, 0.0)
        else:
            # Preserve actual world offset → body frame
            dx = float(cargo_pos[0] - robot_pos[0])
            dy = float(cargo_pos[1] - robot_pos[1])
            dz = float(cargo_pos[2] - robot_pos[2])
            cy = math.cos(-self._yaw)
            sy = math.sin(-self._yaw)
            self._cargo_body_offset = (cy * dx - sy * dy, sy * dx + cy * dy, dz)

    def _release_cargo(self):
        if self._cargo_path:
            if self.manage_physics:
                set_prim_kinematic(self.stage, self._cargo_path, False)
        self._cargo_path = None
        self._cargo_body_offset = (0.0, 0.0, 0.0)

    def move(self, _p1, p2) -> bool:
        return self._move_toward(p2)

    def push(self, action: dict) -> bool:
        """Single-robot body push: approach behind obstacle → attach at PUSH_CONTACT → drive to dest."""
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"

        if self._phase == "approach":
            if not self._move_toward(action["p1"]):
                return False
            self._attach_cargo(obj_path, body_x=self.PUSH_CONTACT)
            self._phase = "push"

        if self._phase == "push":
            done = self._move_toward(action["p3"])
            if done:
                self._release_cargo()
                self._phase = None
            return done
        return False

    def pickup(self, action: dict) -> bool:
        """Face-manipulator pickup: approach → attach at ARM_REACH → carry to dest."""
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"

        if self._phase == "approach":
            if not self._move_toward(action["p2"]):
                return False
            self._attach_cargo(obj_path, body_x=self.ARM_REACH)
            self._phase = "carry"

        if self._phase == "carry":
            done = self._move_toward(action["p1"])
            if done:
                self._release_cargo()
                self._phase = None
            return done
        return False

    def place(self, action: dict) -> bool:
        """Move to destination and release cargo (item was already attached via pickup)."""
        if self._phase is None:
            self._phase = "place"
        # Re-attach at arm reach if cargo lost (e.g. after action boundary)
        if not self._cargo_path:
            obj_path = _object_prim_path(action)
            self._attach_cargo(obj_path, body_x=self.ARM_REACH)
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
        """Cooperative push: both dogs flank the obstacle and push it to p_dest.

        Formation phase: r1 approaches p_r1, r2 approaches p_r2 (opposite sides).
        Transport phase: box and both robots move together toward p_dest.
        Each robot faces the push direction and is offset PUSH_CONTACT from the box.
        """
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
        push_yaw   = math.atan2(float(direction[1]), float(direction[0]))
        opp_yaw    = push_yaw + math.pi
        delta = Gf.Vec3d(direction[0] * step, direction[1] * step, 0.0)

        # Move box
        new_box = box_pos + delta
        set_prim_world_pose(self.stage, self._coop_object, new_box)

        # r1 stays PUSH_CONTACT behind box in push direction
        r1_offset = Gf.Vec3d(-direction[0] * KinematicRobotDogController.PUSH_CONTACT,
                             -direction[1] * KinematicRobotDogController.PUSH_CONTACT, 0.0)
        r1_pos = Gf.Vec3d(new_box[0] + r1_offset[0],
                          new_box[1] + r1_offset[1],
                          self.r1.translation[2])
        set_prim_world_pose(self.stage, self.r1.prim_path, r1_pos, yaw_rad=push_yaw)
        self.r1._yaw = push_yaw

        # r2 stays PUSH_CONTACT behind box in opposite direction
        r2_offset = Gf.Vec3d(direction[0] * KinematicRobotDogController.PUSH_CONTACT,
                             direction[1] * KinematicRobotDogController.PUSH_CONTACT, 0.0)
        r2_pos = Gf.Vec3d(new_box[0] + r2_offset[0],
                          new_box[1] + r2_offset[1],
                          self.r2.translation[2])
        set_prim_world_pose(self.stage, self.r2.prim_path, r2_pos, yaw_rad=opp_yaw)
        self.r2._yaw = opp_yaw

        return False


# ---------------------------------------------------------------------------
# Spot Policy Locomotion Controller (SpotFlatTerrainPolicy from Isaac Sim)
# ---------------------------------------------------------------------------

def _quat_wxyz_to_rot3x3(q):
    """(w, x, y, z) quaternion → 3x3 rotation matrix (numpy)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y)],
        [  2*(x*y + w*z), 1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [  2*(x*z - w*y),   2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float32)


def _build_actor_from_ckpt(checkpoint_path: str):
    """Load the actor MLP from an RSL-RL checkpoint file.

    Weights layout in checkpoint: actor.0.weight, actor.2.weight, ... (even indices)
    Activations between layers: ELU.
    """
    import torch

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ck["model_state_dict"]

    layers = []
    i = 0
    while f"actor.{i * 2}.weight" in state:
        w = state[f"actor.{i * 2}.weight"]
        b = state[f"actor.{i * 2}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=True)
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers.append(lin)
        if f"actor.{(i + 1) * 2}.weight" in state:
            layers.append(torch.nn.ELU())
        i += 1

    actor = torch.nn.Sequential(*layers)
    actor.eval()
    return actor


def _default_joint_pos_from_names(joint_names, robot_type: str) -> np.ndarray:
    """Compute Isaac Lab init_state joint positions given DOF names and robot type."""
    defaults = np.zeros(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        if robot_type == "anymal":
            # ANYmal C: HAA=0, front HFE=0.4, hind HFE=-0.4, front KFE=-0.8, hind KFE=0.8
            if "HAA" in name:
                defaults[i] = 0.0
            elif "F_HFE" in name:
                defaults[i] = 0.4
            elif "H_HFE" in name:
                defaults[i] = -0.4
            elif "F_KFE" in name:
                defaults[i] = -0.8
            elif "H_KFE" in name:
                defaults[i] = 0.8
        elif robot_type == "spot":
            # Spot: fl/hl_hx=+0.1, fr/hr_hx=-0.1, f*_hy=0.9, h*_hy=1.1, *_kn=-1.5
            n = name.lower()
            if n.endswith("_hx"):
                defaults[i] = 0.1 if n[1] == "l" else -0.1
            elif n.endswith("_hy"):
                defaults[i] = 0.9 if n[0] == "f" else 1.1
            elif n.endswith("_kn"):
                defaults[i] = -1.5
    return defaults


class SpotPolicyController:
    """Autonomous Spot agent with hierarchical navigation stack.

    Architecture (mirrors real ROS2 Nav2 + Spot deployment):

        Task Planner (CRANE)  →  assign(action)
              ↓  goal + task context
        TaskAwareNavigator  →  A* path + ORCA cmd_vel  (50 Hz, rendering rate)
              ↓  [vx, wz] body-frame velocity
        SpotFlatTerrainPolicy  →  joint torques         (500 Hz, physics rate)

    Physics-navigation decoupling:
      - physics_dt = 1/500 Hz  (SpotFlatTerrainPolicy PD stability requirement)
      - Navigation updates once per rendering frame (~50 Hz)
      - Isaac Sim runs ~10 physics substeps per rendering frame automatically
      - The policy is advanced via a registered SimulationContext physics callback

    Each robot operates independently: assign(action) to set goal, step() every
    rendering frame for navigation updates. When idle, robot holds standing pose.
    """

    ARRIVAL_THRESHOLD = 0.80    # m — arrival radius
                               # Must exceed ROBOT_RADIUS + BOX_RADIUS (0.45+0.30=0.75m);
                               # robot body physically cannot enter the contact zone.
    ARM_REACH   = 0.60
    PUSH_CONTACT = 0.55
    MAX_STEPS = 3000            # per-action rendering-frame budget (3000 @ 50Hz = 60s)

    # Box prim name keywords for occupancy grid building
    _BOX_KEYWORDS = ("Box", "Cardbox", "Pallet", "Obstacle", "Barrel", "Crate")

    def __init__(self, stage, robot_prim, name: str,
                 manage_physics: bool = True,
                 world_bounds=None):
        if robot_prim is None or not robot_prim.IsValid():
            raise ValueError(f"Invalid robot prim for {name}")
        self.stage = stage
        self.name = name
        self.prim_path = robot_prim.GetPath().pathString
        self.manage_physics = manage_physics
        # world_bounds for occupancy grid: ((min_x, min_y), (max_x, max_y))
        self._world_bounds = world_bounds or ((-20.0, -20.0), (20.0, 20.0))

        self._waypoint_ctrl = None
        self._navigator = None
        self._sibling: "SpotPolicyController | None" = None

        self._current_action = None
        self._action_steps = 0
        self._phase = None
        self._cargo_path = None
        self._cargo_body_offset = (0.0, 0.0, 0.0)
        self._yaw = 0.0
        self._nav_replan = True    # trigger A* replan on next nav step
        self._nav_target = None    # cached navigation target (x, y)
        self._fall_cooldown = 0    # frames remaining in post-fall stabilisation
        self._box_prim_paths: list = []     # pre-scanned at initialize()
        self._box_positions: dict = {}     # path -> (x, y); cached at initialize(), no runtime USD reads
        self._physics_cb_name = f"crane_spot_{name}"
        # dt for forward(): rendering_dt so PhysX runs 10 substeps per call
        # at physics_dt=1/500, rendering_dt=1/50.  Policy observations scale correctly.
        self.dt = 1.0 / 50.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self):
        """Bind SpotFlatTerrainPolicy + setup navigator. Call after sim.play()."""
        import numpy as np
        from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
        from my_utils.spot_policy import SpotPolicyWaypointController
        from my_utils.navigation import TaskAwareNavigator

        policy = SpotFlatTerrainPolicy(prim_path=self.prim_path, name=self.name)
        policy.initialize()
        self._waypoint_ctrl = SpotPolicyWaypointController(
            policy, name=self.name,
            max_vx=0.55, max_wz=0.45,
            stop_distance=self.ARRIVAL_THRESHOLD - 0.10,
        )

        # Corrective spawn: z=0.80 m prevents Spot from falling through the floor.
        try:
            robot = policy.robot
            pos, ori = robot.get_world_pose()
            robot.set_world_pose(
                position=np.array([float(pos[0]), float(pos[1]), 0.80], dtype=np.float64),
                orientation=np.asarray(ori, dtype=np.float64),
            )
            robot.set_linear_velocity(np.zeros(3, dtype=np.float64))
            robot.set_angular_velocity(np.zeros(3, dtype=np.float64))
            print(
                f"[SpotPolicy] {self.name}: spawn corrected to z=0.80 "
                f"({float(pos[0]):.2f}, {float(pos[1]):.2f})",
                flush=True,
            )
        except Exception as exc:
            print(f"[SpotPolicy] {self.name}: height reset skipped ({exc})", flush=True)

        # Setup TaskAwareNavigator for A* + ORCA path planning
        self._navigator = TaskAwareNavigator(self._world_bounds)

        # Pre-scan /World direct children for box/obstacle prims and cache their
        # initial world-space (x, y) positions.  We read USD attributes here ONCE
        # (during initialization) rather than on every A* replan, because
        # omni.usd.get_world_transform_matrix() triggers a deferred global
        # USD↔physics sync that snaps both Spot robots to their original USD spawn
        # pose on the subsequent physics substep.  Caching at init time means
        # _refresh_nav_obstacles() can run without any USD reads at all.
        # NOTE: this USD read triggers the snap; fall detection in stabilize_step()
        # recovers the robots during the 600-frame warm-up before actions start.
        try:
            world_prim = self.stage.GetPrimAtPath("/World")
            if world_prim and world_prim.IsValid():
                for child in world_prim.GetChildren():
                    leaf = child.GetPath().pathString.split("/")[-1]
                    if any(kw in leaf for kw in self._BOX_KEYWORDS):
                        path = child.GetPath().pathString
                        self._box_prim_paths.append(path)
                        try:
                            pos = get_prim_world_position(self.stage, path)
                            self._box_positions[path] = (float(pos[0]), float(pos[1]))
                        except Exception:
                            pass
            print(
                f"[SpotPolicy] {self.name}: scanned {len(self._box_prim_paths)} box prims, "
                f"cached {len(self._box_positions)} positions",
                flush=True,
            )
        except Exception as exc:
            print(f"[SpotPolicy] {self.name}: box scan failed ({exc})", flush=True)

        print(f"[SpotPolicy] {self.name}: initialized at {self.prim_path}", flush=True)

    def set_sibling(self, sibling: "SpotPolicyController"):
        """Register the other robot for ORCA multi-robot collision avoidance."""
        self._sibling = sibling

    # ------------------------------------------------------------------
    # Physics callback (500 Hz) — locomotion only
    # ------------------------------------------------------------------

    def _physics_step_cb(self, dt: float):
        """Called at physics_dt (500 Hz) via World.add_physics_callback().
        Advances SpotFlatTerrainPolicy with current velocity command.
        Navigation commands (cmd_vel) are updated by step() at rendering rate (50 Hz).
        """
        if self._waypoint_ctrl is None:
            return
        try:
            self._waypoint_ctrl.forward(dt)
            _pos, quat = self._waypoint_ctrl.pose()
            from isaacsim.core.utils.rotations import quat_to_rot_matrix
            R = quat_to_rot_matrix(quat)
            self._yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            # update_cargo() skipped: USD writes trigger global Fabric↔physics sync
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Action dispatch interface (rendering rate, ~50 Hz)
    # ------------------------------------------------------------------

    @property
    def is_idle(self) -> bool:
        return self._current_action is None

    def assign(self, action: dict):
        """Assign a new action goal. Only call when is_idle is True."""
        self._current_action = action
        self._phase = None
        self._action_steps = 0
        self._nav_replan = True

    def step(self) -> bool:
        """Navigation update — call once per rendering frame (~50 Hz).

        Updates A* + ORCA velocity commands for the SpotFlatTerrainPolicy.
        forward() is called at 500 Hz by the World physics callback registered via
        register_physics_callback(). Do NOT call forward() here.

        Returns True the rendering frame the current action completes or times out.
        """
        if self._waypoint_ctrl is None:
            return False

        if self._current_action is None:
            self._waypoint_ctrl.stop()
            return False

        # Fall recovery: teleport back to standing pose if body is too close to floor.
        # Cooldown frames are not counted against MAX_STEPS so timeout budget is fair.
        if self._fall_cooldown > 0:
            self._fall_cooldown -= 1
            return False
        try:
            _fpos, _fquat = self._waypoint_ctrl.pose()
            _z = float(_fpos[2])
            if self._action_steps % 50 == 1:   # log z every ~1 s for tuning the threshold
                print(f"[SpotPolicy] {self.name}: z={_z:.3f}m", flush=True)
            if _z < 0.35:
                print(
                    f"[SpotPolicy] {self.name}: fall detected "
                    f"(z={float(_fpos[2]):.2f}m) — recovering",
                    flush=True,
                )
                self._waypoint_ctrl.reset_pose(
                    [float(_fpos[0]), float(_fpos[1]), 0.80]
                )
                # Reset policy internal state so the NN starts from a clean
                # standing condition rather than a mid-fall action history.
                try:
                    pol = self._waypoint_ctrl.policy
                    pol._previous_action = np.zeros(12, dtype=np.float32)
                    pol._policy_counter = 0
                    if hasattr(pol, "action"):
                        pol.action = np.zeros(12, dtype=np.float32)
                    pol.robot.set_joint_positions(pol.default_pos)
                    pol.robot.set_joint_velocities(np.zeros(len(pol.default_pos)))
                except Exception:
                    pass
                self._fall_cooldown = 500   # ~1 s at 500 Hz physics to restabilise
                self._nav_replan = True
                return False
        except Exception:
            pass

        self._action_steps += 1
        done = self._execute_nav(self._current_action)

        # forward() is called at 500 Hz by World physics callback registered in
        # RLMultiRobotDogController.register_physics_callback(). Do NOT call it here.

        if not done and self._action_steps >= self.MAX_STEPS:
            print(
                f"[SpotPolicy] {self.name}: timeout — "
                f"{self._current_action['action_name']}",
                flush=True,
            )
            self._release_cargo()
            self._phase = None
            done = True

        if done:
            self._current_action = None
            self._action_steps = 0
            self._phase = None
            return True
        return False

    def stabilize_step(self):
        """Zero-command step during warm-up stabilization (300 render frames).

        Also detects and recovers from any fall caused by the one-time USD read
        in initialize() (box position caching triggers a deferred physics snap).
        """
        if self._waypoint_ctrl is None:
            return
        self._waypoint_ctrl.stop()
        try:
            _spos, _squat = self._waypoint_ctrl.pose()
            _sz = float(_spos[2])
            if _sz < 0.35:
                self._waypoint_ctrl.reset_pose(
                    [float(_spos[0]), float(_spos[1]), 0.80], _squat
                )
                try:
                    pol = self._waypoint_ctrl.policy
                    pol._previous_action = np.zeros(12, dtype=np.float32)
                    pol._policy_counter = 0
                    if hasattr(pol, "action"):
                        pol.action = np.zeros(12, dtype=np.float32)
                    pol.robot.set_joint_positions(pol.default_pos)
                    pol.robot.set_joint_velocities(np.zeros(len(pol.default_pos)))
                except Exception:
                    pass
        except Exception:
            pass

    # ------------------------------------------------------------------
    # High-level action executors (use navigator for path planning)
    # ------------------------------------------------------------------

    def _execute_nav(self, action: dict) -> bool:
        name = action["action_name"]
        if name == "move":
            return self._do_move(action)
        if name == "push":
            return self._do_push(action)
        if name == "pickup":
            return self._do_pickup(action)
        if name in ("placeonground", "placeonobstacle"):
            return self._do_place(action)
        return True

    # ------------------------------------------------------------------
    # Properties / helpers
    # ------------------------------------------------------------------

    @property
    def translation(self) -> Gf.Vec3d:
        if self._waypoint_ctrl is not None:
            pos = self._waypoint_ctrl.position()
            return Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]))
        return get_prim_world_position(self.stage, self.prim_path)

    # ------------------------------------------------------------------
    # Cargo tracking (kinematic USD)
    # ------------------------------------------------------------------

    def update_cargo(self):
        # In RL mode, skip USD writes for carried boxes.
        # set_prim_world_pose() writes USD attributes (xformOp:transform) on a
        # physics-backed prim, which triggers the same global Fabric↔physics sync
        # that snaps Spot robots to their USD spawn pose.
        # Box movement is tracked conceptually; physical placement happens once
        # when the action completes via _update_box_position().
        pass

    def _attach_cargo(self, prim_path: str, body_x: float = None):
        if not prim_path:
            return
        # Skip set_prim_kinematic(): writing physics:rigidBodyEnabled to USD also
        # triggers the global Fabric sync (same root cause as set_prim_world_pose).
        # The box stays a rigid body; the robot carries it conceptually only.
        self._cargo_path = prim_path
        if body_x is not None:
            self._cargo_body_offset = (body_x, 0.0, 0.0)
        else:
            # Compute body-frame offset from current robot→cargo vector.
            # Only read USD position here (no body_x given); push/pickup always
            # provide body_x so this branch (and the USD read) is skipped.
            cached = self._box_positions.get(prim_path)
            if cached is not None:
                cargo_xy = cached
            else:
                try:
                    cargo_pos = get_prim_world_position(self.stage, prim_path)
                    cargo_xy = (float(cargo_pos[0]), float(cargo_pos[1]))
                except ValueError:
                    self._cargo_path = None
                    return
            robot_pos = self.translation
            dx = cargo_xy[0] - float(robot_pos[0])
            dy = cargo_xy[1] - float(robot_pos[1])
            dz = 0.0  # keep cargo at robot's z
            cy = math.cos(-self._yaw)
            sy = math.sin(-self._yaw)
            self._cargo_body_offset = (cy * dx - sy * dy, sy * dx + cy * dy, dz)

    def _release_cargo(self):
        if self._cargo_path and self.manage_physics:
            set_prim_kinematic(self.stage, self._cargo_path, False)
        self._cargo_path = None
        self._cargo_body_offset = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Navigation primitive — TaskAwareNavigator + ORCA
    # ------------------------------------------------------------------

    def _get_sibling_agent_state(self):
        """Build ORCA AgentState for the sibling robot (for collision avoidance)."""
        if self._sibling is None or self._sibling._waypoint_ctrl is None:
            return None
        from my_utils.navigation import AgentState
        try:
            sib_pos = np.asarray(self._sibling._waypoint_ctrl.position()[:2], dtype=np.float64)
            sib_cmd = self._sibling._waypoint_ctrl.command
            sib_yaw = self._sibling._yaw
            sib_vel = np.array([
                float(sib_cmd[0]) * math.cos(sib_yaw),
                float(sib_cmd[0]) * math.sin(sib_yaw),
            ], dtype=np.float64)
            return AgentState(position=sib_pos, velocity=sib_vel)
        except Exception:
            return None

    def _refresh_nav_obstacles(self, exclude_prim: str = None):
        """Rebuild occupancy grid from the cached box positions.

        _box_positions is built ONCE at initialize() time (before navigation starts)
        and updated after box-moving actions complete.  No USD attribute reads happen
        here — omni.usd.get_world_transform_matrix() triggers a deferred global
        USD↔physics sync that snaps articulated Spot bodies to z≈0.07 m.
        """
        if self._navigator is None:
            return
        obstacles = [
            (path, xy)
            for path, xy in self._box_positions.items()
            if path != exclude_prim
        ]
        self._navigator.update_obstacles(self.stage, obstacles)

    def _update_box_position(self, path: str):
        """Refresh the cached (x, y) for a single box after it has been moved.

        Called after push/place/pickup completes.  Reads USD ONCE per action end
        rather than on every navigation replan.
        """
        try:
            pos = get_prim_world_position(self.stage, path)
            self._box_positions[path] = (float(pos[0]), float(pos[1]))
        except Exception:
            pass

    def _move_to(self, target, exclude_prim: str = None) -> bool:
        """Navigate toward target using A* + ORCA. Returns True when arrived.

        Navigation commands are updated here (rendering rate, ~50 Hz).
        The physics callback advances the policy at 500 Hz independently.
        """
        if self._navigator is None:
            # Fallback: direct velocity command (no path planning)
            result = self._waypoint_ctrl.command_to(target)
            return result.reached

        pos = np.asarray(self._waypoint_ctrl.position()[:2], dtype=np.float64)
        goal = (float(target[0]), float(target[1]))
        dist_to_goal = float(np.linalg.norm(pos - np.array(goal)))

        if dist_to_goal < self.ARRIVAL_THRESHOLD:
            self._waypoint_ctrl.stop()
            return True

        # Replan A* path when goal changes or action just started
        if self._nav_replan or self._nav_target != goal:
            self._nav_target = goal
            self._refresh_nav_obstacles(exclude_prim)
            n = self._navigator.plan_path(tuple(pos), goal)
            self._nav_replan = False
            print(
                f"[Nav] {self.name}: A* plan {n} waypoints → "
                f"({goal[0]:.2f},{goal[1]:.2f})",
                flush=True,
            )

        # Get ORCA-adjusted velocity command
        sibling = self._get_sibling_agent_state()
        _pos_arr, quat = self._waypoint_ctrl.pose()
        from isaacsim.core.utils.rotations import quat_to_rot_matrix
        R = quat_to_rot_matrix(quat)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        robot_vel = np.array([
            float(self._waypoint_ctrl.command[0]) * math.cos(yaw),
            float(self._waypoint_ctrl.command[0]) * math.sin(yaw),
        ], dtype=np.float64)

        status = self._navigator.navigate(
            robot_pos=pos,
            robot_vel=robot_vel,
            sibling=sibling,
            yaw=yaw,
        )

        # Set velocity command for physics callback to apply at 500 Hz.
        # Clamp wz to the policy's stable range (max_wz) so the navigator's
        # wider ±0.65 clamp doesn't exceed what SpotFlatTerrainPolicy can handle.
        clamped_wz = float(np.clip(status.cmd_vel[1],
                                   -self._waypoint_ctrl.max_wz,
                                   self._waypoint_ctrl.max_wz))
        self._waypoint_ctrl.set_command([status.cmd_vel[0], 0.0, clamped_wz])

        if self._action_steps % 50 == 0:
            print(
                f"[Nav] {self.name} dist={dist_to_goal:.2f}m "
                f"wp={status.waypoint_idx}/{status.total_waypoints} "
                f"vx={status.cmd_vel[0]:.2f} wz={status.cmd_vel[1]:.2f}",
                flush=True,
            )
        return False

    # ------------------------------------------------------------------
    # Action primitives (pass exclude_prim so target object is not an obstacle)
    # ------------------------------------------------------------------

    def _do_move(self, action: dict) -> bool:
        return self._move_to(action["p2"])

    def _do_push(self, action: dict) -> bool:
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"
            self._nav_replan = True
        if self._phase == "approach":
            # Exclude target from occupancy grid so approach path reaches it
            if not self._move_to(action["p1"], exclude_prim=obj_path):
                return False
            self._attach_cargo(obj_path, body_x=self.PUSH_CONTACT)
            self._phase = "push"
            self._nav_replan = True
        if self._phase == "push":
            done = self._move_to(action["p3"], exclude_prim=obj_path)
            if done:
                self._release_cargo()
                self._phase = None
            return done
        return False

    def _do_pickup(self, action: dict) -> bool:
        obj_path = _object_prim_path(action)
        if self._phase is None:
            self._phase = "approach"
            self._nav_replan = True
        if self._phase == "approach":
            if not self._move_to(action["p2"], exclude_prim=obj_path):
                return False
            self._attach_cargo(obj_path, body_x=self.ARM_REACH)
            self._phase = "carry"
            self._nav_replan = True
        if self._phase == "carry":
            done = self._move_to(action["p1"])
            if done:
                self._release_cargo()
                self._phase = None
            return done
        return False

    def _do_place(self, action: dict) -> bool:
        obj_path = _object_prim_path(action)
        if not self._cargo_path:
            self._attach_cargo(obj_path, body_x=self.ARM_REACH)
            self._nav_replan = True
        done = self._move_to(action["p2"])
        if done:
            self._release_cargo()
        return done

    # Backward-compatible aliases
    def move(self, _p1, p2) -> bool:
        return self._move_to(p2)
    def push(self, action):  return self._do_push(action)
    def pickup(self, action): return self._do_pickup(action)
    def place(self, action):  return self._do_place(action)
    def reset_action(self):
        self._current_action = None
        self._phase = None
        self._nav_replan = True
        self._nav_target = None
        self._release_cargo()
        if self._waypoint_ctrl is not None:
            self._waypoint_ctrl.stop()


# Keep alias for backward compat with solve script import
RLRobotDogController = SpotPolicyController


class RLMultiRobotDogController:
    """Parallel two-Spot dispatcher for CRANE actions.

    Both robots are stepped every simulation frame. Actions are split into
    per-robot queues so r1 and r2 can execute simultaneously. Cooperative
    actions act as sync-barriers (both robots must be idle before starting).
    """

    COOP_THRESHOLD = 0.30

    def __init__(self, stage, r1_prim, r2_prim,
                 r1_checkpoint: str = "", r2_checkpoint: str = "",
                 robot_type: str = "spot",
                 max_action_steps: int = 600,
                 manage_physics: bool = True,
                 world_bounds=None):
        self.stage = stage
        self.manage_physics = manage_physics
        wb = world_bounds or ((-20.0, -20.0), (20.0, 20.0))
        self.r1 = SpotPolicyController(stage, r1_prim, "r1", manage_physics, wb)
        self.r2 = SpotPolicyController(stage, r2_prim, "r2", manage_physics, wb)
        self.action_idx = 0          # total actions dispatched (for progress display)

        self._r1_queue: list = []
        self._r2_queue: list = []
        self._r1_ptr = 0
        self._r2_ptr = 0
        self._coop_queue: list = []  # (r1_idx_threshold, r2_idx_threshold, action)
        self._coop_phase = None
        self._coop_action = None
        self._coop_object = None
        self._coop_steps = 0

    def initialize(self):
        """Call after world.reset() to bind SpotFlatTerrainPolicy handles and ORCA sibling."""
        self.r1.initialize()
        self.r2.initialize()
        # Register each robot as the other's sibling for ORCA collision avoidance
        self.r1.set_sibling(self.r2)
        self.r2.set_sibling(self.r1)
        print("[Dispatcher] ORCA sibling registration: r1 ↔ r2", flush=True)

    def register_physics_callback(self, world):
        """Register World physics callback so forward() runs at 500 Hz.

        Must be called after initialize() and after world.reset().
        World.add_physics_callback() fires after every PhysX step (500 Hz),
        unlike SimulationContext which doesn't fire within simulation_app.update().
        """
        world.add_physics_callback("crane_spot_r1_fwd", self.r1._physics_step_cb)
        world.add_physics_callback("crane_spot_r2_fwd", self.r2._physics_step_cb)
        print(
            "[Dispatcher] Registered 500 Hz physics callbacks for r1 and r2",
            flush=True,
        )

    def stabilize_step(self):
        """Zero-command step for both robots during warm-up."""
        self.r1.stabilize_step()
        self.r2.stabilize_step()

    def load_actions(self, action_list: list):
        """Split action list into per-robot queues. Call before the main loop."""
        for action in action_list:
            name = action["action_name"]
            robot = action.get("robot", "r1")
            if name == "turn":
                continue
            if robot == "both":
                # Record how many r1/r2 actions precede this coop so we can sync
                self._coop_queue.append((
                    len(self._r1_queue),
                    len(self._r2_queue),
                    action,
                ))
            elif robot == "r2":
                self._r2_queue.append(action)
            else:
                self._r1_queue.append(action)

        print(
            f"[Dispatcher] queues — r1:{len(self._r1_queue)} "
            f"r2:{len(self._r2_queue)} coop:{len(self._coop_queue)}",
            flush=True,
        )

    def step(self, action_list):
        """Call once per simulation_app.update(). Steps both robots every frame."""
        # ---- Step both robots unconditionally ----
        r1_done = self.r1.step()
        r2_done = self.r2.step()

        if r1_done:
            self.action_idx += 1
        if r2_done:
            self.action_idx += 1

        # ---- Handle active cooperative action ----
        if self._coop_action is not None:
            finished = self._step_coop(self._coop_action)
            if finished:
                self._coop_action = None
                self._coop_phase = None
                if self._coop_object and self.manage_physics:
                    set_prim_kinematic(self.stage, self._coop_object, False)
                self._coop_object = None
                self._coop_steps = 0
                self.action_idx += 1
            else:
                self._coop_steps += 1
                if self._coop_steps >= SpotPolicyController.MAX_STEPS:
                    print(
                        f"[Dispatcher] coop timeout: "
                        f"{self._coop_action['action_name']}",
                        flush=True,
                    )
                    self._coop_action = None
                    self._coop_phase = None
                    self._coop_object = None
                    self._coop_steps = 0
                    self.action_idx += 1
            return

        # ---- Check whether next coop barrier is reached ----
        if self._coop_queue:
            r1_thresh, r2_thresh, coop_act = self._coop_queue[0]
            if self._r1_ptr >= r1_thresh and self._r2_ptr >= r2_thresh:
                if self.r1.is_idle and self.r2.is_idle:
                    self._coop_queue.pop(0)
                    self._coop_action = coop_act
                    self._coop_phase = None
                    self._coop_steps = 0
                    return

        # ---- Dispatch next actions to idle robots ----
        if self.r1.is_idle and self._r1_ptr < len(self._r1_queue):
            self.r1.assign(self._r1_queue[self._r1_ptr])
            self._r1_ptr += 1

        if self.r2.is_idle and self._r2_ptr < len(self._r2_queue):
            self.r2.assign(self._r2_queue[self._r2_ptr])
            self._r2_ptr += 1

    def _step_coop(self, action: dict) -> bool:
        """Cooperative push: flank formation then kinematically transport box."""
        if self._coop_phase is None:
            self._coop_phase = "formation"

        if self._coop_phase == "formation":
            r1_done = self.r1._move_to(action["p_r1"])
            r2_target = action.get("p_r2", action["p_r1"])
            r2_done = self.r2._move_to(r2_target)
            if not (r1_done and r2_done):
                return False
            self._coop_object = _object_prim_path(action)
            if self.manage_physics:
                set_prim_kinematic(self.stage, self._coop_object, True)
            self._coop_phase = "transport"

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
            return True

        step_size = min(float(dist), 0.55 * self.r1.dt)
        direction = diff / max(float(dist), 1e-9)
        delta = Gf.Vec3d(float(direction[0]) * step_size,
                         float(direction[1]) * step_size, 0.0)
        new_box = box_pos + delta
        set_prim_world_pose(self.stage, self._coop_object, new_box)

        contact = SpotPolicyController.PUSH_CONTACT
        self.r1._move_to((float(new_box[0]) - float(direction[0]) * contact,
                          float(new_box[1]) - float(direction[1]) * contact))
        self.r2._move_to((float(new_box[0]) + float(direction[0]) * contact,
                          float(new_box[1]) + float(direction[1]) * contact))
        return False
