# CRANE — SpotArm Push Task Environment
# Task: Spot (legs only, arm tucked) pushes a small cube to a target position on flat ground.
# Policy input: locomotion obs + box/target relative position
# Policy output: 12 leg joint positions (arm is fixed/tucked)

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import mdp as crane_mdp
from spot_arm_cfg import SPOT_ARM_CFG


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@configclass
class PushSceneCfg(InteractiveSceneCfg):
    """Flat arena with one Spot+Arm robot, one small box, and a target marker."""

    # ground
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=GroundPlaneCfg(),
    )

    # robot (arm tucked — controlled only at leg joints)
    robot: ArticulationCfg = SPOT_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # small push target — 0.15m cube (~0.5kg)
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 0.075)),
        spawn=sim_utils.CuboidCfg(
            size=(0.15, 0.15, 0.15),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.4, 0.1)),
        ),
    )

    # static target marker (kinematic, non-colliding visual only)
    target_marker = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetMarker",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.01)),
        spawn=sim_utils.CylinderCfg(
            radius=0.15,
            height=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.1), opacity=0.6),
        ),
    )

    # contact sensor on robot body
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    # lighting — cinematic dome + key light
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1500.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(5.0, -5.0, 8.0), rot=(0.923, 0.0, 0.383, 0.0)),
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.95, 0.85)),
    )


# ---------------------------------------------------------------------------
# MDP components
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    """Leg joint position targets (arm fixed in tucked pose)."""
    joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_h[xy]", ".*_kn"],  # 12 leg joints
        scale=0.2,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # locomotion obs
        base_lin_vel = ObsTerm(func=loco_mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=loco_mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=loco_mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=loco_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])}, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_vel = ObsTerm(func=loco_mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])}, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=loco_mdp.last_action)
        # task obs
        object_pos = ObsTerm(func=crane_mdp.object_position_in_robot_root_frame)
        object_vel = ObsTerm(func=crane_mdp.object_velocity_in_robot_root_frame)
        target_pos = ObsTerm(func=crane_mdp.target_position_in_robot_root_frame)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    """Domain randomization."""

    reset_robot = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-math.pi, math.pi)},
            "velocity_range": {},
        },
    )

    reset_object = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "pose_range": {"x": (1.0, 2.0), "y": (-0.8, 0.8), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )

    reset_target = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target_marker"),
            "pose_range": {"x": (2.5, 4.0), "y": (-1.0, 1.0), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    # task rewards
    box_at_target = RewTerm(
        func=crane_mdp.object_to_target_distance,
        weight=5.0,
        params={"std": 0.3},
    )
    box_moving_toward_target = RewTerm(
        func=crane_mdp.object_moving_toward_target,
        weight=1.0,
    )
    robot_behind_box = RewTerm(
        func=crane_mdp.robot_behind_object,
        weight=2.0,
        params={"std": 0.5},
    )
    # locomotion regularization
    base_orientation = RewTerm(
        func=loco_mdp.flat_orientation_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    joint_torques = RewTerm(
        func=loco_mdp.joint_torques_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])},
    )
    joint_accel = RewTerm(
        func=loco_mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])},
    )
    action_rate = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    robot_fall = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["body", ".*leg"]), "threshold": 1.0},
    )
    object_out_of_bounds = DoneTerm(
        func=crane_mdp.object_too_far_from_target,
        params={"max_dist": 6.0},
    )


# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------

@configclass
class SpotArmPushEnvCfg(ManagerBasedRLEnvCfg):
    """Spot+Arm push task — train Spot to push a box to a target position."""

    scene: PushSceneCfg = PushSceneCfg(num_envs=4096, env_spacing=6.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # cinematic low-angle camera
    viewer = ViewerCfg(eye=(4.0, -4.0, 2.5), lookat=(1.5, 0.0, 0.0))

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 10          # policy at 50 Hz
        self.episode_length_s = 30.0
        self.sim.dt = 0.002           # physics at 500 Hz
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 0.8
        self.scene.contact_forces.update_period = self.sim.dt


class SpotArmPushEnvCfg_PLAY(SpotArmPushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 6.0
        self.observations.policy.enable_corruption = False
