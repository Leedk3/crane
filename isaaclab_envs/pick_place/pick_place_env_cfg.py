# CRANE — SpotArm Pick-and-Place Task Environment
# Task: Spot+Arm navigates to a small object, picks it up with the arm,
#       navigates to target, and places it there.
# Policy output: 12 leg joints + 6 arm joints + 1 gripper = 19 DOF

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
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg  # used by ee_frame
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab.envs.mdp as base_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp

from isaaclab_envs import mdp as crane_mdp
from isaaclab_envs.spot_arm_cfg import SPOT_ARM_CFG


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    """Arena with Spot+Arm, a graspable object, and a target location."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())

    robot: ArticulationCfg = SPOT_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # small graspable object — 0.10m cube
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.2, 0.0, 0.05)),
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.10, 0.10),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 0.9)),
        ),
    )

    # target marker
    target_marker = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetMarker",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.5, 0.0, 0.01)),
        spawn=sim_utils.CylinderCfg(
            radius=0.12,
            height=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.1), opacity=0.6),
        ),
    )

    # end-effector frame tracker (gripper tip)
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/arm_link_wr1",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/arm_link_wr1",
                name="end_effector",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.15)),  # gripper tip offset
            )
        ],
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1500.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.0, -4.0, 7.0), rot=(0.923, 0.0, 0.383, 0.0)),
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.95, 0.85)),
    )


# ---------------------------------------------------------------------------
# MDP components
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    """Full Spot+Arm control: 12 leg + 6 arm + 1 gripper joints."""
    leg_joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_h[xy]", ".*_kn"],
        scale=0.2,
        use_default_offset=True,
    )
    arm_joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1"],
        scale=0.1,
        use_default_offset=True,
    )
    gripper_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["arm0_f1x"],
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # locomotion base state
        base_lin_vel = ObsTerm(func=loco_mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=loco_mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=loco_mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")}, noise=Unoise(n_min=-0.05, n_max=0.05))
        # leg joints
        leg_pos = ObsTerm(func=loco_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])}, noise=Unoise(n_min=-0.05, n_max=0.05))
        leg_vel = ObsTerm(func=loco_mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])}, noise=Unoise(n_min=-0.5, n_max=0.5))
        # arm joints
        arm_pos = ObsTerm(func=loco_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["arm0_.*"])}, noise=Unoise(n_min=-0.02, n_max=0.02))
        arm_vel = ObsTerm(func=loco_mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["arm0_.*"])}, noise=Unoise(n_min=-0.1, n_max=0.1))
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
    reset_robot = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-math.pi / 2, math.pi / 2)},
            "velocity_range": {},
        },
    )
    reset_object = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "pose_range": {"x": (0.8, 1.5), "y": (-0.5, 0.5), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )
    reset_target = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target_marker"),
            "pose_range": {"x": (2.0, 3.5), "y": (-0.8, 0.8), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    # ── survival ───────────────────────────────────────────────────────────────
    alive = RewTerm(func=base_mdp.is_alive, weight=2.0)
    # ── locomotion ─────────────────────────────────────────────────────────────
    air_time = RewTerm(
        func=crane_mdp.feet_air_time_reward,
        weight=3.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*lleg"),
                "mode_time": 0.3, "velocity_threshold": 0.5},
    )
    # ── task stages ────────────────────────────────────────────────────────────
    robot_to_object = RewTerm(
        func=crane_mdp.robot_behind_object,
        weight=1.0,
        params={"std": 0.4},
    )
    object_lifted = RewTerm(
        func=crane_mdp.object_lifted,
        weight=3.0,
        params={"min_height": 0.08},
    )
    object_at_target = RewTerm(
        func=crane_mdp.object_to_target_distance,
        weight=5.0,
        params={"std": 0.25},
    )
    object_placed = RewTerm(
        func=crane_mdp.object_placed_at_target,
        weight=10.0,
        params={"threshold": 0.15},
    )
    # ── regularization ─────────────────────────────────────────────────────────
    base_orientation = RewTerm(func=loco_mdp.flat_orientation_l2, weight=-1.5, params={"asset_cfg": SceneEntityCfg("robot")})
    joint_torques = RewTerm(func=loco_mdp.joint_torques_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})
    action_rate = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    robot_fall = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*uleg"]), "threshold": 500.0},
    )
    robot_tipped = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": 0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    placed_success = DoneTerm(func=crane_mdp.object_placed_successfully, params={"threshold": 0.15})


# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------

@configclass
class SpotArmPickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """Spot+Arm pick-and-place task."""

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=2048, env_spacing=6.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    viewer = ViewerCfg(eye=(3.5, -3.5, 2.0), lookat=(1.2, 0.0, 0.0))

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 10
        self.episode_length_s = 40.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 0.8
        self.scene.contact_forces.update_period = self.sim.dt


class SpotArmPickPlaceEnvCfg_PLAY(SpotArmPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 8
        self.scene.env_spacing = 6.0
        self.observations.policy.enable_corruption = False
