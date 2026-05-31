# CRANE — Cooperative Push Task Environment
# Task: Two Spot robots push a heavier box together to a target.
#       Each robot receives full scene obs including partner state.
#       Shared reward — both robots get the same signal.
# Note: Two robots share a single policy (parameter sharing).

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

import isaaclab.envs.mdp as base_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp

from isaaclab_envs import mdp as crane_mdp
from isaaclab_envs.spot_arm_cfg import SPOT_ARM_CFG


# ---------------------------------------------------------------------------
# Scene — two Spots, one larger box
# ---------------------------------------------------------------------------

@configclass
class CoopPushSceneCfg(InteractiveSceneCfg):
    """Two Spot robots push a heavier shared object to target."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())

    # ego robot
    robot: ArticulationCfg = SPOT_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # partner robot (same policy, independent instantiation)
    partner: ArticulationCfg = SPOT_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Partner")

    # heavier shared box — 0.3m cube, 5kg (requires cooperation)
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.8, 0.0, 0.15)),
        spawn=sim_utils.CuboidCfg(
            size=(0.30, 0.30, 0.30),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
    )

    # target marker
    target_marker = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetMarker",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.01)),
        spawn=sim_utils.CylinderCfg(
            radius=0.20,
            height=0.02,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.1), opacity=0.6),
        ),
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    partner_contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Partner/.*", history_length=3, track_air_time=True)

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1500.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(6.0, -5.0, 8.0), rot=(0.923, 0.0, 0.383, 0.0)),
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.95, 0.85)),
    )


# ---------------------------------------------------------------------------
# MDP — ego robot perspective (partner is observed, not controlled here)
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    """Leg control for both ego and partner (centralized 24-dim action space)."""
    joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_h[xy]", ".*_kn"],
        scale=0.2,
        use_default_offset=True,
    )
    partner_joint_pos = loco_mdp.JointPositionActionCfg(
        asset_name="partner",
        joint_names=[".*_h[xy]", ".*_kn"],
        scale=0.2,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # ego locomotion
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
        # partner state — relative position/velocity of partner in ego frame
        partner_state = ObsTerm(
            func=crane_mdp.partner_robot_state,
            params={"ego_cfg": SceneEntityCfg("robot"), "partner_cfg": SceneEntityCfg("partner")},
        )
        # partner proprioception — needed for the policy to control partner joints
        partner_joint_pos = ObsTerm(
            func=loco_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("partner", joint_names=[".*_h[xy]", ".*_kn"])},
        )
        partner_joint_vel = ObsTerm(
            func=loco_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("partner", joint_names=[".*_h[xy]", ".*_kn"])},
        )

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
            "pose_range": {"x": (0.3, 0.8), "y": (-1.2, -0.5), "yaw": (math.pi / 4, 3 * math.pi / 4)},
            "velocity_range": {},
        },
    )
    reset_partner = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("partner"),
            "pose_range": {"x": (0.3, 0.8), "y": (0.5, 1.2), "yaw": (-3 * math.pi / 4, -math.pi / 4)},
            "velocity_range": {},
        },
    )
    reset_object = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "pose_range": {"x": (1.5, 2.2), "y": (-0.3, 0.3), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )
    reset_target = EventTerm(
        func=loco_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target_marker"),
            "pose_range": {"x": (3.5, 5.0), "y": (-0.5, 0.5), "yaw": (0.0, 0.0)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    # ── survival signal so the robot doesn't fall immediately ─────────────
    alive = RewTerm(func=base_mdp.is_alive, weight=2.0)

    # ── task rewards ───────────────────────────────────────────────────────
    box_at_target = RewTerm(
        func=crane_mdp.coop_object_to_target_distance,
        weight=6.0,
        params={"std": 0.4},
    )
    # box movement reward — fires when BOTH robots are within proximity of box
    box_moving_coop = RewTerm(
        func=crane_mdp.synchronized_box_push,
        weight=5.0,
        params={"proximity": 2.0},
    )
    # both robots near box simultaneously — guides robots to stay near box together
    both_in_position = RewTerm(
        func=crane_mdp.both_robots_in_position,
        weight=2.0,
        params={"proximity": 2.0},
    )
    # positioning rewards — std=2.0 gives gradient from 5m away (was 0.6, too local)
    robot_behind_box = RewTerm(
        func=crane_mdp.robot_behind_object,
        weight=1.5,
        params={"std": 2.0},
    )
    partner_behind_box = RewTerm(
        func=crane_mdp.partner_behind_object,
        weight=1.5,
        params={"std": 2.0},
    )
    # ── locomotion regularization ──────────────────────────────────────────
    air_time = RewTerm(
        func=crane_mdp.feet_air_time_reward,
        weight=3.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*lleg"),
                "mode_time": 0.3, "velocity_threshold": 0.0},
    )
    base_orientation = RewTerm(func=loco_mdp.flat_orientation_l2, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot")})
    partner_orientation = RewTerm(func=loco_mdp.flat_orientation_l2, weight=-2.0, params={"asset_cfg": SceneEntityCfg("partner")})
    joint_torques = RewTerm(func=loco_mdp.joint_torques_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])})
    partner_torques = RewTerm(func=loco_mdp.joint_torques_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("partner", joint_names=[".*_h[xy]", ".*_kn"])})
    action_rate = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    # Only ego robot fall ends the episode — partner fall is handled via reward penalty
    # (removing partner termination lets ego learn to stand before coop behavior emerges)
    robot_fall = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*uleg"]), "threshold": 500.0},
    )
    robot_tipped = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": 0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    object_out = DoneTerm(
        func=crane_mdp.object_too_far_from_target,
        params={"max_dist": 8.0},
    )


# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------

@configclass
class SpotArmCoopPushEnvCfg(ManagerBasedRLEnvCfg):
    """Cooperative push: two Spot robots sharing a single policy."""

    scene: CoopPushSceneCfg = CoopPushSceneCfg(num_envs=2048, env_spacing=8.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    viewer = ViewerCfg(eye=(5.0, -5.0, 3.5), lookat=(2.0, 0.0, 0.0))

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 10
        self.episode_length_s = 40.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material.static_friction = 1.0
        self.sim.physics_material.dynamic_friction = 0.8
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.partner_contact_forces.update_period = self.sim.dt


class SpotArmCoopPushEnvCfg_PLAY(SpotArmCoopPushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 8
        self.scene.env_spacing = 8.0
        self.observations.policy.enable_corruption = False
