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

import isaaclab.envs.mdp as base_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as loco_mdp
import isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp as spot_mdp

from isaaclab_envs import mdp as crane_mdp
from isaaclab_envs.spot_arm_cfg import SPOT_ARM_CFG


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
    # ---- survival reward — must dominate positioning to prevent rushing ----
    alive = RewTerm(func=base_mdp.is_alive, weight=2.0)
    # ---- locomotion rewards ----
    air_time = RewTerm(
        func=crane_mdp.feet_air_time_reward,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*lleg"),
            "mode_time": 0.3,
            "velocity_threshold": 0.0,  # reward foot lift at any speed to break standing plateau
        },
    )
    gait = RewTerm(
        func=crane_mdp.gait_trot_reward,
        weight=3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces"),
            "std": 0.1,
            "max_err": 0.2,
            "velocity_threshold": 0.0,  # reward trot pattern at any speed
            "synced_feet_pair_names": (("fl_lleg", "hr_lleg"), ("fr_lleg", "hl_lleg")),
        },
    )
    # ---- task rewards ----
    box_at_target = RewTerm(
        func=crane_mdp.object_to_target_distance,
        weight=6.0,
        params={"std": 0.3},
    )
    box_moving_toward_target = RewTerm(
        func=crane_mdp.object_moving_toward_target,
        weight=3.0,
    )
    robot_behind_box = RewTerm(
        func=crane_mdp.robot_behind_object,
        weight=2.0,
        params={"std": 2.0},
    )
    # ---- locomotion penalties ----
    base_orientation = RewTerm(
        func=spot_mdp.base_orientation_penalty,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    base_motion = RewTerm(
        func=spot_mdp.base_motion_penalty,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    joint_torques = RewTerm(
        func=spot_mdp.joint_torques_penalty,
        weight=-5e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_h[xy]", ".*_kn"])},
    )
    foot_slip = RewTerm(
        func=spot_mdp.foot_slip_penalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*lleg"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*lleg"),
            "threshold": 1.0,
        },
    )
    action_smoothness = RewTerm(func=spot_mdp.action_smoothness_penalty, weight=-1.0)
    action_rate = RewTerm(func=loco_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    robot_fall = DoneTerm(
        func=loco_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*uleg"]), "threshold": 500.0},
    )
    # catch "lying flat" local minimum: Spot base > 0.5m standing, < 0.25m = definitely fallen
    robot_tipped = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": 0.25, "asset_cfg": SceneEntityCfg("robot")},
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


@configclass
class TerminationsCfg_TQC:
    """Terminations for TQC off-policy training.

    Hard robot-fall/tipped terminations are removed because on the first physics
    step after a reset, contact sensors fire spuriously (initialization artifact),
    causing ep_len=1 for every episode.  The replay buffer fills with pure-death
    transitions and TQC never learns.  Instead, falling is penalised through the
    reward structure (heavier orientation + fall-penalty reward terms).
    """
    time_out = DoneTerm(func=loco_mdp.time_out, time_out=True)
    object_out_of_bounds = DoneTerm(
        func=crane_mdp.object_too_far_from_target,
        params={"max_dist": 6.0},
    )


@configclass
class RewardsCfg_TQC(RewardsCfg):
    """Rewards for TQC: stronger orientation/motion penalties replace hard terminations."""
    # Crank up base_orientation so the robot strongly avoids tipping — replaces robot_tipped
    base_orientation = RewTerm(
        func=spot_mdp.base_orientation_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


class SpotArmPushEnvCfg_TQC(SpotArmPushEnvCfg):
    """Push env variant for TQC (off-policy) training.

    Removes hard robot-fall/tipped terminations that cause ep_len=1 from physics
    initialisation artifacts (contact sensor history carries over through reset →
    spurious 500N force on uleg → robot_fall fires on step 1).
    Replaces them with stronger reward penalties so TQC can collect multi-step
    trajectories and build a useful replay buffer.
    """

    def __post_init__(self):
        super().__post_init__()
        # Replace terminations: remove robot_fall/robot_tipped, keep only time_out + oob
        self.terminations = TerminationsCfg_TQC()
        # Strengthen orientation penalty to substitute for the removed hard terminations
        self.rewards.base_orientation = RewTerm(
            func=spot_mdp.base_orientation_penalty,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
