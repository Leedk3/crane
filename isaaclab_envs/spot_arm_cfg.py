# CRANE — Spot+Arm robot configuration for Isaac Lab
# USD path: verify at runtime with `ls $ISAAC_NUCLEUS_DIR/Robots/BostonDynamics/spot/`
# Likely candidates: spot_with_arm.usd, spot_arm.usd

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg, RemotizedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.spot import joint_parameter_lookup

# Spot+Arm USD — adjust filename if Nucleus uses a different name
_SPOT_ARM_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/BostonDynamics/spot/spot_with_arm.usd"

SPOT_ARM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_SPOT_ARM_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),
        joint_pos={
            # legs — same defaults as SPOT_CFG
            "[fh]l_hx": 0.1,
            "[fh]r_hx": -0.1,
            "f[rl]_hy": 0.9,
            "h[rl]_hy": 1.1,
            ".*_kn": -1.5,
            # arm — tucked/folded default pose (joint prefix is "arm0_")
            "arm0_sh0": 0.0,
            "arm0_sh1": -3.14,
            "arm0_el0": 3.14,
            "arm0_el1": 0.0,
            "arm0_wr0": 0.0,
            "arm0_wr1": 0.0,
            "arm0_f1x": 0.0,  # gripper open
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "spot_hip": DelayedPDActuatorCfg(
            joint_names_expr=[".*_h[xy]"],
            effort_limit=45.0,
            stiffness=60.0,
            damping=1.5,
            min_delay=0,
            max_delay=4,
        ),
        "spot_knee": RemotizedPDActuatorCfg(
            joint_names_expr=[".*_kn"],
            joint_parameter_lookup=joint_parameter_lookup,
            effort_limit=None,
            stiffness=60.0,
            damping=1.5,
            min_delay=0,
            max_delay=4,
        ),
        # arm shoulder + elbow — stiff position control (prefix: arm0_)
        "spot_arm_sh": ImplicitActuatorCfg(
            joint_names_expr=["arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1"],
            effort_limit=56.0,
            stiffness=80.0,
            damping=4.0,
        ),
        # wrist — lighter
        "spot_arm_wr": ImplicitActuatorCfg(
            joint_names_expr=["arm0_wr0", "arm0_wr1"],
            effort_limit=10.0,
            stiffness=40.0,
            damping=2.0,
        ),
        # gripper
        "spot_gripper": ImplicitActuatorCfg(
            joint_names_expr=["arm0_f1x"],
            effort_limit=10.0,
            stiffness=20.0,
            damping=1.0,
        ),
    },
)
