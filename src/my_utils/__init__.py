# from .pddl_utils import *
# from .isaacsim_utils import *

import os

WAREHOUSE_SIZE = 2
assets_root_path = f"{os.getcwd()}/assets"

_CDN = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
_NVD = f"{_CDN}/NVIDIA/Assets"

config = {
    "launch_config": {
        "renderer": "RayTracedLighting",
        "headless": True,
    },
    "resolution": [512, 512],
    "rt_subframes": 16,
    "num_frames": 1,
    "env_url": f"{assets_root_path}/{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_warehouse_base_0.usd",
    "clear_previous_semantics": True,

    # walls
    "traffic_cone": {
        "url": f"{_NVD}/DigitalTwin/Assets/Warehouse/Safety/Cones/Heavy-Duty_Traffic/HeavyDutyTrafficCone_A05_71cm_PR_V_NVD_01.usd",
        "class": "TrafficCone",
    },
    "metal_fencing": {
        "url": f"{_NVD}/ArchVis/Industrial/Railing/MetalFencing_A2.usd",
        "class": "MetalFencing",
    },
    "rack_long_empty": {
        "url": f"{_NVD}/ArchVis/Industrial/Shelves/RackLongEmpty_A2.usd",
        "class": "RackLongEmpty",
    },

    # light boxes
    "cardbox": {
        "url": f"{_NVD}/ArchVis/Industrial/Containers/Cardboard/Cardbox_A1.usd",
        "class": "Cardbox",
    },
    "pallet": {
        "url": f"{_NVD}/DigitalTwin/Assets/Warehouse/Shipping/Pallets/Plastic/Export_A/ExportPallet_A04_PR_NVD_01.usd",
        "class": "Pallet",
    },

    # heavy / extra-heavy boxes (same visual, differentiated by mass + prim name)
    "plastic_box": {
        "url": f"{_NVD}/DigitalTwin/Assets/Warehouse/Storage/Boxes/Box_A/Box_A09_40x30x23cm_PR_V_NVD_01.usd",
        "class": "PlasticBox",
    },

    # robot — ForkliftB with physics joints matching ForkliftController
    "forklift": {
        "url": f"{_CDN}/Isaac/Robots/IsaacSim/ForkliftB/forklift_b.usd",
        "class": "Forklift",
    },

    # goal marker
    "goal": {
        "url": f"{_NVD}/ArchVis/Residential/Misc/Dropcloths/GroundCloth_01.usd",
        "class": "Goal",
    },

    "close_app_after_run": True,
}
