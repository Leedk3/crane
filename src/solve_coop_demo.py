"""
CRANE cooperative demo: side-by-side ExtraLarge push.

Loads assets/coop_demo.usd (built by generate_coop_demo_scene.py).
Two forklifts approach an ExtraLarge box from both sides and push it
one grid unit downward — no planner needed, action is hardcoded.

Layout:
  Forklift_0 (r1) at x=-X_OFF, y=U+drift  [left]   → pushes from left
  Forklift_1 (r2) at x=+X_OFF, y=U+drift  [right]  → pushes from right
  IndustrialBox_0 at (0, 0) → pushed to (0, -U)

Usage:
    /isaac-sim/python.sh src/solve_coop_demo.py [--headless]
"""

import os, sys, time, argparse
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import imageio
import numpy as np

from isaacsim import SimulationApp

_parser = argparse.ArgumentParser(description="CRANE coop demo execution")
_parser.add_argument("--headless", action="store_true")
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",
})

from pxr import Gf

import omni.usd
from isaacsim.core.api import SimulationContext
from isaacsim.core.utils.stage import open_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.sensors.camera import Camera

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from my_utils import assets_root_path
from my_utils.isaacsim_utils import (
    MultiRobotController,
    UNIT_SIZE,
    SPEED_ROLLER, SPEED_BACK_WHEEL_MOVE, SPEED_BACK_WHEEL_TURNING,
    H_PLACEONGROUND, H_PLACEONOBJECT, H_MOVE,
)

USD_PATH   = os.path.join(assets_root_path, "coop_demo.usd")
VIDEO_PATH = os.path.join(assets_root_path, "coop_demo.mp4")

U     = UNIT_SIZE         # 1.7 m
X_OFF = 0.5 * U           # must match generate_coop_demo_scene.py


# ── Camera ────────────────────────────────────────────────────────────────────

def _setup_camera(stage):
    eye    = [-5.0, 3.0, 8.0]
    target = [0.0, 0.0, 0.0]
    set_camera_view(eye=eye, target=target,
                    camera_prim_path="/OmniverseKit_Persp")
    cam = Camera(
        prim_path="/World/Camera_0",
        frequency=20,
        resolution=(1920, 1080),
    )
    cam.initialize()
    cam_prim = stage.GetPrimAtPath("/World/Camera_0")
    cam_prim.GetAttribute("focalLength").Set(18.15)
    cam_prim.GetAttribute("focusDistance").Set(float(400))
    set_camera_view(eye=eye, target=target,
                    camera_prim_path="/World/Camera_0")
    return cam


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(USD_PATH):
        raise FileNotFoundError(
            f"USD not found: {USD_PATH}\n"
            f"Run generate_coop_demo_scene.py first."
        )

    print(f"Loading USD: {USD_PATH}", flush=True)
    open_stage(USD_PATH)
    stage = omni.usd.get_context().get_stage()

    # Ensure lights exist for RTX headless rendering
    from pxr import UsdLux, Gf as _Gf
    if not stage.GetPrimAtPath("/World/DomeLight").IsValid():
        _dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        _dome.GetIntensityAttr().Set(1000.0)
        _dome.GetColorAttr().Set(_Gf.Vec3f(1.0, 1.0, 1.0))
    if not stage.GetPrimAtPath("/World/DistantLight").IsValid():
        _dist = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        _dist.GetIntensityAttr().Set(3000.0)
        _dist.GetAngleAttr().Set(0.53)

    for key in ("Forklift_0", "Forklift_1", "IndustrialBox_0"):
        if not stage.GetPrimAtPath(f"/World/{key}").IsValid():
            raise RuntimeError(f"Expected prim '/World/{key}' not found in stage.")
    print("Stage prims: Forklift_0, Forklift_1, IndustrialBox_0 — OK", flush=True)

    # Hardcoded cooperative side-push: both robots push the ExtraLarge box
    # from x=±X_OFF downward by one grid unit (to y = -U).
    isaacsim_action_list = [{
        "action_name": "coopp_side",
        "robot":       "both",
        "o_prim":      "/World/IndustrialBox_0",
        "p_dest":      Gf.Vec3d(0.0, -U, 0.0),
    }]

    print(f"\nHardcoded action: coopp_side")
    print(f"  Box destination: (0, {-U:.3f}, 0)", flush=True)

    # Setup controllers
    r1_prim = stage.GetPrimAtPath("/World/Forklift_0")
    r2_prim = stage.GetPrimAtPath("/World/Forklift_1")
    multi_ctrl = MultiRobotController(
        stage=stage,
        r1_prim=r1_prim,
        r2_prim=r2_prim,
        speed_roller=SPEED_ROLLER,
        speed_back_wheel_move=SPEED_BACK_WHEEL_MOVE,
        speed_back_wheel_turning=SPEED_BACK_WHEEL_TURNING,
        h_placeonground=H_PLACEONGROUND,
        h_placeonobject=H_PLACEONOBJECT,
        h_move=H_MOVE,
    )

    # Physics
    sim = SimulationContext()
    sim.reset()
    sim.play()

    # Camera
    cam = _setup_camera(stage)

    # Warm up renderer (60 frames ≈ 1 s at 60 fps)
    print("Warming up renderer (60 frames)...", flush=True)
    for _ in range(60):
        simulation_app.update()

    diag = cam.get_rgb()
    if diag is None:
        print("[WARN] Camera still returns None after warmup!", flush=True)
    else:
        mean_px = float(np.mean(diag))
        max_px  = int(np.max(diag))
        print(f"Renderer ready: mean={mean_px:.1f}  max={max_px}", flush=True)
        diag_png = os.path.join(assets_root_path, "diag_coop_demo.png")
        imageio.imwrite(diag_png, diag.astype("uint8"))
        print(f"Diagnostic PNG saved: {diag_png}", flush=True)
        if max_px == 0:
            print("[WARN] Frame is all-black — GPU renderer may not be rendering",
                  flush=True)

    # Execute action + record video
    print(f"\nRecording → {VIDEO_PATH}", flush=True)
    frames_captured = 0
    frame_count     = 0

    with imageio.get_writer(VIDEO_PATH, fps=20) as writer:
        while multi_ctrl.action_idx < len(isaacsim_action_list):
            simulation_app.update()
            if not sim._timeline.is_playing():
                continue

            frame_rgb = cam.get_rgb()
            if frame_rgb is not None and frame_rgb.shape[0] > 0:
                writer.append_data(frame_rgb.astype("uint8"))
                frames_captured += 1

            multi_ctrl.step(isaacsim_action_list)

            if frame_count % 60 == 0:
                print(f"  step={frame_count:5d}  frames={frames_captured}"
                      f"  idx={multi_ctrl.action_idx}/{len(isaacsim_action_list)}",
                      flush=True)
            frame_count += 1

    sim.pause()
    print(f"\nVideo saved: {VIDEO_PATH}  ({frames_captured} frames)", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
