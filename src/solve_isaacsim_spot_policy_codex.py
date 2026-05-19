"""Policy-based Spot validation for CRANE-style Isaac experiments.

This is a Codex-only experiment runner. It does not replace the existing
forklift or kinematic robot-dog pipeline. It uses Isaac Sim's learned
SpotFlatTerrainPolicy for locomotion, then layers simple CRANE primitives on
top:

  1. blank-grid PDDL-style waypoint following
  2. single Spot box push
  3. two-Spot cooperative box push

Usage:
    /isaac-sim/python.sh src/solve_isaacsim_spot_policy_codex.py \
        --headless --scenario all --record-video
"""

import argparse
import json
import os
import sys
import time

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import imageio
import numpy as np

from isaacsim import SimulationApp


_parser = argparse.ArgumentParser(description="CRANE Codex Spot policy validation")
_parser.add_argument("--headless", action="store_true")
_parser.add_argument(
    "--scenario",
    choices=["waypoints", "single_push", "coop_push", "all"],
    default="all",
)
_parser.add_argument("--record-video", action="store_true", dest="record_video")
_parser.add_argument("--max-steps", type=int, default=9000)
_parser.add_argument("--video-stride", type=int, default=3)
_parser.add_argument("--size", type=int, default=12)
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",
})

import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
from isaacsim.core.utils.prims import define_prim
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
from isaacsim.sensors.camera import Camera
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdLux

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from my_utils import assets_root_path
from my_utils.isaacsim_utils import UNIT_SIZE
from my_utils.spot_policy_codex import SpotPolicyWaypointController


def _grid_xy(row: int, col: int, size: int) -> tuple[float, float]:
    x_3d = (col - size / 2 + 0.5) * UNIT_SIZE
    y_3d = (-row + size / 2 - 0.5) * UNIT_SIZE
    return x_3d, y_3d


def _ensure_lights(stage):
    if not stage.GetPrimAtPath("/World/DomeLight").IsValid():
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.GetIntensityAttr().Set(1000.0)
        dome.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    if not stage.GetPrimAtPath("/World/DistantLight").IsValid():
        dist = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        dist.GetIntensityAttr().Set(3500.0)
        dist.GetAngleAttr().Set(0.53)


def _add_face_pusher(stage, robot_path: str):
    root_path = f"{robot_path}/CodexFaceManipulator"
    root = UsdGeom.Xform.Define(stage, root_path)
    UsdGeom.XformCommonAPI(root.GetPrim()).SetTranslate(Gf.Vec3d(0.58, 0.0, 0.38))

    specs = [
        ("Mount", (0.00, 0.0, 0.00), (0.10, 0.30, 0.16), (0.05, 0.055, 0.06)),
        ("Boom", (0.22, 0.0, 0.02), (0.34, 0.055, 0.055), (0.55, 0.58, 0.60)),
        ("Wrist", (0.43, 0.0, -0.02), (0.08, 0.18, 0.10), (0.95, 0.78, 0.22)),
        ("PushPad", (0.51, 0.0, -0.03), (0.055, 0.42, 0.26), (0.10, 0.22, 0.95)),
    ]
    for name, translate, scale, color in specs:
        cube = UsdGeom.Cube.Define(stage, f"{root_path}/{name}")
        cube.GetSizeAttr().Set(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        xform = UsdGeom.XformCommonAPI(cube.GetPrim())
        xform.SetTranslate(Gf.Vec3d(*translate))
        xform.SetScale(Gf.Vec3f(*scale))


def _setup_scene(world: World):
    stage = omni.usd.get_context().get_stage()
    assets_root = get_assets_root_path()
    if assets_root:
        prim = define_prim("/World/Ground", "Xform")
        prim.GetReferences().AddReference(
            assets_root + "/Isaac/Environments/Grid/default_environment.usd"
        )
    _ensure_lights(stage)

    # Low-profile grid markers. They are visual only and help read the PDDL
    # lattice in videos without changing contacts.
    for row in range(4, 8):
        for col in range(3, 9):
            x, y = _grid_xy(row, col, _args.size)
            world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/GridMarker_{row}_{col}",
                    name=f"grid_marker_{row}_{col}",
                    position=np.array([x, y, 0.012]),
                    scale=np.array([0.035, 0.035, 0.006]),
                    color=np.array([0.18, 0.18, 0.18]),
                )
            )


def _setup_camera():
    eye = [-8.0, -12.0, 10.0]
    target = [0.0, 0.0, 0.0]
    set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")
    cam = Camera(
        prim_path="/World/Camera_SpotPolicyCodex",
        frequency=20,
        resolution=(1920, 1080),
    )
    cam.initialize()
    set_camera_view(eye=eye, target=target, camera_prim_path="/World/Camera_SpotPolicyCodex")
    return cam


def _camera_rgb(cam):
    rgb = cam.get_rgb()
    if rgb is None:
        rgba = cam.get_rgba()
        if rgba is not None and getattr(rgba, "shape", (0,))[0] > 0:
            rgb = rgba[:, :, :3]
    if rgb is not None and hasattr(rgb, "numpy"):
        rgb = rgb.numpy()
    return rgb


def _make_spots():
    r1_xy = _grid_xy(6, 3, _args.size)
    r2_xy = _grid_xy(7, 3, _args.size)
    spot0 = SpotFlatTerrainPolicy(
        prim_path="/World/Spot_0",
        name="Spot_0",
        position=np.array([r1_xy[0], r1_xy[1], 0.8]),
    )
    spot1 = SpotFlatTerrainPolicy(
        prim_path="/World/Spot_1",
        name="Spot_1",
        position=np.array([r2_xy[0], r2_xy[1], 0.8]),
    )
    stage = omni.usd.get_context().get_stage()
    _add_face_pusher(stage, "/World/Spot_0")
    _add_face_pusher(stage, "/World/Spot_1")
    return (
        SpotPolicyWaypointController(spot0, "r1"),
        SpotPolicyWaypointController(spot1, "r2"),
    )


def _make_boxes(world: World):
    single_xy = _grid_xy(6, 6, _args.size)
    coop_xy = _grid_xy(7, 7, _args.size)
    single = world.scene.add(
        DynamicCuboid(
            prim_path="/World/SinglePushBox",
            name="single_push_box",
            position=np.array([single_xy[0], single_xy[1], 0.32]),
            scale=np.array([0.65, 0.65, 0.55]),
            color=np.array([0.95, 0.55, 0.20]),
            mass=1.5,
        )
    )
    coop = world.scene.add(
        DynamicCuboid(
            prim_path="/World/CoopPushBox",
            name="coop_push_box",
            position=np.array([coop_xy[0], coop_xy[1], 0.36]),
            scale=np.array([0.95, 0.75, 0.65]),
            color=np.array([0.20, 0.45, 0.95]),
            mass=3.0,
        )
    )
    # A backstop makes the grid read as a task area in the camera.
    world.scene.add(
        FixedCuboid(
            prim_path="/World/TaskAreaBackstop",
            name="task_area_backstop",
            position=np.array([single_xy[0] + 3.2, single_xy[1] - 1.2, 0.12]),
            scale=np.array([0.08, 2.8, 0.24]),
            color=np.array([0.20, 0.20, 0.22]),
        )
    )
    return single, coop


class ScenarioRunner:
    def __init__(self, r1, r2, single_box, coop_box):
        self.r1 = r1
        self.r2 = r2
        self.single_box = single_box
        self.coop_box = coop_box
        self.stage_name = "init"
        self.stage_idx = 0
        self.reset_count = 0
        self.metrics = {
            "scenario": _args.scenario,
            "waypoints_reached": 0,
            "waypoints_total": 0,
            "phase_resets": 0,
            "r1_start": r1.position().tolist(),
            "r2_start": r2.position().tolist(),
            "single_push_start": single_box.get_world_pose()[0].tolist(),
            "coop_push_start": coop_box.get_world_pose()[0].tolist(),
        }

        self.waypoints = [
            (
                _grid_xy(6, 4, _args.size),
                _grid_xy(7, 4, _args.size),
            ),
            (
                _grid_xy(5, 5, _args.size),
                _grid_xy(8, 5, _args.size),
            ),
            (
                _grid_xy(5, 6, _args.size),
                _grid_xy(8, 6, _args.size),
            ),
        ]
        self.metrics["waypoints_total"] = len(self.waypoints) * 2
        self.single_targets = {
            "approach": _grid_xy(6, 5, _args.size),
            "push_to": (_grid_xy(6, 6, _args.size)[0] + 0.75, _grid_xy(6, 6, _args.size)[1]),
        }
        self.coop_targets = {
            "r1_approach": (_grid_xy(7, 7, _args.size)[0] - 0.9, _grid_xy(7, 7, _args.size)[1] + 0.42),
            "r2_approach": (_grid_xy(7, 7, _args.size)[0] - 0.9, _grid_xy(7, 7, _args.size)[1] - 0.42),
            "push_to_x": _grid_xy(7, 7, _args.size)[0] + 0.65,
        }

    def _enabled(self, name: str) -> bool:
        return _args.scenario in ("all", name)

    def done(self) -> bool:
        return self.stage_name == "done"

    def _reset_robots_for_phase(self):
        r1_xy = _grid_xy(6, 3, _args.size)
        r2_xy = _grid_xy(7, 3, _args.size)
        self.r1.reset_pose([r1_xy[0], r1_xy[1], 0.8])
        self.r2.reset_pose([r2_xy[0], r2_xy[1], 0.8])
        self.reset_count += 1
        self.metrics["phase_resets"] = self.reset_count

    def step(self):
        if self.stage_name == "init":
            if self._enabled("waypoints"):
                self.stage_name = "waypoints"
                self.stage_idx = 0
            elif self._enabled("single_push"):
                self.stage_name = "single_approach"
            elif self._enabled("coop_push"):
                self.stage_name = "coop_approach"
            else:
                self.stage_name = "done"

        if self.stage_name == "waypoints":
            if self.stage_idx >= len(self.waypoints):
                self.r1.stop()
                self.r2.stop()
                if self._enabled("single_push"):
                    self._reset_robots_for_phase()
                self.stage_name = "single_approach" if self._enabled("single_push") else (
                    "coop_approach" if self._enabled("coop_push") else "done"
                )
                return
            t1, t2 = self.waypoints[self.stage_idx]
            a = self.r1.command_to(t1)
            b = self.r2.command_to(t2)
            self.metrics["last_waypoint_distances"] = [a.distance, b.distance]
            self.metrics["last_commands"] = [a.command.tolist(), b.command.tolist()]
            if a.reached and b.reached:
                self.metrics["waypoints_reached"] += 2
                self.stage_idx += 1
            return

        if self.stage_name == "single_approach":
            self.r2.stop()
            if self.r1.command_to(self.single_targets["approach"], stop_distance=0.32).reached:
                self.stage_name = "single_push"
            return

        if self.stage_name == "single_push":
            box_pos = self.single_box.get_world_pose()[0]
            single_dx = float(box_pos[0] - self.metrics["single_push_start"][0])
            if single_dx >= 0.55:
                self.r1.stop()
                if self._enabled("coop_push"):
                    self._reset_robots_for_phase()
                    self.stage_name = "coop_approach"
                else:
                    self.stage_name = "done"
            else:
                self.r1.set_command([0.35, 0.0, 0.0])
            self.r2.stop()
            return

        if self.stage_name == "coop_approach":
            a = self.r1.command_to(self.coop_targets["r1_approach"], stop_distance=0.32)
            b = self.r2.command_to(self.coop_targets["r2_approach"], stop_distance=0.32)
            if a.reached and b.reached:
                self.stage_name = "coop_push"
            return

        if self.stage_name == "coop_push":
            box_pos = self.coop_box.get_world_pose()[0]
            coop_dx = float(box_pos[0] - self.metrics["coop_push_start"][0])
            if coop_dx >= 0.40:
                self.r1.stop()
                self.r2.stop()
                self.stage_name = "done"
            else:
                self.r1.set_command([0.32, 0.0, 0.0])
                self.r2.set_command([0.32, 0.0, 0.0])

    def finalize(self):
        single_end = self.single_box.get_world_pose()[0]
        coop_end = self.coop_box.get_world_pose()[0]
        self.metrics["r1_end"] = self.r1.position().tolist()
        self.metrics["r2_end"] = self.r2.position().tolist()
        self.metrics["single_push_end"] = single_end.tolist()
        self.metrics["coop_push_end"] = coop_end.tolist()
        self.metrics["single_push_dx"] = float(single_end[0] - self.metrics["single_push_start"][0])
        self.metrics["coop_push_dx"] = float(coop_end[0] - self.metrics["coop_push_start"][0])
        self.metrics["single_push_success"] = self.metrics["single_push_dx"] >= 0.55
        self.metrics["coop_push_success"] = self.metrics["coop_push_dx"] >= 0.40
        self.metrics["final_stage"] = self.stage_name
        return self.metrics


def main():
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 500, rendering_dt=1 / 50)
    _setup_scene(world)
    single_box, coop_box = _make_boxes(world)
    r1, r2 = _make_spots()

    world.reset()
    policy_state = {"initialized": False}

    def on_physics_step(step_size):
        if not policy_state["initialized"]:
            r1.initialize()
            r2.initialize()
            policy_state["initialized"] = True
            return
        r1.forward(step_size)
        r2.forward(step_size)

    world.add_physics_callback("spot_policy_codex_step", callback_fn=on_physics_step)
    r1.stop()
    r2.stop()
    print("Stabilizing Spot policies with zero command...", flush=True)
    for _ in range(250):
        world.step(render=True)

    cam = _setup_camera() if _args.record_video else None
    writer = None
    video_path = os.path.join(assets_root_path, f"spot_policy_codex_{_args.scenario}.mp4")
    if _args.record_video:
        for _ in range(80):
            world.step(render=True)
        diag = _camera_rgb(cam)
        if diag is not None:
            diag_path = os.path.join(assets_root_path, f"spot_policy_codex_{_args.scenario}_diag.png")
            imageio.imwrite(diag_path, diag.astype("uint8"))
            print(f"Renderer ready: diag={diag_path} mean={float(np.mean(diag)):.1f}", flush=True)
        writer = imageio.get_writer(video_path, fps=max(1, 50 // max(_args.video_stride, 1)))

    runner = ScenarioRunner(r1, r2, single_box, coop_box)
    frames = 0
    print(f"Running Spot policy scenario={_args.scenario}", flush=True)
    for step in range(_args.max_steps):
        runner.step()
        world.step(render=True)

        if writer is not None and step % max(_args.video_stride, 1) == 0:
            rgb = _camera_rgb(cam)
            if rgb is not None and rgb.shape[0] > 0:
                writer.append_data(rgb.astype("uint8"))
                frames += 1

        if step % 250 == 0:
            print(f"  step={step:5d} stage={runner.stage_name} frames={frames}", flush=True)
        if runner.done():
            break

    r1.stop()
    r2.stop()
    for _ in range(80):
        world.step(render=True)

    metrics = runner.finalize()
    metrics_path = os.path.join(assets_root_path, f"spot_policy_codex_{_args.scenario}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)

    if writer is not None:
        writer.close()
        print(f"Video saved: {video_path} ({frames} frames)", flush=True)

    if not _args.headless:
        try:
            while simulation_app.is_running():
                world.step(render=True)
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
    simulation_app.close()


if __name__ == "__main__":
    main()
