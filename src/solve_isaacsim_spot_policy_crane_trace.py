"""Replay CRANE/PDDL obstacle-clearing primitives with SpotFlatTerrainPolicy.

This Codex runner is a bridge between the successful CRANE symbolic trace and
the policy-based Spot validation. It reads the existing `_spot_actions.json`,
selects real CRANE actions, places lightweight physics boxes at the trace
coordinates, and asks two learned Spot policies to execute:

  - first single-robot push
  - first cooperative action, embodied as side-by-side pushing

It is intentionally primitive-level validation, not full-plan manipulation.
"""

import argparse
import ast
import json
import math
import os
import sys
import time

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import imageio
import numpy as np
from isaacsim import SimulationApp


_parser = argparse.ArgumentParser(description="CRANE trace primitives with Spot policy")
_parser.add_argument("--headless", action="store_true")
_parser.add_argument("--record-video", action="store_true", dest="record_video")
_parser.add_argument("--max-steps", type=int, default=6500)
_parser.add_argument("--video-stride", type=int, default=4)
_parser.add_argument("--actions-json", type=str, default="")
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",
})

import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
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
from my_utils.spot_policy import SpotPolicyWaypointController


def _vec(value):
    if isinstance(value, (list, tuple)):
        return np.array(value[:3], dtype=np.float64)
    return np.array(ast.literal_eval(value), dtype=np.float64)


def _unit_xy(src, dst):
    delta = np.asarray(dst[:2], dtype=np.float64) - np.asarray(src[:2], dtype=np.float64)
    norm = float(np.linalg.norm(delta))
    if norm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float64)
    return delta / norm


def _perp_xy(direction):
    return np.array([-direction[1], direction[0]], dtype=np.float64)


def _side_by_side_push_poses(box_xy, push_dir, backoff=1.0, lateral=0.42):
    box_xy = np.asarray(box_xy[:2], dtype=np.float64)
    push_dir = np.asarray(push_dir[:2], dtype=np.float64)
    perp = _perp_xy(push_dir)
    center = box_xy - push_dir * backoff
    left = center + perp * lateral
    right = center - perp * lateral
    return left, right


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
        ("PushPad", (0.51, 0.0, -0.03), (0.055, 0.42, 0.26), (0.10, 0.22, 0.95)),
    ]
    for name, translate, scale, color in specs:
        cube = UsdGeom.Cube.Define(stage, f"{root_path}/{name}")
        cube.GetSizeAttr().Set(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        xform = UsdGeom.XformCommonAPI(cube.GetPrim())
        xform.SetTranslate(Gf.Vec3d(*translate))
        xform.SetScale(Gf.Vec3f(*scale))


def _setup_camera():
    eye = [-8.5, -13.5, 13.0]
    target = [-1.5, 3.6, 0.0]
    set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")
    cam = Camera(
        prim_path="/World/Camera_SpotPolicyTraceCodex",
        frequency=20,
        resolution=(1920, 1080),
    )
    cam.initialize()
    set_camera_view(eye=eye, target=target, camera_prim_path="/World/Camera_SpotPolicyTraceCodex")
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


def _load_actions():
    path = _args.actions_json or os.path.join(
        assets_root_path, "crane_multi_12x12_0_spot_actions.json"
    )
    with open(path) as f:
        actions = json.load(f)
    single = next(a for a in actions if a["action_name"] == "push")
    coop = (
        next((a for a in actions if a["action_name"] == "coopp"), None)
        or next((a for a in actions if a["action_name"] == "coopp_side"), None)
        or next(a for a in actions if a["action_name"] == "coopcarry")
    )
    print(
        f"Loaded CRANE trace primitives: single={single['action_name']} "
        f"coop={coop['action_name']} from {path}",
        flush=True,
    )
    return single, coop, path


def _setup_scene(world, single_action, coop_action):
    stage = omni.usd.get_context().get_stage()
    assets_root = get_assets_root_path()
    if assets_root:
        prim = define_prim("/World/Ground", "Xform")
        prim.GetReferences().AddReference(
            assets_root + "/Isaac/Environments/Grid/default_environment.usd"
        )
    _ensure_lights(stage)

    single_box_pos = _vec(single_action["p2"])
    coop_box_pos = _vec(coop_action.get("p_box", coop_action.get("p_r1")))

    single_box = world.scene.add(
        DynamicCuboid(
            prim_path="/World/TraceSingleBox",
            name="trace_single_box",
            position=np.array([single_box_pos[0], single_box_pos[1], 0.24]),
            scale=np.array([0.46, 0.46, 0.42]),
            color=np.array([0.95, 0.55, 0.20]),
            mass=0.9,
        )
    )
    coop_box = world.scene.add(
        DynamicCuboid(
            prim_path="/World/TraceCoopBox",
            name="trace_coop_box",
            position=np.array([coop_box_pos[0], coop_box_pos[1], 0.30]),
            scale=np.array([1.20, 0.58, 0.52]),
            color=np.array([0.20, 0.45, 0.95]),
            mass=2.2,
        )
    )

    coop_dir = _unit_xy(coop_box_pos, _vec(coop_action.get("p_dest", coop_action.get("p_box"))))
    side_a, side_b = _side_by_side_push_poses(coop_box_pos, coop_dir)
    points = [
        _vec(single_action["p1"]), _vec(single_action["p2"]), _vec(single_action["p3"]),
        np.array([side_a[0], side_a[1], 0.0]),
        np.array([side_b[0], side_b[1], 0.0]),
        _vec(coop_action.get("p_dest", coop_action.get("p_box"))),
    ]
    for idx, p in enumerate(points):
        world.scene.add(
            VisualCuboid(
                prim_path=f"/World/TraceMarker_{idx}",
                name=f"trace_marker_{idx}",
                position=np.array([p[0], p[1], 0.018]),
                scale=np.array([0.06, 0.06, 0.008]),
                color=np.array([0.10, 0.10, 0.10]),
            )
        )
    return single_box, coop_box


def _make_spots(single_action):
    p1 = _vec(single_action["p1"])
    p2 = _vec(single_action["p2"])
    direction = _unit_xy(p1, p2)
    # Start slightly behind the first CRANE push pose.
    r1_start = p1 - np.array([direction[0], direction[1], 0.0]) * 1.0
    r2_start = p1 - np.array([direction[0], direction[1], 0.0]) * 2.0
    spot0 = SpotFlatTerrainPolicy(
        prim_path="/World/Spot_0",
        name="Spot_0",
        position=np.array([r1_start[0], r1_start[1] + 0.55, 0.8]),
    )
    spot1 = SpotFlatTerrainPolicy(
        prim_path="/World/Spot_1",
        name="Spot_1",
        position=np.array([r2_start[0], r2_start[1] - 0.55, 0.8]),
    )
    stage = omni.usd.get_context().get_stage()
    _add_face_pusher(stage, "/World/Spot_0")
    _add_face_pusher(stage, "/World/Spot_1")
    return (
        SpotPolicyWaypointController(spot0, "r1"),
        SpotPolicyWaypointController(spot1, "r2"),
    )


class CraneTraceRunner:
    def __init__(self, r1, r2, single_box, coop_box, single_action, coop_action):
        self.r1 = r1
        self.r2 = r2
        self.single_box = single_box
        self.coop_box = coop_box
        self.single = single_action
        self.coop = coop_action
        self.stage_name = "single_approach"
        self.single_start = single_box.get_world_pose()[0]
        self.coop_start = coop_box.get_world_pose()[0]
        self.single_dir = _unit_xy(_vec(single_action["p1"]), _vec(single_action["p3"]))
        self.coop_dir = _unit_xy(_vec(coop_action.get("p_box", "0,0,0")), _vec(coop_action["p_dest"]))
        self.coop_pose_a, self.coop_pose_b = _side_by_side_push_poses(
            _vec(coop_action.get("p_box", "0,0,0")), self.coop_dir
        )
        self.metrics = {
            "single_action": single_action["action_name"],
            "single_object": single_action.get("o"),
            "coop_action": coop_action["action_name"],
            "coop_object": coop_action.get("o"),
            "coop_physical_formation": "side_by_side_push",
            "single_start": self.single_start.tolist(),
            "coop_start": self.coop_start.tolist(),
        }

    def done(self):
        return self.stage_name == "done"

    def _reset_for_coop(self):
        self.r1.reset_pose([self.coop_pose_a[0], self.coop_pose_a[1], 0.8])
        self.r2.reset_pose([self.coop_pose_b[0], self.coop_pose_b[1], 0.8])

    def step(self):
        if self.stage_name == "single_approach":
            p1 = _vec(self.single["p1"])
            reached = self.r1.command_to([p1[0], p1[1]], stop_distance=0.32).reached
            self.r2.stop()
            if reached:
                yaw = math.atan2(float(self.single_dir[1]), float(self.single_dir[0]))
                if self.r1.command_heading(yaw).reached:
                    self.stage_name = "single_push"
            return

        if self.stage_name == "single_push":
            pos = self.single_box.get_world_pose()[0]
            disp = np.dot(np.asarray(pos[:2]) - np.asarray(self.single_start[:2]), self.single_dir)
            if float(disp) >= 0.45:
                self.r1.stop()
                self._reset_for_coop()
                self.stage_name = "coop_approach"
            else:
                self.r1.set_world_velocity(0.34 * self.single_dir)
            self.r2.stop()
            return

        if self.stage_name == "coop_approach":
            a = self.r1.command_to(self.coop_pose_a, stop_distance=0.34)
            b = self.r2.command_to(self.coop_pose_b, stop_distance=0.34)
            if a.reached and b.reached:
                yaw = math.atan2(float(self.coop_dir[1]), float(self.coop_dir[0]))
                ha = self.r1.command_heading(yaw)
                hb = self.r2.command_heading(yaw)
                if ha.reached and hb.reached:
                    self.stage_name = "coop_push"
            return

        if self.stage_name == "coop_push":
            pos = self.coop_box.get_world_pose()[0]
            disp = np.dot(np.asarray(pos[:2]) - np.asarray(self.coop_start[:2]), self.coop_dir)
            if float(disp) >= 0.32:
                self.r1.stop()
                self.r2.stop()
                self.stage_name = "done"
            else:
                self.r1.set_world_velocity(0.30 * self.coop_dir)
                self.r2.set_world_velocity(0.30 * self.coop_dir)

    def finalize(self):
        single_end = self.single_box.get_world_pose()[0]
        coop_end = self.coop_box.get_world_pose()[0]
        single_disp = np.dot(np.asarray(single_end[:2]) - np.asarray(self.single_start[:2]), self.single_dir)
        coop_disp = np.dot(np.asarray(coop_end[:2]) - np.asarray(self.coop_start[:2]), self.coop_dir)
        self.metrics.update({
            "single_end": single_end.tolist(),
            "coop_end": coop_end.tolist(),
            "single_displacement": float(single_disp),
            "coop_displacement": float(coop_disp),
            "single_success": float(single_disp) >= 0.45,
            "coop_success": float(coop_disp) >= 0.32,
            "final_stage": self.stage_name,
        })
        return self.metrics


def main():
    single_action, coop_action, actions_path = _load_actions()
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 500, rendering_dt=1 / 50)
    single_box, coop_box = _setup_scene(world, single_action, coop_action)
    r1, r2 = _make_spots(single_action)

    world.reset()
    state = {"initialized": False}

    def on_physics_step(step_size):
        if not state["initialized"]:
            r1.initialize()
            r2.initialize()
            state["initialized"] = True
            return
        r1.forward(step_size)
        r2.forward(step_size)

    world.add_physics_callback("spot_policy_trace_step", callback_fn=on_physics_step)
    r1.stop()
    r2.stop()
    print("Stabilizing Spot policies with zero command...", flush=True)
    for _ in range(250):
        world.step(render=True)

    cam = _setup_camera() if _args.record_video else None
    writer = None
    frames = 0
    video_path = os.path.join(assets_root_path, "spot_policy_crane_trace_spot.mp4")
    if _args.record_video:
        for _ in range(80):
            world.step(render=True)
        diag = _camera_rgb(cam)
        if diag is not None:
            diag_path = os.path.join(assets_root_path, "spot_policy_crane_trace_spot_diag.png")
            imageio.imwrite(diag_path, diag.astype("uint8"))
            print(f"Renderer ready: diag={diag_path} mean={float(np.mean(diag)):.1f}", flush=True)
        writer = imageio.get_writer(video_path, fps=max(1, 50 // max(_args.video_stride, 1)))

    runner = CraneTraceRunner(r1, r2, single_box, coop_box, single_action, coop_action)
    print(f"Running CRANE trace Spot policy primitives from {actions_path}", flush=True)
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
    metrics_path = os.path.join(assets_root_path, "spot_policy_crane_trace_spot_metrics.json")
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
