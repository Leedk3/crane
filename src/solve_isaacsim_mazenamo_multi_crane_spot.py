"""Codex CRANE execution path for robot-dog style Isaac Sim experiments.

This script leaves the existing forklift pipeline untouched. It reuses the
same scene/PDDL/planner path, then executes the symbolic plan with a USD-pose
kinematic robot-dog primitive controller. This is a concept-validation baseline,
not a physically valid Spot gait/contact controller.

Usage:
    /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_spot.py \
        --size 12 --problem_idx 0 --headless --max-actions 20
"""

import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import argparse
import json
import time

import imageio
import numpy as np

from isaacsim import SimulationApp


_parser = argparse.ArgumentParser(
    description="CRANE Codex robot-dog execution in Isaac Sim"
)
_parser.add_argument("--size", type=int, default=12)
_parser.add_argument("--problem_idx", type=int, default=0)
_parser.add_argument("--mode", type=str, default="hard")
_parser.add_argument("--headless", action="store_true")
_parser.add_argument("--timeout", type=float, default=60.0)
_parser.add_argument("--planner", type=str, default="crane",
                     choices=["crane", "flax", "pure"])
_parser.add_argument("--max-actions", type=int, default=0, dest="max_actions")
_parser.add_argument("--video-stride", type=int, default=2, dest="video_stride")
_parser.add_argument("--no-video", action="store_true", dest="no_video",
                     help="Execute actions and save JSON without creating a camera/video writer")
_parser.add_argument("--no-physics", action="store_true", dest="no_physics",
                     help="Run the kinematic executor as USD pose updates without starting physics playback")
_parser.add_argument("--speed", type=float, default=2.2,
                     help="Kinematic robot speed in metres/sec")
_parser.add_argument("--no-resample", action="store_true", dest="no_resample",
                     help="Do not add sampled free positions; solve only current scene graph")
_parser.add_argument("--embodiment", type=str, default="auto",
                     choices=["auto", "spot", "anymal", "forklift"],
                     help="Which Isaac scene embodiment to load")
_parser.add_argument("--use-original-pddl", action="store_true",
                     dest="use_original_pddl",
                     help="Solve the existing CRANE/PDDL problem directly instead of rebuilding PDDL from stage geometry")
_parser.add_argument("--plan-file", type=str, default="",
                     help="Optional saved text plan to execute instead of invoking a planner")
_parser.add_argument("--rl-mode", action="store_true", dest="rl_mode",
                     help="Use pre-trained RSL-RL locomotion policy instead of kinematic control")
_parser.add_argument("--rl-checkpoint", type=str, default="", dest="rl_checkpoint",
                     help="Path to RSL-RL checkpoint .pt (auto-detected from --embodiment if empty)")
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",   # PathTracing causes RTX/PhysX mutex crash; RayTracedLighting is stable
})


import omni.usd
import pddlgym
from pddlgym.structs import LiteralConjunction
from isaacsim.core.api import SimulationContext, World
from isaacsim.core.utils.stage import open_stage
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, UsdLux

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from my_utils import WAREHOUSE_SIZE, assets_root_path
from my_utils.pddl_utils import create_guider
from my_utils.isaacsim_utils import (
    UNIT_SIZE,
    get_object_positions,
    get_isaacsim_action_list_multi,
    isaacsim_to_pddl_multi,
    link_multi_pddl_file_to_pddlgym,
    sample_additional_positions,
)
from my_utils.isaacsim_utils_spot import (
    CodexMultiRobotDogController,
    RLMultiRobotDogController,
    find_robot_prim,
    normalize_robot_object_names,
)
from planning import (
    CRANEPlanner,
    FD,
    FlaxPlanner,
    PlanningFailure,
    PlanningTimeout,
)


def _grid_pos_dict(size):
    out = {}
    for row in range(size):
        for col in range(size):
            x_3d = (col - size / 2 + 0.5) * UNIT_SIZE
            y_3d = (-row + size / 2 - 0.5) * UNIT_SIZE
            out[f"p{row * size + col}"] = (x_3d, y_3d)
    return out


def _stage_obj2grid_pos(stage, size):
    """Map root-level stage prims to original PDDL p{idx} grid cells."""
    from my_utils.isaacsim_utils_spot import get_prim_world_position

    out = {}
    for prim in stage.Traverse():
        parts = prim.GetPath().pathString.split("/")
        if len(parts) != 3:
            continue
        name = parts[2]
        if not name.startswith((
            "Spot_", "ANYmal_", "Anymal_", "RobotDog_", "Forklift_",
            "IndustrialBox_", "PlasticBox_", "Cardbox_", "Goal_",
        )):
            continue
        try:
            pos = get_prim_world_position(stage, f"/World/{name}")
        except Exception:
            continue
        col = int(round(float(pos[0]) / UNIT_SIZE + size / 2 - 0.5))
        row = int(round(size / 2 - 0.5 - float(pos[1]) / UNIT_SIZE))
        if 0 <= row < size and 0 <= col < size:
            out[name] = f"p{row * size + col}"

    out = normalize_robot_object_names(out)
    return out


def _parse_pddl_object_positions(pddl_path):
    import re
    content = open(pddl_path).read()
    return dict(re.findall(r"\(oAt\s+([A-Za-z0-9_]+)\s+(p\d+)\)", content))


class _TextPlanAction:
    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


def _load_text_plan(plan_path):
    actions = []
    with open(plan_path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(";") or line.startswith("#"):
                continue
            if line.startswith("(") and line.endswith(")"):
                line = line[1:-1].strip()
            if "(" in line and line.endswith(")"):
                text = line
            else:
                parts = line.split()
                text = f"{parts[0]}({','.join(parts[1:])})"
            actions.append(_TextPlanAction(text))
    print(f"Loaded text plan: {plan_path} ({len(actions)} actions)", flush=True)
    return actions


def _annotate_action_prims(action_list, stage_obj2pos, pddl_obj2pos):
    pos_to_prim = {}
    for prim_name, pos_name in stage_obj2pos.items():
        if prim_name.startswith(("IndustrialBox_", "PlasticBox_", "Cardbox_")):
            pos_to_prim[pos_name] = f"/World/{prim_name}"

    for action in action_list:
        for key in ("o", "o1", "o2"):
            obj_name = action.get(key)
            if not obj_name:
                continue
            pos_name = pddl_obj2pos.get(obj_name)
            prim_path = pos_to_prim.get(pos_name)
            if prim_path:
                action["o_prim"] = prim_path
    return action_list


def _ensure_lights(stage):
    if not stage.GetPrimAtPath("/World/DomeLight").IsValid():
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.GetIntensityAttr().Set(1000.0)
        dome.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    if not stage.GetPrimAtPath("/World/DistantLight").IsValid():
        dist = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        dist.GetIntensityAttr().Set(3000.0)
        dist.GetAngleAttr().Set(0.53)


def _setup_camera(size, pos_dict):
    """Create a top-down overview camera and attach a Replicator RGB annotator.

    Capture strategy: switch the ACTIVE VIEWPORT to our overview camera so
    that world.step(render=True) drives the annotator directly, without
    requiring rep.orchestrator.step() calls that are unreliable alongside
    500 Hz physics callbacks.

    Camera height: with default ~60° hFOV and 1920×1080 (vFOV ≈ 36°),
    the vertical coverage at height h is h * tan(18°) ≈ h * 0.32 each side.
    For a (size*2)-metre scene we need h ≥ size*2 / (2*0.32) ≈ size*3.1.
    We use size*3.5 (≥42 m) to give a comfortable 10% margin.

    Returns (render_product, rgb_annotator).
    """
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    import omni.usd

    xs = [v[0] for v in pos_dict.values()]
    ys = [v[1] for v in pos_dict.values()]
    # Use min/max midpoint: object positions cluster in task areas, but the grid
    # is symmetric around (0,0). Average would be biased; midpoint is not.
    cx = (min(xs) + max(xs)) / 2 if xs else 0.0
    cy = (min(ys) + max(ys)) / 2 if ys else 0.0

    # Grid spans ±(size/2 * UNIT_SIZE). Add 15% margin for walls.
    from my_utils.isaacsim_utils import UNIT_SIZE as _UNIT
    half_extent = size / 2 * _UNIT * 1.15
    # height h so that h*tan(30°) ≥ half_extent  →  h ≥ half_extent / tan(30°)
    import math as _math
    height = max(half_extent / _math.tan(_math.radians(30)), 20.0)
    eye    = [cx, cy, height]
    target = [cx, cy, 0.0]

    # Create USD camera prim
    stage = omni.usd.get_context().get_stage()
    cam_path = "/World/Camera_Overview"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 10000.0))
    set_camera_view(eye=eye, target=target, camera_prim_path=cam_path)

    # Switch the active viewport to our camera so world.step(render=True)
    # renders OUR camera every frame. Attach the annotator to the viewport's
    # render product — data is always current after world.step(render=True).
    # Switch active viewport to our camera so world.step(render=True) drives it.
    # Also create an explicit 1920×1080 render product to guarantee resolution
    # independent of the virtual display DPI scaling.
    try:
        from omni.kit.viewport.utility import get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = cam_path
            try:
                viewport.set_resolution(1920, 1080)
            except Exception:
                pass
    except Exception as e:
        print(f"[Camera] Viewport switch failed ({e})", flush=True)

    # Always create a direct render product at the target resolution.
    # world.step(render=True) updates all render products in Isaac Sim 4.x.
    rp = rep.create.render_product(cam_path, (1920, 1080))
    print(f"[Camera] render product 1920×1080 on {cam_path}", flush=True)

    # DiffuseAlbedo is a G-buffer output — bypasses the RTX denoiser entirely.
    # This prevents the 500 Hz physics dirty-flag resets from zeroing the frame.
    rgb_annot = rep.AnnotatorRegistry.get_annotator("DiffuseAlbedo", device="cpu")
    rgb_annot.attach([rp])
    print(f"[Camera] annotator=DiffuseAlbedo height={height:.1f}m eye=({cx:.1f},{cy:.1f},{height:.1f})", flush=True)
    return rp, rgb_annot


def _camera_rgb(cam_tuple):
    """Fetch the latest frame from the DiffuseAlbedo G-buffer annotator."""
    _, rgb_annot = cam_tuple
    data = rgb_annot.get_data()
    if data is None:
        return None
    if hasattr(data, "numpy"):
        data = data.numpy()
    # DiffuseAlbedo returns float32 in [0, 1]; convert to uint8 for imageio
    if data.dtype != np.uint8:
        data = (np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
    if data.ndim == 3 and data.shape[2] == 4:
        return data[:, :, :3]
    return data


def _apply_rtx_no_accumulation():
    """Force synchronous rendering so annotator always gets a complete frame.

    Root cause of black frames: world.step(render=True) QUEUES the render
    asynchronously; get_data() then reads a still-zeroed GPU buffer before the
    render finishes.  The replicator orchestrator fixes this by setting
    /app/asyncRendering=False before every capture (orchestrator.py:570).
    We apply the same fix permanently so all world.step(render=True) calls block
    until the render is fully committed to the annotator buffer.
    """
    try:
        import carb
        s = carb.settings.get_settings()
        s.set_bool("/app/asyncRendering", False)              # synchronous render (key fix)
        s.set_bool("/app/asyncRenderingLowLatency", False)
        s.set("/rtx/post/aa/op", 0)                          # disable temporal AA
        s.set("/rtx/directIllumination/samplesPerPixel", 1)  # 1 SPP, fast render
        s.set_bool("/rtx/ecoMode/enabled", False)
        # Force viewport to 1920×1080 so world.step(render=True) renders at full res
        s.set("/app/renderer/resolution/width", 1920)
        s.set("/app/renderer/resolution/height", 1080)
        print("[Camera] asyncRendering=False, RTL 1-SPP, viewport 1920×1080", flush=True)
    except Exception as e:
        print(f"[Camera] RTX settings unavailable: {e}", flush=True)


def _read_initial_dirs(size, problem_idx):
    pddl_src = os.path.join(
        _ROOT, "pddlgym", "pddl", f"mazenamo_multi_{size}x{size}",
        f"multi_problem_{problem_idx}.pddl",
    )
    r1_dir = r2_dir = "dirIsDown"
    if os.path.exists(pddl_src):
        import re
        content = open(pddl_src).read()
        m1 = re.search(r"\((dirIs\w+)\s+r1\)", content)
        m2 = re.search(r"\((dirIs\w+)\s+r2\)", content)
        if m1:
            r1_dir = m1.group(1)
        if m2:
            r2_dir = m2.group(1)
    return r1_dir, r2_dir


def _make_planner(planner_type, domain_name, timeout, seed=8):
    if planner_type == "pure":
        return FD(alias_flag="--alias lama-first")

    base_planner = FD(alias_flag="--alias lama-first")
    guider = create_guider("no-guidance", "fd-lama-first", 1, True, 1, seed)
    guider.seed(seed)
    guider.train(domain_name)

    planner_cls = CRANEPlanner if planner_type == "crane" else FlaxPlanner
    return planner_cls(
        is_strips_domain=True,
        base_planner=base_planner,
        search_guider=guider,
        seed=seed,
        complementary_rules="config/mazenamo_multi_complementary_rules_gemma3-12b.json",
        relaxation_rules="config/mazenamo_multi_relaxation_rules_gemma3-12b.json",
    )


def _solve(domain_name, planner_type, timeout):
    env = pddlgym.make(f"PDDLEnv{domain_name}Test-v0")
    problem_idx = 0
    for i, prob in enumerate(env.problems):
        if "multi_problem_0.pddl" in prob.problem_fname:
            problem_idx = i
            break
    env.fix_problem_index(problem_idx)

    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))

    planner = _make_planner(planner_type, domain_name, timeout)
    start = time.time()
    try:
        if planner_type == "pure":
            plan = planner(env.domain, state, timeout=timeout)
        else:
            plan, _ = planner(env.domain, state, timeout=timeout)
    except (PlanningTimeout, PlanningFailure) as exc:
        print(f"Planning failed: {exc}", flush=True)
        plan = []
    print(f"Plan length {len(plan)} in {time.time() - start:.2f}s", flush=True)
    return plan


def main():
    candidates = []
    if _args.embodiment in ("auto", "spot"):
        candidates.append(os.path.join(
            assets_root_path,
            f"{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_namo_multi_robotdog_spot_{_args.size}_{_args.problem_idx}.usd",
        ))
    if _args.embodiment in ("auto", "anymal"):
        candidates.append(os.path.join(
            assets_root_path,
            f"{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_namo_multi_robotdog_anymal_{_args.size}_{_args.problem_idx}.usd",
        ))
    if _args.embodiment in ("auto", "forklift"):
        candidates.append(os.path.join(
            assets_root_path,
            f"{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}_namo_multi_{_args.size}_{_args.problem_idx}.usd",
        ))
    usd_path = next((p for p in candidates if os.path.exists(p)), None)
    if usd_path is None:
        raise FileNotFoundError(
            "USD not found. Tried:\n"
            + "\n".join(f"  - {p}" for p in candidates)
            + "\nGenerate robot-dog scenes with generate_isaacsim_mazenamo_multi_robotdog_spot.py."
        )

    print(f"Loading USD: {usd_path}", flush=True)
    open_stage(usd_path)
    stage = omni.usd.get_context().get_stage()
    _ensure_lights(stage)

    pos_dict, obj2pos_raw = get_object_positions(stage)
    obj2pos = normalize_robot_object_names(obj2pos_raw)
    print(f"Scene positions={len(pos_dict)} objects={len(obj2pos_raw)}", flush=True)

    r1_prim = find_robot_prim(stage, 0)
    r2_prim = find_robot_prim(stage, 1)
    if r1_prim is None or r2_prim is None:
        raise RuntimeError("Could not find two robot prims under /World/*_0 and /World/*_1")
    print(f"Robots: {r1_prim.GetPath()} and {r2_prim.GetPath()}", flush=True)

    sim = None
    world = None
    render_timeline = _args.no_physics and not _args.no_video
    if not _args.no_physics or render_timeline:
        # SpotFlatTerrainPolicy PD gains are tuned for 500 Hz physics.
        # At lower rates the constraint solver diverges and Spot falls immediately.
        # rendering_dt=1/50 → Isaac Sim runs 10 physics substeps per render frame.
        #
        # RL mode uses World API so World.add_physics_callback() fires forward() at
        # 500 Hz. SimulationContext.add_physics_callback() does NOT fire within
        # simulation_app.update(); World.step(render=True) triggers it correctly.
        if _args.rl_mode:
            world = World(physics_dt=1.0 / 500.0, rendering_dt=1.0 / 50.0)
            world.reset()  # resets physics and starts playing
        else:
            sim = SimulationContext()
            sim.reset()
            sim.play()
        if render_timeline:
            print(
                "Physics controller disabled, but timeline enabled for camera capture",
                flush=True,
            )
    else:
        print("Physics disabled: executing as deterministic USD pose updates", flush=True)

    r = 0.5 * UNIT_SIZE
    r1_dir, r2_dir = _read_initial_dirs(_args.size, _args.problem_idx)
    tmp_pddl = os.path.join(assets_root_path, "namo_multi_problem_spot.pddl")
    original_pddl = os.path.join(
        _ROOT, "pddlgym", "pddl", f"mazenamo_multi_{_args.size}x{_args.size}",
        f"multi_problem_{_args.problem_idx}.pddl",
    )

    if _args.use_original_pddl:
        if not os.path.exists(original_pddl):
            raise FileNotFoundError(original_pddl)
        link_multi_pddl_file_to_pddlgym(original_pddl)
        pos_dict = _grid_pos_dict(_args.size)
        obj2pos = _stage_obj2grid_pos(stage, _args.size)
        pddl_obj2pos = _parse_pddl_object_positions(original_pddl)
        if _args.plan_file:
            plan = _load_text_plan(_args.plan_file)
        else:
            plan = _solve("Mazenamomulti", _args.planner, _args.timeout)
    else:
        pddl_obj2pos = {}
        while True:
            solve_pos_dict = pos_dict if _args.no_resample else sample_additional_positions(pos_dict, r)
            isaacsim_to_pddl_multi(
                obj2pos, solve_pos_dict, radius=r,
                r1_direction=r1_dir, r2_direction=r2_dir,
                tmp_pddl_path=tmp_pddl,
            )
            link_multi_pddl_file_to_pddlgym(tmp_pddl)
            plan = _solve("Mazenamomulti", _args.planner, _args.timeout)
            if plan or _args.no_resample:
                pos_dict = solve_pos_dict
                break
            print("No plan found; resampling extra free positions...", flush=True)

    if not plan:
        simulation_app.close()
        return

    action_list = get_isaacsim_action_list_multi(plan, pos_dict, obj2pos)
    if _args.use_original_pddl:
        action_list = _annotate_action_prims(action_list, obj2pos, pddl_obj2pos)
    coop_count = sum(1 for a in action_list
                     if a["action_name"] in ("coopp", "coopcarry", "coopp_side"))
    print(f"Isaac actions={len(action_list)} cooperative={coop_count}", flush=True)

    out_plan = os.path.join(
        assets_root_path,
        f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_spot_actions.json",
    )
    with open(out_plan, "w") as f:
        json.dump([{k: str(v) for k, v in a.items()} for a in action_list], f, indent=2)
    print(f"Action trace saved: {out_plan}", flush=True)

    if _args.rl_mode:
        # Resolve checkpoint path automatically if not specified
        ckpt = _args.rl_checkpoint
        if not ckpt:
            robot_type = "anymal" if "anymal" in usd_path.lower() else "spot"
            ckpt_name = f"{'anymal_c' if robot_type == 'anymal' else 'spot'}_flat_rsl_rl.pt"
            ckpt = os.path.join(_ROOT, "model", "locomotion", ckpt_name)
        robot_type = "anymal" if "anymal" in usd_path.lower() else "spot"
        print(f"RL mode: robot_type={robot_type} checkpoint={ckpt}", flush=True)

        # Compute world bounds for TaskAwareNavigator occupancy grid
        if pos_dict:
            all_xy = [(float(v[0]), float(v[1])) for v in pos_dict.values()]
            margin = 3.0
            wb = (
                (min(x for x, _ in all_xy) - margin, min(y for _, y in all_xy) - margin),
                (max(x for x, _ in all_xy) + margin, max(y for _, y in all_xy) + margin),
            )
        else:
            wb = ((-20.0, -20.0), (20.0, 20.0))
        print(f"Navigator world bounds: {wb}", flush=True)

        controller = RLMultiRobotDogController(
            stage, r1_prim, r2_prim,
            r1_checkpoint=ckpt, r2_checkpoint=ckpt,
            robot_type=robot_type,
            manage_physics=not _args.no_physics,
            world_bounds=wb,
        )
        # Must initialize after world.reset() so articulation handles are valid.
        # Then register World physics callback so forward() runs at 500 Hz on every
        # physics substep (10x per render frame). SimulationContext callbacks do NOT
        # fire within simulation_app.update() — World.step(render=True) is required.
        controller.initialize()
        controller.register_physics_callback(world)
        # Stabilize: let the 500 Hz physics callback hold Spot in standing pose.
        # 600 render frames × 10 physics substeps = 6000 policy steps at 500 Hz.
        # Extra frames give the policy time to recover from any initial-pose mismatch.
        print("[SpotPolicy] Stabilizing Spot (600 render frames @ 500 Hz physics)...",
              flush=True)
        for _ in range(600):
            world.step(render=True)          # fires physics CB 10x at 500 Hz
            controller.stabilize_step()      # sets zero velocity command
        print("[SpotPolicy] Stabilization complete.", flush=True)
        controller.load_actions(action_list)
    else:
        controller = CodexMultiRobotDogController(
            stage, r1_prim, r2_prim, speed_mps=_args.speed,
            manage_physics=not _args.no_physics,
        )
    cam = None
    writer = None
    frames = 0
    video_path = os.path.join(
        assets_root_path,
        f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_spot.mp4",
    )
    if not _args.no_video:
        _apply_rtx_no_accumulation()
        cam = _setup_camera(_args.size, pos_dict)
        print("Warming up renderer (120 frames)...", flush=True)
        for _ in range(120):
            if _args.rl_mode and world is not None:
                world.step(render=True)
            else:
                simulation_app.update()

        diag = _camera_rgb(cam)
        if diag is None:
            print("[WARN] Camera returned no RGB data after warmup", flush=True)
        else:
            diag_path = os.path.join(
                assets_root_path,
                f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_spot_diag.png",
            )
            imageio.imwrite(diag_path, diag.astype("uint8"))
            print(
                f"Renderer ready: shape={diag.shape} mean={float(np.mean(diag)):.1f} "
                f"max={int(np.max(diag))}; diag={diag_path}",
                flush=True,
            )

        writer = imageio.get_writer(
            video_path,
            fps=max(1, 60 // max(_args.video_stride, 1)),
            format="ffmpeg",
            output_params=["-movflags", "+frag_keyframe+empty_moov"],
        )
    else:
        print("Video disabled: executing without Camera/SyntheticData capture", flush=True)

    limit = _args.max_actions if _args.max_actions > 0 else len(action_list)
    frame_count = 0
    print(f"Executing Codex path: limit={limit}", flush=True)

    def _rl_done(ctrl):
        """All per-robot queues consumed and both robots idle."""
        return (ctrl._r1_ptr >= len(ctrl._r1_queue) and
                ctrl._r2_ptr >= len(ctrl._r2_queue) and
                not ctrl._coop_queue and
                ctrl._coop_action is None and
                ctrl.r1.is_idle and ctrl.r2.is_idle)

    def _loop_active(ctrl):
        if _args.rl_mode:
            return not _rl_done(ctrl)
        return ctrl.action_idx < min(limit, len(action_list))

    while _loop_active(controller):
        if _args.rl_mode and world is not None:
            world.step(render=True)
        else:
            simulation_app.update()
            if sim is not None and not sim._timeline.is_playing():
                continue

        if writer is not None and frame_count % max(_args.video_stride, 1) == 0:
            rgb = _camera_rgb(cam)
            if rgb is not None and rgb.shape[0] > 0 and float(np.mean(rgb)) >= 5.0:
                writer.append_data(rgb.astype("uint8"))
                frames += 1

        controller.step(action_list)
        if frame_count % 60 == 0:
            if _args.rl_mode:
                print(
                    f"  frame={frame_count:5d} frames={frames} "
                    f"r1:{controller._r1_ptr}/{len(controller._r1_queue)} "
                    f"r2:{controller._r2_ptr}/{len(controller._r2_queue)} "
                    f"dispatched={controller.action_idx}",
                    flush=True,
                )
            else:
                action = action_list[min(controller.action_idx, len(action_list) - 1)]
                print(
                    f"  frame={frame_count:5d} frames={frames} "
                    f"idx={controller.action_idx}/{limit} action={action['action_name']}",
                    flush=True,
                )
        frame_count += 1

    print(
        f"Execution finished: idx={controller.action_idx}/{min(limit, len(action_list))}",
        flush=True,
    )
    if _args.rl_mode and world is not None:
        world.pause()
    elif sim is not None:
        sim.pause()
    if writer is not None:
        writer.close()
        print(f"Video saved: {video_path} ({frames} frames)", flush=True)

    if not _args.headless:
        try:
            while simulation_app.is_running():
                simulation_app.update()
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
    simulation_app.close()


if __name__ == "__main__":
    main()
