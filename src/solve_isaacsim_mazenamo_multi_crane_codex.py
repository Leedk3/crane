"""Codex CRANE execution path for robot-dog style Isaac Sim experiments.

This script leaves the existing forklift pipeline untouched. It reuses the
same scene/PDDL/planner path, then executes the symbolic plan with a USD-pose
kinematic robot-dog primitive controller. This is a concept-validation baseline,
not a physically valid Spot gait/contact controller.

Usage:
    /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_codex.py \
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
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",
})


import omni.usd
import pddlgym
from pddlgym.structs import LiteralConjunction
from isaacsim.core.api import SimulationContext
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
from my_utils.isaacsim_utils_codex import (
    CodexMultiRobotDogController,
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
    from my_utils.isaacsim_utils_codex import get_prim_world_position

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
    from isaacsim.sensors.camera import Camera

    xs = [v[0] for v in pos_dict.values()]
    ys = [v[1] for v in pos_dict.values()]
    cx = sum(xs) / max(len(xs), 1)
    cy = sum(ys) / max(len(ys), 1)
    camera_dis = 1.24 * max(1.0, size / 10.0)
    eye = [cx - 2 * camera_dis, cy - 14 * camera_dis, 16 * camera_dis]
    target = [cx, cy, 0.0]
    set_camera_view(eye=eye, target=target,
                    camera_prim_path="/OmniverseKit_Persp")
    cam = Camera(
        prim_path="/World/Camera_Codex",
        frequency=20,
        resolution=(1920, 1080),
    )
    cam.initialize()
    set_camera_view(eye=eye, target=target,
                    camera_prim_path="/World/Camera_Codex")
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
            + "\nGenerate robot-dog scenes with generate_isaacsim_mazenamo_multi_robotdog_codex.py."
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
    render_timeline = _args.no_physics and not _args.no_video
    if not _args.no_physics or render_timeline:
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
    tmp_pddl = os.path.join(assets_root_path, "namo_multi_problem_codex.pddl")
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
        f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_codex_actions.json",
    )
    with open(out_plan, "w") as f:
        json.dump([{k: str(v) for k, v in a.items()} for a in action_list], f, indent=2)
    print(f"Action trace saved: {out_plan}", flush=True)

    controller = CodexMultiRobotDogController(
        stage, r1_prim, r2_prim, speed_mps=_args.speed,
        manage_physics=not _args.no_physics,
    )
    cam = None
    writer = None
    frames = 0
    video_path = os.path.join(
        assets_root_path,
        f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_codex.mp4",
    )
    if not _args.no_video:
        cam = _setup_camera(_args.size, pos_dict)
        print("Warming up renderer (120 frames)...", flush=True)
        for _ in range(120):
            simulation_app.update()

        diag = _camera_rgb(cam)
        if diag is None:
            print("[WARN] Camera returned no RGB data after warmup", flush=True)
        else:
            diag_path = os.path.join(
                assets_root_path,
                f"crane_multi_{_args.size}x{_args.size}_{_args.problem_idx}_codex_diag.png",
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
    while controller.action_idx < min(limit, len(action_list)):
        simulation_app.update()
        if sim is not None and not sim._timeline.is_playing():
            continue

        if writer is not None and frame_count % max(_args.video_stride, 1) == 0:
            rgb = _camera_rgb(cam)
            if rgb is not None and rgb.shape[0] > 0:
                writer.append_data(rgb.astype("uint8"))
                frames += 1

        controller.step(action_list)
        if frame_count % 60 == 0:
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
    if sim is not None:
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
