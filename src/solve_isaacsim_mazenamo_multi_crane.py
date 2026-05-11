"""
CRANE multi-robot execution in Isaac Sim.

Pipeline:
  1. Load a pre-built multi-robot USD scene.
  2. Optionally run force-based obstacle classification (ObstacleClassifier)
     to verify EH / Heavy / Light labels.
  3. Build a mazenamo_multi PDDL problem from the Isaac Sim positions.
  4. Solve with the CRANE planner (FlaxPlanner with EH-aware rules).
  5. Execute the resulting plan with MultiRobotController (handles
     CoopPushTrain and CoopCarrySandwich coop actions).
  6. Record a perspective video.

Usage:
    conda run -n isaac python src/solve_isaacsim_mazenamo_multi_crane.py \\
        --size 12 --problem_idx 0 [--classify] [--headless]
"""

import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

import argparse
import math
import time
import json
import imageio

from isaacsim import SimulationApp

# ── Argument parsing (before SimulationApp so --headless reaches it) ─────────
_parser = argparse.ArgumentParser(
    description="CRANE multi-robot execution in Isaac Sim"
)
_parser.add_argument("--size",        type=int, default=12)
_parser.add_argument("--problem_idx", type=int, default=0)
_parser.add_argument("--classify",    action="store_true",
                     help="Run force-based obstacle classification before planning")
_parser.add_argument("--classify-only", action="store_true", dest="classify_only",
                     help="Only run classification (skip planning/execution)")
_parser.add_argument("--classify-method", type=str, default="mass",
                     choices=["mass", "force"], dest="classify_method",
                     help="Classification method: mass (instant, reads USD physics) or force (robot probing)")
_parser.add_argument("--headless",    action="store_true")
_parser.add_argument("--timeout",     type=float, default=60.0,
                     help="Planner timeout in seconds")
_parser.add_argument("--planner",     type=str, default="crane",
                     choices=["crane", "flax", "pure"],
                     help="Planner type: crane (EH-aware FlaxPlanner), flax, or pure FD")
_parser.add_argument("--max-actions", type=int, default=0, dest="max_actions",
                     help="Stop after N actions and save video (0 = run to completion)")
_parser.add_argument("--video-stride", type=int, default=1, dest="video_stride",
                     help="Record every Nth frame (e.g. 55 turns a 55-min video into ~1 min)")
_parser.add_argument("--use-llm-motion", action="store_true", dest="use_llm_motion",
                     help="Use LLM-based motion planning (Level 2) via gemma3:12b ollama")
_parser.add_argument("--ollama-url", type=str, default="http://localhost:11434",
                     dest="ollama_url",
                     help="Ollama API URL for LLM motion planner")
_args = _parser.parse_args()

simulation_app = SimulationApp({
    "headless": _args.headless,
    "renderer": "RayTracedLighting",
})

# ── Late imports (must follow SimulationApp) ──────────────────────────────────
import omni.usd
from isaacsim.core.api import SimulationContext
from isaacsim.core.utils.stage import open_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.sensors.camera import Camera
from isaacsim.util.debug_draw import _debug_draw

import sys, os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from my_utils import *
from my_utils.pddl_utils import *
from my_utils.isaacsim_utils import (
    get_object_positions,
    sample_additional_positions,
    isaacsim_to_pddl_multi,
    link_multi_pddl_file_to_pddlgym,
    get_isaacsim_action_list_multi,
    MultiRobotController,
    ObstacleClassifier,
    classify_obstacle_by_mass,
    UNIT_SIZE,
    SPEED_ROLLER, SPEED_BACK_WHEEL_MOVE, SPEED_BACK_WHEEL_TURNING,
    H_PLACEONGROUND, H_PLACEONOBJECT, H_MOVE,
)

import pddlgym
from pddlgym.structs import LiteralConjunction
from planning import (PlanningTimeout, PlanningFailure, validate_strips_plan,
                      IncrementalPlanner, FlaxPlanner)


# ── Planner helpers ───────────────────────────────────────────────────────────

def _solve_crane(domain_name, timeout, seed=8,
                 guider_name="no-guidance",
                 train_planner_name="fd-lama-first",
                 cmpl_rules="config/mazenamo_multi_complementary_rules_gemma3-12b.json",
                 relx_rules="config/mazenamo_multi_relaxation_rules_gemma3-12b.json"):
    """Run CRANE (FlaxPlanner) on the mazenamo_multi_test env (problem 0)."""
    from planning import FD
    base_planner = FD(alias_flag="--alias lama-first")
    guider = create_guider(guider_name, train_planner_name,
                           1, True, 1, seed)
    guider.seed(seed)
    guider.train(domain_name)

    planner = FlaxPlanner(
        is_strips_domain=True,
        base_planner=base_planner,
        search_guider=guider,
        seed=seed,
        complementary_rules=cmpl_rules,
        relaxation_rules=relx_rules,
    )

    env = pddlgym.make(f"PDDLEnv{domain_name}Test-v0")
    # Use the single problem we just linked
    for i, prob in enumerate(env.problems):
        if "multi_problem_0.pddl" in prob.problem_fname:
            env.fix_problem_index(i)
            break

    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))

    t0 = time.time()
    try:
        plan, vis_info = planner(env.domain, state, timeout=timeout)
    except (PlanningTimeout, PlanningFailure) as e:
        print(f"  Planning failed: {e}")
        plan = []

    print(f"  Plan length {len(plan)} in {time.time()-t0:.2f}s")
    return plan


def _solve_pure_fd(domain_name, timeout):
    """Run pure FD (no guidance) on the linked multi problem."""
    from planning import FD
    planner = FD(alias_flag="--alias lama-first")

    env = pddlgym.make(f"PDDLEnv{domain_name}Test-v0")
    for i, prob in enumerate(env.problems):
        if "multi_problem_0.pddl" in prob.problem_fname:
            env.fix_problem_index(i)
            break

    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))

    t0 = time.time()
    try:
        plan = planner(env.domain, state, timeout=timeout)
    except (PlanningTimeout, PlanningFailure) as e:
        print(f"  Planning failed: {e}")
        plan = []

    print(f"  Plan length {len(plan)} in {time.time()-t0:.2f}s")
    return plan


# ── Camera helpers ────────────────────────────────────────────────────────────

def _setup_cameras(stage, size, pos_dict=None):
    # Scale camera distance with grid size
    camera_dis = 1.24 * max(1.0, size / 10.0)

    # Compute grid centroid from all known positions so both robots stay in frame
    if pos_dict:
        xs = [v[0] for v in pos_dict.values()]
        ys = [v[1] for v in pos_dict.values()]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
    else:
        cx, cy = 0.0, 0.0

    # Position camera above and slightly behind centre — overhead angle covers
    # the full grid so neither robot is cropped in the bottom-right corner.
    eye    = [cx - 2 * camera_dis, cy - 14 * camera_dis, 16 * camera_dis]
    target = [cx, cy, 0.0]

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


# ── Classification experiment ─────────────────────────────────────────────────

def run_classification_experiment(stage, sim, simulation_app, r1_ctrl, obj2pos, pos_dict,
                                   method="mass"):
    """Classify each movable obstacle and compare to its true label.

    method='mass'  — instant: reads rigid-body mass from USD physics (recommended)
    method='force' — physical: robot drives to obstacle, pushes, measures displacement

    Returns a dict: {obj_name: {'true': str, 'predicted': str}}.
    """
    from pxr import Gf

    results = {}
    for obj_name in sorted(obj2pos.keys()):
        if not (obj_name.startswith("IndustrialBox_") or
                obj_name.startswith("PlasticBox_") or
                obj_name.startswith("Cardbox_")):
            continue

        true_label = (
            "ExtraHeavy" if "IndustrialBox" in obj_name else
            "Heavy"      if "PlasticBox"    in obj_name else
            "Light"
        )

        if method == "mass":
            predicted = classify_obstacle_by_mass(stage, obj_name)
        else:
            pos_name   = obj2pos[obj_name]
            obs_2d     = pos_dict[pos_name]
            r1_pos_2d  = pos_dict[obj2pos["Forklift_0"]]
            approach_pos = Gf.Vec3d(
                obs_2d[0] - (obs_2d[0] - r1_pos_2d[0]) * 0.3,
                obs_2d[1] - (obs_2d[1] - r1_pos_2d[1]) * 0.3,
                0.0,
            )
            obstacle_pos = Gf.Vec3d(obs_2d[0], obs_2d[1], 0.0)
            classifier = ObstacleClassifier(r1_ctrl, stage)
            predicted  = None
            while predicted is None:
                simulation_app.update()
                if not sim._timeline.is_playing():
                    continue
                predicted = classifier.probe(obj_name, approach_pos, obstacle_pos)
            classifier.reset()

        results[obj_name] = {"true": true_label, "predicted": predicted}
        print(f"  {obj_name:25s}  true={true_label:12s}  pred={predicted}", flush=True)

    correct = sum(1 for v in results.values() if v["true"] == v["predicted"])
    print(f"\nClassification accuracy: {correct}/{len(results)} = "
          f"{100*correct/max(len(results),1):.1f}%", flush=True)
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    size             = _args.size
    prob_idx         = _args.problem_idx
    classify         = _args.classify or _args.classify_only
    classify_only    = _args.classify_only
    classify_method  = _args.classify_method
    timeout          = _args.timeout
    planner_t        = _args.planner

    usd_path = (
        f"{assets_root_path}/{WAREHOUSE_SIZE}x{WAREHOUSE_SIZE}"
        f"_namo_multi_{size}_{prob_idx}.usd"
    )
    if not os.path.exists(usd_path):
        raise FileNotFoundError(
            f"USD not found: {usd_path}\n"
            f"Run generate_isaacsim_mazenamo_multi_from_gridmap.py first."
        )

    print(f"Loading USD: {usd_path}")
    open_stage(usd_path)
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

    # ── Extract 2-D object positions from stage ────────────────────────────────
    pos_dict, obj2pos = get_object_positions(stage)
    print(f"Stage objects: {len(obj2pos)}  positions: {len(pos_dict)}")

    # ── Setup robots ───────────────────────────────────────────────────────────
    motion_planner = None
    if _args.use_llm_motion:
        from planning.motion_planner import LLMMotionPlanner
        motion_planner = LLMMotionPlanner(ollama_url=_args.ollama_url)
        print(f"LLM Motion Planner enabled (gemma3:12b @ {_args.ollama_url})",
              flush=True)

    r1_prim = stage.GetPrimAtPath("/World/Forklift_0")
    r2_prim = stage.GetPrimAtPath("/World/Forklift_1")
    multi_ctrl = MultiRobotController(
        stage=stage,
        r1_prim=r1_prim,
        r2_prim=r2_prim,
        motion_planner=motion_planner,
        speed_roller=SPEED_ROLLER,
        speed_back_wheel_move=SPEED_BACK_WHEEL_MOVE,
        speed_back_wheel_turning=SPEED_BACK_WHEEL_TURNING,
        h_placeonground=H_PLACEONGROUND,
        h_placeonobject=H_PLACEONOBJECT,
        h_move=H_MOVE,
    )

    # ── Physics simulation ─────────────────────────────────────────────────────
    sim = SimulationContext()
    sim.reset()
    sim.play()

    # ── Classification-only mode ───────────────────────────────────────────────
    if classify_only:
        print(f"\n── Obstacle classification phase (method={classify_method}) ──", flush=True)
        clf_results = run_classification_experiment(
            stage, sim, simulation_app,
            multi_ctrl.r1, obj2pos, pos_dict,
            method=classify_method,
        )
        clf_path = (
            f"{os.getcwd()}/assets/crane_multi_{size}x{size}"
            f"_{prob_idx}_classification.json"
        )
        with open(clf_path, "w") as f:
            json.dump(clf_results, f, indent=2)
        print(f"  Classification results saved to {clf_path}")
        sim.pause()
        if not _args.headless:
            try:
                while simulation_app.is_running():
                    simulation_app.update()
                    time.sleep(0.01)
            except KeyboardInterrupt:
                pass
        simulation_app.close()
        return

    r = 0.5 * UNIT_SIZE
    tmp_pddl = f"{assets_root_path}/namo_multi_problem.pddl"

    # Determine initial robot directions from the PDDL source
    pddl_src = os.path.join(
        _ROOT, "pddlgym", "pddl", f"mazenamo_multi_{size}x{size}",
        f"multi_problem_{prob_idx}.pddl"
    )
    r1_dir = r2_dir = "dirIsDown"
    if os.path.exists(pddl_src):
        import re
        content = open(pddl_src).read()
        m1 = re.search(r'\((dirIs\w+)\s+r1\)', content)
        m2 = re.search(r'\((dirIs\w+)\s+r2\)', content)
        if m1: r1_dir = m1.group(1)
        if m2: r2_dir = m2.group(1)

    # ── Build PDDL + link to pddlgym ──────────────────────────────────────────
    while True:
        tmp_pos_dict = sample_additional_positions(pos_dict, r)
        isaacsim_to_pddl_multi(
            obj2pos, tmp_pos_dict, radius=r,
            r1_direction=r1_dir, r2_direction=r2_dir,
            tmp_pddl_path=tmp_pddl,
        )
        link_multi_pddl_file_to_pddlgym(tmp_pddl)

        # ── Solve ──────────────────────────────────────────────────────────────
        print(f"\nSolving with {planner_t} planner (timeout={timeout}s) ...")
        domain_name = "Mazenamomulti"  # → PDDLEnvMazenamomultiTest-v0

        if planner_t in ("crane", "flax"):
            plan = _solve_crane(domain_name, timeout)
        else:
            plan = _solve_pure_fd(domain_name, timeout)

        if len(plan) > 0:
            pos_dict = tmp_pos_dict
            break
        print("No plan found — resampling positions...")

    # ── Build Isaac Sim action list ────────────────────────────────────────────
    isaacsim_action_list = get_isaacsim_action_list_multi(plan, pos_dict, obj2pos)
    coop_count = sum(1 for a in isaacsim_action_list
                     if a["action_name"] in ("coopp", "coopcarry"))
    print(f"\nPlan has {len(isaacsim_action_list)} Isaac Sim actions "
          f"({coop_count} cooperative).")

    # ── Setup cameras ──────────────────────────────────────────────────────────
    cam = _setup_cameras(stage, size, pos_dict=pos_dict)

    # Warmup: rep.create.render_product (created inside cam.initialize()) needs
    # several simulation_app.update() calls before the annotator returns valid
    # data.  Without warmup, cam.get_rgb() returns None every frame in headless
    # mode, producing an empty video file.
    print("Warming up renderer (60 frames)...", flush=True)
    for _ in range(60):
        simulation_app.update()

    # Diagnostic: check if camera actually produces non-black pixels
    import numpy as np
    _diag = cam.get_rgb()
    if _diag is None:
        print("[WARN] Camera still returns None after warmup!", flush=True)
    else:
        _mean = float(np.mean(_diag))
        _max  = int(np.max(_diag))
        print(f"Renderer ready. Diagnostic frame: shape={_diag.shape} mean={_mean:.1f} max={_max}", flush=True)
        if _max == 0:
            print("[WARN] Frame is all-black — GPU renderer may not be producing color output", flush=True)
        # Save a diagnostic PNG so we can visually verify rendering
        _png = f"{os.getcwd()}/assets/diag_frame_{size}x{size}_{prob_idx}.png"
        imageio.imwrite(_png, _diag.astype("uint8"))
        print(f"  Diagnostic PNG saved: {_png}", flush=True)

    frame_count  = 0
    max_actions  = _args.max_actions
    video_stride = _args.video_stride
    video_path   = (
        f"{os.getcwd()}/assets/crane_multi_{size}x{size}_{prob_idx}.mp4"
    )
    # frag_keyframe+empty_moov makes the file valid even on mid-run interruption
    writer = imageio.get_writer(
        video_path, fps=max(1, 60 // video_stride), format="ffmpeg",
        output_params=["-movflags", "+frag_keyframe+empty_moov"],
    )

    # Optional classification phase
    if classify:
        print(f"\n── Obstacle classification phase (method={classify_method}) ──", flush=True)
        clf_results = run_classification_experiment(
            stage, sim, simulation_app,
            multi_ctrl.r1, obj2pos, pos_dict,
            method=classify_method,
        )
        clf_path = video_path.replace(".mp4", "_classification.json")
        with open(clf_path, "w") as f:
            json.dump(clf_results, f, indent=2)
        print(f"  Classification results saved to {clf_path}")

    # Execution phase
    limit = max_actions if max_actions > 0 else len(isaacsim_action_list)
    print(f"\n── Execution phase (limit={limit} actions, stride={video_stride}) ──")
    frames_captured = 0
    while multi_ctrl.action_idx < min(limit, len(isaacsim_action_list)):
        simulation_app.update()
        if not sim._timeline.is_playing():
            continue

        if frame_count % video_stride == 0:
            frame_rgb = cam.get_rgb()
            if frame_rgb is not None and frame_rgb.shape[0] > 0:
                writer.append_data(frame_rgb.astype("uint8"))
                frames_captured += 1

        multi_ctrl.step(isaacsim_action_list)

        if frame_count % 60 == 0:
            action = isaacsim_action_list[
                min(multi_ctrl.action_idx, len(isaacsim_action_list) - 1)]
            print(f"  step={frame_count:5d}  frames={frames_captured}"
                  f"  action={action['action_name']}"
                  f"  robot={action.get('robot','?')}"
                  f"  idx={multi_ctrl.action_idx}/{limit}",
                  flush=True)

        frame_count += 1

    sim.pause()
    writer.close()
    print(f"\nVideo saved to {video_path}  ({frames_captured} frames)")

    # Keep window open until Ctrl-C (non-headless mode)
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
