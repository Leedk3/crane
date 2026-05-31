"""Unit tests for astar_planner, waypoint_manager, task_executor.

Run (no Isaac Sim needed):
    python -m pytest isaaclab_envs/execution/test_execution.py -v
    # or:
    python isaaclab_envs/execution/test_execution.py
"""

import math
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from isaaclab_envs.execution import AStarPlanner, WaypointManager, TaskExecutor


# ── A* planner ────────────────────────────────────────────────────────────────

def test_astar_open_space():
    p = AStarPlanner(resolution=0.2, robot_radius=0.3)
    path = p.plan(np.array([0.0, 0.0]), np.array([3.0, 0.0]), obstacles=[], bounds=(-1,-1,5,1))
    assert path is not None
    assert len(path) >= 2
    assert np.linalg.norm(path[-1] - np.array([3.0, 0.0])) < 0.3
    print(f"  open-space path: {len(path)} waypoints")


def test_astar_around_obstacle():
    p = AStarPlanner(resolution=0.2, robot_radius=0.3)
    # wall at x=1.5, blocking the direct y=0 path
    obstacles = [(1.5, 0.0, 0.5)]
    path = p.plan(np.array([0.0, 0.0]), np.array([3.0, 0.0]), obstacles=obstacles,
                  bounds=(-1,-2,5,2))
    assert path is not None
    # path must detour: max y should be > 0.3 (went around the obstacle)
    max_y = max(abs(wp[1]) for wp in path)
    assert max_y > 0.3, f"Expected detour but max_y={max_y:.2f}"
    print(f"  around-obstacle path: {len(path)} waypoints, max detour={max_y:.2f}m")


def test_astar_no_path():
    p = AStarPlanner(resolution=0.2, robot_radius=0.1)
    # complete wall blocking the path
    obstacles = [(1.5, y, 0.15) for y in np.arange(-2.0, 2.2, 0.2)]
    path = p.plan(np.array([0.0, 0.0]), np.array([3.0, 0.0]), obstacles=obstacles,
                  bounds=(-1,-2,5,2))
    assert path is None
    print("  no-path correctly returned None")


# ── Waypoint manager ──────────────────────────────────────────────────────────

def test_waypoint_advance():
    wm = WaypointManager(arrival_threshold=0.3)
    wm.set_waypoints([np.array([0.0, 0.0]),
                      np.array([1.0, 0.0]),
                      np.array([2.0, 0.0])])

    # far from wp0
    t = wm.get_current(np.array([0.5, 0.5]))
    assert np.allclose(t, [0.0, 0.0]), f"Expected wp0, got {t}"

    # arrive at wp0 → advance to wp1
    t = wm.get_current(np.array([0.1, 0.0]))
    assert np.allclose(t, [1.0, 0.0]), f"Expected wp1, got {t}"

    # arrive at wp1 → advance to wp2 (final)
    t = wm.get_current(np.array([1.0, 0.1]))
    assert np.allclose(t, [2.0, 0.0]), f"Expected wp2, got {t}"

    # arrive at wp2
    t = wm.get_current(np.array([2.0, 0.0]))
    assert wm.is_done, "Should be done after reaching final waypoint"
    print("  waypoint advance: OK")


# ── TaskExecutor ──────────────────────────────────────────────────────────────

def test_push_context_phases():
    executor = TaskExecutor(grid_resolution=0.2, robot_radius=0.3,
                            approach_offset=0.8, waypoint_threshold=0.3)
    robot  = np.array([0.0,  0.0])
    box    = np.array([2.0,  0.0])
    target = np.array([5.0,  0.0])
    obstacles = [(3.5, 0.0, 0.4)]  # obstacle between box and target

    ctx = executor.plan_push(robot, box, target, obstacles,
                             bounds=(-2,-3,8,3))
    assert ctx is not None
    print(f"  approach waypoints : {len(ctx.approach_waypoints)}")
    print(f"  push    waypoints  : {len(ctx.push_waypoints)}")

    # --- simulate approach phase ---
    # Robot walks to approach point (behind box)
    for wp in ctx.approach_waypoints:
        t = ctx.get_target(wp + 0.05, box)   # almost at each waypoint
    assert ctx.phase in ("push", "approach")
    # Force arrival at approach
    t = ctx.get_target(ctx.approach_waypoints[-1], box)
    print(f"  after approach, phase = {ctx.phase}")

    # --- simulate push phase ---
    for wp in ctx.push_waypoints:
        t = ctx.get_target(ctx.approach_waypoints[-1], wp + 0.05)
    t = ctx.get_target(ctx.approach_waypoints[-1], ctx.push_waypoints[-1])
    print(f"  after push,     phase = {ctx.phase}")
    assert ctx.phase == "done", f"Expected done, got {ctx.phase}"
    print("  push context phases: OK")


def test_coop_push_context():
    executor = TaskExecutor()
    r1 = np.array([0.0, -1.0])
    r2 = np.array([0.0,  1.0])
    box    = np.array([3.0, 0.0])
    target = np.array([6.0, 0.0])

    ctx = executor.plan_coop_push(r1, r2, box, target, obstacles=[],
                                  bounds=(-2,-3,8,3))
    t1, t2 = ctx.get_targets(r1, r2, box)
    assert t1 is not None and t2 is not None
    print(f"  coop targets: robot1→{t1}, robot2→{t2}")
    print("  coop push context: OK")


if __name__ == "__main__":
    tests = [
        test_astar_open_space,
        test_astar_around_obstacle,
        test_astar_no_path,
        test_waypoint_advance,
        test_push_context_phases,
        test_coop_push_context,
    ]
    passed = 0
    for t in tests:
        print(f"\n[{t.__name__}]")
        try:
            t()
            print(f"  ✓ PASS")
            passed += 1
        except Exception as e:
            print(f"  ✗ FAIL: {e}")
    print(f"\n{passed}/{len(tests)} passed")
