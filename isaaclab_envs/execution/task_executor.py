"""TaskExecutor — bridges PDDL-level actions with trained RL policies.

Architecture
------------

PDDL planner
    ↓  TaskType + object_pos + target_pos
TaskExecutor
    ↓  A* waypoints (obstacle-aware)
WaypointManager
    ↓  next_waypoint (fed as target_pos to RL obs)
RL Policy  (Push / PickPlace / CoopPush checkpoint)
    ↓  joint actions
Robot

The executor has two phases per PDDL action:

  Phase 1 – APPROACH:  navigate robot to the push/grasp position
            Uses A* from robot → approach_point (behind / beside object)

  Phase 2 – TASK:      execute the manipulation
            Uses A* from object → target_pos as the box's push path;
            the policy receives the NEXT PUSH WAYPOINT as target_pos.

For a trained push policy the interface is identical to training:
  obs = [loco_obs ... | object_pos_in_robot_frame | object_vel | next_wp_in_robot_frame]
  action = 12 leg joint targets
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np

from .astar_planner import AStarPlanner
from .waypoint_manager import WaypointManager


class TaskType(Enum):
    PUSH = auto()
    PICK_PLACE = auto()
    COOP_PUSH = auto()


# Obstacle representation: (cx, cy, radius) in world frame
Obstacle = Tuple[float, float, float]


class TaskExecutor:
    """Execution-time bridge between high-level PDDL actions and RL policies.

    The executor is stateless between calls — each ``plan_*`` call returns a
    fresh execution context (waypoints) that the caller drives step-by-step.

    Typical usage in a sim loop::

        executor = TaskExecutor()

        # PDDL says: push box_A to goal_pos
        ctx = executor.plan_push(
            robot_pos   = robot.get_pos(),
            object_pos  = box_A.get_pos(),
            target_pos  = goal_pos,
            obstacles   = scene.get_obstacle_circles(),
        )

        while not ctx.is_done(robot_pos, box_pos):
            # Get the target the RL policy should see this step
            obs_target = ctx.get_target(robot_pos, box_pos)
            # obs_target replaces target_pos in the RL observation
            action = policy(build_obs(..., target_pos=obs_target))
            env.step(action)
    """

    def __init__(
        self,
        grid_resolution: float = 0.2,
        robot_radius: float = 0.55,
        approach_offset: float = 0.8,   # how far behind the box to stand
        waypoint_threshold: float = 0.35,
        push_waypoint_threshold: float = 0.25,
    ):
        self.planner = AStarPlanner(resolution=grid_resolution, robot_radius=robot_radius)
        self.approach_offset = approach_offset
        self.wp_thresh = waypoint_threshold
        self.push_thresh = push_waypoint_threshold

    # ------------------------------------------------------------------
    # Plan builders
    # ------------------------------------------------------------------

    def plan_push(
        self,
        robot_pos: np.ndarray,
        object_pos: np.ndarray,
        target_pos: np.ndarray,
        obstacles: List[Obstacle],
        bounds: Tuple[float, float, float, float] = (-12.0, -12.0, 12.0, 12.0),
    ) -> "PushContext":
        """Create an execution context for a push task.

        Phase 1: navigate robot to the approach point (behind box, opposite
                 side from target).
        Phase 2: push box along A* path toward target_pos.
        """
        obj_xy = np.array(object_pos[:2])
        tgt_xy = np.array(target_pos[:2])
        rob_xy = np.array(robot_pos[:2])

        # Approach point: behind the box, offset away from target
        push_dir = tgt_xy - obj_xy
        dist = np.linalg.norm(push_dir)
        if dist < 1e-6:
            push_dir = np.array([1.0, 0.0])
        else:
            push_dir /= dist
        approach_pt = obj_xy - push_dir * self.approach_offset

        # Phase 1 path: robot → approach_point
        approach_path = self.planner.plan(rob_xy, approach_pt, obstacles, bounds)
        if approach_path is None:
            approach_path = [rob_xy, approach_pt]  # fallback: direct line

        # Phase 2 path: box → target (robot follows same waypoints, pushing)
        push_path = self.planner.plan(obj_xy, tgt_xy, obstacles, bounds)
        if push_path is None:
            push_path = [obj_xy, tgt_xy]  # fallback: direct push

        return PushContext(
            approach_path=approach_path,
            push_path=push_path,
            approach_threshold=self.wp_thresh,
            push_threshold=self.push_thresh,
        )

    def plan_pick_place(
        self,
        robot_pos: np.ndarray,
        object_pos: np.ndarray,
        target_pos: np.ndarray,
        obstacles: List[Obstacle],
        bounds: Tuple[float, float, float, float] = (-12.0, -12.0, 12.0, 12.0),
    ) -> "PickPlaceContext":
        """Create execution context for pick-and-place.

        Phase 1: navigate robot to the object.
        Phase 2: carry object to target along A* path.
        """
        obj_xy = np.array(object_pos[:2])
        tgt_xy = np.array(target_pos[:2])
        rob_xy = np.array(robot_pos[:2])

        nav_path = self.planner.plan(rob_xy, obj_xy, obstacles, bounds)
        if nav_path is None:
            nav_path = [rob_xy, obj_xy]

        carry_path = self.planner.plan(obj_xy, tgt_xy, obstacles, bounds)
        if carry_path is None:
            carry_path = [obj_xy, tgt_xy]

        return PickPlaceContext(
            nav_path=nav_path,
            carry_path=carry_path,
            nav_threshold=self.wp_thresh,
            carry_threshold=self.wp_thresh,
        )

    def plan_coop_push(
        self,
        robot1_pos: np.ndarray,
        robot2_pos: np.ndarray,
        object_pos: np.ndarray,
        target_pos: np.ndarray,
        obstacles: List[Obstacle],
        bounds: Tuple[float, float, float, float] = (-12.0, -12.0, 12.0, 12.0),
    ) -> "CoopPushContext":
        """Create execution context for two-robot cooperative push.

        Both robots approach from opposite sides, then push together.
        """
        obj_xy = np.array(object_pos[:2])
        tgt_xy = np.array(target_pos[:2])

        push_dir = tgt_xy - obj_xy
        dist = np.linalg.norm(push_dir)
        if dist < 1e-6:
            push_dir = np.array([1.0, 0.0])
        else:
            push_dir /= dist
        perp = np.array([-push_dir[1], push_dir[0]])

        # Robot 1: behind (opposite to target direction)
        ap1 = obj_xy - push_dir * self.approach_offset
        # Robot 2: beside (perpendicular) to help steer
        ap2 = obj_xy + perp * self.approach_offset

        path1 = self.planner.plan(robot1_pos[:2], ap1, obstacles, bounds) or [robot1_pos[:2], ap1]
        path2 = self.planner.plan(robot2_pos[:2], ap2, obstacles, bounds) or [robot2_pos[:2], ap2]
        push_path = self.planner.plan(obj_xy, tgt_xy, obstacles, bounds) or [obj_xy, tgt_xy]

        return CoopPushContext(
            approach_path1=path1,
            approach_path2=path2,
            push_path=push_path,
            threshold=self.wp_thresh,
        )


# ------------------------------------------------------------------
# Execution Contexts — step-by-step state machines
# ------------------------------------------------------------------

class PushContext:
    """Step-by-step state machine for a single-robot push task."""

    def __init__(
        self,
        approach_path: List[np.ndarray],
        push_path: List[np.ndarray],
        approach_threshold: float,
        push_threshold: float,
    ):
        self._approach_wm = WaypointManager(approach_threshold)
        self._approach_wm.set_waypoints(approach_path)

        self._push_wm = WaypointManager(push_threshold)
        self._push_wm.set_waypoints(push_path)

        self._phase = "approach"  # "approach" | "push" | "done"

    def get_target(
        self,
        robot_pos: np.ndarray,
        object_pos: np.ndarray,
    ) -> np.ndarray:
        """Return the [x, y] target the RL policy should aim for this step.

        During APPROACH: targets the next navigation waypoint.
        During PUSH:     targets the next push waypoint (box destination).
        """
        rob_xy = np.array(robot_pos[:2])
        obj_xy = np.array(object_pos[:2])

        if self._phase == "approach":
            wp = self._approach_wm.get_current(rob_xy)
            if wp is None or self._approach_wm.is_done:
                self._phase = "push"
            else:
                return wp

        if self._phase == "push":
            wp = self._push_wm.get_current(obj_xy)
            if wp is None or self._push_wm.is_done:
                self._phase = "done"
                return self._push_wm._waypoints[-1] if self._push_wm._waypoints else obj_xy
            return wp

        # done — keep pointing at final goal
        return self._push_wm._waypoints[-1] if self._push_wm._waypoints else obj_xy

    def is_done(self, robot_pos: np.ndarray, object_pos: np.ndarray) -> bool:
        self.get_target(robot_pos, object_pos)  # trigger state advance
        return self._phase == "done"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def push_waypoints(self) -> List[np.ndarray]:
        return self._push_wm._waypoints

    @property
    def approach_waypoints(self) -> List[np.ndarray]:
        return self._approach_wm._waypoints


class PickPlaceContext:
    """Step-by-step state machine for a pick-and-place task."""

    def __init__(
        self,
        nav_path: List[np.ndarray],
        carry_path: List[np.ndarray],
        nav_threshold: float,
        carry_threshold: float,
    ):
        self._nav_wm = WaypointManager(nav_threshold)
        self._nav_wm.set_waypoints(nav_path)

        self._carry_wm = WaypointManager(carry_threshold)
        self._carry_wm.set_waypoints(carry_path)

        self._phase = "navigate"  # "navigate" | "carry" | "done"
        self._object_picked = False

    def get_target(
        self,
        robot_pos: np.ndarray,
        object_pos: np.ndarray,
        object_picked: Optional[bool] = None,
    ) -> np.ndarray:
        rob_xy = np.array(robot_pos[:2])
        obj_xy = np.array(object_pos[:2])

        if object_picked is not None:
            self._object_picked = object_picked

        if self._phase == "navigate":
            wp = self._nav_wm.get_current(rob_xy)
            if wp is None or self._nav_wm.is_done or self._object_picked:
                self._phase = "carry"
            else:
                return wp

        if self._phase == "carry":
            wp = self._carry_wm.get_current(rob_xy)
            if wp is None or self._carry_wm.is_done:
                self._phase = "done"
                return self._carry_wm._waypoints[-1] if self._carry_wm._waypoints else obj_xy
            return wp

        return self._carry_wm._waypoints[-1] if self._carry_wm._waypoints else obj_xy

    def notify_picked(self) -> None:
        """Call when the robot has successfully grasped the object."""
        self._object_picked = True

    def is_done(self, robot_pos, object_pos) -> bool:
        self.get_target(robot_pos, object_pos)
        return self._phase == "done"

    @property
    def phase(self) -> str:
        return self._phase


class CoopPushContext:
    """Step-by-step state machine for two-robot cooperative push."""

    def __init__(
        self,
        approach_path1: List[np.ndarray],
        approach_path2: List[np.ndarray],
        push_path: List[np.ndarray],
        threshold: float,
    ):
        self._ap1 = WaypointManager(threshold)
        self._ap1.set_waypoints(approach_path1)
        self._ap2 = WaypointManager(threshold)
        self._ap2.set_waypoints(approach_path2)

        self._push_wm = WaypointManager(threshold)
        self._push_wm.set_waypoints(push_path)

        self._phase = "approach"

    def get_targets(
        self,
        robot1_pos: np.ndarray,
        robot2_pos: np.ndarray,
        object_pos: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (target_for_robot1, target_for_robot2)."""
        r1 = np.array(robot1_pos[:2])
        r2 = np.array(robot2_pos[:2])
        obj = np.array(object_pos[:2])

        if self._phase == "approach":
            t1 = self._ap1.get_current(r1)
            t2 = self._ap2.get_current(r2)
            if (t1 is None or self._ap1.is_done) and (t2 is None or self._ap2.is_done):
                self._phase = "push"
            else:
                t1 = t1 if t1 is not None else self._ap1._waypoints[-1]
                t2 = t2 if t2 is not None else self._ap2._waypoints[-1]
                return t1, t2

        if self._phase == "push":
            wp = self._push_wm.get_current(obj)
            if wp is None or self._push_wm.is_done:
                self._phase = "done"
                final = self._push_wm._waypoints[-1] if self._push_wm._waypoints else obj
                return final, final
            return wp, wp

        final = self._push_wm._waypoints[-1] if self._push_wm._waypoints else obj
        return final, final

    def is_done(self, robot1_pos, robot2_pos, object_pos) -> bool:
        self.get_targets(robot1_pos, robot2_pos, object_pos)
        return self._phase == "done"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def push_waypoints(self) -> List[np.ndarray]:
        return self._push_wm._waypoints

    @property
    def approach_waypoints1(self) -> List[np.ndarray]:
        return self._ap1._waypoints

    @property
    def approach_waypoints2(self) -> List[np.ndarray]:
        return self._ap2._waypoints
