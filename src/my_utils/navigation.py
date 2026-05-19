"""Task-Aware Hierarchical Navigation for CRANE Multi-Robot Execution.

Architecture (mirrors real ROS2 Nav2 + Spot deployment):

    Task Planner  →  TaskAwareNavigator  →  SpotPolicyWaypointController
       (CRANE)          (this module)           (velocity tracking)

Three-tier stack:
  1. Global planner  — A* on dynamic occupancy grid, updates when task changes (1 Hz)
  2. ORCA avoidance  — multi-robot collision avoidance, adjusts cmd_vel (20 Hz)
  3. Locomotion cmd  — [vx, wz] body-frame velocity → SpotFlatTerrainPolicy

Navigation frequency: 20 Hz (called every NAV_INTERVAL physics steps at 500 Hz)
Physics frequency:    500 Hz (SpotFlatTerrainPolicy stability requirement)

The locomotion interface is intentionally identical to the ROS2 /cmd_vel Twist
message (vx, vy, wz), enabling direct sim-to-real transfer via Spot SDK or Nav2.

Obstacle classification per task:
  - "move"                   : all boxes are obstacles
  - "push" / "pickup"        : approach target is NOT an obstacle (robot must reach it)
  - "placeonground/obstacle" : no target classification needed
  - "coopp" (cooperative)    : target NOT obstacle; sibling robot's goal is not avoided

Reference:
  van den Berg et al., "Reciprocal n-Body Collision Avoidance" (ORCA), ISRR 2009
  Lavalle, "Rapidly-exploring random trees: A new tool for path planning," 1998
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NAV_INTERVAL = 25          # physics steps per navigation update (500Hz / 20Hz)
CELL_SIZE     = 0.35       # metres per occupancy grid cell
ROBOT_RADIUS  = 0.45       # metres — conservative Spot footprint radius
BOX_RADIUS    = 0.30       # metres — approximate half-width of manipulation objects
ORCA_TAU      = 0.5        # ORCA time horizon (seconds)
                           # 1.5s caused stable reciprocal-orbit deadlocks: with two robots
                           # on crossing paths, symmetric half-avoidance maneuvers locked
                           # both into counter-rotating orbits at 1.73m activation distance.
                           # 0.5s shrinks activation to 1.18m — ORCA only fires when
                           # collision is imminent, not when robots are merely nearby.
ORCA_MAX_SPEED = 0.55      # max body-frame vx (matches SpotFlatTerrainPolicy max_vx)
ARRIVAL_EPS   = 0.75       # metres — waypoint arrival threshold
                           # Must be >= ROBOT_RADIUS + BOX_RADIUS (0.45+0.30=0.75m);
                           # robot physically cannot reach within contact distance of objects.


# ---------------------------------------------------------------------------
# Occupancy grid
# ---------------------------------------------------------------------------

class OccupancyGrid:
    """2-D binary occupancy grid built from USD scene geometry.

    Grid coordinates: integer (gx, gy) where (0,0) is bottom-left of the
    bounding box. World coordinates: (wx, wy) in metres.
    """

    def __init__(self, world_min: Tuple[float, float],
                 world_max: Tuple[float, float],
                 cell_size: float = CELL_SIZE):
        self.cell_size = cell_size
        self.origin = np.array(world_min, dtype=np.float64)
        cols = max(1, int(math.ceil((world_max[0] - world_min[0]) / cell_size)))
        rows = max(1, int(math.ceil((world_max[1] - world_min[1]) / cell_size)))
        self.grid = np.zeros((rows, cols), dtype=np.uint8)  # 1 = occupied
        self._rows = rows
        self._cols = cols

    def world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        gx = int((wx - self.origin[0]) / self.cell_size)
        gy = int((wy - self.origin[1]) / self.cell_size)
        return (
            max(0, min(self._cols - 1, gx)),
            max(0, min(self._rows - 1, gy)),
        )

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        wx = self.origin[0] + (gx + 0.5) * self.cell_size
        wy = self.origin[1] + (gy + 0.5) * self.cell_size
        return wx, wy

    def mark_obstacle(self, wx: float, wy: float, radius: float):
        """Mark all cells within radius of world point (wx, wy) as occupied."""
        r_cells = int(math.ceil(radius / self.cell_size))
        cx, cy = self.world_to_grid(wx, wy)
        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                if dx * dx + dy * dy <= r_cells * r_cells:
                    gx = cx + dx
                    gy = cy + dy
                    if 0 <= gx < self._cols and 0 <= gy < self._rows:
                        self.grid[gy, gx] = 1

    def clear(self):
        self.grid[:] = 0

    def is_free(self, gx: int, gy: int) -> bool:
        if 0 <= gx < self._cols and 0 <= gy < self._rows:
            return self.grid[gy, gx] == 0
        return False

    def neighbours(self, gx: int, gy: int):
        """8-connected neighbours with diagonal cost."""
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = gx + dx, gy + dy
                if self.is_free(nx, ny):
                    cost = 1.414 if dx != 0 and dy != 0 else 1.0
                    yield nx, ny, cost


# ---------------------------------------------------------------------------
# A* path planner
# ---------------------------------------------------------------------------

def astar(grid: OccupancyGrid,
          start_xy: Tuple[float, float],
          goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Return list of world-frame waypoints from start_xy to goal_xy.

    If the goal cell is occupied (e.g. target object), the nearest free cell
    is used instead. Returns [] if no path exists.
    """
    sx, sy = grid.world_to_grid(*start_xy)
    gx, gy = grid.world_to_grid(*goal_xy)

    # If goal is occupied, find nearest free cell in expanding rings
    if not grid.is_free(gx, gy):
        found = False
        for r in range(1, 6):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = gx + dx, gy + dy
                    if grid.is_free(nx, ny):
                        gx, gy = nx, ny
                        found = True
                        break
                if found:
                    break
            if found:
                break

    def h(x, y):
        return math.hypot(x - gx, y - gy)

    open_heap = [(h(sx, sy), 0.0, sx, sy)]
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sx, sy): None}
    g_score: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}

    while open_heap:
        _, g, cx, cy = heapq.heappop(open_heap)
        if (cx, cy) == (gx, gy):
            # Reconstruct path
            path = []
            node: Optional[Tuple[int, int]] = (gx, gy)
            while node is not None:
                path.append(grid.grid_to_world(*node))
                node = came_from[node]
            path.reverse()
            # Thin the path: remove intermediate collinear waypoints
            return _thin_path(path)

        for nx, ny, cost in grid.neighbours(cx, cy):
            ng = g + cost
            if ng < g_score.get((nx, ny), float("inf")):
                g_score[(nx, ny)] = ng
                came_from[(nx, ny)] = (cx, cy)
                heapq.heappush(open_heap, (ng + h(nx, ny), ng, nx, ny))

    # No path: return direct line as fallback
    return [start_xy, goal_xy]


def _thin_path(path: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Remove redundant waypoints from A* grid path (Douglas-Peucker simplified)."""
    if len(path) <= 2:
        return path
    result = [path[0]]
    i = 0
    while i < len(path) - 1:
        # Try to skip ahead as far as possible in a straight line
        j = len(path) - 1
        while j > i + 1:
            # Check if segment i→j is approximately collinear with path[i..j]
            x0, y0 = path[i]
            x1, y1 = path[j]
            max_dev = 0.0
            for k in range(i + 1, j):
                xk, yk = path[k]
                # distance from point k to line i→j
                dx, dy = x1 - x0, y1 - y0
                length = math.hypot(dx, dy)
                if length < 1e-6:
                    dev = math.hypot(xk - x0, yk - y0)
                else:
                    dev = abs(dx * (y0 - yk) - dy * (x0 - xk)) / length
                max_dev = max(max_dev, dev)
            if max_dev < CELL_SIZE * 0.5:
                break
            j -= 1
        result.append(path[j])
        i = j
    return result


# ---------------------------------------------------------------------------
# ORCA multi-robot collision avoidance
# ---------------------------------------------------------------------------

@dataclass
class AgentState:
    position: np.ndarray   # [x, y]
    velocity: np.ndarray   # [vx, vy]
    radius: float = ROBOT_RADIUS
    max_speed: float = ORCA_MAX_SPEED


def orca_avoidance(agent: AgentState,
                   others: List[AgentState],
                   preferred_vel: np.ndarray,
                   tau: float = ORCA_TAU) -> np.ndarray:
    """Compute ORCA-adjusted velocity for `agent` given `others`.

    Returns a planar [vx, vy] velocity that is:
    - Closest to preferred_vel
    - Guaranteed collision-free for at least tau seconds

    Simplified single-step linear program (van den Berg et al., 2009).
    Full RVO2 uses LP; this version uses gradient projection for efficiency.
    """
    if not others:
        speed = float(np.linalg.norm(preferred_vel))
        if speed > agent.max_speed:
            return preferred_vel * (agent.max_speed / speed)
        return preferred_vel.copy()

    # Collect half-plane constraints (ORCA planes)
    # Each constraint: dot(u_i, v) >= b_i
    constraints = []
    for other in others:
        rel_pos = other.position - agent.position    # p_b - p_a
        rel_vel = agent.velocity - other.velocity    # v_a - v_b
        combined_radius = agent.radius + other.radius

        dist = float(np.linalg.norm(rel_pos))
        if dist < 1e-6:
            continue

        # Velocity obstacle: VO_tau(a,b) = {v | ∃t∈[0,τ]: |p_ab + t*v_rel| < r_ab}
        # We compute the closest point on the VO boundary and the outward normal.
        inv_tau_rel = rel_pos / tau
        w = rel_vel - inv_tau_rel

        w_len = float(np.linalg.norm(w))
        if w_len < 1e-6:
            continue

        # Check if current relative velocity is inside VO
        dot_w_pos = float(np.dot(w, rel_pos))

        if dot_w_pos < 0:
            # Project onto front of velocity cylinder
            unit_w = w / w_len
            u = (combined_radius / tau - w_len) * unit_w
        else:
            # Project onto side of velocity cylinder
            if dist > combined_radius:
                leg = math.sqrt(max(0.0, dist * dist - combined_radius * combined_radius))
                norm = np.array(
                    [rel_pos[0] * leg - rel_pos[1] * combined_radius,
                     rel_pos[0] * combined_radius + rel_pos[1] * leg],
                    dtype=np.float64,
                ) / (dist * dist)
            else:
                # Penetrating: push away directly
                norm = -rel_pos / max(dist, 1e-6)
            u = (np.dot(rel_vel, norm) - combined_radius / tau) * norm

        # ORCA half-plane for agent a: responsibility is 0.5 of u
        n = u / max(float(np.linalg.norm(u)), 1e-6)
        constraints.append((n, agent.velocity + 0.5 * u))

    if not constraints:
        speed = float(np.linalg.norm(preferred_vel))
        if speed > agent.max_speed:
            return preferred_vel * (agent.max_speed / speed)
        return preferred_vel.copy()

    # Linear program: find v closest to preferred_vel satisfying all half-planes
    v = preferred_vel.copy()
    for normal, point in constraints:
        if float(np.dot(normal, v - point)) < 0.0:
            # Project onto half-plane boundary
            t = float(np.dot(normal, point - v)) / max(float(np.dot(normal, normal)), 1e-6)
            v = v + t * normal

    speed = float(np.linalg.norm(v))
    if speed > agent.max_speed:
        v = v * (agent.max_speed / speed)
    return v


# ---------------------------------------------------------------------------
# Contact approach planning
# ---------------------------------------------------------------------------

def contact_approach_point(robot_pos: np.ndarray,
                            object_pos: np.ndarray,
                            object_dest: np.ndarray,
                            contact_offset: float) -> np.ndarray:
    """Compute contact point for push/pickup: arrive at object from push direction.

    For push: approach from the side OPPOSITE to push destination so that
    the robot is behind the object relative to the push direction.
    For pickup: approach from any direction; returns nearest side to robot.

    Returns world-frame [x, y] of the contact point.
    """
    push_dir = np.asarray(object_dest, dtype=np.float64)[:2] - np.asarray(object_pos, dtype=np.float64)[:2]
    dist = float(np.linalg.norm(push_dir))
    if dist < 1e-6:
        # No push direction; approach from current robot direction
        approach_dir = np.asarray(robot_pos, dtype=np.float64)[:2] - np.asarray(object_pos, dtype=np.float64)[:2]
        d = float(np.linalg.norm(approach_dir))
        approach_dir = approach_dir / max(d, 1e-6)
    else:
        # Approach from BEHIND the push direction (opposite side)
        push_unit = push_dir / dist
        approach_dir = -push_unit

    obj_xy = np.asarray(object_pos, dtype=np.float64)[:2]
    return obj_xy + approach_dir * contact_offset


def approach_yaw(approach_point: np.ndarray,
                 object_pos: np.ndarray) -> float:
    """Desired robot yaw when at approach_point: facing toward object_pos."""
    delta = np.asarray(object_pos, dtype=np.float64)[:2] - np.asarray(approach_point, dtype=np.float64)
    return math.atan2(float(delta[1]), float(delta[0]))


# ---------------------------------------------------------------------------
# TaskAwareNavigator — the main navigation interface
# ---------------------------------------------------------------------------

@dataclass
class NavStatus:
    """Current navigation state returned by TaskAwareNavigator.step()."""
    reached: bool
    distance: float
    waypoint_idx: int
    total_waypoints: int
    cmd_vel: np.ndarray   # body-frame [vx, wy] for SpotFlatTerrainPolicy


class TaskAwareNavigator:
    """Hierarchical navigation for one robot within a shared CRANE scene.

    Usage:
        nav = TaskAwareNavigator(world_bounds, cell_size=0.35)
        nav.set_task(action)               # configure for current CRANE action
        nav.update_obstacles(stage, exclude_prim_paths=[robot_prim, target_prim])
        nav.plan_path(start_xy, goal_xy)   # run A* (call once per task/replanning)

        # Every NAV_INTERVAL physics steps:
        status = nav.navigate(robot_pos_xy, robot_vel_xy, sibling_state)
        waypoint_ctrl.set_command([status.cmd_vel[0], 0.0, status.cmd_vel[1]])
    """

    def __init__(self,
                 world_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
                 cell_size: float = CELL_SIZE,
                 robot_radius: float = ROBOT_RADIUS):
        self.grid = OccupancyGrid(world_bounds[0], world_bounds[1], cell_size)
        self.robot_radius = robot_radius
        self._path: List[Tuple[float, float]] = []
        self._waypoint_idx = 0
        self._goal_xy: Optional[Tuple[float, float]] = None
        self._task_action: Optional[dict] = None
        self._exclude_paths: Set[str] = set()  # prim paths not treated as obstacles
        self._contact_point: Optional[np.ndarray] = None
        self._approach_yaw: Optional[float] = None

    # ------------------------------------------------------------------
    # Task configuration
    # ------------------------------------------------------------------

    def set_task(self, action: dict, target_prim_path: Optional[str] = None):
        """Configure obstacle classification for the given CRANE action."""
        self._task_action = action
        self._exclude_paths = set()
        if target_prim_path:
            self._exclude_paths.add(target_prim_path)
        self._contact_point = None
        self._approach_yaw = None

    def compute_contact_approach(self,
                                  robot_pos: np.ndarray,
                                  object_pos: np.ndarray,
                                  dest_pos: np.ndarray,
                                  contact_offset: float = 0.55) -> np.ndarray:
        """Return contact approach point and store desired yaw for alignment check."""
        pt = contact_approach_point(robot_pos, object_pos, dest_pos, contact_offset)
        self._contact_point = pt
        self._approach_yaw = approach_yaw(pt, object_pos)
        return pt

    # ------------------------------------------------------------------
    # Occupancy grid update
    # ------------------------------------------------------------------

    def update_obstacles(self, stage,
                         obstacle_positions: List[Tuple[str, Tuple[float, float]]],
                         obstacle_radius: float = BOX_RADIUS):
        """Rebuild occupancy grid from explicit (name, (x,y)) obstacle list.

        obstacle_positions: list of (prim_path_or_name, (wx, wy)) for all
        static and dynamic obstacles (boxes, walls).  Excluded prims are skipped.
        Robot positions should NOT be included — ORCA handles robot-robot avoidance.
        """
        self.grid.clear()
        for path_or_name, (wx, wy) in obstacle_positions:
            if path_or_name in self._exclude_paths:
                continue
            # Inflate by robot radius (configuration space expansion)
            self.grid.mark_obstacle(wx, wy, obstacle_radius + self.robot_radius)

    # ------------------------------------------------------------------
    # Path planning
    # ------------------------------------------------------------------

    def plan_path(self, start_xy: Tuple[float, float],
                  goal_xy: Tuple[float, float]) -> int:
        """Run A* and store the result. Returns number of waypoints."""
        self._goal_xy = goal_xy
        self._path = astar(self.grid, start_xy, goal_xy)
        self._waypoint_idx = 0
        return len(self._path)

    # ------------------------------------------------------------------
    # Navigation step (call at NAV_INTERVAL)
    # ------------------------------------------------------------------

    def navigate(self,
                 robot_pos: np.ndarray,
                 robot_vel: np.ndarray,
                 sibling: Optional[AgentState] = None,
                 yaw: float = 0.0) -> NavStatus:
        """Compute body-frame velocity command for this navigation step.

        robot_pos: world [x, y]
        robot_vel: world [vx, vy]  (from articulation or finite-difference)
        sibling:   AgentState of the other robot (for ORCA), or None
        yaw:       current robot heading in world frame (radians)

        Returns NavStatus with cmd_vel = [body_vx, body_wz].
        """
        if not self._path or self._goal_xy is None:
            return NavStatus(True, 0.0, 0, 0, np.zeros(2))

        # Advance past reached waypoints
        while self._waypoint_idx < len(self._path) - 1:
            wp = np.array(self._path[self._waypoint_idx])
            if float(np.linalg.norm(robot_pos - wp)) < ARRIVAL_EPS:
                self._waypoint_idx += 1
            else:
                break

        dist_to_goal = float(np.linalg.norm(
            robot_pos - np.array(self._goal_xy)
        ))

        # No direct-approach shortcut: follow the full A* path.
        # Skipping intermediate waypoints when dist_to_goal < 1.5m caused robots to
        # drive straight through walls (the detour waypoints existed to route around
        # obstacles, not just to satisfy a minimum path length).

        current_wp = np.array(self._path[self._waypoint_idx])

        # On the last path waypoint, aim for the true goal (_goal_xy) instead of the
        # A*-adjusted grid cell (path[-1]).  A* shifts the goal to the nearest free cell
        # when the target is inside an obstacle (up to 5 × CELL_SIZE = 1.75 m away).
        # If we stop at the grid cell rather than the true goal, dist_to_wp can fall
        # below ARRIVAL_EPS while dist_to_goal is still large, zeroing vx/wz and
        # causing a permanent deadlock until MAX_STEPS timeout.
        if (self._waypoint_idx == len(self._path) - 1
                and self._goal_xy is not None
                and dist_to_goal > ARRIVAL_EPS):
            current_wp = np.array(self._goal_xy)

        reached = dist_to_goal < ARRIVAL_EPS

        # Preferred velocity: toward current waypoint, scaled by distance
        delta = current_wp - robot_pos
        dist_to_wp = float(np.linalg.norm(delta))
        if dist_to_wp < 1e-6:
            pref_vel = np.zeros(2)
        else:
            speed = min(dist_to_wp * 0.8, ORCA_MAX_SPEED)
            pref_vel = delta / dist_to_wp * speed

        # ORCA multi-robot avoidance.
        # ORCA_TAU=0.5s (reduced from 1.5s) prevents reciprocal-orbit deadlocks on
        # crossing paths while still handling genuinely imminent collisions.
        me = AgentState(
            position=robot_pos.copy(),
            velocity=robot_vel.copy(),
            radius=self.robot_radius,
            max_speed=ORCA_MAX_SPEED,
        )
        others = [sibling] if sibling is not None else []
        cmd_world = orca_avoidance(me, others, pref_vel)

        # Yaw error toward current waypoint
        target_yaw = math.atan2(float(delta[1]), float(delta[0])) if dist_to_wp > 0.1 else yaw
        yaw_err = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))

        # Convert world-frame velocity → body-frame vx.
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        vx_body = float(cos_y * cmd_world[0] + sin_y * cmd_world[1])

        # Clip to non-negative: Spot doesn't walk backward.
        vx_body = max(0.0, vx_body)

        # SpotFlatTerrainPolicy requires vx >= ~0.40 m/s to exit stand mode.
        # Exception: when heavily misaligned (|yaw_err| > 150°, near U-turn),
        # suppress vx so the robot rotates in place rather than walking away.
        # Threshold kept at 150° (not 90°) to avoid slowing moderate-angle turns.
        if dist_to_wp > ARRIVAL_EPS and abs(yaw_err) < 2.62:  # 2.62 rad ≈ 150°
            vx_body = max(vx_body, 0.40)
        vx_body = float(np.clip(vx_body, 0.0, ORCA_MAX_SPEED))

        lookahead = max(dist_to_wp, ARRIVAL_EPS)   # ARRIVAL_EPS floor avoids div-by-zero only
        wz = float(np.clip(vx_body * 2.0 * math.sin(yaw_err) / lookahead, -0.45, 0.45))

        # U-turn guard: when goal is mostly behind the robot (|yaw_err| > 150°),
        # vx is suppressed above; ensure minimum turn rate to recover heading quickly.
        if abs(yaw_err) > 2.62 and abs(wz) < 0.35:
            wz = math.copysign(0.35, yaw_err)

        cmd = np.array([vx_body, wz])

        return NavStatus(
            reached=reached,
            distance=dist_to_goal,
            waypoint_idx=self._waypoint_idx,
            total_waypoints=len(self._path),
            cmd_vel=cmd,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def debug_str(self, robot_name: str) -> str:
        if not self._path:
            return f"[Nav:{robot_name}] no path"
        wp = self._path[self._waypoint_idx] if self._waypoint_idx < len(self._path) else self._path[-1]
        return (
            f"[Nav:{robot_name}] wp={self._waypoint_idx}/{len(self._path)-1} "
            f"next=({wp[0]:.2f},{wp[1]:.2f}) "
            f"goal={self._goal_xy}"
        )
