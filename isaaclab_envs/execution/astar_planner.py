"""2D A* path planner for obstacle-aware waypoint generation.

Used at execution time to convert PDDL-level goals (push box to X) into
waypoint sequences that avoid static obstacles in the scene.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np


class AStarPlanner:
    """Grid-based 2D A* with circular obstacle inflation.

    Obstacles are expanded by `robot_radius` so the robot center can follow
    the path without collision.  After A* finds a raw grid path, a line-of-sight
    string-pulling step removes redundant intermediate waypoints.
    """

    def __init__(self, resolution: float = 0.2, robot_radius: float = 0.55):
        """
        Args:
            resolution: Grid cell size in metres.
            robot_radius: Obstacle inflation radius (metres).  Use Spot body
                          half-width ≈ 0.35m + safety margin.
        """
        self.resolution = resolution
        self.robot_radius = robot_radius

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        obstacles: List[Tuple[float, float, float]],
        bounds: Tuple[float, float, float, float] = (-12.0, -12.0, 12.0, 12.0),
    ) -> Optional[List[np.ndarray]]:
        """Compute an obstacle-free 2D path.

        Args:
            start: [x, y] start position in world frame.
            goal:  [x, y] goal  position in world frame.
            obstacles: list of (cx, cy, radius) circles in world frame.
            bounds: (x_min, y_min, x_max, y_max) of the planning region.

        Returns:
            List of [x, y] waypoints from start to goal (world frame),
            or None if no path exists.  The first waypoint is always ``start``
            and the last is ``goal``.
        """
        x_min, y_min, x_max, y_max = bounds
        res = self.resolution

        # grid dimensions
        cols = int((x_max - x_min) / res) + 1
        rows = int((y_max - y_min) / res) + 1

        def w2g(pos: np.ndarray) -> Tuple[int, int]:
            c = int((pos[0] - x_min) / res)
            r = int((pos[1] - y_min) / res)
            return (np.clip(c, 0, cols - 1), np.clip(r, 0, rows - 1))

        def g2w(c: int, r: int) -> np.ndarray:
            return np.array([x_min + c * res, y_min + r * res])

        # build occupancy grid (True = blocked)
        grid = np.zeros((cols, rows), dtype=bool)
        inflate = self.robot_radius + res  # extra cell margin
        for cx, cy, rad in obstacles:
            total = rad + inflate
            c0, r0 = w2g(np.array([cx - total, cy - total]))
            c1, r1 = w2g(np.array([cx + total, cy + total]))
            for ci in range(c0, c1 + 1):
                for ri in range(r0, r1 + 1):
                    wx, wy = g2w(ci, ri)
                    if math.hypot(wx - cx, wy - cy) <= total:
                        grid[ci, ri] = True

        sg = w2g(start[:2])
        gg = w2g(goal[:2])

        if grid[gg]:
            # goal inside obstacle — try small dilation around goal
            gg = self._find_free_near(grid, gg, cols, rows)
            if gg is None:
                return None

        path_grid = self._astar(grid, sg, gg, cols, rows)
        if path_grid is None:
            return None

        # convert to world coords and simplify
        path_world = [g2w(c, r) for c, r in path_grid]
        path_world[0] = start[:2].copy()
        path_world[-1] = goal[:2].copy()
        simplified = self._string_pull(path_world, grid, w2g)
        return simplified

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _astar(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        cols: int,
        rows: int,
    ) -> Optional[List[Tuple[int, int]]]:
        def h(c, r):
            return math.hypot(c - goal[0], r - goal[1])

        open_heap: list = []
        heapq.heappush(open_heap, (h(*start), 0.0, start, None))
        came_from: dict = {}
        g_score: dict = {start: 0.0}

        # 8-connected neighbours with correct costs
        moves = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414),
        ]

        while open_heap:
            _, g, current, parent = heapq.heappop(open_heap)
            if current in came_from:
                continue
            came_from[current] = parent

            if current == goal:
                return self._reconstruct(came_from, goal)

            cc, cr = current
            for dc, dr, cost in moves:
                nc, nr = cc + dc, cr + dr
                if not (0 <= nc < cols and 0 <= nr < rows):
                    continue
                if grid[nc, nr]:
                    continue
                nb = (nc, nr)
                ng = g + cost
                if ng < g_score.get(nb, float("inf")):
                    g_score[nb] = ng
                    heapq.heappush(open_heap, (ng + h(nc, nr), ng, nb, current))

        return None

    def _reconstruct(self, came_from: dict, goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = []
        node = goal
        while node is not None:
            path.append(node)
            node = came_from[node]
        path.reverse()
        return path

    def _string_pull(self, path: List[np.ndarray], grid, w2g) -> List[np.ndarray]:
        """Remove waypoints that are visible from an earlier waypoint (line-of-sight)."""
        if len(path) <= 2:
            return path
        simplified = [path[0]]
        anchor = 0
        i = 2
        while i < len(path):
            if not self._los(path[anchor], path[i], grid, w2g):
                simplified.append(path[i - 1])
                anchor = i - 1
            i += 1
        simplified.append(path[-1])
        return simplified

    def _los(self, a: np.ndarray, b: np.ndarray, grid, w2g) -> bool:
        """Bresenham line-of-sight check between two world points."""
        ac, ar = w2g(a)
        bc, br = w2g(b)
        dc, dr = abs(bc - ac), abs(br - ar)
        sc = 1 if bc > ac else -1
        sr = 1 if br > ar else -1
        err = dc - dr
        c, r = ac, ar
        while True:
            if grid[c, r]:
                return False
            if c == bc and r == br:
                break
            e2 = 2 * err
            if e2 > -dr:
                err -= dr
                c += sc
            if e2 < dc:
                err += dc
                r += sr
        return True

    def _find_free_near(self, grid, cell, cols, rows, radius=3):
        for d in range(1, radius + 1):
            for dc in range(-d, d + 1):
                for dr in range(-d, d + 1):
                    nc, nr = cell[0] + dc, cell[1] + dr
                    if 0 <= nc < cols and 0 <= nr < rows and not grid[nc, nr]:
                        return (nc, nr)
        return None
