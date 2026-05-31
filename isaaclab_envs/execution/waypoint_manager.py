"""Waypoint manager — tracks progress along an A* path and exposes the
current target to the RL policy as a simple [x, y] position.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class WaypointManager:
    """Manages a list of 2D waypoints and advances on proximity.

    Usage::

        wm = WaypointManager(arrival_threshold=0.3)
        wm.set_waypoints(astar_path)

        # inside control loop:
        target_xy = wm.get_current(robot_xy)   # returns current waypoint
        if wm.is_done:
            break
    """

    def __init__(self, arrival_threshold: float = 0.35):
        """
        Args:
            arrival_threshold: Distance (m) at which the robot is considered
                to have arrived at a waypoint and advances to the next one.
        """
        self.arrival_threshold = arrival_threshold
        self._waypoints: List[np.ndarray] = []
        self._idx: int = 0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_waypoints(self, waypoints: List[np.ndarray]) -> None:
        """Load a new waypoint list and reset progress."""
        self._waypoints = [np.array(w, dtype=float) for w in waypoints]
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    # ------------------------------------------------------------------
    # Runtime
    # ------------------------------------------------------------------

    def get_current(self, robot_pos: np.ndarray) -> Optional[np.ndarray]:
        """Return the current target waypoint, advancing if close enough.

        Args:
            robot_pos: Current robot [x, y] (or [x, y, z] — only xy used).

        Returns:
            Current waypoint [x, y], or None if the path is finished.
        """
        if not self._waypoints or self.is_done:
            return None

        robot_xy = np.array(robot_pos[:2], dtype=float)

        # advance through waypoints the robot has passed (including the final one)
        while self._idx < len(self._waypoints):
            dist = np.linalg.norm(robot_xy - self._waypoints[self._idx])
            if dist < self.arrival_threshold:
                self._idx += 1
            else:
                break

        if self.is_done:
            return None

        return self._waypoints[self._idx].copy()

    @property
    def is_done(self) -> bool:
        """True when the robot has reached the final waypoint."""
        return self._idx >= len(self._waypoints)

    @property
    def current_index(self) -> int:
        return self._idx

    @property
    def total_waypoints(self) -> int:
        return len(self._waypoints)

    @property
    def progress(self) -> float:
        """Fraction of waypoints completed [0, 1]."""
        if not self._waypoints:
            return 0.0
        return self._idx / len(self._waypoints)
