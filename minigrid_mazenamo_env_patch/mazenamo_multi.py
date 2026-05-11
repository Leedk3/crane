"""
Multi-agent MazeNamo environment.

Two robots (agents) cooperate to solve navigation problems that contain
ExtraHeavyBox obstacles, which cannot be moved by a single robot.

Cooperative mechanics
---------------------
1. CoopPushTrain  — both robots lined up behind the box, same direction:
       r2 → r1 → [B*] → dest
   Both robots and the box advance one step.

2. CoopCarrySandwich — robots on opposite sides of the box, facing each other:
       dest ← r1_front(↓) ← [B*] ← r2_back(↑)
   The whole assembly shifts one step toward r1_front.

Joint step
----------
env.step([action_r1, action_r2]) returns (obs, reward, terminated, truncated, info).
Robots act simultaneously each timestep.  If both robots attempt an incompatible
move (e.g., both move to the same empty cell) the second agent's action is blocked.
Cooperative actions are detected automatically when the resulting positions
satisfy the formation constraints.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, SupportsFloat

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import ActType, ObsType

from minigrid.core.grid_3d import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import (
    WorldObj, Goal, Wall,
    MoveableHeavyBox, MoveableLightBox, MoveableExtraHeavyBox,
)
from minigrid.minigrid_env import MiniGridEnv


# ── Direction helpers ─────────────────────────────────────────────────────────

DIR_VECS = {
    0: np.array((1, 0)),   # right
    1: np.array((0, 1)),   # down
    2: np.array((-1, 0)),  # left
    3: np.array((0, -1)),  # up
}

# Opposite direction index
OPPOSITE = {0: 2, 1: 3, 2: 0, 3: 1}


class Actions(IntEnum):
    left    = 0
    right   = 1
    forward = 2
    pickup  = 3
    drop    = 4


class AgentState:
    """Mutable state for one robot."""

    def __init__(self, pos, direction: int):
        self.pos: np.ndarray = np.array(pos)
        self.dir: int = direction          # 0=right,1=down,2=left,3=up
        self.carrying: WorldObj | None = None

    @property
    def front_pos(self) -> np.ndarray:
        return self.pos + DIR_VECS[self.dir]

    @property
    def front_pos_2(self) -> np.ndarray:
        return self.pos + DIR_VECS[self.dir] * 2


class MultiAgentMazeNamoEnv(gym.Env):
    """
    Two-robot cooperative MazeNamo environment.

    Grid encoding values (numpy grid array passed at construction):
        0 EMPTY
        1 WALL
        2 HEAVY_OBJECT
        3 LIGHT_OBJECT
        4 ROBOT_1        (agent 0 start)
        5 GOAL_1         (goal for agent 0)
        6 EXTRA_HEAVY    (requires 2 robots)
        7 ROBOT_2        (agent 1 start)
        8 GOAL_2         (goal for agent 1)
        9 SHARED_GOAL    (either robot reaching it counts)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 5}

    # Grid value constants
    EMPTY        = 0
    WALL         = 1
    HEAVY        = 2
    LIGHT        = 3
    ROBOT1       = 4
    GOAL1        = 5
    EXTRA_HEAVY  = 6
    ROBOT2       = 7
    GOAL2        = 8
    SHARED_GOAL  = 9

    # Agent colors for rendering
    AGENT_COLORS = ["red", "blue"]

    def __init__(
        self,
        size: int = 10,
        agent_start_poses=((1, 1), (1, 2)),
        agent_start_dirs=(0, 0),
        max_steps: int = 1000,
        render_mode: str | None = None,
        grid_array: np.ndarray | None = None,
    ):
        super().__init__()

        self.size = size
        self.width = size
        self.height = size
        self.max_steps = max_steps
        self.render_mode = render_mode
        self._init_grid_array = grid_array
        self._init_agent_start_poses = [np.array(p) for p in agent_start_poses]
        self._init_agent_start_dirs = list(agent_start_dirs)

        # Action / observation spaces (per-agent; wrapped as Tuple for joint)
        single_action = spaces.Discrete(len(Actions))
        self.action_space = spaces.Tuple((single_action, single_action))

        # Observation: flattened grid (width×height) of object indices
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(
                low=0, high=255,
                shape=(size, size, 3),
                dtype=np.uint8,
            ),
            "agents": spaces.Box(
                low=0, high=size - 1,
                shape=(2, 3),   # [pos_x, pos_y, dir] per agent
                dtype=np.int32,
            ),
        })

        self.step_count = 0
        self.agents: list[AgentState] = []
        self.grid: Grid | None = None
        self.goal_positions: list[tuple] = []   # per-robot goal positions
        self.window = None
        self.clock = None

    # ── Environment setup ─────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self._build_grid()
        obs = self._get_obs()
        return obs, {}

    def _build_grid(self):
        """Construct Grid from grid_array or random generation."""
        self.grid = Grid(self.width, self.height)
        self.agents = []
        self.goal_positions = [None, None]

        if self._init_grid_array is not None:
            arr = self._init_grid_array
        else:
            arr = self._random_grid()

        self._parse_grid_array(arr)

        # Fallback defaults if agents not found in grid array
        if len(self.agents) == 0:
            for i, (pos, d) in enumerate(
                zip(self._init_agent_start_poses, self._init_agent_start_dirs)
            ):
                self.agents.append(AgentState(pos, d))
        elif len(self.agents) == 1:
            pos = self._init_agent_start_poses[1]
            self.agents.append(AgentState(pos, self._init_agent_start_dirs[1]))

    def _parse_grid_array(self, arr: np.ndarray):
        h, w = arr.shape
        for i in range(h):
            for j in range(w):
                v = arr[i, j]
                if v == self.WALL:
                    self.grid.set(j, i, Wall())
                elif v == self.HEAVY:
                    self.grid.set(j, i, MoveableHeavyBox("blue"))
                elif v == self.LIGHT:
                    self.grid.set(j, i, MoveableLightBox("yellow"))
                elif v == self.EXTRA_HEAVY:
                    self.grid.set(j, i, MoveableExtraHeavyBox("purple"))
                elif v == self.GOAL1:
                    self.grid.set(j, i, Goal())
                    self.goal_positions[0] = (j, i)
                elif v == self.GOAL2:
                    self.grid.set(j, i, Goal())
                    self.goal_positions[1] = (j, i)
                elif v == self.SHARED_GOAL:
                    self.grid.set(j, i, Goal())
                    self.goal_positions[0] = (j, i)
                    self.goal_positions[1] = (j, i)
                elif v == self.ROBOT1:
                    if len(self.agents) == 0:
                        self.agents.append(AgentState((j, i), self._init_agent_start_dirs[0]))
                elif v == self.ROBOT2:
                    if len(self.agents) <= 1:
                        self.agents.append(AgentState((j, i), self._init_agent_start_dirs[1] if len(self._init_agent_start_dirs) > 1 else 0))

    def _random_grid(self) -> np.ndarray:
        size = self.size
        arr = np.zeros((size, size), dtype=int)
        arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = self.WALL

        rng = np.random.default_rng()
        inner = [(i, j) for i in range(1, size - 1) for j in range(1, size - 1)]
        rng.shuffle(inner)

        placed = 0
        for (i, j) in inner:
            r = rng.random()
            if r < 0.15:
                arr[i, j] = self.WALL
            elif r < 0.22:
                arr[i, j] = self.HEAVY
            elif r < 0.28:
                arr[i, j] = self.LIGHT
            elif r < 0.33:
                arr[i, j] = self.EXTRA_HEAVY

        # Place robots and goals in remaining empty cells
        empty = list(zip(*np.where(arr == self.EMPTY)))
        rng.shuffle(empty)
        labels = [self.ROBOT1, self.ROBOT2, self.GOAL1, self.GOAL2]
        for idx, label in enumerate(labels):
            arr[empty[idx]] = label

        return arr

    # ── Step logic ────────────────────────────────────────────────────────────

    def step(self, actions):
        """
        Execute one joint timestep.

        Parameters
        ----------
        actions : tuple[int, int]
            One action per agent (Actions enum values).
        """
        assert len(actions) == 2
        self.step_count += 1

        reward = 0.0
        terminated = False

        action0, action1 = int(actions[0]), int(actions[1])

        # Process each agent's action; collect desired moves first
        # to handle conflicts (two agents want same empty cell).
        new_positions = [None, None]
        valid = [True, True]

        # ── Detect cooperative push before individual steps ────────────────
        coop_result = self._check_coop_push(action0, action1)
        if coop_result is not None:
            reward, terminated = coop_result
        else:
            # Individual actions
            for idx, action in enumerate(actions):
                r, t, v = self._step_agent(idx, int(action), other_idx=1 - idx)
                reward += r
                terminated = terminated or t
                valid[idx] = v

        truncated = self.step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, {"valid": valid}

    def _step_agent(self, idx: int, action: int, other_idx: int):
        """Execute a single agent's action.  Returns (reward, terminated, valid)."""
        agent = self.agents[idx]
        fwd = tuple(agent.front_pos)
        fwd2 = tuple(agent.front_pos_2)

        valid = True
        reward = 0.0
        terminated = False

        if action == Actions.left:
            agent.dir = (agent.dir - 1) % 4

        elif action == Actions.right:
            agent.dir = (agent.dir + 1) % 4

        elif action == Actions.forward:
            fwd_cell = self._get_cell(*fwd)
            fwd2_cell = self._get_cell(*fwd2) if self._in_bounds(*fwd2) else None
            other_pos = tuple(self.agents[other_idx].pos)

            if fwd == other_pos:
                valid = False  # other robot is blocking
            elif fwd_cell is None:
                # Move into empty cell (carrying object along if held)
                if agent.carrying is not None:
                    agent.carrying.cur_pos = fwd
                    self.grid.set(*fwd, agent.carrying)
                    self.grid.set(*tuple(agent.pos), None)
                agent.pos = np.array(fwd)
            elif isinstance(fwd_cell, WorldObj):
                moveable = "moveable" in fwd_cell.type
                extra_heavy = fwd_cell.type == "moveable_extra_heavy_box"
                if (moveable and not extra_heavy and agent.carrying is None
                        and (fwd2_cell is None
                             or (isinstance(fwd2_cell, WorldObj) and fwd2_cell.type == "goal"))
                        and fwd2 != other_pos):
                    # Push single-robot moveable box
                    agent.pos = np.array(fwd)
                    fwd_cell.cur_pos = fwd2
                    self.grid.set(*fwd, None)
                    if fwd2_cell and fwd2_cell.type == "goal":
                        self.grid.set(*fwd2, [fwd2_cell, fwd_cell])
                    else:
                        self.grid.set(*fwd2, fwd_cell)
                elif fwd_cell.type == "goal":
                    # Step onto goal
                    if agent.carrying is not None:
                        agent.carrying.cur_pos = fwd
                        self.grid.set(*fwd, [fwd_cell, agent.carrying])
                        self.grid.set(*tuple(agent.pos), None)
                    agent.pos = np.array(fwd)
                    if tuple(agent.pos) == self.goal_positions[idx]:
                        terminated = True
                        reward = 1000.0
                else:
                    valid = False
            elif isinstance(fwd_cell, list) and fwd_cell[0].type == "goal":
                # Box stacked on goal: can push off if space behind exists
                if (agent.carrying is None
                        and "moveable" in fwd_cell[-1].type
                        and fwd2_cell is None
                        and fwd2 != other_pos):
                    agent.pos = np.array(fwd)
                    fwd_cell[-1].cur_pos = fwd2
                    self.grid.set(*fwd, fwd_cell[0])
                    self.grid.set(*fwd2, fwd_cell[-1])
                    terminated = True
                    reward = 1000.0
                else:
                    valid = False
            else:
                valid = False

        elif action == Actions.pickup:
            fwd_cell = self._get_cell(*fwd)
            if fwd_cell is not None and agent.carrying is None:
                if isinstance(fwd_cell, WorldObj) and fwd_cell.can_pickup():
                    agent.carrying = fwd_cell
                    agent.carrying.cur_pos = tuple(agent.pos)
                    self.grid.set(*fwd, None)
                    self.grid.set(*tuple(agent.pos), agent.carrying)
                elif isinstance(fwd_cell, list):
                    top = fwd_cell[-1]
                    if top.can_pickup():
                        agent.carrying = top
                        agent.carrying.cur_pos = tuple(agent.pos)
                        fwd_cell.pop()
                        self.grid.set(*fwd, fwd_cell[0] if len(fwd_cell) == 1 else fwd_cell)
                        self.grid.set(*tuple(agent.pos), agent.carrying)
                    else:
                        valid = False
                else:
                    valid = False
            else:
                valid = False

        elif action == Actions.drop:
            if agent.carrying:
                fwd_cell = self._get_cell(*fwd)
                if fwd_cell is None:
                    self.grid.set(*fwd, agent.carrying)
                    agent.carrying.cur_pos = fwd
                    self.grid.set(*tuple(agent.pos), None)
                    agent.carrying = None
                elif isinstance(fwd_cell, WorldObj) and fwd_cell.type == "moveable_heavy_box":
                    self.grid.set(*fwd, [fwd_cell, agent.carrying])
                    agent.carrying.cur_pos = fwd
                    self.grid.set(*tuple(agent.pos), None)
                    agent.carrying = None
                else:
                    valid = False
            else:
                valid = False

        else:
            valid = False

        return reward, terminated, valid

    # ── Cooperative push detection ────────────────────────────────────────────

    def _check_coop_push(self, action0: int, action1: int):
        """
        Check whether the two agents' simultaneous forward actions constitute
        a cooperative push (train or sandwich).  Returns (reward, terminated)
        or None if not a coop push.
        """
        if action0 != Actions.forward or action1 != Actions.forward:
            return None

        a0, a1 = self.agents[0], self.agents[1]

        # Both agents must have empty hands for coop push
        if a0.carrying is not None or a1.carrying is not None:
            return None

        # ── TRAIN formation: a0 is immediately behind a1, both same direction,
        #    a1 is immediately behind an ExtraHeavyBox  ──────────────────────
        for front, back in [(a0, a1), (a1, a0)]:
            if front.dir != back.dir:
                continue
            dv = DIR_VECS[front.dir]
            box_pos = tuple(front.pos + dv)
            back_expected = tuple(front.pos - dv)
            if tuple(back.pos) != back_expected:
                continue
            box_cell = self._get_cell(*box_pos)
            if not (isinstance(box_cell, WorldObj)
                    and box_cell.type == "moveable_extra_heavy_box"):
                continue
            dest = tuple(np.array(box_pos) + dv)
            if not self._in_bounds(*dest):
                continue
            dest_cell = self._get_cell(*dest)
            if dest_cell is not None and not (isinstance(dest_cell, WorldObj) and dest_cell.type == "goal"):
                continue
            # Execute train push
            self.grid.set(*box_pos, None)
            if dest_cell and dest_cell.type == "goal":
                self.grid.set(*dest, [dest_cell, box_cell])
                terminated = True
                reward = 1000.0
            else:
                self.grid.set(*dest, box_cell)
                terminated = False
                reward = 0.0
            box_cell.cur_pos = dest
            back.pos = front.pos.copy()
            front.pos = np.array(box_pos)
            return reward, terminated

        # ── SANDWICH formation: a0 and a1 face each other with box between,
        #    both moving toward the box → box moves toward the leading robot ─
        if a0.dir == OPPOSITE[a1.dir]:
            for leader, follower in [(a0, a1), (a1, a0)]:
                # leader moves "forward" = into box space; follower faces opposite
                dv_l = DIR_VECS[leader.dir]
                box_pos = tuple(leader.pos + dv_l)
                follower_expected = tuple(np.array(box_pos) + dv_l)
                if tuple(follower.pos) != follower_expected:
                    continue
                box_cell = self._get_cell(*box_pos)
                if not (isinstance(box_cell, WorldObj)
                        and box_cell.type == "moveable_extra_heavy_box"):
                    continue
                # Box moves toward leader (into leader's former position)
                dest = tuple(leader.pos)
                beyond_leader = tuple(leader.pos - dv_l)
                if not self._in_bounds(*beyond_leader):
                    continue
                beyond_cell = self._get_cell(*beyond_leader)
                if beyond_cell is not None and not (
                    isinstance(beyond_cell, WorldObj) and beyond_cell.type == "goal"
                ):
                    continue
                # Execute sandwich carry: box→dest, leader→beyond, follower→box_pos
                self.grid.set(*box_pos, None)
                self.grid.set(*dest, box_cell)
                box_cell.cur_pos = dest
                if beyond_cell and beyond_cell.type == "goal":
                    self.grid.set(*beyond_leader, [beyond_cell, box_cell])
                    box_cell.cur_pos = beyond_leader
                    self.grid.set(*dest, None)
                    terminated = True
                    reward = 1000.0
                else:
                    terminated = False
                    reward = 0.0
                leader.pos = np.array(beyond_leader)
                follower.pos = np.array(box_pos)
                return reward, terminated

        return None

    # ── Observation and utilities ─────────────────────────────────────────────

    def _get_obs(self):
        img = np.zeros((self.width, self.height, 3), dtype=np.uint8)
        for j in range(self.height):
            for i in range(self.width):
                cell = self.grid.get(i, j)
                if cell is not None:
                    if isinstance(cell, list):
                        cell = cell[-1]
                    from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX
                    img[i, j, 0] = OBJECT_TO_IDX.get(cell.type, 0)
                    img[i, j, 1] = COLOR_TO_IDX.get(cell.color, 0)

        agents_obs = np.array([
            [a.pos[0], a.pos[1], a.dir] for a in self.agents
        ], dtype=np.int32)

        return {"grid": img, "agents": agents_obs}

    def _get_cell(self, x: int, y: int):
        if not self._in_bounds(x, y):
            return "wall"
        return self.grid.get(x, y)

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self):
        img = self._render_grid()
        if self.render_mode == "rgb_array":
            return img
        if self.render_mode == "human":
            import pygame
            if self.window is None:
                pygame.init()
                pygame.display.init()
                self.window = pygame.display.set_mode(img.shape[:2][::-1])
                pygame.display.set_caption("MultiAgent MazeNamo")
                self.clock = pygame.time.Clock()
            surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
            self.window.blit(surf, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def _render_grid(self) -> np.ndarray:
        from minigrid.core.constants import TILE_PIXELS
        from minigrid.utils.rendering import (
            fill_coords, point_in_triangle, rotate_fn, highlight_img
        )

        tile = TILE_PIXELS
        img = np.zeros((self.height * tile, self.width * tile, 3), dtype=np.uint8)

        for j in range(self.height):
            for i in range(self.width):
                cell = self.grid.get(i, j)
                tile_img = np.zeros((tile, tile, 3), dtype=np.uint8)
                tile_img[:] = (40, 40, 40)  # dark background

                if isinstance(cell, list):
                    for obj in cell:
                        obj.render(tile_img)
                elif cell is not None:
                    cell.render(tile_img)

                img[j * tile:(j + 1) * tile, i * tile:(i + 1) * tile] = tile_img

        # Draw agents as colored triangles
        agent_rgb = [(255, 60, 60), (60, 120, 255)]
        for idx, agent in enumerate(self.agents):
            ax, ay = int(agent.pos[0]), int(agent.pos[1])
            agent_img = img[ay * tile:(ay + 1) * tile, ax * tile:(ax + 1) * tile]
            tri_fn = point_in_triangle(
                (0.12, 0.19), (0.87, 0.50), (0.12, 0.81)
            )
            rot_fn = rotate_fn(tri_fn, cx=0.5, cy=0.5, theta=0.5 * np.pi * agent.dir)
            fill_coords(agent_img, rot_fn, agent_rgb[idx])

        return img

    def close(self):
        if self.window:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.window = None
