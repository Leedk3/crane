"""
LLM-based zero-shot motion planner for CRANE (Level 2).

Translates each symbolic PDDL action into a JSON motion step sequence
using gemma3:12b via ollama. The sequence is executed frame-by-frame
by ForkliftController in Isaac Sim.

Supported PDDL actions → motion primitives:
  move            → [move_to]
  push            → [move_to, drive_forward]
  pickup          → [move_to, set_fork_height, drive_forward,
                     attach_cargo, set_fork_height, move_to]
  placeonground   → [move_to, set_fork_height, detach_cargo, move_to]
  placeonobstacle → [move_to, set_fork_height, detach_cargo, move_to]
  coopp / coopp_side → [drive_forward]  (both robots, synchronized)
"""

import json
import requests
from typing import Any


OLLAMA_URL  = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:12b"

# Approach offset: stop this far in front of the object (metres)
APPROACH_OFFSET = 1.2
# Distance to drive under the box after reaching approach position
FORK_INSERT_DIST = 0.9


_SYSTEM = """\
You are a motion planner for a forklift robot in Isaac Sim.
Given a symbolic PDDL action and the current world state, output ONLY a
JSON object (no prose, no markdown) with a single key "steps" whose value
is a list of motion primitives.

Available primitives (use exactly these type strings):
  {"type": "move_to",         "x": <float>, "y": <float>}
  {"type": "set_fork_height", "height": <float>}   # 0.0=ground, 1.0=carry
  {"type": "drive_forward",   "distance": <float>}
  {"type": "drive_backward",  "distance": <float>}
  {"type": "attach_cargo",    "object": <string>}  # weld box to forks
  {"type": "detach_cargo",    "object": <string>}  # release box

Rules:
  1. Always lower fork (height=0.0) before driving under an object.
  2. Call attach_cargo only after fork is at ground level and robot is
     directly under the object.
  3. Lift fork (height=1.0) only after attach_cargo.
  4. Call detach_cargo before lowering fork at destination.
  5. After placing, back away (drive_backward) so the box is free.
  6. All x/y coordinates are in metres in the Isaac Sim world frame.
"""


def _prompt_move(robot_pos, goal_pos):
    return (
        f"Action: move\n"
        f"Robot position: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})\n"
        f"Goal position:  ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})\n"
        f"Generate the motion steps to move the robot to the goal."
    )


def _prompt_push(robot_pos, obj_pos, dest_pos):
    dx = obj_pos[0] - dest_pos[0]
    dy = obj_pos[1] - dest_pos[1]
    dist = (dx**2 + dy**2) ** 0.5
    # Approach from the side opposite to the push direction
    approach_x = obj_pos[0] + (dx / dist) * APPROACH_OFFSET
    approach_y = obj_pos[1] + (dy / dist) * APPROACH_OFFSET
    return (
        f"Action: push\n"
        f"Robot position:  ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})\n"
        f"Object position: ({obj_pos[0]:.2f}, {obj_pos[1]:.2f})\n"
        f"Destination:     ({dest_pos[0]:.2f}, {dest_pos[1]:.2f})\n"
        f"Approach from:   ({approach_x:.2f}, {approach_y:.2f})\n"
        f"Push distance:   {dist:.2f} m\n"
        f"Generate the motion steps to push the object to the destination."
    )


def _prompt_pickup(robot_pos, obj_pos, goal_pos, obj_name):
    # Approach position: APPROACH_OFFSET behind the object relative to goal
    dx = obj_pos[0] - goal_pos[0]
    dy = obj_pos[1] - goal_pos[1]
    dist = max((dx**2 + dy**2) ** 0.5, 1e-6)
    ap_x = obj_pos[0] + (dx / dist) * APPROACH_OFFSET
    ap_y = obj_pos[1] + (dy / dist) * APPROACH_OFFSET
    return (
        f"Action: pickup\n"
        f"Robot position:  ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})\n"
        f"Object:          {obj_name} at ({obj_pos[0]:.2f}, {obj_pos[1]:.2f})\n"
        f"Carry goal:      ({goal_pos[0]:.2f}, {goal_pos[1]:.2f})\n"
        f"Approach point:  ({ap_x:.2f}, {ap_y:.2f})\n"
        f"Fork insert dist: {FORK_INSERT_DIST} m\n"
        f"Generate the motion steps to pick up the object and carry it to "
        f"the goal (do NOT place — just carry there)."
    )


def _prompt_place(robot_pos, obj_pos, dest_pos, obj_name, mode):
    return (
        f"Action: {mode}\n"
        f"Robot position:  ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})\n"
        f"Object:          {obj_name} at ({obj_pos[0]:.2f}, {obj_pos[1]:.2f})\n"
        f"Destination:     ({dest_pos[0]:.2f}, {dest_pos[1]:.2f})\n"
        f"Generate the motion steps to place the object at the destination "
        f"and retreat."
    )


def _call_ollama(user_prompt: str,
                 model: str = OLLAMA_MODEL,
                 url: str = OLLAMA_URL) -> dict:
    """Call ollama and return parsed JSON steps dict."""
    payload = {
        "model": model,
        "system": _SYSTEM,
        "prompt": user_prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
    }
    try:
        resp = requests.post(f"{url}/api/generate", json=payload, timeout=60)
        resp.raise_for_status()
        raw = resp.json().get("response", "{}")
        return json.loads(raw)
    except Exception as e:
        print(f"[LLMMotionPlanner] ollama error: {e}", flush=True)
        return {}


class LLMMotionPlanner:
    """Zero-shot LLM motion planner using gemma3:12b via ollama.

    Usage:
        planner = LLMMotionPlanner()
        steps = planner.plan_action(action, robot_state, env_state)
        # steps: list of dicts, e.g. [{"type": "move_to", "x": 1.0, "y": 2.0}, ...]
    """

    def __init__(self, model: str = OLLAMA_MODEL, ollama_url: str = OLLAMA_URL):
        self.model = model
        self.url   = ollama_url

    def plan_action(self, action: dict, r1_pos, r2_pos=None) -> list[dict]:
        """Generate motion step list for one Isaac Sim action dict.

        action keys used: action_name, robot, o/o1, p1, p2, p3, o_prim, p_dest
        r1_pos / r2_pos: (x, y) tuples of current robot world positions.
        Returns list of step dicts (empty list on failure → fallback to
        hardcoded controller).
        """
        name   = action["action_name"]
        robot  = action.get("robot", "r1")
        r_pos  = r1_pos if robot != "r2" else (r2_pos or r1_pos)

        def _xy(vec):
            return (float(vec[0]), float(vec[1]))

        if name == "move":
            # Hardcoded controller handles navigation reliably; LLM adds no value.
            return []

        elif name == "push":
            prompt = _prompt_push(r_pos, _xy(action["p2"]), _xy(action["p3"]))

        elif name == "pickup":
            prompt = _prompt_pickup(
                r_pos, _xy(action["p2"]), _xy(action["p1"]),
                action.get("o", "object"),
            )

        elif name in ("placeonground", "placeonobstacle"):
            prompt = _prompt_place(
                r_pos, _xy(action["p1"]), _xy(action["p2"]),
                action.get("o", action.get("o1", "object")),
                name,
            )

        elif name in ("coopp", "coopp_side", "coopcarry"):
            # Cooperative push: both robots drive forward to p_dest
            # LLM only needed for approach; actual sync drive is hardcoded
            return []

        else:
            return []

        result = _call_ollama(prompt, model=self.model, url=self.url)
        steps  = result.get("steps", [])

        if not steps:
            print(f"[LLMMotionPlanner] No steps for '{name}' — using fallback",
                  flush=True)
        else:
            print(f"[LLMMotionPlanner] '{name}' → {len(steps)} steps", flush=True)
            for s in steps:
                print(f"  {s}", flush=True)

        return steps
