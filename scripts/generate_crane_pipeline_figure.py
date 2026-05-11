"""
Generate a CRANE pipeline figure for the cooperative domain.

Panels:
  (a) Full cooperative problem  — two robots (R1, R2), EH/H/L obstacles, goals
  (b) LLM-Flax failure mode     — rule1 removes EH objects → invalid single-robot plan
  (c) CRANE with EH lock        — EH objects retained, FD searches cooperative space
  (d) Final cooperative plan    — plan paths for both robots including EH push steps

Usage:
    cd /home/leedk/crane
    conda run -n flax python scripts/generate_crane_pipeline_figure.py \
        --problem_idx 0 [--size 10]

Output:
    paper/figures/crane_pipeline_{size}x{size}_{idx}.{pdf,png}
"""

import os
import sys
import re
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pddlgym
from pddlgym.structs import LiteralConjunction
from planning import (PlanningTimeout, PlanningFailure, validate_strips_plan,
                      CRANEPlanner, LLMFlaxPlanner)
from guidance.llm_recovery_guidance import LLMRecoveryGuidance
from guidance import NoSearchGuidance
from my_utils.pddl_utils import _create_planner

# ── Colors ────────────────────────────────────────────────────────────────────
EMPTY = 0; WALL = 1; HEAVY = 2; LIGHT = 3; EH = 4; R1 = 5; R2 = 6; GOAL = 7

CELL_COLOR = {
    EMPTY: "#F5F5F5",
    WALL:  "#2C2C2C",
    HEAVY: "#3A7EC5",   # blue
    LIGHT: "#E8A020",   # amber
    EH:    "#9B2D30",   # dark red  (ExtraHeavy)
    R1:    "#27AE60",   # green
    R2:    "#1A6B9A",   # darker blue-green
    GOAL:  "#E74C3C",   # red
}
CELL_LABEL = {
    HEAVY: "H", LIGHT: "L", EH: "EH",
    R1: "R1", R2: "R2", GOAL: "G",
}

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "paper", "figures")


# ── PDDL problem parser ───────────────────────────────────────────────────────

def parse_problem(pddl_path, size):
    """Parse a MazeNamoMulti PDDL problem into a grid numpy array."""
    with open(pddl_path) as f:
        text = f.read()

    grid = np.zeros((size, size), dtype=int)

    # Position → (row, col) mapping: pos_idx = row*size + col
    def pos_to_rc(p):
        k = int(p[1:])
        return k // size, k % size

    # Walls: positions not listed as posEmpty and not occupied by an object
    # Actually, walls are implicitly "not accessible" positions.
    # From generator: row 0, row N-1, col 0, col N-1 are walls.
    # Inner cells without upTo/downTo/leftTo/rightTo adjacency are walls too.
    # Simplest: mark walls by finding all positions mentioned in adjacency predicates.
    accessible = set()
    for p in re.findall(r'upTo\s+(p\d+)\s+(p\d+)', text):
        accessible.add(p[0]); accessible.add(p[1])

    all_pos = set(re.findall(r'\bp(\d+)\b', text))
    for p_num in all_pos:
        p = f"p{p_num}"
        r, c = pos_to_rc(p)
        if 0 <= r < size and 0 <= c < size:
            if p not in accessible:
                grid[r, c] = WALL

    # Obstacle types
    eh_obs  = set(re.findall(r'isExtraHeavy\s+(o\d+)', text))
    hvy_obs = set(re.findall(r'isHeavy\s+(o\d+)', text))
    lt_obs  = set(re.findall(r'isLight\s+(o\d+)', text))

    # Obstacle positions: oAt o1 p5  →  obstacle o1 at p5
    for m in re.finditer(r'oAt\s+(o\d+)\s+(p\d+)', text):
        o, p = m.group(1), m.group(2)
        r, c = pos_to_rc(p)
        if 0 <= r < size and 0 <= c < size:
            if o in eh_obs:
                grid[r, c] = EH
            elif o in hvy_obs:
                grid[r, c] = HEAVY
            else:
                grid[r, c] = LIGHT

    # Robot positions
    r1_pos = re.search(r'rAt\s+r1\s+(p\d+)', text)
    r2_pos = re.search(r'rAt\s+r2\s+(p\d+)', text)

    r1_rc = r2_rc = None
    if r1_pos:
        r1_rc = pos_to_rc(r1_pos.group(1))
        grid[r1_rc] = R1
    if r2_pos:
        r2_rc = pos_to_rc(r2_pos.group(1))
        grid[r2_rc] = R2

    # Goal positions (from (:goal …) section)
    goal_section = text[text.find("(:goal"):]
    goals_r1 = re.findall(r'rAt\s+r1\s+(p\d+)', goal_section)
    goals_r2 = re.findall(r'rAt\s+r2\s+(p\d+)', goal_section)
    goal_rc = []
    for p in goals_r1 + goals_r2:
        rc = pos_to_rc(p)
        goal_rc.append(rc)

    return grid, r1_rc, r2_rc, goal_rc


# ── Grid drawing ──────────────────────────────────────────────────────────────

def draw_grid(ax, grid, size, title, goal_rc=None,
              greyed_cells=None, path_r1=None, path_r2=None,
              label_size=6.5, cross_cells=None, highlight_cells=None):
    """Draw one grid panel."""
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=4)

    greyed = set(greyed_cells) if greyed_cells else set()
    crossed = set(cross_cells) if cross_cells else set()
    highlighted = set(highlight_cells) if highlight_cells else set()

    for r in range(size):
        for c in range(size):
            val = int(grid[r, c])
            xy = (r, c)

            if xy in greyed and val not in (WALL, R1, R2, GOAL):
                fc = "#C8C8C8"
                alpha = 0.55
            else:
                fc = CELL_COLOR.get(val, CELL_COLOR[EMPTY])
                alpha = 1.0

            rect = mpatches.FancyBboxPatch(
                (c + 0.04, r + 0.04), 0.92, 0.92,
                boxstyle="round,pad=0.04",
                facecolor=fc, edgecolor="#999999",
                linewidth=0.3, alpha=alpha, zorder=1)
            ax.add_patch(rect)

            # Label
            if val in CELL_LABEL and xy not in greyed:
                lbl = CELL_LABEL[val]
                ax.text(c + 0.5, r + 0.5, lbl,
                        ha="center", va="center",
                        fontsize=label_size, fontweight="bold",
                        color="white", zorder=3)

            # Highlight border for EH lock panel
            if xy in highlighted and val == EH:
                border = mpatches.FancyBboxPatch(
                    (c + 0.02, r + 0.02), 0.96, 0.96,
                    boxstyle="round,pad=0.02",
                    facecolor="none", edgecolor="#FFD700",
                    linewidth=2.5, zorder=4)
                ax.add_patch(border)

            # Cross-out for greyed EH
            if xy in crossed and val == EH:
                ax.plot([c + 0.15, c + 0.85], [r + 0.15, r + 0.85],
                        color="#AA0000", linewidth=1.5, zorder=4)
                ax.plot([c + 0.85, c + 0.15], [r + 0.15, r + 0.85],
                        color="#AA0000", linewidth=1.5, zorder=4)

    # Goal markers
    if goal_rc:
        for (gr, gc) in goal_rc:
            ax.add_patch(mpatches.FancyBboxPatch(
                (gc + 0.04, gr + 0.04), 0.92, 0.92,
                boxstyle="round,pad=0.04",
                facecolor=CELL_COLOR[GOAL],
                edgecolor="white", linewidth=1.0, alpha=0.6, zorder=1))
            ax.text(gc + 0.5, gr + 0.5, "G",
                    ha="center", va="center",
                    fontsize=label_size, fontweight="bold",
                    color="white", zorder=3)

    # Paths
    def draw_path(path, color, label):
        if not path or len(path) < 2:
            return
        xs = [c + 0.5 for (r, c) in path]
        ys = [r + 0.5 for (r, c) in path]
        ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85,
                zorder=5, solid_capstyle="round")
        ax.scatter(xs[0], ys[0], c=color, s=40, zorder=6, edgecolors="white")
        ax.annotate("", xy=(xs[-1], ys[-1]),
                    xytext=(xs[-2], ys[-2]),
                    arrowprops=dict(arrowstyle="->", color=color,
                                   lw=1.5, mutation_scale=10),
                    zorder=6)

    if path_r1:
        draw_path(path_r1, "#1DB954", "R1")
    if path_r2:
        draw_path(path_r2, "#1A6B9A", "R2")


# ── Plan path tracing ─────────────────────────────────────────────────────────

def pos_name_to_rc(pos_str, size):
    """Convert 'p42:pos' or 'p42' → (row, col)."""
    m = re.match(r'p(\d+)', pos_str)
    if not m:
        return None
    k = int(m.group(1))
    return k // size, k % size


def trace_two_robot_paths(r1_rc, r2_rc, plan, size):
    """Trace paths for both robots from a cooperative plan.

    Action format: actionname(robot:type, [obstacle:type,] from_pos:pos, to_pos:pos [, ...])
    """
    DIR_DELTA = {
        "whenleft":  (0, -1),
        "whenright": (0,  1),
        "whenup":    (-1, 0),
        "whendown":  (1,  0),
    }

    p1 = list(r1_rc) if r1_rc else [0, 0]
    p2 = list(r2_rc) if r2_rc else [0, 0]
    path1 = [tuple(p1)]
    path2 = [tuple(p2)]

    for action in plan:
        astr_full = str(action)
        # Parse "actionname(arg0, arg1, ...)"
        m = re.match(r'(\w+)\((.+)\)', astr_full)
        if not m:
            continue
        aname = m.group(1).lower()
        args = [a.strip() for a in m.group(2).split(",")]
        if not args:
            continue

        # Determine which robot is acting
        robot_arg = args[0].split(":")[0].strip().lower()
        is_r1 = (robot_arg == "r1")
        cur_p = p1 if is_r1 else p2

        # Find direction
        delta = None
        for suffix, (dr, dc) in DIR_DELTA.items():
            if aname.endswith(suffix):
                delta = (dr, dc)
                break

        if delta is None:
            continue

        if aname.startswith("moveforward"):
            # moveforward*(robot, from_pos, to_pos)
            cur_p = [cur_p[0] + delta[0], cur_p[1] + delta[1]]
        elif aname.startswith("pushobstacle") or aname.startswith("carryobstacle"):
            # pushobstacle*(robot, obstacle, robot_from, obj_from, obj_to)  or similar
            # Robot advances one step in the push direction
            cur_p = [cur_p[0] + delta[0], cur_p[1] + delta[1]]
        elif aname.startswith("coopp") or aname.startswith("coopcarry"):
            # Cooperative: both robots advance in the same direction
            delta_r = delta
            p1 = [p1[0] + delta_r[0], p1[1] + delta_r[1]]
            p2 = [p2[0] + delta_r[0], p2[1] + delta_r[1]]
            path1.append(tuple(p1))
            path2.append(tuple(p2))
            continue

        if is_r1:
            p1 = cur_p
            path1.append(tuple(p1))
        else:
            p2 = cur_p
            path2.append(tuple(p2))

    return path1, path2


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",        type=int, default=10)
    parser.add_argument("--problem_idx", type=int, default=1)
    parser.add_argument("--timeout",     type=float, default=60.0)
    args = parser.parse_args()

    size = args.size
    prob_idx = args.problem_idx

    # ── Load environment ──────────────────────────────────────────────────────
    tag  = f"{size}x{size}"
    env  = pddlgym.make(f"PDDLEnvMazenamomulti{tag}Test-v0")
    env.fix_problem_index(prob_idx)
    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))

    pddl_path = env.problems[prob_idx].problem_fname
    grid, r1_rc, r2_rc, goal_rc = parse_problem(pddl_path, size)

    print(f"Problem: {os.path.basename(pddl_path)}")
    print(f"Grid size: {size}x{size}")
    print(f"R1={r1_rc}, R2={r2_rc}, Goals={goal_rc}")
    eh_cells = [(r, c) for r in range(size) for c in range(size) if grid[r,c] == EH]
    print(f"EH obstacles: {len(eh_cells)}")

    # ── Run CRANE to get a plan ───────────────────────────────────────────────
    cmpl_rules = os.path.join(REPO, "config/mazenamo_multi_complementary_rules_gemma3-12b.json")
    relx_rules = os.path.join(REPO, "config/mazenamo_multi_relaxation_rules_gemma3-12b.json")
    planner    = _create_planner("fd-lama-first")
    llm_rec    = LLMRecoveryGuidance(debug=False)
    guider     = NoSearchGuidance()
    guider.seed(0)
    guider.train(f"Mazenamomulti{tag}", timeout=30.0)

    crane = CRANEPlanner(
        is_strips_domain=True,
        base_planner=planner,
        search_guider=guider,
        seed=0,
        complementary_rules=cmpl_rules,
        relaxation_rules=relx_rules,
        llm_recovery=llm_rec,
        use_robot_pinning=True,
        use_extra_heavy_lock=True,
    )

    print("Running CRANE planner...")
    try:
        plan, vis_info = crane(env.domain, state, timeout=args.timeout)
        print(f"Plan found: {len(plan)} steps")
        path_r1, path_r2 = trace_two_robot_paths(r1_rc, r2_rc, plan, size)
    except (PlanningTimeout, PlanningFailure) as e:
        print(f"CRANE failed: {e}")
        plan = []
        path_r1, path_r2 = None, None

    # ── Build panels ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0))
    fig.subplots_adjust(wspace=0.12, left=0.01, right=0.99)

    # Panel (a): Full cooperative problem
    draw_grid(axes[0], grid, size,
              "(a) Full Cooperative Problem",
              goal_rc=goal_rc)

    # Panel (b): LLM-Flax failure — rule1 removes EH objects (crossed out)
    draw_grid(axes[1], grid, size,
              "(b) LLM-Flax: rule1 Removes EH",
              goal_rc=goal_rc,
              greyed_cells=eh_cells,
              cross_cells=eh_cells)

    # Panel (c): CRANE EH lock — EH objects retained (highlighted with border)
    grid_c = grid.copy()
    draw_grid(axes[2], grid_c, size,
              "(c) CRANE: EH Lock Retains EH",
              goal_rc=goal_rc,
              highlight_cells=eh_cells)

    # Panel (d): Final cooperative plan
    draw_grid(axes[3], grid, size,
              "(d) Cooperative Plan (R1/R2 paths)",
              goal_rc=goal_rc,
              path_r1=path_r1,
              path_r2=path_r2)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(color=CELL_COLOR[EH],    label="ExtraHeavy (EH)"),
        mpatches.Patch(color=CELL_COLOR[HEAVY],  label="Heavy (H)"),
        mpatches.Patch(color=CELL_COLOR[LIGHT],  label="Light (L)"),
        mpatches.Patch(color=CELL_COLOR[R1],     label="Robot 1 (R1)"),
        mpatches.Patch(color=CELL_COLOR[R2],     label="Robot 2 (R2)"),
        mpatches.Patch(color=CELL_COLOR[GOAL],   label="Goal (G)"),
        mpatches.Patch(color="#C8C8C8",          label="Removed by rule1"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=7,
               fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.05))

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    basename = f"crane_pipeline_{size}x{size}_{prob_idx}"
    for ext in ["pdf", "png"]:
        path = os.path.join(OUT_DIR, f"{basename}.{ext}")
        plt.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved {path}")
    plt.close()


if __name__ == "__main__":
    main()
