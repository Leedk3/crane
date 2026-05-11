"""
CRANE Planning Trace Visualization.

Creates two figures:
  (A) crane_trace_{size}x{size}_{idx}.pdf/png
      — 4-panel grid snapshots: initial / before-coop / during-coop / final
  (B) crane_coop_actions.pdf/png
      — Small-grid illustration: CoopPushTrain and CoopCarrySandwich before/after

Usage:
    cd /home/leedk/crane
    conda run -n flax python scripts/generate_crane_trace_figure.py \
        --size 10 --problem_idx 19

Output: paper/figures/crane_trace_*.{pdf,png}  and  paper/figures/crane_coop_actions.{pdf,png}
"""

import os, sys, re, argparse, copy
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pddlgym
from pddlgym.structs import LiteralConjunction
from planning import CRANEPlanner, PlanningTimeout, PlanningFailure
from guidance.llm_recovery_guidance import LLMRecoveryGuidance
from guidance import NoSearchGuidance
from my_utils.pddl_utils import _create_planner

REPO    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "paper", "figures")

# ── Cell types ──────────────────────────────────────────────────────────────
EMPTY=0; WALL=1; HEAVY=2; LIGHT=3; EH=4; R1=5; R2=6; GOAL=7; GOAL_R1=8; GOAL_R2=9

CELL_COLOR = {
    EMPTY:"#F5F5F5", WALL:"#1C1C1C",
    HEAVY:"#3A7EC5", LIGHT:"#E8A020", EH:"#8B2020",
    R1:"#1FAD5E",   R2:"#1A6B9A",
    GOAL:"#DD3B3B", GOAL_R1:"#DD3B3B", GOAL_R2:"#DD3B3B",
}
CELL_LABEL = {HEAVY:"H", LIGHT:"L", EH:"EH", R1:"R1", R2:"R2"}

DIR_DELTA = {
    "whenleft":(0,-1), "whenright":(0,1), "whenup":(-1,0), "whendown":(1,0),
}

# ── PDDL parser ──────────────────────────────────────────────────────────────
def pos_rc(p_str, size):
    k = int(re.match(r'p(\d+)', p_str).group(1))
    return k // size, k % size

def parse_problem(pddl_path, size):
    with open(pddl_path) as f:
        text = f.read()
    grid = np.zeros((size, size), dtype=int)

    accessible = set()
    for a, b in re.findall(r'upTo\s+(p\d+)\s+(p\d+)', text):
        accessible.add(a); accessible.add(b)
    for m2 in re.finditer(r'\bp(\d+)\b', text):
        p = f"p{m2.group(1)}"
        r, c = pos_rc(p, size)
        if 0 <= r < size and 0 <= c < size and p not in accessible:
            grid[r, c] = WALL

    eh_obs  = set(re.findall(r'isExtraHeavy\s+(o\d+)', text))
    hvy_obs = set(re.findall(r'isHeavy\s+(o\d+)', text))
    obs_pos, obs_type_val = {}, {}
    for m2 in re.finditer(r'oAt\s+(o\d+)\s+(p\d+)', text):
        o, p = m2.group(1), m2.group(2)
        r, c = pos_rc(p, size)
        t = EH if o in eh_obs else (HEAVY if o in hvy_obs else LIGHT)
        obs_pos[o] = (r, c)
        obs_type_val[o] = t
        grid[r, c] = t

    r1_m = re.search(r'rAt\s+r1\s+(p\d+)', text)
    r2_m = re.search(r'rAt\s+r2\s+(p\d+)', text)
    r1_rc = pos_rc(r1_m.group(1), size) if r1_m else (0, 0)
    r2_rc = pos_rc(r2_m.group(1), size) if r2_m else (0, 0)
    grid[r1_rc] = R1
    grid[r2_rc] = R2

    goal_text = text[text.find("(:goal"):]
    goal_rcs = [pos_rc(p, size) for p in re.findall(r'rAt\s+r\d\s+(p\d+)', goal_text)]

    return grid, list(r1_rc), list(r2_rc), goal_rcs, obs_pos, obs_type_val


# ── Simulator ─────────────────────────────────────────────────────────────────
def build_grid(size, wall_grid, obs_pos, obs_type_val, r1, r2):
    g = np.zeros((size, size), dtype=int)
    for r in range(size):
        for c in range(size):
            if wall_grid[r, c] == WALL:
                g[r, c] = WALL
    for o, (or_, oc) in obs_pos.items():
        g[or_, oc] = obs_type_val[o]
    g[tuple(r1)] = R1
    g[tuple(r2)] = R2
    return g

def simulate_and_snapshot(wall_grid, r1_init, r2_init, obs_pos_init, obs_type_val,
                           plan, size):
    """Simulate plan, return list of (grid, r1, r2, step, label, is_coop, coop_type)."""
    r1 = list(r1_init)
    r2 = list(r2_init)
    obs_pos = {k: list(v) for k, v in obs_pos_init.items()}

    def snap(step, label, is_coop=False, coop_type=""):
        return (build_grid(size, wall_grid, {k: tuple(v) for k, v in obs_pos.items()},
                           obs_type_val, r1, r2),
                list(r1), list(r2), step, label, is_coop, coop_type)

    snaps = [snap(0, "Initial state\n(step 0)")]

    for i, action in enumerate(plan):
        astr = str(action)
        m = re.match(r'(\w+)\((.+)\)', astr)
        if not m: continue
        aname = m.group(1).lower()
        args  = [a.strip().split(":")[0] for a in m.group(2).split(",")]
        delta = next((d for suf, d in DIR_DELTA.items() if aname.endswith(suf)), None)
        if delta is None: continue

        robot = args[0]
        is_r1 = (robot == "r1")

        if aname.startswith("moveforward") or aname.startswith("turn"):
            if aname.startswith("moveforward"):
                if is_r1: r1[0]+=delta[0]; r1[1]+=delta[1]
                else:      r2[0]+=delta[0]; r2[1]+=delta[1]

        elif aname.startswith("pushobstacle") or aname.startswith("carryobstacle"):
            obs_name = args[1]
            if is_r1: r1[0]+=delta[0]; r1[1]+=delta[1]
            else:      r2[0]+=delta[0]; r2[1]+=delta[1]
            if obs_name in obs_pos:
                obs_pos[obs_name][0] += delta[0]
                obs_pos[obs_name][1] += delta[1]

        elif aname.startswith("coopp"):
            # CoopPushTrainWhen{dir}(?r1 ?r2 ?o ?p_r2 ?p_r1 ?p_box ?p_dest)
            # Both robots and box advance one step in delta direction
            obs_name = args[2]
            pre_state = snap(i, f"Before coop push\n(step {i})")
            # Apply movement
            r1[0]+=delta[0]; r1[1]+=delta[1]
            r2[0]+=delta[0]; r2[1]+=delta[1]
            if obs_name in obs_pos:
                obs_pos[obs_name][0] += delta[0]
                obs_pos[obs_name][1] += delta[1]
            post_state = snap(i+1, f"CoopPushTrain\n(step {i}→{i+1})", True, "train")
            snaps.append(pre_state)
            snaps.append(post_state)
            continue

        elif aname.startswith("coopcarry"):
            # CoopCarrySandwichWhen{dir}(?r1_front ?r2_back ?o ?p_dest ?p_r1 ?p_box ?p_r2)
            # Front robot moves to dest; back robot moves to box; box moves to r1_front's old pos
            # All effectively move one step in delta direction
            obs_name = args[2]
            pre_state = snap(i, f"Before sandwich\n(step {i})")
            r1[0]+=delta[0]; r1[1]+=delta[1]
            r2[0]+=delta[0]; r2[1]+=delta[1]
            if obs_name in obs_pos:
                obs_pos[obs_name][0] += delta[0]
                obs_pos[obs_name][1] += delta[1]
            post_state = snap(i+1, f"CoopCarrySandwich\n(step {i}→{i+1})", True, "sandwich")
            snaps.append(pre_state)
            snaps.append(post_state)
            continue

    snaps.append(snap(len(plan), f"Final state\n(step {len(plan)})"))
    return snaps


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_panel(ax, grid, size, title, goal_rcs=None, is_coop=False,
               coop_type="", r1_pos=None, r2_pos=None, label_size=7.5,
               is_final=False):
    ax.set_xlim(0, size); ax.set_ylim(size, 0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Per-panel subtitle (no figure-level suptitle)
    if title:
        ax.set_title(title, fontsize=9, fontweight="bold", pad=4, linespacing=1.3)

    goal_set = set(tuple(g) for g in (goal_rcs or []))
    g_fontsize = max(label_size, label_size + 1)  # "G" slightly larger than cell labels

    # Step 1: draw goal backgrounds first (behind everything)
    for (gr, gc) in goal_set:
        ax.add_patch(mpatches.FancyBboxPatch(
            (gc+0.05, gr+0.05), 0.90, 0.90,
            boxstyle="round,pad=0.04",
            facecolor=CELL_COLOR[GOAL], edgecolor="#fff",
            linewidth=1.0, alpha=0.35, zorder=1))
        # "G" centered in the goal cell — visible beneath robot text
        ax.text(gc+0.5, gr+0.5, "G", ha="center", va="center",
                fontsize=g_fontsize, fontweight="bold",
                color="#CC0000", alpha=0.55, zorder=3)

    # Step 2: draw all cells
    for r in range(size):
        for c in range(size):
            val = int(grid[r, c])
            if val == EMPTY and (r, c) in goal_set:
                continue  # goal background already drawn
            fc = CELL_COLOR.get(val, CELL_COLOR[EMPTY])
            edgecolor = "#888"
            lw = 0.4
            if val in (R1, R2) and (r, c) in goal_set and is_final:
                edgecolor = "#FFD700"; lw = 2.5
            ax.add_patch(mpatches.FancyBboxPatch(
                (c+0.05, r+0.05), 0.90, 0.90,
                boxstyle="round,pad=0.04",
                facecolor=fc, edgecolor=edgecolor,
                linewidth=lw, zorder=2))
            if val in CELL_LABEL:
                ax.text(c+0.5, r+0.5, CELL_LABEL[val],
                        ha="center", va="center", fontsize=label_size,
                        fontweight="bold", color="white", zorder=4)
            # ✓ badge when robot reaches goal in final panel
            if val in (R1, R2) and (r, c) in goal_set and is_final:
                ax.text(c+0.5, r+0.72, "✓",
                        ha="center", va="center",
                        fontsize=max(label_size + 4, 12),
                        fontweight="bold", color="#FFD700",
                        path_effects=[
                            matplotlib.patheffects.withStroke(
                                linewidth=2, foreground="#8B6000")],
                        zorder=6)

    # Coop border on EH cells
    if is_coop:
        for r in range(size):
            for c in range(size):
                if int(grid[r, c]) == EH:
                    ax.add_patch(mpatches.FancyBboxPatch(
                        (c+0.02, r+0.02), 0.96, 0.96,
                        boxstyle="round,pad=0.02",
                        facecolor="none", edgecolor="#FFD700",
                        linewidth=3.0, zorder=4))

    # Coop badge
    if is_coop:
        badge_color = "#E05000" if coop_type == "train" else "#6A0080"
        badge_text  = "Train" if coop_type == "train" else "Sandwich"
        ax.text(size-0.1, size-0.1, badge_text,
                ha="right", va="bottom", fontsize=7, fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=badge_color,
                          edgecolor="none", alpha=0.9),
                zorder=10)


def draw_coop_illustration_panel(ax, formation, size=7, title="", goal_rc=None):
    """Draw a small grid showing a specific formation."""
    grid = np.zeros((size, size), dtype=int)
    grid[0,:]=WALL; grid[-1,:]=WALL; grid[:,0]=WALL; grid[:,-1]=WALL

    for (r, c, ct) in formation:
        grid[r, c] = ct

    draw_panel(ax, grid, size, title, goal_rcs=[goal_rc] if goal_rc else None,
               label_size=11)


# ── Cooperative action illustration ──────────────────────────────────────────
def make_coop_illustration():
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.8))
    fig.subplots_adjust(hspace=0.08, wspace=0.08, left=0.10,
                        right=0.99, top=0.97, bottom=0.10)
    sz = 7  # 7×7 grid — interior cells 1-5, walls at 0 and 6

    # Row 0: CoopPushTrain (push RIGHT)
    # Formation: R2(3,2) → R1(3,3) → EH(3,4); after push: R2(3,3),R1(3,4),EH(3,5)
    # Goal placed at (5,4) — clearly not in the push axis, EH never lands there
    draw_coop_illustration_panel(
        axes[0,0],
        [(3,2,R2),(3,3,R1),(3,4,EH)], sz,
        "(a) CoopPushTrain — Before\n(R2→R1→EH, pushing →)",
        goal_rc=(5,4))
    # Single large arrow below the formation, pointing right
    axes[0,0].annotate("", xy=(4.8, 4.2), xytext=(2.2, 4.2),
        arrowprops=dict(arrowstyle="-|>", color="#E05000", lw=3.0, mutation_scale=22), zorder=8)

    # After: R2(3,3), R1(3,4), EH(3,5) — EH pushed right, goal (5,4) unobstructed
    draw_coop_illustration_panel(
        axes[0,1],
        [(3,3,R2),(3,4,R1),(3,5,EH)], sz,
        "(b) CoopPushTrain — After\n(EH pushed right, corridor cleared)",
        goal_rc=(5,4))

    # Row 1: CoopCarrySandwich (move UP = row decreases)
    # Formation: R1(front, row 3) | EH(row 4) | R2(back, row 5); all move up by 1
    # Goal placed at (2,5) — not in the carry axis, EH never lands there
    draw_coop_illustration_panel(
        axes[1,0],
        [(3,3,R1),(4,3,EH),(5,3,R2)], sz,
        "(c) CoopCarrySandwich — Before\n(R1|EH|R2 sandwich, moving ↑)",
        goal_rc=(2,5))
    # Single large arrow to the left of the formation, pointing up
    axes[1,0].annotate("", xy=(2.2, 2.8), xytext=(2.2, 5.8),
        arrowprops=dict(arrowstyle="-|>", color="#6A0080", lw=3.0, mutation_scale=22), zorder=8)

    # After: R1(2,3), EH(3,3), R2(4,3) — all shifted up by 1
    draw_coop_illustration_panel(
        axes[1,1],
        [(2,3,R1),(3,3,EH),(4,3,R2)], sz,
        "(d) CoopCarrySandwich — After\n(EH carried up, corridor cleared)",
        goal_rc=(2,5))

    # Row labels (rotated, left side)
    for row_ax, lbl in [(axes[0,0], "CoopPushTrain"), (axes[1,0], "CoopCarrySandwich")]:
        row_ax.set_ylabel(lbl, fontsize=11, fontweight="bold", rotation=90, labelpad=6)

    legend_patches = [
        mpatches.Patch(color=CELL_COLOR[EH],   label="ExtraHeavy (EH)"),
        mpatches.Patch(color=CELL_COLOR[R1],    label="Robot 1 (R1)"),
        mpatches.Patch(color=CELL_COLOR[R2],    label="Robot 2 (R2)"),
        mpatches.Patch(color=CELL_COLOR[WALL],  label="Wall"),
        mpatches.Patch(color=CELL_COLOR[GOAL],  label="Goal (G)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))

    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ["pdf", "png"]:
        p = os.path.join(OUT_DIR, f"crane_coop_actions.{ext}")
        plt.savefig(p, bbox_inches="tight", dpi=150)
        print(f"Saved {p}")
    plt.close()


# ── Main trace figure ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size",        type=int,   default=12)
    parser.add_argument("--problem_idx", type=int,   default=0)
    parser.add_argument("--timeout",     type=float, default=60.0)
    parser.add_argument("--coop_only",   action="store_true")
    args = parser.parse_args()

    print("Generating cooperative action illustration...")
    make_coop_illustration()
    if args.coop_only:
        return

    size = args.size
    tag  = f"{size}x{size}"
    env  = pddlgym.make(f"PDDLEnvMazenamomulti{tag}Test-v0")
    env.fix_problem_index(args.problem_idx)
    state, _ = env.reset()
    if type(state.goal).__name__ == "Literal":
        state = state.with_goal(LiteralConjunction([state.goal]))

    pddl_path = env.problems[args.problem_idx].problem_fname
    grid, r1_rc, r2_rc, goal_rcs, obs_pos_init, obs_type_val = \
        parse_problem(pddl_path, size)

    # Wall mask
    wall_grid = np.zeros((size, size), dtype=int)
    for r in range(size):
        for c in range(size):
            if grid[r, c] == WALL:
                wall_grid[r, c] = WALL

    cmpl = os.path.join(REPO, "config/mazenamo_multi_complementary_rules_gemma3-12b.json")
    relx = os.path.join(REPO, "config/mazenamo_multi_relaxation_rules_gemma3-12b.json")
    planner = _create_planner("fd-lama-first")
    llm_rec = LLMRecoveryGuidance(debug=False)
    guider  = NoSearchGuidance(); guider.seed(0)
    guider.train(f"Mazenamomulti{tag}", timeout=10.0)

    crane = CRANEPlanner(
        is_strips_domain=True, base_planner=planner,
        search_guider=guider, seed=0,
        complementary_rules=cmpl, relaxation_rules=relx,
        llm_recovery=llm_rec,
        use_robot_pinning=True, use_extra_heavy_lock=True)

    print(f"Running CRANE on problem {args.problem_idx} ({size}×{size})...")
    try:
        plan, _ = crane(env.domain, state, timeout=args.timeout)
        print(f"Plan: {len(plan)} steps")
    except (PlanningTimeout, PlanningFailure) as e:
        print(f"CRANE failed: {e}"); return

    coop_acts = [(i, str(a)) for i, a in enumerate(plan) if "coop" in str(a).lower()]
    print(f"Cooperative actions: {len(coop_acts)}")
    for i, ca in coop_acts:
        print(f"  step {i}: {ca[:80]}")

    # Simulate
    snaps = simulate_and_snapshot(wall_grid, r1_rc, r2_rc, obs_pos_init,
                                  obs_type_val, plan, size)

    # Select: initial, before-first-coop, after-first-coop, final
    # snaps contains (grid, r1, r2, step, label, is_coop, coop_type)
    coop_snap_idxs = [i for i, s in enumerate(snaps) if s[5]]  # s[5]=is_coop

    if coop_snap_idxs:
        # Pick: initial, pre-coop (just before first coop snap), first coop, final
        ci = coop_snap_idxs[0]
        pre_ci = max(0, ci - 1)
        selected = [snaps[0], snaps[pre_ci], snaps[ci], snaps[-1]]
        # Deduplicate consecutive identical indices
        seen_steps = []; final_snaps = []
        for s in selected:
            if s[3] not in seen_steps:
                seen_steps.append(s[3]); final_snaps.append(s)
    else:
        # No coop: early, mid, late
        n = min(3, len(snaps))
        step = max(1, (len(snaps)-1) // (n-1))
        idxs = list(dict.fromkeys([0] + [i*step for i in range(1, n)] + [len(snaps)-1]))
        final_snaps = [snaps[i] for i in idxs if i < len(snaps)]

    n_panels = len(final_snaps)
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]

    fig, axes = plt.subplots(1, n_panels, figsize=(3.8*n_panels, 4.2))
    if n_panels == 1: axes = [axes]
    fig.subplots_adjust(wspace=0.03, left=0.01, right=0.99, top=0.97, bottom=0.10)

    for pi, (g, r1_, r2_, step, lbl, is_coop, coop_type) in enumerate(final_snaps):
        ax = axes[pi]
        title = f"{panel_labels[pi]} {lbl}"
        draw_panel(ax, g, size, title, goal_rcs=goal_rcs,
                   is_coop=is_coop, coop_type=coop_type,
                   r1_pos=r1_, r2_pos=r2_,
                   is_final=(pi == n_panels - 1))

    legend_patches = [
        mpatches.Patch(color=CELL_COLOR[EH],   label="ExtraHeavy (EH)"),
        mpatches.Patch(color=CELL_COLOR[HEAVY], label="Heavy (H)"),
        mpatches.Patch(color=CELL_COLOR[LIGHT], label="Light (L)"),
        mpatches.Patch(color=CELL_COLOR[R1],    label="Robot 1"),
        mpatches.Patch(color=CELL_COLOR[R2],    label="Robot 2"),
        mpatches.Patch(color=CELL_COLOR[GOAL],  label="Goal"),
        mpatches.Patch(facecolor="none", edgecolor="#FFD700", linewidth=2,
                       label="Active EH (coop)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=7,
               fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.0))

    os.makedirs(OUT_DIR, exist_ok=True)
    base = f"crane_trace_{size}x{size}_{args.problem_idx}"
    for ext in ["pdf", "png"]:
        p = os.path.join(OUT_DIR, f"{base}.{ext}")
        plt.savefig(p, bbox_inches="tight", dpi=150)
        print(f"Saved {p}")
    plt.close()


if __name__ == "__main__":
    main()
