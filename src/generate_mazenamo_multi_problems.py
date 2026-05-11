"""
Generate cooperative multi-agent MazeNamo PDDL problems.

Each accepted problem satisfies two conditions:
  1. COOPERATIVE SOLVABLE  — two robots together find a plan within coop_timeout.
  2. SINGLE-ROBOT UNSOLVABLE — neither robot alone can solve it (within single_timeout),
     because ExtraHeavyBox obstacles are treated as immovable for single-robot tests.

Output layout (mirrors the single-agent convention):
  pddlgym/pddl/mazenamo_multi/          ← training problems  (1 - test_ratio)
  pddlgym/pddl/mazenamo_multi_test/     ← test problems      (test_ratio)
  mazenamo_multi_problems/map/           ← pickled grid dicts
  mazenamo_multi_problems/solution/      ← plan text files

Grid value constants (numpy int array):
    0 EMPTY, 1 WALL, 2 HEAVY, 3 LIGHT,
    4 ROBOT1, 5 GOAL1, 6 EXTRA_HEAVY, 7 ROBOT2, 8 GOAL2

Adjacency convention (matches single-agent generator):
    upTo(A, B)    A is reached by moving UP from B    (A is one row ABOVE B)
    downTo(A, B)  A is reached by moving DOWN from B  (A is one row BELOW B)
    leftTo(A, B)  A is reached by moving LEFT from B  (A is one col LEFT of B)
    rightTo(A, B) A is reached by moving RIGHT from B (A is one col RIGHT of B)

Row increases downward on screen (row 0 = top, row n = bottom).
Moving UP = decreasing row.  Moving DOWN = increasing row.
pos_idx = row * size + col.
"""

import os
import re
import sys
import time
import random
import pickle
import subprocess
import argparse
import numpy as np

# ── repo root on sys.path so we can import planning ──────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from planning.fd import FD

# ── Grid constants ────────────────────────────────────────────────────────────

EMPTY       = 0
WALL        = 1
HEAVY       = 2
LIGHT       = 3
ROBOT1      = 4
GOAL1       = 5
EXTRA_HEAVY = 6
ROBOT2      = 7
GOAL2       = 8

DIRECTIONS = ['dirIsRight', 'dirIsDown', 'dirIsLeft', 'dirIsUp']

# ── Paths ─────────────────────────────────────────────────────────────────────

_PDDL_DIR         = os.path.join(_ROOT, "pddlgym", "pddl")
_MULTI_DOMAIN     = os.path.join(_ROOT, "pddl_files", "domains", "mazenamo_multi.pddl")
_SINGLE_DOMAIN    = os.path.join(_ROOT, "pddl_files", "domains", "mazenamo.pddl")
_MAP_DIR          = os.path.join(_ROOT, "mazenamo_multi_problems", "map")
_SOL_DIR          = os.path.join(_ROOT, "mazenamo_multi_problems", "solution")


# ── Grid generation ───────────────────────────────────────────────────────────

def generate_random_multi_map(size: int, extra_heavy_prob: float = 0.08):
    """Random grid with walls, boxes, two robots, and two goals."""
    grid = np.zeros((size, size), dtype=int)
    grid[0, :]  = WALL
    grid[-1, :] = WALL
    grid[:, 0]  = WALL
    grid[:, -1] = WALL

    for i in range(1, size - 1):
        for j in range(1, size - 1):
            r = random.random()
            if r < 0.18:
                grid[i, j] = WALL
            elif r < 0.28:
                grid[i, j] = HEAVY
            elif r < 0.36:
                grid[i, j] = LIGHT
            elif r < 0.36 + extra_heavy_prob:
                grid[i, j] = EXTRA_HEAVY

    def place_on_empty(value):
        empties = list(zip(*np.where(grid == EMPTY)))
        if not empties:
            raise ValueError("No empty cells")
        pos = random.choice(empties)
        grid[pos] = value
        return pos

    r1_pos = place_on_empty(ROBOT1)
    r1_dir = random.choice(DIRECTIONS)
    r2_pos = place_on_empty(ROBOT2)
    r2_dir = random.choice(DIRECTIONS)
    place_on_empty(GOAL1)
    place_on_empty(GOAL2)

    return grid, r1_pos, r1_dir, r2_pos, r2_dir


# ── PDDL generation ───────────────────────────────────────────────────────────

def _adjacency(i, j, size):
    """Return adjacency predicates for cell (i, j) in a size×size grid.

    Convention (row 0 = top, increasing row = downward):
        upTo(pos_ij, pos_{i+1,j})   — from row i+1 moving UP → row i
        downTo(pos_ij, pos_{i-1,j}) — from row i-1 moving DOWN → row i
        leftTo(pos_ij, pos_{i,j+1}) — from col j+1 moving LEFT → col j
        rightTo(pos_ij, pos_{i,j-1})— from col j-1 moving RIGHT → col j
    """
    w = size
    pos = i * w + j
    facts = []
    if i < size - 1:
        facts.append(f"(upTo p{pos} p{pos + w})")
    if i > 0:
        facts.append(f"(downTo p{pos} p{pos - w})")
    if j < size - 1:
        facts.append(f"(leftTo p{pos} p{pos + 1})")
    if j > 0:
        facts.append(f"(rightTo p{pos} p{pos - 1})")
    return facts


def grid_to_pddl_multi(size, grid, r1_pos, r1_dir, r2_pos, r2_dir, pddl_path=None):
    """
    Build a two-robot PDDL problem from the numpy grid.

    posEmpty semantics: a position is posEmpty iff no robot AND no obstacle is there.
    Robot start positions are NOT posEmpty.
    Goal positions ARE posEmpty initially (goal marker, robot steps onto it).
    Wall positions are NOT posEmpty and have no obstacle object in PDDL.
    """
    w = h = size
    objects    = ["r1 r2 - robot"]
    init_state = [
        f"(rAt r1 p{r1_pos[0] * h + r1_pos[1]})",
        f"(rAt r2 p{r2_pos[0] * h + r2_pos[1]})",
        "(handempty r1)",
        "(handempty r2)",
        f"({r1_dir} r1)",
        f"({r2_dir} r2)",
    ]
    goal = []
    robot_cells = {(int(r1_pos[0]), int(r1_pos[1])),
                   (int(r2_pos[0]), int(r2_pos[1]))}
    obj_idx = 1

    for i in range(h):
        for j in range(w):
            pos_idx = i * h + j
            v       = int(grid[i, j])

            objects.append(f"p{pos_idx} - pos")

            if v == WALL:
                pass  # wall: not posEmpty, no obstacle object needed

            elif v == HEAVY:
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isHeavy o{obj_idx})",
                    f"(isMoveable o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == LIGHT:
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isLight o{obj_idx})",
                    f"(isMoveable o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == EXTRA_HEAVY:
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isExtraHeavy o{obj_idx})",
                    f"(isMoveable o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == GOAL1:
                goal.append(f"(rAt r1 p{pos_idx})")
                init_state.append(f"(posEmpty p{pos_idx})")

            elif v == GOAL2:
                goal.append(f"(rAt r2 p{pos_idx})")
                init_state.append(f"(posEmpty p{pos_idx})")

            elif v == ROBOT1 or v == ROBOT2:
                pass  # robot present → not posEmpty

            else:  # EMPTY
                if (i, j) not in robot_cells:
                    init_state.append(f"(posEmpty p{pos_idx})")

            # Adjacency for every non-wall cell (links to wall pos are included;
            # walls are unreachable because they lack posEmpty).
            if v != WALL:
                init_state.extend(_adjacency(i, j, size))

    pddl = (
        "(define (problem mazenamo_multi_problem)\n"
        "    (:domain mazenamo_multi)\n"
        "    (:objects\n\t\t{}\n    )\n"
        "    (:init\n\t\t{}\n    )\n"
        "    (:goal (and\n\t\t{}\n    ))\n"
        ")"
    ).format(
        "\n\t\t".join(objects),
        "\n\t\t".join(init_state),
        "\n\t\t".join(goal),
    )

    if pddl_path:
        os.makedirs(os.path.dirname(pddl_path), exist_ok=True)
        with open(pddl_path, "w") as f:
            f.write(pddl)

    return pddl


def grid_to_pddl_single(size, grid, robot_pos, robot_dir, robot_id: str,
                         pddl_path=None):
    """
    Single-robot problem for solo-solvability verification.

    ExtraHeavyBox obstacles are kept but WITHOUT isMoveable → immovable,
    so the single robot cannot push them, faithfully modelling solo incapability.
    The other robot's start position is treated as empty.
    """
    w = h = size
    robot_cell = (int(robot_pos[0]), int(robot_pos[1]))

    # Determine which goal belongs to this robot
    target_goal_value = GOAL1 if robot_id == "r1" else GOAL2

    objects    = ["r - robot"]
    init_state = [
        f"(rAt r p{robot_pos[0] * h + robot_pos[1]})",
        "(handempty r)",
        f"({robot_dir} r)",
    ]
    goal = []
    obj_idx = 1
    has_goal = False

    for i in range(h):
        for j in range(w):
            pos_idx = i * h + j
            v       = int(grid[i, j])

            objects.append(f"p{pos_idx} - pos")

            if v == WALL:
                pass

            elif v == HEAVY:
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isHeavy o{obj_idx})",
                    f"(isMoveable o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == LIGHT:
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isLight o{obj_idx})",
                    f"(isMoveable o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == EXTRA_HEAVY:
                # isMoveable intentionally omitted → single robot cannot push
                objects.append(f"o{obj_idx} - obstacle")
                init_state += [
                    f"(oAt o{obj_idx} p{pos_idx})",
                    f"(isExtraHeavy o{obj_idx})",
                    f"(onGround o{obj_idx})",
                    f"(clear o{obj_idx})",
                ]
                obj_idx += 1

            elif v == target_goal_value:
                goal.append(f"(rAt r p{pos_idx})")
                init_state.append(f"(posEmpty p{pos_idx})")
                has_goal = True

            elif v in (GOAL1, GOAL2):
                # Other robot's goal — just an empty cell for this robot
                init_state.append(f"(posEmpty p{pos_idx})")

            elif v == ROBOT1 or v == ROBOT2:
                # This robot's cell: not posEmpty
                if (i, j) == robot_cell:
                    pass  # robot here → not posEmpty
                else:
                    # Other robot's start cell: treat as empty for solo test
                    init_state.append(f"(posEmpty p{pos_idx})")

            else:  # EMPTY
                if (i, j) != robot_cell:
                    init_state.append(f"(posEmpty p{pos_idx})")

            if v != WALL:
                init_state.extend(_adjacency(i, j, size))

    if not has_goal:
        return None

    pddl = (
        "(define (problem mazenamo_single_problem)\n"
        "    (:domain mazenamo)\n"
        "    (:objects\n\t\t{}\n    )\n"
        "    (:init\n\t\t{}\n    )\n"
        "    (:goal (and\n\t\t{}\n    ))\n"
        ")"
    ).format(
        "\n\t\t".join(objects),
        "\n\t\t".join(init_state),
        "\n\t\t".join(goal),
    )

    if pddl_path:
        os.makedirs(os.path.dirname(pddl_path), exist_ok=True)
        with open(pddl_path, "w") as f:
            f.write(pddl)

    return pddl


# ── FD wrapper ────────────────────────────────────────────────────────────────

def _run_fd(domain_path, problem_path, timeout, planner):
    """Run FD on a raw domain+problem file pair.  Returns (solved, elapsed, plan)."""
    cmd = planner._get_cmd_str(domain_path, problem_path, timeout=timeout)
    start   = time.time()
    output  = subprocess.getoutput(cmd)
    elapsed = time.time() - start
    planner._cleanup()
    solved = "Solution found!" in output
    plan   = re.findall(r"(.+) \(\d+?\)", output.lower()) if solved else []
    return solved, elapsed, plan


# ── Main generation loop ───────────────────────────────────────────────────────

def _setup_symlinks(size: int):
    """Point the canonical mazenamo_multi[_test] dirs to the size-specific ones."""
    canonical_train = os.path.join(_PDDL_DIR, "mazenamo_multi")
    canonical_test  = os.path.join(_PDDL_DIR, "mazenamo_multi_test")
    target_train    = os.path.join(_PDDL_DIR, f"mazenamo_multi_{size}x{size}")
    target_test     = os.path.join(_PDDL_DIR, f"mazenamo_multi_{size}x{size}_test")

    for link, target in [(canonical_train, target_train),
                         (canonical_test,  target_test)]:
        if os.path.islink(link):
            os.unlink(link)
        elif os.path.isdir(link):
            # If it's a real dir (first run), leave it — only replace with symlink
            pass
        if not os.path.exists(link):
            os.symlink(target, link)
            print(f"  Symlink: {link} → {target}")


def generate_multi_problems(
    size: int,
    max_problems: int,
    coop_timeout: float   = 60.0,
    single_timeout: float = 30.0,
    extra_heavy_prob: float = 0.10,
    min_extra_heavy: int  = 2,
    min_plan_length: int  = None,
    test_ratio: float     = 0.2,
    name_suffix: str      = "",
):
    """
    Generate cooperative problems and save PDDL + pickle files.

    Acceptance criteria:
      - Grid contains at least min_extra_heavy ExtraHeavyBox cells
      - Two-robot plan found within coop_timeout
      - Plan length ≥ min_plan_length
      - Single robot r1 CANNOT find a plan within single_timeout
      - Single robot r2 CANNOT find a plan within single_timeout
    """
    if min_plan_length is None:
        min_plan_length = max(10, int(0.08 * size ** 2))

    # Size-specific output dirs
    size_tag = f"{size}x{size}{name_suffix}"
    train_pddl_dir = os.path.join(_PDDL_DIR, f"mazenamo_multi_{size_tag}")
    test_pddl_dir  = os.path.join(_PDDL_DIR, f"mazenamo_multi_{size_tag}_test")
    map_dir = os.path.join(_ROOT, f"mazenamo_multi_problems_{size_tag}", "map")
    sol_dir = os.path.join(_ROOT, f"mazenamo_multi_problems_{size_tag}", "solution")
    for d in (train_pddl_dir, test_pddl_dir, map_dir, sol_dir):
        os.makedirs(d, exist_ok=True)

    # Determine split point
    n_test  = max(1, int(max_problems * test_ratio))
    n_train = max_problems - n_test

    print(f"Generating {max_problems} cooperative problems "
          f"({n_train} train / {n_test} test) — grid {size}×{size}")
    print(f"  coop_timeout={coop_timeout}s  single_timeout={single_timeout}s")
    print(f"  extra_heavy_prob={extra_heavy_prob}  min_extra_heavy={min_extra_heavy}")
    print(f"  min_plan_length={min_plan_length}\n")

    # Instantiate planners once
    print("Instantiating FD planners...")
    coop_planner   = FD(alias_flag="--alias lama-first")
    single_planner = FD(alias_flag="--alias lama-first")

    tmp_multi  = os.path.join(_ROOT, "tmp_multi_problem.pddl")
    tmp_single = os.path.join(_ROOT, "tmp_single_problem.pddl")

    found = 0
    train_idx = 0
    test_idx  = 0
    attempts  = 0

    while found < max_problems:
        attempts += 1

        try:
            grid, r1_pos, r1_dir, r2_pos, r2_dir = generate_random_multi_map(
                size, extra_heavy_prob
            )
        except ValueError:
            continue

        # ── ExtraHeavy minimum check ──────────────────────────────────────────
        n_extra = int((grid == EXTRA_HEAVY).sum())
        if n_extra < min_extra_heavy:
            continue
        has_extra = n_extra > 0

        # ── Two-robot plan ────────────────────────────────────────────────────
        grid_to_pddl_multi(size, grid, r1_pos, r1_dir, r2_pos, r2_dir, tmp_multi)
        coop_solved, coop_time, plan = _run_fd(
            _MULTI_DOMAIN, tmp_multi, coop_timeout, coop_planner
        )
        if not coop_solved:
            _rm(tmp_multi, tmp_single)
            continue
        if len(plan) < min_plan_length:
            _rm(tmp_multi, tmp_single)
            continue

        # ── Single robot r1 blocked? ──────────────────────────────────────────
        pddl_r1 = grid_to_pddl_single(
            size, grid, r1_pos, r1_dir, "r1", tmp_single
        )
        r1_blocked = True
        if pddl_r1 is not None:
            r1_solved, _, _ = _run_fd(
                _SINGLE_DOMAIN, tmp_single, single_timeout, single_planner
            )
            r1_blocked = not r1_solved

        if not r1_blocked:
            _rm(tmp_multi, tmp_single)
            continue

        # ── Single robot r2 blocked? ──────────────────────────────────────────
        pddl_r2 = grid_to_pddl_single(
            size, grid, r2_pos, r2_dir, "r2", tmp_single
        )
        r2_blocked = True
        if pddl_r2 is not None:
            r2_solved, _, _ = _run_fd(
                _SINGLE_DOMAIN, tmp_single, single_timeout, single_planner
            )
            r2_blocked = not r2_solved

        if not r2_blocked:
            _rm(tmp_multi, tmp_single)
            continue

        # ── Accept ────────────────────────────────────────────────────────────
        is_test   = found < n_test
        split_dir = test_pddl_dir if is_test else train_pddl_dir
        split_idx = test_idx if is_test else train_idx

        pddl_fname = f"multi_problem_{split_idx}.pddl"
        pddl_out   = os.path.join(split_dir, pddl_fname)
        map_out    = os.path.join(map_dir, f"multi_map_{found}.pkl")
        sol_out    = os.path.join(sol_dir, f"multi_solution_{found}.txt")

        grid_to_pddl_multi(size, grid, r1_pos, r1_dir, r2_pos, r2_dir, pddl_out)

        problem_data = {
            "grid":        grid,
            "r1_pos":      r1_pos, "r1_dir": r1_dir,
            "r2_pos":      r2_pos, "r2_dir": r2_dir,
            "plan_length": len(plan),
            "coop_time":   coop_time,
            "n_extra_heavy": n_extra,
            "split":       "test" if is_test else "train",
        }
        with open(map_out, "wb") as f:
            pickle.dump(problem_data, f)
        with open(sol_out, "w") as f:
            f.write("\n".join(plan) + "\n")

        tag = "TEST" if is_test else "TRAIN"
        print(
            f"  [{tag} #{split_idx}] len={len(plan)}  coop={coop_time:.1f}s"
            f"  extra_heavy={n_extra}  attempts={attempts}"
        )

        found += 1
        if is_test:
            test_idx += 1
        else:
            train_idx += 1
        _rm(tmp_multi, tmp_single)

    _rm(tmp_multi, tmp_single)
    rate = 100 * found / max(attempts, 1)
    print(f"\nDone: {found} problems ({n_train} train / {n_test} test) "
          f"in {attempts} attempts ({rate:.1f}% acceptance rate)")
    _setup_symlinks(size)


def _rm(*paths):
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate cooperative multi-agent MazeNamo PDDL problems"
    )
    parser.add_argument("--size",             type=int,   default=10)
    parser.add_argument("--max_problems",     type=int,   default=50)
    parser.add_argument("--coop_timeout",     type=float, default=60.0)
    parser.add_argument("--single_timeout",   type=float, default=30.0)
    parser.add_argument("--extra_heavy_prob", type=float, default=0.12)
    parser.add_argument("--min_extra_heavy",  type=int,   default=2,
                        help="Minimum number of ExtraHeavyBox cells required per problem")
    parser.add_argument("--min_plan_length",  type=int,   default=None)
    parser.add_argument("--test_ratio",       type=float, default=0.2)
    parser.add_argument("--seed",             type=int,   default=42)
    parser.add_argument("--name_suffix",      type=str,   default="",
                        help="Suffix appended to the size tag in output directory names (e.g. 'expert' → mazenamo_multi_12x12expert)")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    generate_multi_problems(
        size             = args.size,
        max_problems     = args.max_problems,
        coop_timeout     = args.coop_timeout,
        single_timeout   = args.single_timeout,
        extra_heavy_prob = args.extra_heavy_prob,
        min_extra_heavy  = args.min_extra_heavy,
        min_plan_length  = args.min_plan_length,
        test_ratio       = args.test_ratio,
        name_suffix      = args.name_suffix,
    )
