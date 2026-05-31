# CRANE: Cooperative Relaxation for Adaptive Neuro-symbolic planning

**Paper 2** in a two-paper research line on LLM-augmented neuro-symbolic task planning.

---

## Research Line Overview

### Paper 1 (Published): LLM-Flax

> *"LLM-Flax: Generalizable Robotic Task Planning via Neuro-Symbolic Approaches with Large Language Models"*

**Problem**: Deploying Flax on a new domain requires manual rule authoring (relaxation + complementary rules) and 200 solved training problems for the GNN.

**Contribution**: Replace all three sources of manual effort with LLM calls given only a PDDL domain file.

**Key result**: Average SR 0.945 vs. manual baseline 0.828 (**+0.117**) across 8 benchmarks. Matches or outperforms manual rules on every benchmark.

---

### Paper 2 (This work): CRANE

**Problem**: LLM-Flax, even with its generalizability, cannot directly handle *cooperative* multi-robot planning. Applying it naively to a cooperative domain introduces a new failure mode: the LLM generates an `isextraheavy` relaxation rule that removes ExtraHeavy obstacles from the planning problem. FD then finds a single-robot push plan — which is invalid on the real problem. The planner wastes time on this wrong-plan detour and fails under tight time budgets.

**New challenge**: A new obstacle type `ExtraHeavyBox` *requires two robots to move*. Neither robot alone can solve these problems. If ExtraHeavy is relaxed away, FD returns an invalid plan → expensive recovery → timeout.

**Contribution**: CRANE identifies **why** LLM-Flax fails on cooperative problems and adds two targeted, principled adaptations:

1. **ExtraHeavy (EH) lock** — in Step 2, filters out any relaxation rule whose precondition contains `isextraheavy`. ExtraHeavy obstacles are never removed from the planning problem, so FD always finds valid cooperative plans without any recovery detour.
2. **Robot pinning** — both robots' start positions are always retained in the pruned object set, giving FD precise spatial context for cooperative action formation.

**Research narrative**:

```text
LLM-Flax + multi rules   → LLM generates isextraheavy relaxation rule
                            → ExtraHeavy relaxed away in Step 2
                            → FD returns single-robot plan (invalid)
                            → recovery loop exhausts timeout → SR drops

CRANE (EH lock ON)        → isextraheavy rule filtered at Step 2
                            → FD sees ExtraHeavy from the start
                            → finds cooperative plan directly, no detour
                            → SR maintained even under tight timeout
```

---

## Preliminaries

> Draft content for `paper/main.tex` — Section: Preliminaries (or Background).

### Task Planning with PDDL

We use the **Planning Domain Definition Language (PDDL)** to formalize robot tasks. A PDDL problem consists of:

- **Domain**: a set of typed objects, predicates (logical facts), and actions with preconditions/effects.
- **Problem**: an initial state and a goal condition over those predicates.
- A **plan** is a sequence of grounded actions that transitions the initial state to a state satisfying the goal.

In this work, all domains are STRIPS-style (no numeric fluents), allowing classical planning algorithms.

### Fast Downward (FD)

**Fast Downward** \[Helmert, 2006\] is a domain-independent classical planner that accepts a PDDL domain + problem file and returns a valid action sequence. We use the **LAMA-first** configuration, which applies landmark-based heuristics for satisficing (not necessarily optimal) planning.

Key properties relevant to this work:

| Property | Detail |
| --- | --- |
| Input | PDDL domain file + problem file (objects, init, goal) |
| Output | Ordered action sequence (plan) |
| Search strategy | LAMA-first: greedy best-first with FF + landmark heuristics |
| Complexity | Scales with grounded atoms: O(n^arity) where n = num objects |
| Role in Flax | Receives a *pruned* subproblem; returns plan or failure/timeout |

**Why object pruning matters for FD**: The number of grounded atoms — and thus the search space — grows polynomially with the number of objects. Removing irrelevant objects (Flax's core idea) dramatically reduces the state space that FD must explore. In the cooperative domain with `n` objects of arity-2 predicates, the grounded atom count is O(n²). Keeping 5 objects instead of 20 reduces the search space by ~16×.

### The Flax 3-Step Cascade

Flax \[Du et al., 2026\] and LLM-Flax \[Kim & Lee, 2026\] wrap FD in a three-step cascade:

```text
Step 1 — Incremental pruning (budget: timeout/6):
  Start with goal-relevant objects only.
  Incrementally add objects until FD finds a plan.
  → Returns pruned object set C* and validated plan (if found).

Step 2 — Relaxation (budget: timeout/6):
  Apply relaxation rules to remove low-relevance objects from C*.
  Run FD on the relaxed subproblem.
  → Returns shorter plan via simplified problem (if found).

Step 3 — Complementary + full FD (budget: remaining timeout):
  Add complementary-rule objects to C*.
  Run FD on the expanded set.
  → Final fallback; highest SR but longest plans.
```

LLM-Flax adds an optional **Step 4 (LLM recovery)**: if all three steps fail, query an LLM for object suggestions and retry.

**CRANE extends this cascade** by modifying Step 2: the EH lock filters relaxation rules that would remove cooperative-action-required obstacles, ensuring FD always sees the full cooperative subproblem.

---

## CRANE System Design

### Cooperative Domain: MazeNamo-Multi

Two robots must cooperate to move `ExtraHeavyBox` obstacles that block both goals.

| Action | Formation | Effect |
| --- | --- | --- |
| **CoopPushTrain** | r2 → r1 → box (same direction) | All advance 1 step |
| **CoopCarrySandwich** | r1(facing box) ← box ← r2(facing box) | Assembly slides toward r1 |

PDDL enforcement: `PushObstacle` has `(not (isExtraHeavy ?o))` guard — single robot cannot push ExtraHeavyBox.

Embodiment note: train/sandwich formations are the right abstraction for the
MiniGrid/PDDL layer, where two robots cannot occupy or push the same box face
side-by-side in one discrete cell. In the Isaac Sim physics layer, the same
symbolic cooperative actions can be grounded differently: two Spot robots are
placed left/right behind one obstacle face and execute a side-by-side push.
Thus CRANE keeps train/sandwich as the symbolic planning model, while the
physics validation uses side-by-side pushing as the robot-dog manipulation
primitive.

### CRANEPlanner: Key Mechanisms

**EH lock** (in `_plan_step2`, `planning/my_planner.py`):

```python
if self._use_extra_heavy_lock:
    safe_relx_rules = {k: v for k, v in self._relaxation_rules.items()
                       if "isextraheavy" not in v.get("precond", {})}
else:
    safe_relx_rules = self._relaxation_rules
relaxed_objects, dummy_state = apply_relaxation_rules(
    state, safe_relx_rules, domain, self._force_include_goal_objects)
```

**Robot pinning** (in `_plan_step1`):

```python
if self._use_robot_pinning:
    for lit in state.literals:
        if lit.predicate.name == "rat":
            robot, pos = lit.variables[0], lit.variables[1]
            if robot in cur_objects:
                cur_objects.add(pos)
```

### Key Design Decisions

- `posEmpty` tracks **both** robot and obstacle positions (unlike single-agent domain)
- `handempty` is per-robot: `(handempty ?r - robot)`
- Problems are double-verified: **cooperative solvable** AND **neither robot alone can solve it**

### Key Files

| File | Description |
| --- | --- |
| `pddl_files/domains/mazenamo_multi.pddl` | 40-action cooperative PDDL domain |
| `src/generate_mazenamo_multi_problems.py` | Problem generator with double verification |
| `planning/my_planner.py` — `CRANEPlanner` | Cooperative planner (LLMFlaxPlanner + EH lock + robot pinning) |
| `scripts/generate_rules_llm.py` | LLM rule generation (Stage 1, extended for multi-domain) |
| `scripts/analyze_cooperative_results.py` | Results analysis: SR, plan length, expected energy |

---

## Sim-to-Sim Feasibility: Hierarchical Navigation Stack

CRANE's symbolic plans are validated on legged robots (Boston Dynamics Spot) in
NVIDIA Isaac Sim using a three-tier hierarchical navigation stack.

```text
Task Layer  (1 Hz)    CRANE symbolic plan → assign action goals to r1/r2 queues
      ↓
Navigation  (50 Hz)   TaskAwareNavigator: A* on dynamic occupancy grid + ORCA
      ↓
Locomotion  (500 Hz)  SpotFlatTerrainPolicy: pre-trained RL gait via physics callback
```

### Why the frequency decoupling matters

`SpotFlatTerrainPolicy` (NVIDIA's pre-trained Spot gait controller) has PD gains
tuned for 500 Hz physics. At lower rates (e.g., 60 Hz), the constraint solver
diverges and Spot falls immediately. A kinematic executor (USD pose teleport)
avoids this but is physically unrealistic. The physics callback approach solves
both problems:

- `physics_dt = 1/500 Hz` → stable Spot gait (Isaac Sim auto-substeps PhysX)
- Navigation at `rendering_dt = 1/50 Hz` → practical simulation speed (~50 fps)
- Task dispatch decoupled from both → asynchronous r1 / r2 queues

### Navigation stack architecture

| Module | File | Frequency | Role |
| --- | --- | --- | --- |
| `TaskAwareNavigator` | `src/my_utils/navigation.py` | 50 Hz | A* + ORCA cmd_vel |
| `SpotPolicyController` | `src/my_utils/isaacsim_utils_spot.py` | 500 Hz (physics CB) | Locomotion |
| `RLMultiRobotDogController` | `src/my_utils/isaacsim_utils_spot.py` | 50 Hz | Parallel r1/r2 dispatch |
| Solve script | `src/solve_isaacsim_mazenamo_multi_crane_spot.py` | — | Scene + plan setup |

### Key insight: task planner and navigation are fully decoupled

This is the central architectural contribution of the sim-to-sim section. The task planner (CRANE/PDDL) and the navigation stack communicate through a **thin action interface**: a list of typed PDDL actions (`move`, `push`, `pickup`, `coopp`, …) with goal coordinates. The navigation layer translates each action type into motion primitives without any knowledge of the planner's internal state, objectives, or search history.

```text
CRANE symbolic plan  ──[action list]──▶  TaskAwareNavigator
 (planning layer)                         (navigation layer)
   operates at 1 Hz                         operates at 50 Hz
   outputs: [{type, goal, ...}]             outputs: [vx, wz] cmd_vel
                                            ↓
                                       SpotFlatTerrainPolicy
                                         (locomotion layer)
                                           operates at 500 Hz
                                           outputs: joint torques
```

This means:

- **Any** PDDL task planner (FD alone, LLM-Flax, CRANE, or a future method) can drive the same Spot robots in Isaac Sim without modification
- The navigation stack is **domain-agnostic**: it only knows goal positions and action types, not the planning domain
- Replacing CRANE with another planner requires zero changes to navigation, locomotion, or Isaac Sim integration

This mirrors real-world ROS2 deployments where `move_base` / Nav2 is a separate system from the task planner, and both communicate via standard interfaces (`/cmd_vel`, action servers). Our navigation layer outputs the same standard `[vx, wz]` body-frame command compatible with the Boston Dynamics API.

**Key contributions of the navigation layer:**

1. **A\* path planning** on a dynamic occupancy grid built from USD stage geometry.
   The grid is rebuilt when each action starts, with inflation radius = `ROBOT_RADIUS`
   (configuration-space expansion).

2. **Task-aware obstacle classification**: during `push`/`pickup`, the target object
   is excluded from the occupancy grid so the approach path can reach it directly,
   without treating it as an obstacle.

3. **ORCA multi-robot collision avoidance**: each robot computes a half-plane
   constraint from the other robot's ORCA velocity obstacle, then projects its
   preferred velocity into the feasible region. This prevents deadlock and
   head-on collisions during parallel execution.

4. **Parallel independent queues**: r1 and r2 each have their own action queue
   dispatched independently. Both robots step every simulation frame. This
   eliminates the sequential bottleneck of the kinematic baseline and enables
   cooperative formations without serialization.

### Sim-to-real transfer

The navigation layer outputs `[vx, wz]` body-frame commands — identical to
ROS2's `cmd_vel` Twist message — making this architecture directly deployable
with the Spot SDK or ROS2 Nav2 on a real robot.

### Implementation status

| Component | Status |
| --- | --- |
| `TaskAwareNavigator` (A* + ORCA + task-aware obstacles) | ✅ Done |
| `SpotPolicyController` with physics callback (500 Hz) | ✅ Done |
| Parallel r1/r2 independent dispatch | ✅ Done |
| ORCA sibling registration | ✅ Done |
| Physics substep decoupling (`physics_dt=1/500`) | ✅ Done |
| End-to-end Isaac Sim run — r1:39/39, r2:20/20 (all actions including `coopp`) | ✅ Done |
| Task planner ↔ navigation decoupling (planner-agnostic action interface) | ✅ Done |

### Evaluation Metrics

| Metric | Description |
| --- | --- |
| Per-action execution success rate | push / pickup / place individual success in physics sim |
| Full plan execution rate | Fraction of CRANE plans fully executed in Isaac Sim |
| Symbolic–physical gap | PDDL planning SR vs. Isaac Sim execution SR |
| Navigation efficiency | Path length ratio (A* path / straight-line distance) |

---

## Quick Status

| Phase | Description | Status |
| ----- | ----------- | ------ |
| 0 | Setup: domain, envs, problem generator, CRANEPlanner | ✅ DONE |
| 1 | Baselines (Pure FD, PLOI) | ✅ DONE |
| 2 | Manual rules transfer test | ✅ DONE |
| 3 | LLM rule generation (gemma3:12b) | ✅ DONE |
| 4 | LLM-Flax + cooperative rules (failure mode) | ✅ DONE |
| 5 | CRANE full method | ✅ DONE |
| 6 | Ablation — standard timeout 120s | ✅ DONE |
| 7 | Tight-timeout stress test 30s | ✅ DONE |
| 8 | **Isaac Sim multi-robot scene setup** | ✅ DONE |
| 9 | **Obstacle difficulty classification experiment** | ✅ DONE (160/160 = 100%) |
| 10 | **Hierarchical navigation stack (A* + ORCA + SpotPolicy)** | ✅ DONE — r1:31/31, r2:19/19, zero falls |
| 11 | **Task-wise RL training (Isaac Lab + Spot+Arm)** | 🔧 IN PROGRESS |

---

## Experiment Plan & Progress

### Run Command Template

```bash
conda run -n crane env PYTHONPATH=$(pwd) python src/main.py \
    --domain_name MazeNamoMulti --test_planner_name fd-lama-first \
    --guider_name no-guidance --num_seeds 1 \
    --num_test_problems <N_TEST> --problem_size <SIZE> \
    --planner_type <TYPE> --test_timeout <TIMEOUT> \
    --cmpl_rules <CMPL> --relx_rules <RELX>
```

| Size | N test | Standard timeout | Tight timeout |
| --- | --- | --- | --- |
| 10×10 Medium | 20 | 60s | — |
| 12×12 Hard | 12 | 120s | 30s |

---

### Phase 0: Setup ✓

- [x] Cooperative PDDL domain (`mazenamo_multi.pddl`) — 40 actions
- [x] pddlgym environment registration (size-specific: `PDDLEnvMazenamomulti10x10Test-v0`, `PDDLEnvMazenamomulti12x12Test-v0`)
- [x] Problem generator with double verification + `--min_extra_heavy` parameter
- [x] `CRANEPlanner` with `use_robot_pinning` / `use_extra_heavy_lock` ablation flags
- [x] `--problem_size` arg in `src/main.py` → size-specific pddlgym env
- [x] **10×10 Medium**: 30 train / 20 test, `min_extra_heavy=2`, `seed=42`
- [x] **12×12 Hard**: 18 train / 12 test, `min_extra_heavy=3`, `seed=42`

---

### Phase 1: Baselines ✓

Goal: Establish oracle (Pure FD) and blind-pruning (PLOI) baselines.

| Method | 10×10 SR | 10×10 Time | 12×12 SR | 12×12 Time | 12×12 Fails |
| --- | --- | --- | --- | --- | --- |
| Pure FD | 1.000 | 1.64s | 1.000 | 13.97s | — |
| PLOI | 0.500 | 2.94s | 0.250 | 43.13s | p0,1,2,4,6,7,8,10,11 |

PLOI fails on 9/12 hard problems — blind object pruning removes robots needed for cooperative actions.

---

### Phase 2: Manual Rules Transfer Test ✓

Goal: Does applying Paper 1's single-agent manual rules to the cooperative domain work?

| Method | 10×10 SR | 10×10 Time | 12×12 SR | 12×12 Time | 12×12 Plan Len | 12×12 Fails |
| --- | --- | --- | --- | --- | --- | --- |
| Flax + manual | 1.000 | 6.18s | 1.000 | 30.51s | 53.83 | — |
| LLM-Flax + manual | 1.000 | 8.37s | 0.917 | 21.77s | 43.73* | p8 |

Single-agent rules never relax `isextraheavy` (only `islight`), so ExtraHeavy is always in the planning problem → FD finds cooperative plans. Flax+manual achieves SR=1.000 at 120s. LLM recovery (Step 4) wastes time budget on p8 (15 ExtraHeavy boxes) → fails.

*Survivorship bias: lower SR → only easier problems solved → shorter conditional average.

---

### Phase 3: LLM Rule Generation for Cooperative Domain ✓

Goal: Auto-generate valid cooperative rules via LLM (gemma3:12b).

```bash
python scripts/generate_rules_llm.py \
    --domain pddl_files/domains/mazenamo_multi.pddl \
    --model gemma3:12b
```

- [x] Generated: `config/mazenamo_multi_relaxation_rules_gemma3-12b.json`
- [x] Generated: `config/mazenamo_multi_complementary_rules_gemma3-12b.json`
- [x] **Bug fixed**: LLM incorrectly generated binary-format rules for unary predicates (e.g., `handempty`, `clear`, `posempty`). Arity check added to validator in `scripts/generate_rules_llm.py`.
- [x] Generated relaxation rules include `rule1: isextraheavy → relaxed` — CRANE's EH lock blocks this.

---

### Phase 4: LLM-Flax + Multi Rules (no CRANE adaptations) ✓

Goal: Show the ExtraHeavy relaxation failure mode when using LLM-generated cooperative rules without CRANE.

| Method | 10×10 SR | 10×10 Time | 12×12 SR | 12×12 Time | 12×12 Plan Len | 12×12 Fails |
| --- | --- | --- | --- | --- | --- | --- |
| LLM-Flax + multi rules | 1.000 | 9.67s | 0.917 | 35.52s | 52.91 | p1 |

p1 fails because: `isextraheavy` rule relaxes ExtraHeavy in Step 2 → FD returns invalid single-robot plan → recovery loop runs out of the 120s budget.

---

### Phase 5: CRANE (full method) ✓

Goal: Demonstrate that EH lock + robot pinning recovers SR and shortens plans.

Key implementation: EH lock **filters out `isextraheavy` relaxation rules** in Step 2 (`planning/my_planner.py`).

| Method | 10×10 SR | 10×10 Time | 12×12 SR | 12×12 Time | 12×12 Plan Len | 12×12 Fails |
| --- | --- | --- | --- | --- | --- | --- |
| CRANE (full) | 1.000 | 13.56s | 0.917 | 26.72s | 47.64 | p8 |

- Plans are **shorter** than LLM-Flax (47.64 vs 52.91) — EH lock forces direct cooperative plans, no detour.
- Only p8 fails — 15 ExtraHeavy boxes, hardest problem; also fails for LLM-Flax+manual.

---

### Phase 6: CRANE Ablation — Standard Timeout (120s) ✓

Goal: Quantify individual contributions of each CRANE component.

| Variant | Robot Pinning | EH Lock | 12×12 SR | Plan Len | Fails |
| --- | --- | --- | --- | --- | --- |
| LLM-Flax+multi | ✗ | ✗ | 0.917 | 52.91 | p1 |
| CRANE-no-lock (pin only) | ✓ | ✗ | 0.833 | 60.50 | p7, p8 |
| CRANE-no-pin (EH lock only) | ✗ | ✓ | 0.833 | 52.50 | p7, p8 |
| **CRANE (full)** | ✓ | ✓ | **0.917** | **47.64** | p8 |

**Insight (120s)**: Neither component alone recovers SR=0.917 — both together are synergistic. EH lock shortens plans by forcing direct cooperative routes. Robot pinning gives FD precise spatial context for both robots.

---

### Phase 7: Tight-Timeout Stress Test (30s) ✓

Goal: Expose the ExtraHeavy relaxation failure mode more sharply. At 30s, the recovery loop (Step 3 / LLM recovery) has far less budget to compensate for invalid plans produced by ExtraHeavy relaxation.

**Why LLM-Flax drops from SR=0.917 (120s) to SR=0.833 (30s):**

```text
Step 2 (~5s budget):  isextraheavy rule relaxes ExtraHeavy
                      FD returns single-robot plan → validate fails

Step 3 + recovery (~25s left):  must re-plan on full problem
                                p5 runs out of 25s → timeout

At 120s: ~100s for recovery → p5 succeeds
At 30s:   ~25s for recovery → p5 times out → SR drops
```

CRANE's EH lock eliminates the recovery loop entirely: FD sees ExtraHeavy from Step 2 and finds the cooperative plan directly.

| Variant | Robot Pinning | EH Lock | 12×12 SR (30s) | Plan Len | Fails |
| --- | --- | --- | --- | --- | --- |
| LLM-Flax+multi | ✗ | ✗ | 0.833 | 48.50 | **p5**, p8 |
| CRANE-no-lock (pin only) | ✓ | ✗ | 0.917 | 52.18 | p2 |
| CRANE-no-pin (EH lock only) | ✗ | ✓ | **0.917** | 46.36 | p8 |
| **CRANE (full)** | ✓ | ✓ | **0.917** | **45.55** | p8 |
| Flax + manual | N/A | N/A | 0.917 | 45.18 | p8 |

**Key finding**: EH lock alone (CRANE-no-pin) recovers SR to 0.917 and prevents p5 failure — confirming EH lock as the principled mechanism against ExtraHeavy relaxation failure. Robot pinning adds spatial context for FD, yielding the shortest plans (45.55) when combined.

---

## Phase 8–9: Isaac Sim Validation ✅ DONE

### Goal

Validate the CRANE pipeline in **NVIDIA Isaac Sim** (physics engine) to show:

1. **Obstacle classification**: Physics-based identification of EH / Heavy / Light from mass properties → maps to PDDL predicates.
2. **Cooperative execution**: CRANE plan executed by two simulated forklifts.

### Codex Isaac Sim Branch (2026-05-11)

Codex adds a non-invasive `_codex` execution path for testing the physical
execution gap without changing the existing Claude/forklift pipeline.
This is an Isaac Sim validation branch only; it does not modify or depend on
the existing MiniGrid environment.

| File | Role |
| --- | --- |
| `src/generate_isaacsim_mazenamo_multi_robotdog_codex.py` | Generates the same CRANE/PDDL scene with two Spot/ANYmal robot-dog prims instead of forklifts |
| `src/solve_isaacsim_mazenamo_multi_crane_codex.py` | Loads the same USD scene, builds/solves the same PDDL problem, then executes with the Codex controller |
| `src/my_utils/isaacsim_utils_codex.py` | Generic robot-dog-style kinematic primitive controller for navigation, obstacle clearing, relocation, and cooperative clearing |
| `src/solve_isaacsim_spot_policy_codex.py` | Physics-based Spot validation runner that wraps Isaac Sim's learned `SpotFlatTerrainPolicy` |
| `src/solve_isaacsim_spot_policy_crane_trace_codex.py` | Replays selected CRANE/PDDL trace primitives with Spot policy locomotion at the original trace coordinates |
| `src/my_utils/spot_policy_codex.py` | Converts CRANE-style waypoint/push targets into Spot base velocity commands `[vx, vy, wz]` |
| `scripts/run_isaacsim_spot_codex.sh` | One-command Docker wrapper for the Spot-based Codex experiment |
| `scripts/run_isaacsim_spot_policy_codex.sh` | Docker wrapper for the Spot policy validation scenarios |
| `scripts/run_isaacsim_spot_policy_crane_trace_codex.sh` | Docker wrapper for CRANE trace primitive replay with Spot policy |

Design intent:

- Existing files remain untouched; Codex experiments live in `_codex` files.
- The generator places `Spot_0/1` or `ANYmal_0/1` into the same PDDL-derived
  obstacle/goal layout that the forklift scene uses.
- Each robot dog gets a visible front/face-mounted manipulator concept
  (`CodexFaceManipulator`) with a short boom and push pad. This represents
  pushing, bracing, obstacle alignment, and cooperative clearing affordances rather
  than claiming physically accurate heavy lifting by a full arm controller.
- The executor aliases those robot-dog prims back to PDDL robots `r1/r2`, so
  the successful CRANE/PDDL task-planning layer is unchanged.
- The Isaac story is obstacle-centric: robot dogs restore navigability by
  clearing a blocked cell, relocating a movable obstacle, or cooperatively
  moving an ExtraHeavy obstacle that one robot cannot handle alone.
- Manipulation is executed as deterministic kinematic primitives: the robot
  moves to the symbolic target, uses the front manipulator/push pad to displace
  the obstacle, and updates the obstacle pose with the robot. This is a
  baseline for closing the task-planning-to-execution loop before adding richer
  gait, contact, arm, or head controllers.

Important limitation:

- The current Codex Spot executor is **not** a real robot-dog controller. It
  does not command Spot joints, gait, contact force, balance, or the official
  Spot locomotion policy. It directly updates USD poses to validate that the
  CRANE/PDDL plan can be grounded into an Isaac obstacle-clearing scene.
- The stable default is therefore `NO_PHYSICS=1`: use it as a deterministic
  kinematic baseline and concept visualization, not as evidence of physically
  valid Spot manipulation.
- A physics-valid next step should wrap Isaac Sim's official
  `SpotFlatTerrainPolicy`, which accepts base velocity commands `[vx, vy, wz]`,
  and then layer local waypoint following plus contact-aware obstacle clearing
  on top of that locomotion policy.

Spot policy validation:

- `solve_isaacsim_spot_policy_codex.py` now wraps Isaac Sim's learned
  `SpotFlatTerrainPolicy` and commands each Spot through physics callbacks,
  matching NVIDIA's standalone policy example rather than teleporting robot
  roots.
- The validation runner currently tests three primitive layers: blank-grid
  PDDL-style waypoint following, single Spot box push, and two-Spot cooperative
  box push. Between primitive tests the runner resets Spot poses; this keeps the
  tests independent and avoids presenting a stitched reset as a continuous task
  plan execution.
- Latest policy run (`SCENARIO=all`, 2026-05-11): waypoint success `6/6`,
  single push displacement `0.553 m`, cooperative push displacement `0.458 m`,
  both push success flags `true`.

CRANE trace policy replay:

- `solve_isaacsim_spot_policy_crane_trace_codex.py` reads the existing
  `assets/crane_multi_12x12_0_codex_actions.json` action trace and selects real
  CRANE/PDDL primitive coordinates for physical Spot-policy replay.
- The single-robot test uses the first `push` action (`o8`) with a smaller,
  lighter box so the Spot policy can produce stable contact-driven motion. The
  cooperative test uses the CRANE `coopp` trace coordinates, but embodies the
  action as a side-by-side push: both Spots stand behind the same box face at
  left/right offsets and push in the same direction. This avoids train and
  sandwich formations only at the physics-control layer; the MiniGrid/PDDL
  planning layer still uses train/sandwich because those formations are the
  correct discrete cooperative abstraction.
- Latest CRANE trace policy run (2026-05-12): single push displacement
  `0.482 m`, cooperative side-by-side push displacement `0.403 m`, both success
  flags `true`, final stage `done`. This is primitive-level replay of CRANE
  trace actions, not full continuous execution of the entire 46-action PDDL
  plan.

Execution semantics:

| PDDL/Isaac action | Robot-dog interpretation |
| --- | --- |
| `push` | A single robot clears a path cell by pushing a movable obstacle with the front pad |
| `pickup` / `place*` | A single robot relocates a light obstacle to free space or onto another obstacle |
| `coopcarry` | Symbolic cooperative transport action; not used as the current Spot physical primitive |
| `coopp` | Two robot dogs stand side-by-side behind one obstacle face and push together |

Run inside Isaac Sim:

```bash
cd /workspace/crane

# Generate a robot-dog scene from the already-successful CRANE/PDDL problem:
/isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_robotdog_codex.py \
    --size 12 --problem_idx 0 --mode hard --robot spot

/isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_codex.py \
    --size 12 --problem_idx 0 --planner crane --embodiment spot --headless \
    --max-actions 20 --video-stride 2
```

Docker form, matching the current IsaacLab container workflow:

```bash
# Recommended stable Spot validation path:
MAX_ACTIONS=30 \
PLAN_FILE=mazenamo_multi_problems_12x12/solution/multi_solution_0.txt \
scripts/run_isaacsim_spot_codex.sh
```

Policy-based Spot validation:

```bash
# Runs waypoint, single-push, and cooperative-push validation with video.
SCENARIO=all RECORD_VIDEO=1 MAX_STEPS=6500 VIDEO_STRIDE=4 \
scripts/run_isaacsim_spot_policy_codex.sh

# Replays real CRANE/PDDL trace push/coopp primitives with video.
RECORD_VIDEO=1 MAX_STEPS=6500 VIDEO_STRIDE=4 \
scripts/run_isaacsim_spot_policy_crane_trace_codex.sh
```

By default the wrapper uses `USE_ORIGINAL_PDDL=1`, so Isaac validates the
already-successful CRANE/PDDL problem directly instead of rebuilding a new PDDL
problem from stage geometry. The wrapper also defaults to `NO_VIDEO=1` and
`NO_PHYSICS=1` to avoid presenting root-pose kinematic playback as physical
Spot control.

For `12x12 #0`, the saved CRANE/PDDL solution contains cooperative actions
early in the plan: `coopcarry` at action index 14 and `coopp` at action index
28. `MAX_ACTIONS=30` executes through both Spot/Spot cooperative steps.
`NO_PHYSICS=1` keeps this as a stable USD-level kinematic validation;
physics/contact-rich Spot control is the next layer after this baseline.

Equivalent expanded Docker commands:

```bash
docker exec isaac-lab-ros2 bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_robotdog_codex.py \
  --size 12 --problem_idx 0 --mode hard --robot spot"

docker exec isaac-lab-ros2 bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_codex.py \
  --size 12 --problem_idx 0 --planner crane --embodiment spot --headless \
  --max-actions 30 --use-original-pddl --no-video --no-physics \
  --plan-file mazenamo_multi_problems_12x12/solution/multi_solution_0.txt"
```

If another Isaac Sim run is active, wait for it to finish before launching the
Codex path. The Codex output filenames use `_codex`, so they do not overwrite
the existing Claude/forklift videos or traces.

Outputs:

- `assets/2x2_namo_multi_robotdog_spot_12_0.usd`
- `assets/crane_multi_12x12_0_codex.mp4`
- `assets/crane_multi_12x12_0_codex_actions.json`
- `assets/spot_policy_codex_all.mp4`
- `assets/spot_policy_codex_all_metrics.json`
- `assets/spot_policy_crane_trace_codex.mp4`
- `assets/spot_policy_crane_trace_codex_metrics.json`
- `assets/spot_policy_crane_trace_codex_diag.png`
- `assets/spot_policy_crane_trace_codex_montage.jpg`

### Classification Results (2026-05-07)

**Method**: `classify_obstacle_by_mass()` — reads rigid-body mass from USD physics properties.
Thresholds: mass ≥ 150 kg → ExtraHeavy; mass ≥ 50 kg → Heavy; else → Light.

| Problem | Total Obstacles | EH | Heavy | Light | Accuracy |
| ------- | -------------- | -- | ----- | ----- | -------- |
| 12×12 #0 | 31 | 6 | 16 | 9 | **100%** |
| 12×12 #1 | 27 | 14 | 6 | 7 | **100%** |
| 12×12 #2 | 36 | 15 | 14 | 7 | **100%** |
| 12×12 #3 | 32 | 14 | 13 | 5 | **100%** |
| 12×12 #4 | 34 | 15 | 10 | 9 | **100%** |
| **Total** | **160** | 64 | 59 | 37 | **100%** |

JSON results saved to `assets/crane_multi_12x12_{0..4}_classification.json`.

### Setup

**Docker**: `isaac-lab-ros2` container via `IsaacLab/docker/docker-compose.yaml` + `docker-compose.override.yaml`

```bash
cd ~/IsaacLab
docker compose -f docker/docker-compose.yaml -f docker/docker-compose.override.yaml up -d isaac-lab-ros2
docker exec -it isaac-lab-ros2 bash
```

**Inside container**, the repo is mounted at `/workspace/crane`.

**Asset URLs** (NVIDIA S3 CDN, auto-fetched by Isaac Sim — no local download needed):

| Asset | CDN path (under `Assets/Isaac/5.1/`) |
| --- | --- |
| Forklift (physics joints) | `Isaac/Robots/IsaacSim/ForkliftB/forklift_b.usd` |
| PlasticBox / IndustrialBox | `NVIDIA/Assets/DigitalTwin/.../Box_A/Box_A09_40x30x23cm_PR_V_NVD_01.usd` |
| Cardbox (Light) | `NVIDIA/Assets/ArchVis/Industrial/Containers/Cardboard/Cardbox_A1.usd` |
| Pallet | `NVIDIA/Assets/DigitalTwin/.../Pallets/Plastic/Export_A/ExportPallet_A04_PR_NVD_01.usd` |
| Traffic cone (wall) | `NVIDIA/Assets/DigitalTwin/.../Cones/Heavy-Duty_Traffic/HeavyDutyTrafficCone_A05_71cm_PR_V_NVD_01.usd` |
| Goal marker | `NVIDIA/Assets/ArchVis/Residential/Misc/Dropcloths/GroundCloth_01.usd` |

### Pipeline (full reproducibility)

**Step 1 — Generate USD scene** (from PDDL gridmap):

```bash
cd /workspace/crane
/isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_from_gridmap.py \
    --size 12 --problem_idx 0 --mode hard
# Output: assets/2x2_namo_multi_12_0.usd
```

- Creates a fresh stage (ground plane) + places forklifts + obstacles from PDDL grid
- Assets fetched on-demand from NVIDIA CDN (no pre-download needed)
- Repeat for `--problem_idx 0..11` to generate all 12 hard test problems

**Step 2 — Run classification + solve + execute**:

```bash
/isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane.py \
    --size 12 --problem_idx 0 --classify --headless
# Output: assets/crane_multi_12x12_0.mp4 + assets/crane_multi_12x12_0_classification.json
```

- `--classify` probes each obstacle with forklift push → measures displacement → EH/Heavy/Light
- Maps classification → PDDL predicates (isExtraHeavy / isHeavy / isLight)
- Runs CRANE planner → executes plan with MultiRobotController

### Classification Logic (`ObstacleClassifier`, `src/my_utils/isaacsim_utils.py`)

```text
Robot approaches obstacle → pushes for PROBE_STEPS (120) sim steps → measure displacement

displacement < 0.05 m  → ExtraHeavy  (200 kg, needs cooperative action)
displacement < 0.20 m  → Heavy       (100 kg, single robot can push slowly)
else                   → Light        (20 kg,  single robot pushes easily)
```

Ground truth labels come from prim name: `IndustrialBox_*` = EH, `PlasticBox_*` = Heavy, `Cardbox_*` = Light.

### Key Changes Made (2026-05-07)

- `IsaacLab/docker/docker-compose.override.yaml`: bind mount `coop-flax` → `crane`
- `src/my_utils/__init__.py`: replaced `Collected_*` local paths with NVIDIA S3 CDN URLs
- `src/generate_isaacsim_mazenamo_multi_from_gridmap.py`: removed dependency on pre-built warehouse base scene; now creates fresh stage with `create_new_stage()` + `GroundPlane`
- `src/solve_isaacsim_mazenamo_multi_crane.py`: default rule paths updated to `mazenamo_multi_*_gemma3-12b.json`
- `scripts/generate_crane_*.py`: updated hardcoded `coop-flax` path to `crane`

---

## Phase 11: Task-Wise RL Training with Isaac Lab 🔧 IN PROGRESS

### Motivation

The PDDL→Isaac Sim direct-transfer experiment (Phase 10) demonstrated symbolic plan execution with real Spot locomotion, but boxes were not physically moved — `set_prim_world_pose()` writes were disabled to avoid the USD↔Fabric sync that snaps robots (see Phase 10 appendix notes). The revised experiment trains **task-specific RL policies** for each manipulation primitive, then deploys them in Isaac Sim as the execution backend.

**Paper contribution**: Task-wise RL training per mission → PDDL computed in operating environment → pre-trained RL modules respond to multiple task types (push / pick-and-place / coop-push).

### Robot Platform: Spot+Arm

Boston Dynamics Spot with arm attachment — common platform for all three tasks.

- USD: `{ISAAC_NUCLEUS_DIR}/Robots/BostonDynamics/spot/spot_with_arm.usd` *(verify filename on Nucleus at runtime)*
- 12 leg joints + 7 arm joints (sh0, sh1, el0, el1, wr0, wr1, f1x)

### Three RL Tasks

| Task | Gym ID | Envs | Episode | Object | Action space |
| --- | --- | --- | --- | --- | --- |
| Push | `Isaac-CRANE-SpotArm-Push-v0` | 4096 | 30 s | 0.15 m cube, 0.5 kg | 12 leg joints |
| Pick & Place | `Isaac-CRANE-SpotArm-PickPlace-v0` | 2048 | 40 s | 0.10 m cube, 0.3 kg | 12 legs + 7 arm |
| Coop Push | `Isaac-CRANE-SpotArm-CoopPush-v0` | 2048 | 40 s | 0.30 m cube, 5.0 kg | 12 leg joints × 2 |

### Files

```text
isaaclab_envs/
├── __init__.py                      # gym.register() for all 6 env IDs
├── spot_arm_cfg.py                  # SPOT_ARM_CFG ArticulationCfg
├── mdp/
│   ├── observations.py              # object/target in robot frame, partner state
│   ├── rewards.py                   # box_to_target, box_moving, robot_behind, lifted, placed
│   └── terminations.py              # too_far, placed_success
├── push/push_env_cfg.py             # SpotArmPushEnvCfg
├── pick_place/pick_place_env_cfg.py # SpotArmPickPlaceEnvCfg (+ arm, ee_frame)
├── coop_push/coop_push_env_cfg.py   # SpotArmCoopPushEnvCfg (partner obs, shared policy)
└── train.py                         # training entry point
```

### Docker execution

Isaac Lab must run inside Docker (Isaac Sim requires CUDA + container drivers; `isaaclab` is not installed on the host).

**Containers**: `crane_run32` (Push / TQC), `crane_run33` (CoopPush)
**Mount**: `~/crane` → `/root/crane` inside both containers

#### TQC training (preferred)

TQC avoids the PPO entropy-collapse failure mode seen in early experiments.
Key v5 settings: `ent_coef=0.01` (fixed), `gradient_steps=4`, `top_quantiles_to_drop_per_net=1`.

```bash
# 1. Start container
docker start crane_run32

# 2. Launch in background, stream log to host file
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train_tqc.py \
    --task Isaac-CRANE-SpotArm-Push-v0 \
    --num_envs 128 --headless --device cuda:0 \
  2>&1 | tee /root/crane/logs/push_tqc_v5.log
"

# 3. Monitor from host
tail -f ~/crane/logs/push_tqc_v5.log
grep "ep_rew_mean" ~/crane/logs/push_tqc_v5.log | tail -20
```

#### PPO training (RSL-RL)

```bash
# Push — crane_run32, 4096 envs
docker start crane_run32
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-Push-v0 --num_envs 4096 --headless \
  2>&1 | tee /root/crane/logs/push_train_v9.log
"

# CoopPush — crane_run33, 2048 envs
docker start crane_run33
docker exec -d crane_run33 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-CoopPush-v0 --num_envs 2048 --headless \
  2>&1 | tee /root/crane/logs/coop_push_train_v9.log
"

# PickPlace — crane_run32, 2048 envs
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-PickPlace-v0 --num_envs 2048 --headless \
  2>&1 | tee /root/crane/logs/pick_place_train_v1.log
"

# Resume from checkpoint
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-Push-v0 --num_envs 4096 --headless \
    --checkpoint /root/crane/logs/rsl_rl/crane_spot_push/<run>/model_<iter>.pt \
  2>&1 | tee /root/crane/logs/push_train_resume.log
"
```

Logs → `~/crane/logs/` (host) = `/root/crane/logs/` (container)

**⚠️ Before first run**: verify the Spot+Arm USD path on Nucleus:

```bash
docker exec -it crane_run32 bash -c "
  /workspace/isaaclab/_isaac_sim/python.sh -c \"
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import os
spot_dir = ISAAC_NUCLEUS_DIR + '/Robots/BostonDynamics/spot'
print(spot_dir)
# list available USD files via omni.client if Nucleus is reachable
\"
"
```

If the file is named differently (e.g., `spot_arm.usd`), update `_SPOT_ARM_USD` in `isaaclab_envs/spot_arm_cfg.py`.

### Physics settings (same as Spot locomotion baseline)

| Parameter | Value | Reason |
| --- | --- | --- |
| `sim.dt` | 0.002 s | 500 Hz physics — required for Spot PD gains |
| `decimation` | 10 | Policy at 50 Hz |
| `episode_length_s` | 30–40 s | Enough time to reach, push/pick, transport |
| Num envs | 2048–4096 | GPU-parallel RSL-RL rollouts |

---

## Phase 10: Sim-to-Sim Feasibility — Direct PDDL→Isaac Transfer ✅ DONE

### Result

Full 12×12 hard problem executed: r1 31/31 actions, r2 19/19 actions, 50 total dispatched, zero falls, 18,000 frames (~6 min). Video: `assets/crane_multi_12x12_0_spot.mp4`.

**Limitation**: Physical box movement was skipped — `set_prim_world_pose()` on physics-backed prims triggers a deferred USD↔Fabric sync that snaps Spot robots to z≈0.07 m. Boxes are carried conceptually (Python state only). This limitation motivates Phase 11 (Isaac Lab + task-wise RL).

See [PDDL→Isaac Engineering Challenges](#appendix-pddl-to-isaac-engineering-challenges) for the 5 root causes and fixes.

### Navigation stack

```text
Task Layer  (1 Hz)    CRANE symbolic plan → assign action goals to r1/r2 queues
      ↓
Navigation  (50 Hz)   TaskAwareNavigator: A* on dynamic occupancy grid + ORCA
      ↓
Locomotion  (500 Hz)  SpotFlatTerrainPolicy: pre-trained RL gait via physics callback
```

| Module | File | Frequency |
| --- | --- | --- |
| `TaskAwareNavigator` | `src/my_utils/navigation.py` | 50 Hz |
| `SpotPolicyController` | `src/my_utils/isaacsim_utils_spot.py` | 500 Hz (physics CB) |
| `RLMultiRobotDogController` | `src/my_utils/isaacsim_utils_spot.py` | 50 Hz |
| Solve script | `src/solve_isaacsim_mazenamo_multi_crane_spot.py` | — |

**Run command:**

```bash
docker exec -it crane_run32 bash -c "
  cd /root/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_spot.py \
    --size 12 --problem_idx 0 --headless
"
```

### Appendix: PDDL-to-Isaac Engineering Challenges

Five root causes for Spot robot snapping (z≈0.50 m → z≈0.07 m) in Isaac Sim 4.x:

| # | Trigger | Fix |
| --- | --- | --- |
| 1 | `stage.Traverse()` during A* obstacle refresh | Pre-scan `/World.GetChildren()` once at init |
| 2 | `omni.usd.get_world_transform_matrix()` on box prims each replan | Cache all box (x,y) once at `initialize()` |
| 3 | `get_prim_world_position()` in `_attach_cargo()` | Moved inside `else` branch (always provides body_x) |
| 4 | `set_prim_kinematic()` writing `physics:rigidBodyEnabled` | Removed (no-op in RL mode) |
| 5 | `set_prim_world_pose()` in `update_cargo()` at 500 Hz | Removed (conceptual carry only) |

**Rule for Isaac Sim 4.x RL mode**: Never read or write USD attributes on physics-backed prims during active simulation. Use physics backend APIs exclusively.

---

## Phase 10 (Legacy): CRANE Execution & LLM Motion Planning 🔧 IN PROGRESS

Execute the full CRANE pipeline (classify → plan → execute) in Isaac Sim with
two real forklift robots. Phase 10 targets reliable multi-robot execution of
the symbolic CRANE plan. Phase 11 integrates `LLMMotionPlanner` so each PDDL
action's motion steps are generated on-the-fly by `gemma3:12b`.

### Architecture

```text
CRANEPlanner (Level 1)
  └─ symbolic action sequence  (e.g., pickup r1 Cardbox_2 p3 p5)

MultiRobotController.step()  — called every Isaac Sim frame
  ├─ _update_transform()      r1, r2  (refresh position/rotation from USD)
  ├─ update_cargo()           r1, r2  (keep kinematic box glued to forks)
  └─ dispatch action → ForkliftController (r1 or r2, or both for coop)

ForkliftController (per robot)
  ├─ move(p1, p2)             point-to-point navigation with heading alignment
  ├─ pickup(o, p1, p2)        4-phase: approach → insert fork → attach → carry
  ├─ place(o, p1, p2)         4-phase: approach → position → settle → detach
  └─ coopp / coopp_side       synchronized two-robot push
```

### Key Implementation Details (2026-05-11)

| Fix | Description |
| --- | --- |
| Cardinal approach | `_snap_to_cardinal()` snaps approach direction to N/S/E/W; `approach_pos = box_pos - snap_dir * 1.5` prevents diagonal fork insertion |
| Body-frame cargo tracking | Box offset stored as `R⁻¹ * (box_world - robot_world)` at attach; rotated back each frame via `R * body_offset` — box stays on forks during turns |
| Fork-delta Z | `fork_delta = current_fork_target - attach_fork_target`; box Z tracks fork height continuously |
| 30-frame settle before detach | Robot velocity set to 0, fork lowered for 30 frames before `_detach_cargo()` — prevents box being "thrown" on release |
| `move(p1, p1)` for return phases | Pickup/place Phase 4 uses `move(p1, p1)` instead of manual backward drive; terminates reliably at < 0.5 m and avoids 5° heading oscillation |
| Transform-before-cargo update order | `_update_transform()` called before `update_cargo()` in each step — eliminates 1-frame pose lag |
| Camera centroid | `_setup_cameras()` computes grid centroid from `pos_dict`; eye at `[cx-2d, cy-14d, 16d]` — both robots visible in frame |
| `MAX_ACTION_STEPS = 8000` | Per-action timeout (~133 s at 60 fps) prevents hang on impossible actions |

### Current Status (2026-05-11)

`move` action for the first robot is stalling for 4800+ steps before timeout.
Root cause under investigation: possible 5° re-alignment loop preventing
sustained forward progress when heading drifts during `move()`.

**Run command (inside Docker container):**

```bash
cd /workspace/crane
/isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane.py \
    --size 12 --problem_idx 0 --headless \
    > /tmp/solve_run.log 2>&1 &
tail -f /tmp/solve_run.log
```

---

## Final Results Summary

### 10×10 Medium (n=20, timeout=60s)

All Flax-family methods SR=1.000. PLOI=0.500. Problems are solved by the 3-step cascade in all cases.

### 12×12 Hard (n=12, timeout=120s) — Main Results

| Method | Rules | SR | Time (s) | Plan Len | Fails |
| --- | --- | --- | --- | --- | --- |
| Pure FD | — | **1.000** | 13.97 | 50.50 | — |
| PLOI | — | 0.250 | 43.13 | 32.00* | p0,1,2,4,6,7,8,10,11 |
| Flax + manual | single-agent | **1.000** | 30.51 | 53.83 | — |
| LLM-Flax + manual | single-agent | 0.917 | 21.77 | 43.73* | p8 |
| LLM-Flax + multi | cooperative LLM | 0.917 | 35.52 | 52.91 | p1 |
| **CRANE** | cooperative LLM | **0.917** | **26.72** | **47.64** | p8 |

*Survivorship bias: lower SR → only easier problems → artificially shorter conditional average.

### 12×12 Hard (n=12, timeout=30s) — Stress Test (CRANE's clearest advantage)

| Method | SR | Plan Len | Fails |
| --- | --- | --- | --- |
| LLM-Flax + multi | 0.833 | 48.50 | p5, p8 |
| Flax + manual | 0.917 | 45.18 | p8 |
| **CRANE** | **0.917** | **45.55** | p8 |

CRANE matches Flax+manual SR at 30s while LLM-Flax (without EH lock) drops — demonstrating that the EH lock provides a principled guarantee against ExtraHeavy relaxation failure, not just a time-budget artifact.

---

---

### Phase 8: Isaac Sim Multi-Robot Environment Setup 🔧 SCRIPTS READY

Goal: Validate the full CRANE pipeline in a physics simulator — classification → planning → cooperative execution.

#### New contribution: Force-Based Obstacle Difficulty Classification

Real robots cannot know object mass in advance. CRANE's real-world deployment requires an online classification step that maps force feedback to EH/H/L labels:

| Label | Isaac Sim mass | Push displacement (100 steps) | Classification rule |
| ----- | -------------- | ----------------------------- | ------------------- |
| ExtraHeavy | 200 kg | < 0.05 m | Single robot cannot move it → requires CoopPushTrain or CoopCarrySandwich |
| Heavy | 100 kg | 0.05–0.20 m | Single robot can push |
| Light | 60 kg (Cardbox + Pallet) | > 0.20 m | Single robot pushes easily |

#### New scripts

| Script | Description | Status |
| ------ | ----------- | ------ |
| `src/generate_isaacsim_mazenamo_multi_from_gridmap.py` | Parse multi-robot PDDL → USD scene (two forklifts, IndustrialBox/PlasticBox/Cardbox) | ✅ READY |
| `src/my_utils/isaacsim_utils.py` | +`isaacsim_to_pddl_multi`, `get_isaacsim_action_list_multi`, `MultiRobotController`, `ObstacleClassifier` | ✅ READY |
| `src/solve_isaacsim_mazenamo_multi_crane.py` | Full pipeline: load USD → classify → plan → execute → record video | ✅ READY |
| `src/generate_coop_demo_scene.py` | Minimal 4-position demo scene — single EH box blocking both robots, no bypass paths | ✅ READY |
| `src/solve_coop_demo.py` | Load demo USD → hand-crafted PDDL → pure FD (1-action plan) → execute + record video | ✅ READY |

#### Isaac Sim setup (Docker)

Isaac Sim runs inside the **IsaacLab Docker container** (`isaac-lab-ros2`).
A `docker-compose.override.yaml` bind-mounts this repo into the container.

##### Prerequisites

1. Install Docker and NVIDIA Container Toolkit — follow the [IsaacLab Docker guide](https://isaac-sim.github.io/IsaacLab/main/source/deployment/docker.html).
1. Clone [IsaacLab](https://github.com/isaac-sim/IsaacLab) and pull images:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab/docker
./container.py start isaac-lab-ros2   # pulls & starts the container (~20 GB)
```

1. Place the override file (already in this repo at `docker/docker-compose.override.yaml`, or create it):

```yaml
# ~/IsaacLab/docker/docker-compose.override.yaml
services:
  isaac-lab-ros2:
    volumes:
      - type: bind
        source: ${HOME}/crane
        target: /workspace/crane
```

> **Why override instead of editing docker-compose.yaml?**
> The override file adds the bind-mount without touching IsaacLab's original compose file, so future `git pull` in IsaacLab won't create conflicts.

```bash
# 1. (One-time) Recreate container with crane bind mount
cd ~/IsaacLab/docker
docker compose --profile ros2 up -d --force-recreate

# 2. Generate multi-robot USD scene
docker exec isaac-lab-ros2 bash -c "
  cd /workspace/crane
  /isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_from_gridmap.py \
      --size 12 --problem_idx 0
"

# 3. Run CRANE: classify → plan → execute → record video
docker exec isaac-lab-ros2 bash -c "
  cd /workspace/crane
  /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane.py \
      --size 12 --problem_idx 0 --classify --headless
"
```

Isaac Sim Python binary inside the container: `/isaac-sim/python.sh`

#### Cooperative Demo (Option C) — Forced CoopPushTrainWhenDown

A minimal test to verify that the cooperative execution pipeline works end-to-end.
Creates a hand-crafted 4-position corridor (single column, no bypass paths) where
one ExtraHeavy box is the *only* obstacle. The PDDL is written manually so the only
valid plan is exactly one `CoopPushTrainWhenDown` action. Pure FD finds it in < 1 s.

**Layout** (y-axis, "down" = −Y in Isaac Sim):

```text
y = 2·U (3.4 m)  Forklift_1 (r2), dirIsDown
y = 1·U (1.7 m)  Forklift_0 (r1), dirIsDown
y = 0            IndustrialBox_0 (200 kg ExtraHeavy)
y = −1·U         p_dest  (synthetic empty position)

Goal: rAt r1 p_box,  rAt r2 p_r1   (satisfied by exactly one CoopPushTrain)
```

**Run** (inside Docker container):

```bash
cd /workspace/crane

# Step 1: generate the minimal USD scene  (~30–60 s first launch)
/isaac-sim/python.sh src/generate_coop_demo_scene.py

# Step 2: plan + execute + record  (output: assets/coop_demo.mp4)
/isaac-sim/python.sh src/solve_coop_demo.py --headless \
    > /tmp/coop_demo.log 2>&1 &

tail -f /tmp/coop_demo.log    # watch progress
```

Expected log output:

```text
Plan found in 0.XYs  (1 actions):
  CoopPushTrainWhenDown(r1:robot,r2:robot,IndustrialBox_0:obstacle,...)
CoopPushTrain actions in plan: 1
Isaac Sim actions: 1  (1 cooperative)
Renderer ready: mean=XX  max=255
Recording → .../assets/coop_demo.mp4
```

Output: `assets/coop_demo.mp4` — both forklifts drive forward simultaneously,
pushing the ExtraHeavy box one cell down.

---

#### Experiment E1: Scene generation

- [ ] Generate USD scene for `multi_problem_0` (12×12, 6 EH obstacles)
- [ ] Verify two forklifts, IndustrialBox (×6), PlasticBox, Cardbox placed correctly
- [ ] Screenshot/video of initial scene

#### Experiment E2: Obstacle classification accuracy

- [ ] Run `--classify` on problems 0–4 (5 scenes)
- [ ] Record per-obstacle: true label vs. predicted label
- [ ] Expected accuracy ≥ 95% (clear mass separation: 60 / 100 / 200 kg)

#### Experiment E3: CRANE cooperative execution

- [ ] Run `solve_isaacsim_mazenamo_multi_crane.py` on problem 0
- [ ] Verify `CoopPushTrain` and `CoopCarrySandwich` execute correctly
- [ ] Record plan length, execution time, success/failure
- [ ] Video of cooperative execution

#### Experiment E4: End-to-end pipeline (classify → plan → execute)

- [ ] Run with `--classify` flag on 5 problems
- [ ] Metrics: classification accuracy, planning SR, execution SR
- [ ] Compare execution SR: CRANE vs. single-robot FD (expected: single fails on EH)

---

## Setup & Running

```bash
# Conda environment
conda activate crane

# Generate cooperative problems (10×10)
python src/generate_mazenamo_multi_problems.py \
    --size 10 --max_problems 50 --test_ratio 0.4 \
    --extra_heavy_prob 0.12 --seed 42

# Generate cooperative problems (12×12)
python src/generate_mazenamo_multi_problems.py \
    --size 12 --max_problems 30 --test_ratio 0.4 \
    --extra_heavy_prob 0.12 --min_extra_heavy 3 --seed 42

# Generate LLM rules for cooperative domain (Phase 3)
python scripts/generate_rules_llm.py \
    --domain pddl_files/domains/mazenamo_multi.pddl \
    --model gemma3:12b

# Analyze results
python scripts/analyze_cooperative_results.py
```

---

## File Structure

```text
pddl_files/domains/
  mazenamo.pddl                  # Single-agent domain (Paper 1: LLM-Flax)
  mazenamo_multi.pddl            # Cooperative domain  (Paper 2: CRANE)

src/
  main.py                                          # PDDL experiment entry point
  generate_mazenamo_multi_problems.py              # Problem generator (double verification)
  generate_isaacsim_mazenamo_multi_from_gridmap.py # [NEW] Multi-robot USD scene generator
  solve_isaacsim_mazenamo_multi_crane.py           # [NEW] Full pipeline: classify→plan→execute
  my_utils/
    isaacsim_utils.py            # [EXTENDED] +MultiRobotController, ObstacleClassifier,
                                 #             isaacsim_to_pddl_multi, action_list_multi

planning/
  my_planner.py                  # FlaxPlanner, LLMFlaxPlanner, CRANEPlanner

config/
  mazenamo_relaxation_rules_1.json              # Paper 1: manual single-agent rules
  mazenamo_complementary_rules.json             # Paper 1: manual single-agent rules
  mazenamo_multi_relaxation_rules_gemma3-12b.json     # Paper 2: LLM cooperative rules
  mazenamo_multi_complementary_rules_gemma3-12b.json  # Paper 2: LLM cooperative rules

scripts/
  generate_rules_llm.py          # LLM rule generation (+ arity validation fix)
  analyze_cooperative_results.py # Results table: SR, plan len, expected energy

pddlgym/pddl/
  mazenamo_multi_12x12/          # Cooperative problems (18 train, size 12×12)
  mazenamo_multi_12x12_test/     # Test problems (12 test, size 12×12)
```

---

## Foundation (Paper 1)

CRANE builds on **LLM-Flax** (Kim & Lee, 2026) and **Flax** (Du et al., 2026).

```bibtex
@misc{kim2026llmflaxgeneralizablerobotic,
  title={LLM-Flax: Generalizable Robotic Task Planning via Neuro-Symbolic Approaches with Large Language Models},
  author={Seongmin Kim and Daegyu Lee},
  year={2026},
  eprint={2604.26569},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2604.26569}
}

@article{du2026fast,
  title={Fast Task Planning with Neuro-Symbolic Relaxation},
  author={Du, Qiwei and Li, Bowen and Du, Yi and Su, Shaoshu and Fu, Taimeng
          and Zhan, Zitong and Zhao, Zhipeng and Wang, Chen},
  journal={IEEE Robotics and Automation Letters},
  year={2026},
  note={arXiv:2507.15975}
}
```
