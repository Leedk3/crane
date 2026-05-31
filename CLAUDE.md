# CRANE — Claude Code Guidelines

## Coding Behavior

**Think before coding.** State assumptions explicitly. If uncertain, ask. If multiple interpretations exist, present them rather than picking silently.

**Minimum code that solves the problem.** No abstractions for single-use code, no unrequested features, no error handling for impossible scenarios.

**Surgical changes.** Touch only what the task requires. Match existing style. Mention unrelated dead code but don't delete it.

**Verify against success criteria.** For multi-step tasks, state a brief plan with verifiable checkpoints before implementing.

---

## Repository Overview

CRANE is a research system for robot task-and-motion planning that combines PDDL symbolic planning with learned RL locomotion policies for a Spot+Arm robot in Isaac Lab / Isaac Sim.

```
crane/
├── src/                          # Main entry points: solve_*, generate_*, main.py
├── planning/                     # PDDL planner implementations (CRANEPlanner, FlaxPlanner, …)
├── guidance/                     # Search guidance modules (GNN, LLM-object, LLM-recovery, none)
├── gnn/                          # Graph Neural Network for heuristic guidance
├── pddlgym/                      # PDDLGym fork (domain/problem parsing, gym wrapper)
├── minigrid_mazenamo_env_patch/  # MiniGrid NAMO env (2D planning testbed)
├── isaaclab_envs/                # Isaac Lab RL task definitions (Push/PickPlace/CoopPush)
│   ├── push/                     # SpotArm Push task env config
│   ├── pick_place/               # SpotArm PickPlace task env config
│   ├── coop_push/                # Two-agent CoopPush task env config
│   ├── mdp/                      # Shared rewards, observations, terminations
│   ├── execution/                # TaskExecutor bridge (PDDL→RL), A*, WaypointManager
│   ├── spot_arm_cfg.py           # SPOT_ARM_CFG articulation config
│   ├── train.py                  # RSL-RL PPO training entry point
│   ├── train_tqc.py              # TQC variant (experimental)
│   ├── play.py                   # Policy rollout viewer
│   └── coop_play.py              # Coop policy rollout viewer
├── config/                       # LLM-generated PDDL complementary/relaxation rules (JSON)
├── assets/                       # USD scenes, demo videos, PDDL problems
├── scripts/                      # Analysis, figure generation, baseline runners
├── logs/                         # Training logs (coop_push_train_*.log, push_train_*.log)
└── pyproject.toml                # Package: crane-isaaclab-envs (isaaclab_envs/)
```

---

## Isaac Lab RL Environments

Registered gym task IDs:

| Task ID | Description |
| ------- | ----------- |
| `Isaac-CRANE-SpotArm-Push-v0` | Spot pushes a cube to target (legs only, arm tucked) |
| `Isaac-CRANE-SpotArm-PickPlace-v0` | Spot+Arm picks and places an object |
| `Isaac-CRANE-SpotArm-CoopPush-v0` | Two Spot robots cooperatively push a large box |
| `Isaac-CRANE-SpotArm-*-Play-v0` | Play variants (render, fewer envs) |

### Training commands (Docker — required, Isaac Sim runs in container)

Isaac Sim requires CUDA + container drivers; `isaaclab` is not installed on the host.

**Containers**: `crane_run32` (Push / TQC), `crane_run33` (CoopPush)
**Mount**: `/home/leedk/crane` → `/root/crane` inside container

#### TQC training (preferred — avoids PPO entropy collapse)

```bash
# 1. Start container
docker start crane_run32

# 2. Run in background, log to file
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train_tqc.py \
    --task Isaac-CRANE-SpotArm-Push-v0 \
    --num_envs 128 --headless --device cuda:0 \
  2>&1 | tee /root/crane/logs/push_tqc_v5.log
"

# 3. Monitor
tail -f /home/leedk/crane/logs/push_tqc_v5.log
grep "ep_rew_mean" /home/leedk/crane/logs/push_tqc_v5.log | tail -20
```

#### PPO training (RSL-RL)

```bash
docker start crane_run32

# Push — 4096 envs
docker exec -d crane_run32 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-Push-v0 --num_envs 4096 --headless \
  2>&1 | tee /root/crane/logs/push_train_v9.log
"

# CoopPush — 2048 envs (use crane_run33)
docker start crane_run33
docker exec -d crane_run33 bash -c "
  cd /workspace/isaaclab && \
  ./isaaclab.sh -p /root/crane/isaaclab_envs/train.py \
    --task Isaac-CRANE-SpotArm-CoopPush-v0 --num_envs 2048 --headless \
  2>&1 | tee /root/crane/logs/coop_push_train_v9.log
"
```

Logs → `/home/leedk/crane/logs/` (host) = `/root/crane/logs/` (container)

### Key files

| File | Purpose |
| ---- | ------- |
| [isaaclab_envs/spot_arm_cfg.py](isaaclab_envs/spot_arm_cfg.py) | `SPOT_ARM_CFG` — Spot+Arm USD articulation config |
| [isaaclab_envs/push/push_env_cfg.py](isaaclab_envs/push/push_env_cfg.py) | Push task scene, obs, rewards, terminations |
| [isaaclab_envs/pick_place/pick_place_env_cfg.py](isaaclab_envs/pick_place/pick_place_env_cfg.py) | PickPlace task config |
| [isaaclab_envs/coop_push/coop_push_env_cfg.py](isaaclab_envs/coop_push/coop_push_env_cfg.py) | CoopPush two-robot task config |
| [isaaclab_envs/mdp/rewards.py](isaaclab_envs/mdp/rewards.py) | Custom reward terms |
| [isaaclab_envs/mdp/observations.py](isaaclab_envs/mdp/observations.py) | Custom observation terms |
| [isaaclab_envs/mdp/terminations.py](isaaclab_envs/mdp/terminations.py) | Custom termination conditions |
| [isaaclab_envs/execution/task_executor.py](isaaclab_envs/execution/task_executor.py) | PDDL→RL bridge (APPROACH + TASK phases) |
| [isaaclab_envs/execution/astar_planner.py](isaaclab_envs/execution/astar_planner.py) | 2D A* for waypoint generation |
| [isaaclab_envs/execution/waypoint_manager.py](isaaclab_envs/execution/waypoint_manager.py) | Waypoint sequencing for RL policy |

### Architecture: Execution bridge

```
PDDL Planner → TaskType + positions
    ↓
TaskExecutor (task_executor.py)
    Phase 1 APPROACH: A* robot → approach_point
    Phase 2 TASK:     A* object → target, feed next waypoint as obs target
    ↓
RL Policy (Push / PickPlace / CoopPush checkpoint)
    obs = [loco_obs | object_pos_robot_frame | object_vel | next_wp_robot_frame]
    action = 12 leg joint targets
    ↓
Spot+Arm robot (Isaac Sim @ 500 Hz physics, ~50 Hz policy)
```

---

## PDDL Planning System

### Entry point

```bash
python src/main.py --domain <domain> --planner <planner_type> [--guidance <guidance_type>]
```

### Planner types

| Class | File | Description |
| ----- | ---- | ----------- |
| `CRANEPlanner` | [planning/my_planner.py](planning/my_planner.py) | Main system planner |
| `FlaxPlanner` | [planning/my_planner.py](planning/my_planner.py) | FLAX complementary-rules planner |
| `LLMFlaxPlanner` | [planning/my_planner.py](planning/my_planner.py) | LLM-assisted FLAX |
| `ComplementaryPlanner` | [planning/my_planner.py](planning/my_planner.py) | Rule-based complementary |
| `PureRelaxationPlanner` | [planning/my_planner.py](planning/my_planner.py) | Relaxation-only baseline |
| `IncrementalPlanner` | [planning/my_planner.py](planning/my_planner.py) | Incremental search |

### Guidance modules (`guidance/`)

| Module | Description |
| ------ | ----------- |
| `NoSearchGuidance` | No guidance (baseline) |
| `GNNSearchGuidance` | GNN heuristic over graph of objects/goals |
| `LLMObjectGuidance` | LLM selects relevant objects |
| `LLMRecoveryGuidance` | LLM generates recovery actions on failure |

### GNN (`gnn/`)

- `gnn.py` — model definition
- `gnn_dataset.py` — dataset construction from PDDL problems
- `gnn_utils.py` — graph building utilities
- `gnn_test.py` — evaluation harness

### PDDL domains / problems

- `mazenamo_multi_problems_12x12/` — 50 multi-robot NAMO problems (12×12 grid)
- `mazenamo_multi_problems_10x10/` — 50 problems (10×10 grid)
- `mazenamo_multi_problems_12x12expert/` — 2 expert problems
- `config/*.json` — LLM-generated complementary and relaxation rules per domain/model

---

## Package installation

```bash
# Install isaaclab_envs as an editable package (required before training)
pip install -e /home/leedk/crane
# or: ./isaaclab.sh -p -m pip install -e /home/leedk/crane
```

---

## Known issues / constraints

- `spot_arm_cfg.py` uses `spot_with_arm.usd` — verify the filename on the Nucleus server at runtime
- Physics callback runs at 500 Hz; policy at ~50 Hz (every 10 sim steps)
- Training collapse pattern (ep_len→1 within first 200 iter) has been seen in v1–v4 push runs; root causes: value function lag, no state diversity at reset, adaptive LR. See `logs/` for details.
