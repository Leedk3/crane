#!/usr/bin/env bash
set -euo pipefail

SIZE="${SIZE:-12}"
PROBLEM_IDX="${PROBLEM_IDX:-0}"
MODE="${MODE:-hard}"
PLANNER="${PLANNER:-pure}"
TIMEOUT="${TIMEOUT:-120}"
MAX_ACTIONS="${MAX_ACTIONS:-0}"
VIDEO_STRIDE="${VIDEO_STRIDE:-4}"
CONTAINER="${CONTAINER:-isaac-lab-ros2}"
USE_ORIGINAL_PDDL="${USE_ORIGINAL_PDDL:-1}"
NO_VIDEO="${NO_VIDEO:-0}"
RL_MODE="${RL_MODE:-1}"
PLAN_FILE="${PLAN_FILE:-}"

# Step 1: Generate the Isaac Sim USD scene with Spot robots
docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_robotdog_codex.py \
  --size ${SIZE} --problem_idx ${PROBLEM_IDX} --mode ${MODE} --robot spot"

# Build option flags
ORIGINAL_FLAG=""
if [[ "${USE_ORIGINAL_PDDL}" == "1" ]]; then
  ORIGINAL_FLAG="--use-original-pddl"
fi

VIDEO_FLAG=""
if [[ "${NO_VIDEO}" == "1" ]]; then
  VIDEO_FLAG="--no-video"
fi

RL_FLAG=""
if [[ "${RL_MODE}" == "1" ]]; then
  RL_FLAG="--rl-mode"
fi

PLAN_FLAG=""
if [[ -n "${PLAN_FILE}" ]]; then
  PLAN_FLAG="--plan-file ${PLAN_FILE}"
fi

# Step 2: Run CRANE planner + hierarchical navigation execution
docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_spot.py \
  --size ${SIZE} --problem_idx ${PROBLEM_IDX} \
  --planner ${PLANNER} --timeout ${TIMEOUT} \
  --embodiment spot --headless \
  --max-actions ${MAX_ACTIONS} \
  --video-stride ${VIDEO_STRIDE} \
  ${ORIGINAL_FLAG} ${VIDEO_FLAG} ${RL_FLAG} ${PLAN_FLAG}"
