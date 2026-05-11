#!/usr/bin/env bash
set -euo pipefail

SIZE="${SIZE:-12}"
PROBLEM_IDX="${PROBLEM_IDX:-0}"
MODE="${MODE:-hard}"
PLANNER="${PLANNER:-crane}"
MAX_ACTIONS="${MAX_ACTIONS:-5}"
VIDEO_STRIDE="${VIDEO_STRIDE:-2}"
CONTAINER="${CONTAINER:-isaac-lab-ros2}"
USE_ORIGINAL_PDDL="${USE_ORIGINAL_PDDL:-1}"
NO_VIDEO="${NO_VIDEO:-1}"
NO_PHYSICS="${NO_PHYSICS:-1}"
PLAN_FILE="${PLAN_FILE:-}"

docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/generate_isaacsim_mazenamo_multi_robotdog_codex.py \
  --size ${SIZE} --problem_idx ${PROBLEM_IDX} --mode ${MODE} --robot spot"

ORIGINAL_FLAG=""
if [[ "${USE_ORIGINAL_PDDL}" == "1" ]]; then
  ORIGINAL_FLAG="--use-original-pddl"
fi

VIDEO_FLAG=""
if [[ "${NO_VIDEO}" == "1" ]]; then
  VIDEO_FLAG="--no-video"
fi

PHYSICS_FLAG=""
if [[ "${NO_PHYSICS}" == "1" ]]; then
  PHYSICS_FLAG="--no-physics"
fi

PLAN_FLAG=""
if [[ -n "${PLAN_FILE}" ]]; then
  PLAN_FLAG="--plan-file ${PLAN_FILE}"
fi

docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_mazenamo_multi_crane_codex.py \
  --size ${SIZE} --problem_idx ${PROBLEM_IDX} --planner ${PLANNER} \
  --embodiment spot --headless --max-actions ${MAX_ACTIONS} \
  --video-stride ${VIDEO_STRIDE} ${ORIGINAL_FLAG} ${VIDEO_FLAG} ${PHYSICS_FLAG} ${PLAN_FLAG}"
