#!/usr/bin/env bash
set -euo pipefail

CONTAINER=${CONTAINER:-isaac-lab-ros2}
HEADLESS=${HEADLESS:-1}
RECORD_VIDEO=${RECORD_VIDEO:-1}
MAX_STEPS=${MAX_STEPS:-6500}
VIDEO_STRIDE=${VIDEO_STRIDE:-4}
ACTIONS_JSON=${ACTIONS_JSON:-}

HEADLESS_FLAG=""
if [[ "${HEADLESS}" == "1" ]]; then
  HEADLESS_FLAG="--headless"
fi

VIDEO_FLAG=""
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  VIDEO_FLAG="--record-video"
fi

ACTIONS_FLAG=""
if [[ -n "${ACTIONS_JSON}" ]]; then
  ACTIONS_FLAG="--actions-json ${ACTIONS_JSON}"
fi

docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_spot_policy_crane_trace.py \
  ${HEADLESS_FLAG} ${VIDEO_FLAG} --max-steps ${MAX_STEPS} \
  --video-stride ${VIDEO_STRIDE} ${ACTIONS_FLAG}"

