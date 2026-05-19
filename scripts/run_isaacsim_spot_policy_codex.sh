#!/usr/bin/env bash
set -euo pipefail

CONTAINER=${CONTAINER:-isaac-lab-ros2}
SCENARIO=${SCENARIO:-all}
HEADLESS=${HEADLESS:-1}
RECORD_VIDEO=${RECORD_VIDEO:-1}
MAX_STEPS=${MAX_STEPS:-9000}
VIDEO_STRIDE=${VIDEO_STRIDE:-3}

HEADLESS_FLAG=""
if [[ "${HEADLESS}" == "1" ]]; then
  HEADLESS_FLAG="--headless"
fi

VIDEO_FLAG=""
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  VIDEO_FLAG="--record-video"
fi

docker exec "${CONTAINER}" bash -c "cd /workspace/crane && \
  /isaac-sim/python.sh src/solve_isaacsim_spot_policy_codex.py \
  --scenario ${SCENARIO} ${HEADLESS_FLAG} ${VIDEO_FLAG} \
  --max-steps ${MAX_STEPS} --video-stride ${VIDEO_STRIDE}"

