#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_tts_workers.sh <PROCS_PER_GPU>
# Environment variables:
#   GPUS="0 1 2 3"
#   BATCH=256
#   PREFECT_API_URL="http://127.0.0.1:27190/api"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <PROCS_PER_GPU>"
  exit 1
fi

PROCS_PER_GPU="$1"
# GPUS="${GPUS:-"0 1 2 3"}"
GPUS="${GPUS:-"0 1 2 3 4 5 6 7"}"
# 
BATCH="${BATCH:-256}"
export PREFECT_API_URL="${PREFECT_API_URL:-"http://127.0.0.1:27190/api"}"

mkdir -p logs
pids=()

start_one () {
  local gpu="$1"
  local idx="$2"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  python -m dataops.flows.audio.audio_processing_flow \
    >"logs/gpu${gpu}_${idx}.log" 2>&1 &
  echo $!
}

for g in ${GPUS}; do
  for ((i=0; i<PROCS_PER_GPU; i++)); do
    pid="$(start_one "$g" "$i")"
    pids+=("$pid")
    echo "started: GPU=${g} idx=${i} pid=${pid}"
  done
done

trap 'echo "Stopping..."; kill ${pids[@]} 2>/dev/null || true' INT TERM
wait


