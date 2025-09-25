#!/usr/bin/env bash
set -euo pipefail

# 사용법:
#   ./run_tts_workers.sh <PROCS_PER_GPU>
# 환경변수로 조정 가능한 값:
#   GPUS="0 1 2 3"                           # 사용할 GPU 목록
#   TABLES="generated_texts contextual_generated_texts"
#   BATCH=256                                # DB에서 한 번에 잠그는 행 수(처리는 1건씩)
#   MAX_RETRIES=3
#   PREFECT_API_URL="http://127.0.0.1:27190/api"
#   OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <PROCS_PER_GPU>"
  exit 1
fi

PROCS_PER_GPU="$1"
GPUS="${GPUS:-"0 1 2 3"}"
TABLES="${TABLES:-"generated_texts contextual_generated_texts"}"
BATCH="${BATCH:-256}"
MAX_RETRIES="${MAX_RETRIES:-3}"
export PREFECT_API_URL="${PREFECT_API_URL:-"http://127.0.0.1:27190/api"}"

# CPU 스레드 경쟁 완화
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p logs
pids=()

start_one () {
  local gpu="$1"
  local idx="$2"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  python -m dataops.dag.audio_processing_flow \
    --table ${TABLES} \
    --batch "${BATCH}" \
    --max-retries "${MAX_RETRIES}" \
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