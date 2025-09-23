#!/bin/bash

# 사용할 GPU를 1번으로 지정합니다.
export CUDA_VISIBLE_DEVICES=0,1,2,3
# Llama-3.3-70B-Instruct 

echo "Starting vLLM for Llama-3.3-70B on GPU 0,1,2,3..."

python -m vllm.entrypoints.openai.api_server \
    --model "meta-llama/Llama-3.3-70B-Instruct" \
    --dtype bfloat16 \
    --tensor-parallel-size 4 \
    --max-model-len 65536 \
    --host "0.0.0.0" \
    --port 27150