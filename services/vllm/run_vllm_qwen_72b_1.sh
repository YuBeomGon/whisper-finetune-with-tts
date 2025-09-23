#!/bin/bash

# 사용할 GPU를 0번, 1번으로 지정합니다.
# export CUDA_VISIBLE_DEVICES=4,5,6,7

# echo "Starting vLLM for Qwen-2.5-72B on GPUs 0,1 with Tensor Parallelism..."

# 4bit 양자화 모델 시간이 오래 걸림, 
# H100 같은 최신 고성능 GPU는 4-bit 같은 초저정밀도 연산보다 bfloat16 같은 네이티브 숫자 형식에 훨씬 더 최적화되어 있습니다.
# python -m vllm.entrypoints.openai.api_server \
#     --model "Qwen/Qwen2.5-72B-Instruct-AWQ" \
#     --quantization awq \
#     --tensor-parallel-size 4 \
#     --max-model-len 8192 \
#     --host "0.0.0.0" \
#     --port 27160


# echo "Starting vLLM for Qwen-2.5-72B with bfloat16 on GPUs 0,1..."

# python -m vllm.entrypoints.openai.api_server \
#     --model "Qwen/Qwen2.5-72B-Instruct" \
#     --dtype bfloat16 \
#     --tensor-parallel-size 4 \
#     --max-model-len 32768 \
#     --host "0.0.0.0" \
#     --port 27160

# ROPE 스케일링 성능 떨어짐..
# python -m vllm.entrypoints.openai.api_server \
#     --model "Qwen/Qwen2.5-72B-Instruct" \
#     --dtype bfloat16 \
#     --tensor-parallel-size 4 \
#     --max-model-len 65536 \
#     --rope-scaling '{"type":"yarn","factor":2.0,"original_max_position_embeddings":32768}' \
#     --host "0.0.0.0" \
#     --port 27160