#!/bin/bash
# 启动 vLLM server (7B policy), 提供 OpenAI 兼容 API
# 用法: bash scripts/vllm_server/7b.sh
#
# 双卡 A800 部署:
#   - GPU 0 (port 8000): 跑 policy，供 agent 决策
#   - GPU 1 (port 8001): 跑 user simulator

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_PATH=${MODEL_PATH:-"models/Qwen2.5-7B-Instruct"}
PORT=${PORT:-8000}
TP_SIZE=${TP_SIZE:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.80}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
CUDA_DEVICES=${CUDA_DEVICES:-0}

echo "=== Starting vLLM server (7B policy) ==="
echo "Model:  $MODEL_PATH"
echo "Port:   $PORT"
echo "TP:     $TP_SIZE"
echo "GPU:    $CUDA_DEVICES"

export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES
export VLLM_USE_V1=1

python -m vllm.entrypoints.openai.api_server \
    --model "$PROJECT_DIR/$MODEL_PATH" \
    --served-model-name "Qwen/Qwen2.5-7B-Instruct" \
    --port $PORT \
    --tensor-parallel-size $TP_SIZE \
    --gpu-memory-utilization $GPU_MEM_UTIL \
    --max-model-len $MAX_MODEL_LEN \
    --max-num-seqs 10 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --trust-remote-code
