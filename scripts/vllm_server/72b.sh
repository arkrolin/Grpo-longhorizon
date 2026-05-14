#!/bin/bash
# 启动 vLLM server (72B AWQ user simulator)
# 用法: bash scripts/vllm_server/72b.sh
#
# 双卡 A800 分离部署:
#   - GPU 0 (port 8000): policy
#   - GPU 1 (port 8001): user simulator
#
# 16K 约束: max_model_len=16384, 留空间给 assistant 生成

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_PATH=${MODEL_PATH:-"models/Qwen2.5-72B-Instruct-AWQ"}
PORT=${PORT:-8001}
TP_SIZE=${TP_SIZE:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
CUDA_DEVICES=${CUDA_DEVICES:-1}

echo "=== Starting vLLM server (72B AWQ user sim) ==="
echo "Model:    $MODEL_PATH"
echo "Port:     $PORT"
echo "TP:       $TP_SIZE"
echo "GPU:      $CUDA_DEVICES"
echo "MaxLen:   $MAX_MODEL_LEN"
echo "MaxSeqs:  $MAX_NUM_SEQS"

export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES
export VLLM_USE_V1=1

python -m vllm.entrypoints.openai.api_server \
    --model "$PROJECT_DIR/$MODEL_PATH" \
    --served-model-name "Qwen/Qwen2.5-72B-Instruct-AWQ" \
    --port $PORT \
    --tensor-parallel-size $TP_SIZE \
    --gpu-memory-utilization $GPU_MEM_UTIL \
    --max-model-len $MAX_MODEL_LEN \
    --max-num-seqs $MAX_NUM_SEQS \
    --quantization awq \
    --enable-prefix-caching \
    --no-enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --trust-remote-code
