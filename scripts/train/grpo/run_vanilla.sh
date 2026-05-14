#!/bin/bash
# Vanilla GRPO (500 step) — full training on 2x A800
# Run: bash scripts/train/grpo/run_vanilla.sh
#
# GPU 分配:
#   GPU 1: 72B-AWQ user sim (port 8001, 单独启动)
#   GPU 0+1: policy (TP=2 vLLM rollout + FSDP LoRA 训练)
#
# Prerequisites:
#   1. SFT merged checkpoint at experiments/sft_lora_merged/
#   2. Start 72B user sim: bash scripts/vllm_server/72b.sh (GPU 0)
#   3. train.parquet and val.parquet ready
set -e

source /opt/conda/etc/profile.d/conda.sh
conda activate agentrl

PROJECT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$PROJECT_DIR"

export CUDA_HOME=/usr/local/cuda-12.4
export TRITON_PTXAS_PATH=/usr/local/cuda-12.4/bin/ptxas
export CUDA_VISIBLE_DEVICES=0,1
export DS_SKIP_TRITON=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export VLLM_USE_V1=1
export HF_HUB_OFFLINE=1
export OPENAI_API_KEY=dummy
export LITELLM_LOCAL_MODEL_COST_MAP="True"
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export VLLM_LOGGING_LEVEL=ERROR

mkdir -p experiments/vanilla

echo "=== Launching Vanilla GRPO (500 steps) ==="
echo "Project dir: $PROJECT_DIR"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

python -m verl.trainer.main_ppo \
    --config-path="$PROJECT_DIR/configs" \
    --config-name=vanilla_grpo \
    2>&1 | tee experiments/vanilla/training.log

echo ""
echo "=== Vanilla GRPO complete ==="
echo "Check log: experiments/vanilla/training.log"
echo "Checkpoints: experiments/vanilla/checkpoints/"
