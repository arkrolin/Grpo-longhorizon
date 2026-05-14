#!/bin/bash
# Mock GRPO 5-step pipeline validation
# Run: bash scripts/train/mock/run_vanilla_grpo_mock.sh
#
# Prerequisites:
#   1. Start 72B user sim: bash scripts/vllm_server/72b.sh  (GPU 0)
#   2. Generate parquet: python scripts/train/grpo/build_grpo_parquet.py --seen-task-ids "0,...,39"
#   3. Generate tool config: python scripts/train/grpo/gen_tool_config.py
set -e

source /opt/conda/etc/profile.d/conda.sh
conda activate agentrl

PROJECT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$PROJECT_DIR"

# CUDA 环境
export CUDA_HOME=/usr/local/cuda-12.4
export TRITON_PTXAS_PATH=/usr/local/cuda-12.4/bin/ptxas
export CUDA_VISIBLE_DEVICES=1           # 72B 在 GPU0，policy 用 GPU1
export DS_SKIP_TRITON=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export VLLM_USE_V1=1
export HF_HUB_OFFLINE=1
export OPENAI_API_KEY=dummy
export LITELLM_LOCAL_MODEL_COST_MAP="True"
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export VLLM_LOGGING_LEVEL=ERROR

mkdir -p experiments/vanilla_mock

echo "=== Launching Mock GRPO (5 step) ==="
echo "Project dir: $PROJECT_DIR"
echo "GPU: $CUDA_VISIBLE_DEVICES"

python -m verl.trainer.main_ppo \
    --config-path="$PROJECT_DIR/configs" \
    --config-name=mock_grpo \
    2>&1 | tee experiments/vanilla_mock/training.log

echo ""
echo "=== Mock GRPO complete ==="
echo "Check log: experiments/vanilla_mock/training.log"
