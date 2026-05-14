#!/bin/bash
# 批量评估 vanilla GRPO checkpoints
# Run: bash scripts/eval/eval_vanilla.sh
#
# 前置条件: 72B user sim 在 port 8001 运行
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_DIR"

STEPS=(50 100 150 200 250 300 350 400 450 500)
SPLIT_FILE="experiments/sft_collect_airline/split.json"

# 如果 vanilla 有自己的 split.json，优先用它
if [ -f "experiments/vanilla/split.json" ]; then
    SPLIT_FILE="experiments/vanilla/split.json"
fi

echo "========================================"
echo "  Vanilla GRPO 批量评估"
echo "  Split file: ${SPLIT_FILE}"
echo "========================================"

for STEP in "${STEPS[@]}"; do
    MODEL_PATH="experiments/vanilla/hf_step_${STEP}"
    OUTPUT_DIR="experiments/vanilla/eval_step_${STEP}"

    if [ ! -d "$MODEL_PATH" ]; then
        echo "Skip step ${STEP}: no checkpoint at ${MODEL_PATH}"
        continue
    fi

    echo ""
    echo "========================================"
    echo "  [$(date '+%H:%M:%S')] Evaluating ${MODEL_PATH}"
    echo "========================================"

    # 清理可能残留的 8000 端口进程
    echo "Cleaning up port 8000..."
    pkill -f "api_server.*port 8000" || true
    sleep 3

    mkdir -p "${OUTPUT_DIR}"

    # 启动 policy server (后台, GPU 0)
    echo "Starting policy server on port 8000 (GPU 0)..."
    CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
        --model "${MODEL_PATH}" \
        --served-model-name "Qwen/Qwen2.5-7B-Instruct" \
        --port 8000 \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.82 \
        --max-model-len 16384 \
        --max-num-seqs 8 \
        --enable-prefix-caching \
        --enable-auto-tool-choice \
        --tool-call-parser hermes \
        --trust-remote-code \
        > "${OUTPUT_DIR}/vllm_server.log" 2>&1 &

    SERVER_PID=$!
    echo "Server PID: ${SERVER_PID}"

    # 等待 vLLM 启动完成
    echo "Waiting for vLLM to be ready..."
    for i in {1..60}; do
        if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
            echo "vLLM is ready!"
            break
        fi
        sleep 5
        if [ $i -eq 60 ]; then
            echo "ERROR: vLLM failed to start within 5 minutes."
            kill $SERVER_PID || true
            exit 1
        fi
    done
    sleep 5

    # 运行评估
    echo "Running eval..."
    python scripts/eval/eval_sft.py \
        --config configs/eval/eval_sft_airline.yaml \
        --split-file "${SPLIT_FILE}"

    # 关闭 policy server
    echo "Stopping policy server..."
    kill $SERVER_PID || true
    sleep 3
    pkill -f "api_server.*port 8000" || true
    sleep 5
done

echo ""
echo "========================================"
echo "  所有评估已完成！"
echo "  结果目录："
for STEP in "${STEPS[@]}"; do
    echo "    experiments/vanilla/eval_step_${STEP}/split_eval_report.json"
done
echo "========================================"
