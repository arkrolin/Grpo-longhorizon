# Grpo-longhorizon

从头复现 GRPO (Group Relative Policy Optimization) 在长视界多工具对话智能体上的训练流程。

## 目标

- 在 tau-bench airline 基准上训练 Qwen2.5-7B-Instruct 作为多工具对话智能体
- 使用 veRL 框架 + vLLM 推理引擎 + Qwen2.5-72B-Instruct-AWQ 作为用户模拟器
- 从 vanilla GRPO baseline 出发, 逐步引入改进 (Turn-Discount, LATA, PRM-Lite)

## 硬件要求

- 2x NVIDIA A800-80GB (或同等算力)
- GPU 0: 7B policy (vLLM rollout + LoRA 训练)
- GPU 1: 72B-AWQ user simulator

## 快速开始

### 1. 环境搭建

```bash
bash setup.sh
conda activate agentrl
```

### 2. 下载模型

```bash
python -c "
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='./models')
snapshot_download('Qwen/Qwen2.5-72B-Instruct-AWQ', cache_dir='./models')
"
```

### 3. 准备数据

```bash
# 生成 tool config
python scripts/train/grpo/gen_tool_config.py

# 生成 parquet 训练数据
python scripts/train/grpo/build_grpo_parquet.py \
    --seen-task-ids "0,1,2,...,39" \
    --output-train experiments/vanilla_mock/train.parquet \
    --output-val experiments/vanilla_mock/val.parquet
```

### 4. 启动服务 + 训练

```bash
# Terminal 1: 启动 72B user simulator (GPU 0)
bash scripts/vllm_server/72b.sh

# Terminal 2: 启动 Mock GRPO (GPU 1)
bash scripts/train/mock/run_vanilla_grpo_mock.sh
```

### 5. 评测

```bash
# 启动 policy vLLM server (GPU 0)
bash scripts/vllm_server/7b.sh

# 运行评测 (需要 72B user sim 在 GPU 1)
python scripts/eval/run_baseline_eval.py --config configs/baseline_airline.yaml
```

## 项目结构

```
src/envs/    - tau-bench 环境封装 (Wrapper, Tool, Interaction, context)
src/models/  - Policy 模型封装 (VLLMPolicy)
src/eval/    - 评测框架 (pass^k eval)
configs/     - Hydra 配置文件
scripts/     - 启动脚本
docs/        - 设计文档 & 诊断文档
verl/        - veRL v0.6.1 训练框架
tau-bench/   - tau-bench 基准
```

## 文档

- [veRL Rollout Pipeline 设计](docs/vanilla_grpo/verl_rollout_design.md)
- [Vanilla GRPO 诊断](docs/vanilla_grpo/vanilla_grpo_diagnosis.md)
- [工程优化笔记](docs/optimization/vanilla_grpo_optimization.md)
