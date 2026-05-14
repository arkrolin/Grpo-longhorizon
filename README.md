# Grpo-longhorizon

GRPO (Group Relative Policy Optimization) 在长视界多工具对话智能体上的训练流程和奖励设计,尽可能作消融实验。

## 目标

- 在 tau-bench airline 基准上训练 Qwen2.5-7B-Instruct 作为多工具对话智能体
- 使用 veRL 框架 + vLLM 推理引擎 + Qwen2.5-72B-Instruct-AWQ 作为用户模拟器
- 从 vanilla GRPO baseline 出发, 逐步引入改进格式奖励、过程奖励、冗余惩罚、幻觉惩罚等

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

# 预热SFT数据采集
bash scripts/vllm_server/72b.sh   # GPU 0: 72B policy (port 8000)
bash scripts/vllm_server/72b.sh   # GPU 1: 72B user sim (port 8001)
python scripts/train/sft/collect_sft_data.py --config configs/train/sft/sft_collect_airline.yaml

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

```{plaintext}
src/envs/    - tau-bench 环境封装 (Wrapper, Tool, Interaction, context)
src/models/  - Policy 模型封装 (VLLMPolicy)
src/eval/    - 评测框架 (pass^k eval)
configs/     - Hydra 配置文件
scripts/     - 启动脚本
docs/        - 设计文档 & 诊断文档
verl/        - veRL v0.6.1 训练框架
tau-bench/   - tau-bench 基准
```

## 核心结果

**最优检查点（step 250）：实验六的综合方案达到 0.252 的整体 pass^1；较基线（0.175）提升 44%。**

| 指标                      | Vanilla | think-advantage | PRM   | loss_agg_mode | Hint  | **综合方案** | 相较 Vanilla |
| ------------------------- | ------- | --------------- | ----- | ------------- | ----- | ------------ | ------------ |
| **整体 pass^1**           | 0.175   | 0.125           | 0.140 | 0.185         | 0.195 | **0.245**    | **+40%**     |
| **泛化能力**              | 0.071   | 0.052           | 0.059 | 0.088         | 0.095 | **0.119**    | **+68%**     |
| **错误率**                | 0.200   | 0.345           | 0.365 | 0.290         | 0.190 | **0.135**    | **−32.5%**   |
| **推理深度** (p50 tokens) | 72      | 245             | 169   | 193           | 145   | **313**      | **+354%**    |

## 实验动机与流程

**GRPO（Group Relative Policy Optimization）** 应用于长链路、多工具对话智能体会出现严重 **奖励稀疏** 与 **梯度塌陷** 问题, 有其他基模较小的情况下,表现为组内奖励全部相同，从而导致训练崩溃。

原因分析：

### 1. 潜在数据泄露

目前常用开源长视界多工具对话对于tau-bench数据集具有很高的场景重合率(例如：fuvty/tau-bench-synthetic)，甚至于就是基于该数据集产生的专家轨迹，因此有着极高的潜在数据泄露风险。在训练任务中有部分任务再SFT阶段见过(有 72B 教师轨迹覆盖), 导致奖励设计失效。此时covered 性能很高，而 uncovered/unseen 几乎为零。既会导致奖励稀疏,也会造成测评结果严重失真。

### 2. 长序列中的激励偏置（Incentive Bias）

优势函数被 $L$ 线性归一化,导致模型学会“厌恶思考”,倾向于快速输出工具调用结果而非进行有效的思考和工具使用。表现为在Step 150左右完全崩溃。

### 3. 组内奖励过于相似

在长链路多工具场景中, 组内样本的奖励过于相似, 导致模型无法区分不同样本的优劣, 从而无法有效优化策略。

### 4. 奖励设计不合理

奖励设计为简单二元（0/1）。当 `group_size=8` 时, 仅基于最终结果的正确与否, 导致训练过程中缺乏有效的指导信号, 无法引导模型学习到正确的工具使用和思考过程。

## 方法

我们设计若干消融实验，对上述原因进行验证，并逐步引入改进：

### 实验 1：鼓励思考，直接基于前期思考token更高权重

通过给每个 assistant turn 中 <tool_call> 之前的 reasoning token 分配更高 advantage 权重（1.0 → 2x），防止思考被长工具调用序列稀释。

**结果**：成功阻止崩溃形状（回复长度 −22% vs Vanilla −65%），但评测仍然较低（0.135），因为缺乏质量引导。pass^1 在 step150 后不坍塌，response_length/mean 稳定。

### 实验 2：开PRM（过程奖励）：通过 22 条规则化的过程质量评分（16 条 per-step + 6 条 trajectory 级）

`score = outcome + 0.3 * process_score`（outcome=0 时 max 0.15 partial credit）

**结果**：成功消除 score/min = 0/1 死锁，但由于PRM在小模型上的容易出现显著的激励偏置，表现为：分数增加了 $0.1$，但分母 $L$ 的增加可能会让整体梯度密度（Token-level gradient density）反而下降。—— 错误率反而恶化至 0.371。

### 实验 3：长度惩罚消融测试

`loss_agg_mode: seq-mean-token- mean` (keep token- mean)

`adv_estimator: grpo_lata` (keep token- mean)

grpo_lata用`1/√L` 替换线性 `1/L` 归一化

loss_agg_mode彻底移除长度平均，直接对 token 梯度求和（Sum）

**结果**：持续提升（0.155 → 0.184 → 0.189），错误率从 0.345 降至 0.290

### 实验四：low_var_kl + entropy_loss

entropy regularization 鼓励策略探索，防止过早收敛到次优策略。启用 `use_kl_loss` 、`low_var_kl`、``actor.kl_loss_coef`

**实现**: `entropy_coeff=0.001`（中等探索强度）。

group score std 在step 150不出现明显衰减趋势，错误率从 0.345 降至 0.254

### 实验五：Hint机制 + Curriculum 学习

当 group 内所有 rollout 失败时，72B user model 生成一个微型 Hint 描述 "需要什么信息"（而非具体 tool call）。随着训练进行，curriculum 逐渐撤除 Hint

指示 72B 聚焦 INFORMATION NEEDED，禁止 tool_call；从 step 0 的 1.0 线性衰减到 step 300 的 0.0（step 200 时仅 33%）

uncovered_seen pass^1 在 step 0-100 显著提升，但随着 hint 的撤除，仍保持稳定提升，错误率下降（0.270 → 0.220 → 0.190）。Unseen 任务表现转正并稳定。

### 实验六：综合消融

**结果**：**0.240 整体表现** —— 超越所有单组件基线。错误率唯一持续下降（0.170 → 0.140 → 0.120）。Unseen 任务表现转正。

**核心洞察**：价值不在于单独拥有过程奖励或更好的归一化 —— 而在于**学习有效性**。 通过更密集的奖励信号（PRM）和更有效的梯度传播，模型能够持续学习和改进，即使在长视界、多工具的复杂环境中。

## 技术总结

### 1. 学习有效性机制

GRPO的学习过程既要有足够的**源知识**（奖励设计），又要有有效的**学习过程**（梯度传播机制），还要有**辅助学习**机制(Hint)。

消融报告实证证明了长链路智能体 GRPO 的**学习有效性原则**：

- **源知识**（奖励设计）：22 条规则化的过程质量评分（16 条 per-step + 6 条 trajectory 级）
- **信号通路**（梯度传播机制）：loss_agg_mode，grpo_lata，low_var_kl + entropy_loss
- **辅助学习**（Hint机制 + Curriculum 学习）：当模型连续失败时提供 Hint，逐渐撤除 Hint 以促进自主学习。

> 此分解是**理论自洽且无关模型的**，具有一定参考意义。

### 2. PRM（过程奖励模型）设计原则

完全可解释、零可训练参数的过程奖励模型：
冗余惩罚、占位符惩罚、幻觉惩罚、工具使用奖励、思考奖励等，覆盖工具使用的各个维度。类 Action Cost的指数递增连续试错惩罚

Token 长度门控;思考特征门控;格式遵守奖励。鼓励小模型多思考，先做对再做快，减少试错风格的工具调用。

### 3. 内存高效的训练系统（工程）

- **Bypass 模式 + 融合内核 + TP=2** 将每步内存峰值从 **OOM 降至 73.2 GB**，在 **2×A800** 上实现 7B 策略 + 72B-AWQ 模拟器。
- **Render-Twice-Diff SFT**：避免 off-by-one token 错误。

## 文档

- [veRL Rollout Pipeline 设计](docs/vanilla_grpo/verl_rollout_design.md)
- [Vanilla GRPO 诊断](docs/vanilla_grpo/vanilla_grpo_diagnosis.md)
- [GRPO Reward Design Ablation Plan](docs/ablation/ablation_plan.md)
- [工程优化笔记](docs/optimization/vanilla_grpo_optimization.md)
