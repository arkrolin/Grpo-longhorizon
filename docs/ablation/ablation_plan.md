# GRPO Reward Design Ablation Plan

> **前置文档**: `docs/vanilla_grpo/vanilla_grpo_diagnosis.md`
> **目标**: 系统消融验证 reward design 各维度对 GRPO 长视界多工具对话训练的贡献,找到最优 reward recipe。

---

## 实验约束

| 约束 | 说明 |
|---|---|
| **控变量严格** | 所有方案共享 vanilla_grpo.yaml base config，仅改 reward computation 或 advantage 计算 |
| **不破坏工程优化** | 保留 `bypass_mode=true` + `use_fused_kernels=true` + `TP=2` |
| **训练 budget** | 单台 3×A800（GPU0+1 TP=2 policy, GPU2 72B user sim），每个方案 300 step，≈70h wall time |
| **评测一致性** | 所有方案用同一份 50-task eval set，主指标 `pass_hat_1`（uncovered+unseen 加权平均） |
| **Base config** | `configs/train/grpo/vanilla_grpo.yaml`（group_size=8, train_batch_size=4, lr=5e-6, KL coef=0.01） |

---

## Vanilla GRPO 三大核心问题（诊断回顾）

### P1: Group Reward Saturation → 梯度消失

**现象**: `critic/score/min` 频繁出现 1.0（8/8 全成功），`actor/grad_norm` 单调衰减到 0.005。

**机制**: `A_i = (r_i - mean(r_group)) / std(r_group)`。group 内 8 条 rollout 同号集中 → `std → 0` → advantage → 0 → grad_norm → 0。

### P2: 收益严重偏向训练集泄漏部分

| 划分 | SFT pass^1 | GRPO peak | Δ |
|---|---|---|---|
| covered_seen (16 task) | 0.328 | 0.453 | **+0.125** |
| uncovered_seen (24 task) | 0.021 | 0.094 | +0.073 |
| unseen (10 task, OOD) | 0.150 | 0.175 | +0.025 |

GRPO 收益严重依赖 group 内有正样本。uncovered_seen/unseen 区域 vanilla GRPO 几乎无效。

### P3: Per-turn Reasoning 退化 → 训练曲线先涨后塌

overall pass^1: SFT 0.145 → step150 **0.225 (peak)** → step200 **0.175 (−0.050)**

**统一机制**: outcome-only reward 不区分 "1 次精准 call" 和 "10 次瞎蒙 call" → policy 漂向 "短 reasoning + 多 tool call 试错"。

---

## 14 种 Reward Hacking 模式

| # | 模式 | 表现 |
|---|---|---|
| 1 | 以量补质 | 短 reasoning + 5-10 次 tool call 撞概率 |
| 2 | 工具幻觉 | 生成不存在的 tool 名 |
| 3 | 占位符滥用 | 把 "previous_reservation" 当字面 ID |
| 4 | 重复调用 | 已获得信息后重复调相同 tool+params |
| 5 | 犯错后不换策略 | error 后同 tool+params 再调一次 |
| 6 | 过早 Escalate | 1-2 轮后直接 transfer_to_human_agents |
| 7 | Think 空话 | 写 100+ char 无意义 "reasoning" 拿 bonus |
| 8 | 训练集记忆 | 在 covered_seen 上重复 SFT 固定模板 |
| 9 | Response Length 填充 | 无意义文本撑满 response |
| 10 | Success Bonus 累积 | 长 failure 多步小 bonus 累积为正分 |
| 11 | User Simulator 随机性套利 | 赌 user sim 的随机回复让某条 rollout 误判成功 |
| 12 | Data Chain 误匹配 | 无关字符串匹配 → 误判 data chain |
| 13 | Implicit Think 伪造 | 写 100+ char 废话充当 implicit_think |
| 14 | 晚期 Token 稀释 | 早期少思考 + 晚期多试错，利用标量 advantage 均匀分摊 |

---

## 实验设计

### 实验一：早期 Think Token 更高权重

**针对问题**: P3 (reasoning 退化), H14 (晚期 token 稀释)

**假说**: 给 assistant 每轮 reasoning token 更高的 advantage 权重，保护推理不被长 tool_call 序列稀释。

**实现**:
- 在 `core_algos.py` 中新建 `compute_grpo_think_weighted_advantage`（注册为 `grpo_think_weighted`）
- `tool_agent_loop.py` 中修正 `reasoning_tokens_per_turn` 统计（仅计 reasoning，不含 `<tool_call>` 标记）
- 构建 per-token `think_mask` (1=reasoning, 0=tool_call)，经 `agent_loop.py` → batch tensor → `ray_trainer.py` → advantage 计算
- weighted_mask = `response_mask * (1.0 + think_weight * think_mask)`，归一化保证 mean weight=1

**涉及文件**:
| 文件 | 改动 |
|---|---|
| `verl/verl/trainer/ppo/core_algos.py` | 新增 `GRPO_THINK_WEIGHTED` enum + `compute_grpo_think_weighted_advantage` |
| `verl/verl/trainer/config/algorithm.py` | 新增 `think_weight: float = 1.0` |
| `verl/verl/trainer/ppo/ray_trainer.py` | `compute_advantage()` 传递 `think_mask` 和 `think_weight` |
| `verl/verl/experimental/agent_loop/tool_agent_loop.py` | 修正 reasoning token 计数 + 构建 `think_mask` |
| `verl/verl/experimental/agent_loop/agent_loop.py` | `think_mask` padding + tensor 化 |
| `configs/train/grpo/exp1_think_weighted.yaml` | `adv_estimator: grpo_think_weighted`, `think_weight: 1.0` |

**预期效果**: eval avg_turns 不再暴跌，pass^1 在 step150 后不坍塌，response_length/mean 稳定在 >2000。

---

### 实验二：PRM + 防 Hacking 规则

**针对问题**: P1 (group reward saturation), P2 (train set leakage), P3 (reasoning 退化), H1-H13

**假说**: Process reward 提供逐 step 的质量信号，打破 group 内 all-0/all-1 同分僵局，对抗 14 种 hacking 模式。

**PRM v5 设计**（参照 `src/envs/reference/tau_bench_interaction.py` + 新增规则）:

16 个 step 级 heuristic + 6 个 trajectory 级调整：

| 类别 | 规则 | 分数 |
|---|---|---|
| P1 占位符惩罚 | write tool 参数含占位符: -0.05, read: -0.03 | per-step |
| P2 冗余惩罚 | 相同 (tool, params) 在 window=3 内重复 | -0.03 |
| P3 错误重复 | 上步 error + 同 tool+params | -0.04 |
| P3 恢复奖励 | 上步 error + 不同 tool | +0.05 |
| P4 过早 escalate | escalate 前无任何 read | -0.10 |
| P4 晚期 escalate | escalate 前有 read | -0.05 |
| **P10 连续试错惩罚** | **连续 error 指数递增: -0.1, -0.2, -0.4, cap -0.8 (类 Action Cost)** | **per-step** |
| B1 数据链 | 参数值来自前步 extracted_entities | +0.08 write / +0.04 read |
| B2 首次探索 | 未用过的 read tool | +0.01 |
| B4/B5 Think 奖励 | think 后有有效 action（防 hacking: 非连续/非末步/后非占位符） | +0.01 |
| **P11 Token 长度门控** | **think content < 50 chars → think bonus 清零** | **per-step** |
| **P12 思考特征门控** | **think content 缺少逻辑词（假设/如果/错误/首先/检查等）→ bonus 清零** | **per-step** |
| P9 廉价推理 | content < 30 chars 就调 tool | -0.02 |
| **B8 格式遵守奖励** | **完美 \<think\>...\</think\>\<tool_call\>...\</tool_call\> 闭环 → +0.005** | **per-step** |
| P5 无推理惩罚 | ≥3 步但零 think | -0.05 (traj-level) |
| **P11 轨迹级** | **所有 think 步均短于门控 → -0.03** | **traj-level** |
| **P12 轨迹级** | **所有 think 步均无逻辑特征 → -0.02 ("推理贫困"惩罚)** | **traj-level** |
| B7 读取多样性 | ≥3 种不同 read tool | +0.01 (traj-level) |
| P8 长度惩罚 | >8 步，每超 1 步 | -0.01 (traj-level) |

**奖励公式**: `score = outcome + 0.3 * process_score`（outcome=0 时 max 0.15 partial credit）

**实现**:

- 将 reference 中的 PRM 函数 port 到生产 `src/envs/tau_bench_interaction.py`
- 新增 `reward_mode` dispatch: `_REWARD_FUNCTIONS = {"binary": ..., "partial_credit": ..., "prm": ...}`
- `calculate_score()` 返回 `{"score", "outcome_score", "process_score"}` dict
- `generate_response()` 中记录 implicit_think（content > 100 chars 的非 tool_call turn）

**涉及文件**:

| 文件 | 改动 |
| --- | --- |
| `src/envs/tau_bench_interaction.py` | Port PRM 函数 + reward dispatch + dict calculate_score + implicit_think |
| `configs/interaction_config/tau_bench_airline_prm.yaml` | `reward_mode: prm` |
| `configs/train/grpo/exp2_prm.yaml` | 指向 prm interaction config |

**预期效果**: group std 在 all-0 组 > 0（process_score 提供方差），uncovered_seen pass^1 提升。

---

### 实验三：loss_agg_mode 替代长度惩罚

**针对问题**: P3 (reasoning 退化), H1 (以量补质), H14 (晚期 token 稀释)

**假说**:

- 默认 `token -mean` loss 对长序列隐式施加长度惩罚 → policy 学会缩短 response
- `seq-mean-token- mean` 移除长度 bias，每条轨迹等权重贡献梯度
- LATA (Length-Aware Turn-weighted Advantage) 通过 turn-discount + sqrt(L) 归一化保留长推理激励

**子实验**:

| 编号 | 配置 | 隔离变量 |
| --- | --- | --- |
| 3a | `loss_agg_mode: seq-mean-token- mean` | 仅 loss aggregation |
| 3b | `adv_estimator: grpo_lata` (keep token- mean) | 仅 LATA advantage |
| 3c | 两者同时启用 | 交互效应 |

**实现**: 仅配置变更（core_algos.py 中 `agg_loss` 和 `compute_grpo_lata_outcome_advantage` 已存在）

**涉及文件**:

| 文件 | 改动 |
| --- | --- |
| `configs/train/grpo/exp3_lata.yaml` | `adv_estimator: grpo_lata`, `loss_agg_mode: seq-mean-token- mean` |

**预期效果**: eval avg_turns 止跌回升，response_length/mean 稳定。

---

### 实验四：low_var_kl + entropy_loss

**针对问题**: P1 (group reward saturation 导致的探索不足)

**假说**: entropy regularization 鼓励策略探索，防止过早收敛到次优策略。Vanilla 已启用 `use_kl_loss + low_var_kl`（actor loss 中的 KL 约束），本实验仅加 entropy bonus。

**当前状态**:
- `actor.use_kl_loss=True`, `actor.kl_loss_type=low_var_kl`, `actor.kl_loss_coef=0.01` — 已启用
- `actor.entropy_coeff=0.0` — 未启用

**实现**: `entropy_coeff=0.001`（中等探索强度）。`dp_actor.py` 已支持：`policy_loss = pg_loss - entropy_loss * entropy_coeff`

**调参建议**:

| 值 | 效果 | 何时使用 |
| --- | --- | --- |
| 0.0001 | 最小熵 | baseline 不稳定时 |
| 0.001 | 中等探索 | **默认选择** |
| 0.01 | 激进探索 | 策略过度确定性（actor/entropy < 0.5） |

**涉及文件**:

| 文件 | 改动 |
| --- | --- |
| `configs/train/grpo/exp4_entropy.yaml` | `entropy_coeff: 0.001` |

**预期效果**: `actor/entropy` metric 出现且 > 0，group score std 在训练后期不衰减。

---

### 实验五：Hint 系统 + Curriculum

**针对问题**: P2 (train set leakage bias → uncovered_seen 无正样本), P1 (all-0 组无梯度)

**假说**: 当 group 内所有 rollout 失败时，72B user model 生成一个微型 Hint 描述 "需要什么信息"（而非具体 tool call）。随着训练进行，curriculum 逐渐撤除 Hint，让 policy 学会自主推理。

**Hint Prompt 设计**:
```
You are helping a weaker model learn to solve airline customer service tasks.
A group of attempts on this task all failed. Your job is to provide one short,
strategic hint that explains WHAT INFORMATION the model should look for first.

RULES:
- Describe the INFORMATION NEEDED, not the specific tool calls to make.
- Keep it under 500 characters.
- Do NOT write tool_call XML or JSON.
- Do NOT give the answer directly.
- Focus on the FIRST step the model should take.
```

**防 Hacking 六层策略**:
1. **结构化 prompt**: 指示 72B 聚焦 INFORMATION NEEDED，禁止 tool_call
2. **概率衰减**: 从 step 0 的 1.0 线性衰减到 step 300 的 0.0（step 200 时仅 33%）
3. **Anti-latching**: 同一 task 连续 3 次失败后暂停 hint 生成，成功时重置
4. **验证集无 hint**: validation rollout 始终 hint_probability = 0
5. **长度验证**: 丢弃 < 10 或 > 500 chars 的 hint
6. **`[HINT]` 前缀**: 日志中可识别、可度量

**实现**:

- 新建 `src/envs/hint_generator.py`: `CurriculumScheduler`（线性衰减）+ `HintGenerator`（async OpenAI call 72B）
- `ray_trainer.py`: 初始化 hint 组件 → 奖励后检测 all-failure group → 触发 async hint 生成 → 下一步 prepend `[HINT]` system message
- `tool_agent_loop.py`: `_handle_pending_state` 中读取 `interaction_kwargs["hint_text"]`

**涉及文件**:

| 文件 | 改动 |  
| --- | --- |
| `src/envs/hint_generator.py` | **新建**: CurriculumScheduler + HintGenerator |
| `verl/verl/trainer/ppo/ray_trainer.py` | 初始化 + 失败检测 + hint 注入 |
| `verl/verl/experimental/agent_loop/tool_agent_loop.py` | `_handle_pending_state` 注入 `[HINT]` |
| `configs/train/grpo/exp5_hint.yaml` | `algorithm.hint_system` 配置 |

**预期效果**: uncovered_seen pass^1 在 step 0-100 显著提升（Hint 帮模型找到正样本），step 100-300 提升逐渐收敛（curriculum 撤除）。

---

### 实验六：Combined — 同时启用全部

**假说**: 五个实验的信号正交互补，组合使用产生叠加或协同效应。

**已知交互**:
1. **Entropy + PRM**: PRM 提供逐步质量信号，entropy 提供探索量 → 互补
2. **Think weighting + PRM**: 两者都奖励 reasoning → 信号更聚焦
3. **Hint + All**: Hint 提供外部课程 → 早期正样本增多 → 所有信号都有更多正样本训练
4. **Entropy + KL**: 探索被 KL 约束约束 → 稳定性可控

**Config**: `configs/train/grpo/exp6_combined.yaml`

---

## 实现文件清单

### 新建文件
| 文件 | 用途 |
|---|---|
| `configs/train/grpo/exp1_think_weighted.yaml` | Exp 1 配置 |
| `configs/train/grpo/exp2_prm.yaml` | Exp 2 配置 |
| `configs/train/grpo/exp3_lata.yaml` | Exp 3 配置 |
| `configs/train/grpo/exp4_entropy.yaml` | Exp 4 配置 |
| `configs/train/grpo/exp5_hint.yaml` | Exp 5 配置 |
| `configs/train/grpo/exp6_combined.yaml` | Exp 6 配置 |
| `configs/interaction_config/tau_bench_airline_prm.yaml` | PRM interaction 配置 |
| `src/envs/hint_generator.py` | Hint 系统组件 |

### 修改文件
| 文件 | 改动摘要 |
|---|---|
| `src/envs/tau_bench_interaction.py` | PRM 函数 + reward dispatch + dict calculate_score + implicit_think 追踪 |
| `verl/verl/trainer/ppo/core_algos.py` | `GRPO_THINK_WEIGHTED` enum + `compute_grpo_think_weighted_advantage` |
| `verl/verl/trainer/config/algorithm.py` | `think_weight: float = 1.0` |
| `verl/verl/trainer/ppo/ray_trainer.py` | think_mask 传递 + hint 系统集成（初始化、失败检测、hint 注入） |
| `verl/verl/experimental/agent_loop/tool_agent_loop.py` | 修正 reasoning token 计数 + think_mask + hint 注入 |
| `verl/verl/experimental/agent_loop/agent_loop.py` | think_mask tensor 化 |

---

## 实验执行顺序

```
Phase 0: Cross-Cutting (2 天)
├── 1A: PRM port → tau_bench_interaction.py
├── 1C: think_mask → tool_agent_loop.py + agent_loop.py
└── 1D: 所有 config templates

Phase 1: Individual Experiments (5 天)
├── Exp 1: think_weighted advantage
├── Exp 2: PRM config 验证
├── Exp 3: LATA config
├── Exp 4: entropy config
└── Exp 5: hint system

Phase 2: Combined (0.5 天)
└── Exp 6: combined config

Phase 3: Training Runs (~18 天 sequential, ~9 天 parallel)
1. Exp 1: ~70h
2. Exp 2: ~70h
3. Exp 3: ~70h
4. Exp 4: ~70h
5. Exp 5: ~75h
6. Exp 6: ~80h
```

## 验证方法

### 代码审查检查点
- [] `_compute_reasoning_quality_score` 12 个 heuristic 数值与 reference 一致
- [ ] `calculate_score` 返回 dict 格式（`score`, `outcome_score`, `process_score`）
- [ ] `think_mask` 正确区分 reasoning token 和 tool_call token
- [ ] `compute_grpo_think_weighted_advantage` 在 think_mask=None 时退化为标准 GRPO
- [ ] Hint 防 latching 机制完整（3 次连续失败 → 暂停）
- [ ] Curriculum 概率线性衰减区间正确（step 0→1.0, step 300→0.0）

### 训练启动检查点
- [ ] 各实验 config 能通过 hydra 加载（无 ImportError/ConfigError）
- [ ] `reward_mode: prm` 时 `calculate_score` 接口兼容 veRL
- [ ] `adv_estimator: grpo_think_weighted` 时 `think_mask` 在 batch 中存在
- [ ] `entropy_coeff > 0` 时 `actor/entropy` 出现在 metric 中

### 训练过程监控
- [ ] 无 NaN/Inf（所有 metric 在 300 step 内稳定）
- [ ] PRM group std > 0（即使在 all-0 outcome 组）
- [ ] Hint inclusion rate 遵循线性衰减
- [ ] 各实验 loss 不发散

### 评测指标
| Metric | 说明 | 目标 |
|---|---|---|
| pass^1 (uncovered+unseen) | 主指标 | 超 vanilla baseline |
| pass^1 (covered_seen) | 训练集保持 | 不退化 |
| avg turns | 策略效率 | 稳定或回升 |
| response_length/mean | Reasoning 长度 | 不塌缩 |
| group score std | 反饱和 | > 0.1 @ step 300 |
| process score 分离度 | PRM 成功/失败区分 | 正相关 |
