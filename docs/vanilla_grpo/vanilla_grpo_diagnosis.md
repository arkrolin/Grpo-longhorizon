# Vanilla GRPO 诊断

> **文档定位**: 在 Mock GRPO 跑通后、进入正式 500-step 训练时产出。记录实际训练过程中观察到的问题、参数调优过程、诊断分析。
>
> **前置**: `verl_rollout_design.md` 的 M1-M3 全部通过。

---

## 实验设置

- **Policy**: Qwen2.5-7B-Instruct + SFT LoRA merged (r=16, alpha=32)
- **Ref model**: 同 SFT merged checkpoint
- **User simulator**: Qwen2.5-72B-Instruct-AWQ @ port 8001
- **GRPO 参数**: group_size=8, train_batch_size=4, lr=5e-6, KL coef=0.01
- **训练集**: 40 seen tasks, 评测集: 50 tasks (overall)
- **训练步数**: 500 (预计)

---

## 核心问题诊断

*(待 500-step 训练完成后填充)*

### 问题 1: Group Reward Saturation

- **表现**: group 内 8 条 rollout 全部成功或全部失败时, advantage std → 0, 梯度消失
- **根本原因**: outcome-only binary reward (0/1) 导致 reward 分布离散
- **影响**: pass^1 先升后降 (collapse)

### 问题 2: Training Set Leakage

- **表现**: covered_seen 任务 pass^1 高, uncovered_seen 和 unseen 任务 pass^1 低
- **根本原因**: group 内需要正样本来产生有效梯度, 但 uncovered_seen/unseen 任务缺少正样本

### 问题 3: Reasoning Degradation

- **表现**: response_length 急剧下降, num_turns 在 eval 上暴跌
- **根本原因**: outcome-only reward 不区分"精准推理后调用 1 次工具" 和 "无推理盲目调用 10 次工具"
- **影响**: 策略漂移为"短 reasoning + 大量 trial-and-error tool calls"

---

## Reward Hacking 模式

*(待训练观察后填充)*

1. Quantity over quality
2. Tool hallucination
3. Placeholder abuse
4. Redundancy
5. Error repetition
6. Premature escalation
7. Think hacking
8. Template memorization
...

---

## 改进方向

基于诊断结果, 为后续消融实验 (Turn-Discount, LATA, PRM-Lite, PRM-Lite+LATA) 提供 motivation。

详见 `docs/ablation/ablation_plan.md`。
