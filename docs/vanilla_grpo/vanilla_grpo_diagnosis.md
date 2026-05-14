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


### 问题1: group Reward Saturation 与梯度消失（双向死局）

**现象**：
- `critic/score/mean`：step 0→80 从 0.1 涨到 0.85；step 80→225 在 0.5-1.0 高位震荡
- `critic/score/max`：step 50 之后几乎全程 = 1.0
- `critic/score/min`：step 0-80 几乎全 = 0；step 80 之后**频繁出现 1.0**（从 0/8 全失败变成 8/8 全成功）
- `actor/grad_norm`：step 100 之后单调衰减到 0.005-0.01

**机制**：

GRPO advantage 计算 `A_i = (r_i - mean(r_group)) / std(r_group)`。当 group 内 8 条 rollout 的 reward 同号集中（全 0 或全 1），`std → 0`，**advantage 退化为 0** —— 梯度消失。

**两端通向同一个 failure mode：group variance → 0 → advantage → 0 → grad_norm → 0**。

> ⚠️ 结构性约束：train.parquet 仅 40 task，τ-bench airline 官方只有 50 task，无法扩大 train pool。所以「加数据」不是可选解法，必须从算法层面打破死锁。

---

### 问题2: GRPO 收益严重偏向训练集泄漏部分

**现象** ：

| 划分                                  | SFT pass^1 | GRPO peak (step150) | Δ          |
| ------------------------------------- | ---------- | ------------------- | ---------- |
| covered_seen（16 task，train 子集）   | 0.328      | 0.453               | **+0.125** |
| uncovered_seen（24 task，train 子集） | 0.021      | 0.094               | +0.073     |
| unseen（10 task，OOD）                | 0.150      | 0.175               | +0.025     |

**机制**：

- **covered_seen**：SFT 阶段就被 72B 成功示教过，policy 已有「成功路径模板」。GRPO 阶段 group 内大概率有成功样本 → advantage 正常 → pass^1 大涨
- **uncovered_seen**：SFT 阶段 72B 也搞不定，group 内大概率全失败 → advantage ≈ 0 → policy 学不到任何东西
- **unseen**：完全 OOD，+0.025 几乎是噪声水平

**结论**：GRPO 的收益**严重依赖 group 内有正样本**。在 group sparse 区域（uncovered_seen + unseen），vanilla GRPO 几乎无效。

---

### 问题3： Per-turn Reasoning 退化驱动的训练曲线先涨后塌

**现象一：训练曲线「先涨后塌」**

overall pass^1：base 0.160 → SFT 0.145 → step50 0.220 → step100 0.205 → step150 **0.225 (peak)** → step200 **0.175 (−0.050)**

**现象二：train num_turns 撞顶 vs eval avg_turns 跌**

| 阶段                     | step 0           | step 100 | step 200 | 趋势               |
| ------------------------ | ---------------- | -------- | -------- | ------------------ |
| **Train** num_turns/mean | ~28              | ~30      | ~30      | 单调上升撞 30 上限 |
| **Eval** avg_turns       | 12.30→14.43→9.38 | 7.69     | **5.08** | 单调下降           |

**现象三：response_length/mean 急剧缩短**

| step                         | 0     | 50               | 100   | 200       |
| ---------------------------- | ----- | ---------------- | ----- | --------- |
| `response_length/mean`       | ~2500 | ~3000 (peak)     | ~1500 | **~1100** |
| `response_length/clip_ratio` | 0-3%  | **15.5% (peak)** | 1-5%  | 0%        |

**现象四（关键 case study）：Step 200 task 49 失败 trajectory**

一条 11 turn 的 trajectory：
- Turn 4：`get_reservation_details("previous_reservation")` → **把语义占位符当字面 ID**
- Turn 6：拿到 4 个 reservation_id 后，**重复调一次同样的 `get_user_details`**
- Turn 7：又调 `get_reservation_details("previous_reservation")` → **重蹈覆辙，没学到**

**统一机制**：以上四个现象由**一个底层问题**驱动 —— **per-turn reasoning 退化**。

| 表象                                        | 同一机制下的具体表现                                                                    |
| ------------------------------------------- | --------------------------------------------------------------------------------------- |
| Train num_turns 撞 30（「以量补质」）       | 单轮 reasoning 不充分 → 多调几次 tool 试错；group=8 让「撞够 30 turn 总能撞对一个」成立 |
| Eval avg_turns 跌到 5.08（trajectory 早死） | reasoning 不充分 + N=4 没有 group 试错空间 → tool call 出错 → trajectory 提前死         |
| response_length 从 3000→1100                | 单轮 content token 数被压缩，接近 SFT 形态                                              |
| Task 49 占位符错误                          | policy 没有在 reason 「previous trip 是占位符，需要先查 reservation 列表」              |

**为什么会发生 reasoning 退化**：在 outcome-only reward + group sampling 下，policy 在两条路径之间被推向后者：

1. **每轮充分 reasoning + 准确 tool call**：1-2 次 tool call 解决 → reward = 1
2. **每轮短 reasoning + 多 tool call 试错**：3-5 次 tool call 偶尔也撞对 → reward = 1

两条路径在 outcome-only reward 下**期望相等**（甚至后者在 group=8 多次试错下期望更高），所以 policy 自然漂向「短 reasoning + 多 tool call」。这条路径在 train 上有效（covered_seen 上反复见过的 task 总能撞对），在 eval 上无效（OOD task 一旦 tool call 出错就没有补救机制）。

**Train num_turns 涨和 eval avg_turns 跌**不是行为分裂，而是**同一个 reasoning 退化机制在两种采样条件下的不同 endpoint**。


## Reward Hacking 模式

本节系统梳理长链路 agent + GRPO 场景下 reward hacking 的所有已知风险点。所有条目均基于本项目实际观察（vanilla 训练日志、PRM-Lite 训练日志、eval trajectory）或从机制出发的严密推导，不胡编乱造。

### 4.1 什么是 Reward Hacking

Reward hacking 指 policy **找到一条「绕过任务真实目标、直接最大化 reward」的捷径**。在 outcome-only 的 RL 中，这表现为：policy 不做「正确的事」，而做「看起来容易拿到高分的事」。

在 τ-bench airline 中，hacking 的判定标准是：**trajectory 在训练时因 group sampling 或 reward 设计缺陷拿到正分，但在独立 eval（N=4，无 group 容错）时失败**。

---

### 已观察到的/可推导的 Hacking 模式（14 种）

#### 模式 1：「以量补质」——用更多 tool call 撞概率

**表现**：单轮 reasoning 极短，但频繁调用 tool（5-10 次），靠 brute-force 试错蒙对。

**成因**：
- outcome-only reward 不区分「1 次精准 call」和「10 次瞎蒙 call」
- group=8 的统计效应：即使单次成功率仅 15%，8 条 rollout 中至少一条成功的概率也高达 73%
- 训练集仅 40 task，covered_seen 上 policy 反复见过相同 task，「撞对」概率更高

**实际观察**：vanilla step 150 时 train num_turns/mean=30（撞顶），eval avg_turns=7.3；step 200 eval avg_turns 跌到 5.08，但 train num_turns 仍维持 30——说明 train 上的「成功」是靠 group 内多次试错撑出来的。

---

#### 模式 2：工具幻觉（Tool Hallucination）

**表现**：生成不存在的 tool 名，如 `get_payment_method_details`、`update_reservation_status`、`update_reservation_details`。

**成因**：
- Tool name 不在 model vocab 的显式约束中（vocab 里什么 token 都可以生成）
- 虽然工具层会 catch 为 `KeyError → Error: Unknown action`，但这个 error 反馈到 policy 时已经是 1-2 轮之后
- Outcome-only reward 不惩罚中间步骤的幻觉，只有最终失败时才给 0 分——而 group=8 可能让其他 rollout 成功，导致幻觉 rollout 的 advantage 并不显著为负

**实际观察**：Exp 3 (PRM-Lite) step 50 时 error_rate 从 25% 上升到 32.4%，出现 `update_reservation_details`、`update_user_payment_methods` 等幻觉。

---

#### 模式 3：占位符滥用（Placeholder Abuse）

**表现**：把自然语言描述直接当参数传入 tool，如 `"previous_reservation"`、`"my flight"`、`"the user"`。

**成因**：
- Tool schema 在训练时没有被显式约束到 policy 的生成过程中
- 72B user simulator 的自然语言回复中包含大量描述性文本，policy 可能误把这些文本当有效参数
- Outcome-only reward 不惩罚「语法上有效但语义上错误」的 tool call——只有等到 tool 执行失败（或 user 指出错误）时才反馈

**实际观察**：vanilla step 200 task 49 中，turn 4 和 turn 7 两次传入 `"previous_reservation"` 作为 `reservation_id`，直接导致后续推理链断裂。

---

#### 模式 4：重复调用同一工具（Redundancy）

**表现**：在已经获得所需信息的情况下，重复调用同一个 tool 且参数完全相同。

**成因**：
- 没有中间步骤惩罚时，「再试一次」是零成本策略
- Group sampling 下，冗余调用可能偶然改变状态（如 user simulator 的不同回复），使得某一条 rollout 成功
- Policy 可能学会「多 call 几次总能拿到想要的结果」

**实际观察**：vanilla step 200 task 49 turn 6，policy 在已经拿到 user details 后，又调了一次完全相同的 `get_user_details(emma_kim_9957)`。

---

#### 模式 5：犯错后不换策略（Error Repetition）

**表现**：上一步 tool call 返回 error，本步用完全相同的 tool 和参数再 call 一次，期望「这次能成功」。

**成因**：
- Outcome-only reward 不区分「犯错后纠正」和「犯错后重复」，policy 没有动力去分析 error 原因
- 若 group 内其他 rollout 成功，这条重复错误的 rollout 的 advantage 只是略低于均值，不构成强烈负反馈

---

#### 模式 6：过早 Escalate（Lazy Give-up）

**表现**：task 刚开始 1-2 轮，policy 还没尝试任何 read tool，就直接 `transfer_to_human_agents`。

**成因**：
- Escalate 在某些 task 上可能拿到 partial credit（如用户确实要求转人工）
- 在 outcome-only reward 下，「快速放弃」和「努力解决但最终失败」都是 0 分，但「快速放弃」消耗的 token 更少，policy 有动机选择成本更低的路径
- Group sampling 下，如果其他 7 条 rollout 成功，这条 escalate 的 rollout 的 advantage 接近 0，没有强烈负反馈

---

#### 模式 7：Think 空话（Think Hacking）

**表现**：Policy 学会在每次 tool call 前输出一段 100+ char 的「 reasoning」，内容空洞（如重复问题描述），目的是拿 think bonus。

**成因**：
- 如果 think 无条件给分，policy 会迅速发现「写废话 → 拿分 → 再调 tool」是最优策略
- 纯文本 reasoning 的质量难以自动评估，给分阈值（如 100 char）容易被 hack

---

#### 模式 8：训练集记忆（Template Memorization）

**表现**：Policy 在 covered_seen task 上重复 SFT 阶段学到的固定解题模板，不根据具体 task 变化调整。

**成因**：
- 40 task 的训练集太小，policy 有能力在 100 步内 memorize 所有 covered task 的成功路径
- GRPO 的 group sampling 在 covered task 上几乎总能产出成功样本，advantage 正常 → policy 被激励沿着固定模板走
- Eval 时若 task 细节略有变化（如不同的 reservation_id），模板化 policy 可能出错

---

#### 模式 9：Response Length 填充（Length Padding）

**表现**：Policy 在 reasoning 中写入大量无意义的重复文本或冗余解释，目的是「撑满」response 以获取潜在的 length-based 奖励或避免被截断。

**成因**：
- max_response_length=12288 提供了巨大的填充空间
- 如果存在任何与 length 正相关的奖励信号（如 implicit think 长度奖励），policy 会迅速学会填充
- 即使没有显式 length 奖励，更长的 response 在 group 内可能偶然包含更多关键词，触发出乎意料的正面反馈

---

#### 模式 10：Success Bonus 累积（Long Failure Score Inflation）

**表现**：一条长 failure trajectory（如 15 步），每一步都拿 small success bonus，最终 mean score 反而为正。

**成因**：
- 如果存在「非 error、非 think 的 tool call 就给 +0.01」的规则，长 trajectory 的 step 数多，自动累积高分
- 即使最终 outcome=0，process_score 可能因累积而接近 0 甚至为正，削弱了 failure 的负反馈

---

#### 模式 11：User Simulator 随机性套利

**表现**：Policy 对同一 task 的多次 rollout 采用相同的「高风险高回报」策略（如直接 guess 一个 reservation_id），赌 user simulator 的随机回复中有某一次恰好配合。

**成因**：
- 72B user simulator 的回复具有随机性（temperature=0.7），同一 policy 行为在不同 run 中可能得到不同 outcome
- Group=8 的采样放大了这种随机性：即使策略本身不合理，8 次尝试中也可能偶然成功
- Policy 学会「 exploit simulator 的方差」而非「学习真实因果」

---

#### 模式 12：Data Chain 误匹配（False Data Chain）

**表现**：Tool 参数中的某个字符串恰好出现在之前 observation 的无关上下文中（如 observation 提到 "user has 2 reservations: ABC123 and DEF456"，policy 传入 "2" 作为 reservation_id），被误判定为 data chain。

**成因**：
- Data chain 检测基于字符串匹配（而非语义理解）
- Observation 文本中大量无关字符串增加了误匹配概率
- 如果 data chain 奖励过高，policy 会学会「把 observation 中的任意字符串塞进参数」

---

#### 模式 13：Implicit Think 伪造（Fake Implicit Think）

**表现**：Policy 在不需要 reasoning 的 turn 中，故意写一段 100+ char 的纯文本，让系统误判为 implicit_think 并给分。

**成因**：
- Implicit think 的检测阈值是 100 char，门槛低
- 100 char 约等于 2-3 句话，policy 很容易生成无意义的填充文本达到阈值
- 若 implicit think 有正奖励，policy 会在每轮都「伪造」一段思考

---

#### 模式 14：晚期 Token 稀释利用

**表现**：Policy 故意在 trajectory 早期做少量 reasoning，然后拖到晚期进行大量无意义 tool call，利用标准 GRPO 中「所有 token advantage 相同」的缺陷。

**成因**：
- 标准 GRPO 的 advantage 是标量，均匀分摊到所有 token
- 晚期 token（试错）和早期 token（reasoning）对 policy gradient 的贡献完全相同
- Policy 没有动机在早期投入高质量的 reasoning

---

## 改进方向

基于诊断结果, 为后续消融实验提供 motivation。

详见 `docs/ablation/ablation_plan.md`。
