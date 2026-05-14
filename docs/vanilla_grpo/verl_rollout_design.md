# veRL Multi-Turn Rollout Pipeline 设计

> **文档定位**: 正式启动 GRPO 训练前的内部技术决策文档。锁定 tau-bench → veRL 的抽象映射、接口契约、数据流设计。
>
> **前置依赖**: baseline (72B-user pass^1=0.160)、`src/envs/tau_bench_wrapper.py`、`src/models/vllm_policy.py`。
>
> **文档范围**: 覆盖"5-step mock GRPO 跑通"前的所有设计决策。实际训练参数调优、诊断观察写入 `vanilla_grpo_diagnosis.md`。

---

## §1 需求与约束

### 1.1 硬件要求

| 需求项 | 具体要求 |
|---|---|
| RL 训练框架 | veRL v0.6.1 |
| Policy 模型 | Qwen2.5-7B-Instruct (+ SFT LoRA merged) |
| User simulator | Qwen2.5-72B-Instruct-AWQ 本地部署 |
| 推理引擎 | vLLM V1 (hermes tool parser) |
| 训练目标 | tau-bench airline 子集上的 vanilla GRPO |
| 评测指标 | pass^1 / pass^4 / pass^8 / turn_efficiency |
| 资源 | 2x A800-80GB (GPU0 user sim / GPU1 policy+training 或 GPU0+1 TP=2 policy) |

### 1.2 tau-bench 环境约束

`tau_bench.envs.get_env(env_name, task_index, ...)` 返回**有状态**的 env 实例:

- `env.reset(task_index)` → 返回 `EnvResetResponse(observation, info)`, observation 是用户第一条消息
- `env.step(Action)` 同时处理两类动作:
  - `Action(name=<tool_name>, kwargs=<tool_args>)` → tool 调用
  - `Action(name=RESPOND_ACTION_NAME, kwargs={"content": ...})` → user simulator 回复
- `env.tools_info` 暴露 14 个 airline tool 的 OpenAI function schema
- **env 状态(订单、数据库、对话历史)绑定在实例内**,跨 task 不能复用

### 1.3 信号干净要求

- **reward 严格等于 tau-bench 原生 outcome reward (0/1)**,不引入任何 shaping
- 每条 trajectory 必须记录 `num_turns` / `num_tool_calls` / 污染标记
- 相同 seed + 相同 checkpoint 下 rollout 结果必须一致
- 与 W1/W2 评测可比: rollout 期间的 policy 行为能用 `pass_k_eval.run_eval` 验证

---

## §2 tau-bench → veRL 抽象映射

### 2.1 veRL v0.6.1 的三个扩展点

| 抽象 | 负责什么 | 生命周期 |
|---|---|---|
| `AgentLoopBase` | 一条 trajectory 的完整循环 | 每个 prompt 一个实例 |
| `BaseTool` | 单个 tool 的 schema + 执行逻辑 | 全局单例 |
| `BaseInteraction` | 模拟用户回复(非 tool 交互) | 全局单例 |

本项目复用 veRL 官方的 `ToolAgentLoop`，不自己写 AgentLoop。

### 2.2 决策: 方案 I (contextvars-based env 共享)

**核心设计**:
- Interaction 持有 env 实例(每条 trajectory 独立 env)
- Tool 通过 `contextvars.ContextVar` 读当前 trajectory 的 env
- contextvar 由 `Interaction.start_interaction` 在进入时 `set`

**为什么可行**:
1. `asyncio.create_task()` 创建新 task 时 context 是**浅拷贝**，不同 task 的 contextvar 修改互不影响
2. ToolAgentLoop 的一条 trajectory 始终在同一个 asyncio task 里运行
3. group_size=G 下 G 条同 task_id 的 rollout 各自独立 task，contextvar **天然隔离**

### 2.3 Rubric 评分

| 维度 | 方案 I (contextvars) |
|---|---|
| 符合 veRL 原生设计 | ✓ 用 veRL 不反对的 contextvar |
| Function calling schema 正确 | ✓ 14 个独立 schema |
| env 状态一致性 | ✓ asyncio 原生隔离 |
| group_size>1 下的并发 env | ✓ contextvar per-task |
| 代码量 | 中 (~60 行 context + ~200 行 tools) |
| 调试复杂度 | 中 (contextvar 行为可测试) |

---

## §3 关键接口契约

### 3.1 架构图

```
asyncio.create_task(traj_A):  context fork -> CURRENT_TAU_ENV.set(env_A)
asyncio.create_task(traj_B):  context fork -> CURRENT_TAU_ENV.set(env_B)
asyncio.create_task(traj_C):  context fork -> CURRENT_TAU_ENV.set(env_C)
asyncio.create_task(traj_D):  context fork -> CURRENT_TAU_ENV.set(env_D)

每条 trajectory 内部: Tool.execute -> CURRENT_TAU_ENV.get() -> env.step(Action)
不同 trajectory 之间: 天然隔离，互不干扰
```

### 3.2 TauBenchToolBase (src/envs/tau_bench_tools.py)

```
TauBenchToolBase(BaseTool)
├── create()            → no-op, 返回 new instance_id
├── execute()           → 从 contextvar 读 env, 调 env.step(Action)
├── calc_reward()       → 返回 0.0 (reward 由 Interaction 处理)
└── release()           → no-op (env 生命周期归 Interaction)
```

14 个静态子类: `TauBench_book_reservation_Tool`, `TauBench_calculate_Tool`, ..., `TauBench_update_reservation_passengers_Tool`

**为什么静态定义而不是 type() 动态生成**: cloudpickle (Ray/FSDP 跨进程) 对动态类序列化是 best-effort。14 行样板代码换 100% pickle 可靠性。

### 3.3 TauBenchInteraction (src/envs/tau_bench_interaction.py)

```
TauBenchInteraction(BaseInteraction)
├── start_interaction()    → get_env() + env.reset(), set contextvar
├── generate_response()    → 检测污染, 驱动 user simulator via env.step(RESPOND)
├── calculate_score()      → 返回 0/1 outcome reward
└── finalize_interaction() → 清理 _instance_dict
```

### 3.4 env 生命周期

| 事件 | 触发函数 | 操作 |
|---|---|---|
| Trajectory 开始 | `Interaction.start_interaction` | `get_env() + env.reset()`, `CURRENT_TAU_ENV.set(env)` |
| Assistant 有 tool_calls | `Tool.execute` | `CURRENT_TAU_ENV.get()` → `env.step(Action)` |
| Assistant 无 tool_calls | `Interaction.generate_response` | `env.step(RESPOND_ACTION)` → user reply |
| Trajectory 结束 | `Interaction.finalize_interaction` | 清理 `_instance_dict` |

### 3.5 污染处理

| 检测条件 | reward | 行为 |
|---|---|---|
| `</tool_response>` 或 `<tool_response>` 出现在 assistant content | 0.0 | 立即终止 trajectory |

### 3.6 数据格式: parquet

| 列名 | 类型 | 说明 |
|---|---|---|
| `prompt` | list[dict] | 只含 system message (date grounding) |
| `extra_info` | dict | index, task_id, split, interaction_kwargs |
| `data_source` | str | "tau_bench_airline" |
| `reward_model` | dict | {"ground_truth": ""} |
| `ability` | str | "tau_bench_airline" |

- 训练集: 40 行 (seen tasks, task ID 0-39)
- 验证集: 50 行 (all tasks, 含 split tag)
- `rollout.n` 由 veRL 在运行时展开

---

## §4 配置文件设计

### 4.1 tool_config (configs/tool_config/tau_bench_airline_tools.yaml)

自动生成 (`scripts/train/grpo/gen_tool_config.py`): 从 `env.tools_info` 读取 14 个 schema, 为每个 tool 创建条目:

```yaml
tools:
  - class_name: "src.envs.tau_bench_tools.TauBench_book_reservation_Tool"
    config:
      type: native
    tool_schema:
      type: function
      function:
        name: book_reservation
        ...
  # ... 其余 13 个 tool
```

### 4.2 interaction_config (configs/interaction_config/tau_bench_airline.yaml)

```yaml
interaction:
  - name: "tau_bench_airline"
    class_name: "src.envs.tau_bench_interaction.TauBenchInteraction"
    config:
      env_name: "airline"
      user_model: "Qwen/Qwen2.5-72B-Instruct-AWQ"
      user_base_url: "http://localhost:8001/v1"
      max_turns: 30
      reward_mode: "binary"
```

### 4.3 Mock GRPO 配置 (configs/train/mock/mock_grpo.yaml)

关键参数 (2x A800, 单卡 mock):

| 参数 | 值 | 说明 |
|---|---|---|
| `data.train_batch_size` | 16 | 每 step 16 个 prompt |
| `rollout.n` | 4 | group_size=4 |
| `rollout.temperature` | 0.7 | 采样温度 |
| `rollout.top_p` | 0.9 | nucleus sampling |
| `rollout.max_model_len` | 16384 | 16K 上下文约束 |
| `rollout.max_num_seqs` | 4 | 并发数 |
| `actor.lr` | 5e-6 | 学习率 |
| `actor.kl_loss_coef` | 0.01 | KL 散度惩罚系数 |
| `trainer.total_training_steps` | 5 | Mock: 5 step |
| `trainer.n_gpus_per_node` | 1 | Mock: 单卡 |

### 4.4 Vanilla GRPO 配置 (configs/train/grpo/vanilla_grpo.yaml)

关键参数 (2x A800, TP=2 双卡):

| 参数 | 值 | 说明 |
|---|---|---|
| `data.train_batch_size` | 4 | 每 step 4 个 prompt |
| `rollout.n` | 8 | group_size=8 |
| `rollout.tensor_model_parallel_size` | 2 | GPU0+GPU1 TP |
| `rollout.calculate_log_probs` | true | vLLM 计算 log_probs |
| `algorithm.rollout_correction.bypass_mode` | true | 跳过 FSDP actor 重算 |
| `actor.use_fused_kernels` | true | CUDA 融合内核 |
| `trainer.total_training_steps` | 500 | 完整训练 |
| `trainer.total_epochs` | 50 | 40 tasks x 50 / 4 batch = 500 steps |
| `trainer.save_freq` | 50 | 每 50 step 保存 checkpoint |
| `trainer.n_gpus_per_node` | 2 | 双卡 |

---

## §5 验收里程碑

### M1: 静态检查通过

| 检查项 | 通过标准 |
|---|---|
| veRL v0.6.1 安装成功 | `import verl; print(verl.__version__)` → 0.6.1 |
| Tool class 一致性 | `verify_tool_classes_match_env()` 返回 14 个 tool 名 |
| Interaction import | `from src.envs.tau_bench_interaction import TauBenchInteraction` 成功 |
| Parquet 生成 | `train.parquet` 存在, 40 行, 每行有 `interaction_kwargs.task_id` |
| Tool config 生成 | `tau_bench_airline_tools.yaml` 含 14 个 class_name |

### M2: 5-step Mock GRPO 不崩

| 检查项 | 通过标准 |
|---|---|
| 训练启动 | 不报 ImportError/ConfigError |
| Rollout 成功 | 每 step 产出 >= 16 条 trajectory |
| Reward 有值 | 至少 1 条 reward=1.0 |
| loss 有值 | `actor/loss` 不为 NaN |
| KL 有值 | `actor/kl_loss` 在 [0, 0.5] |
| 5 step 完成 | wall time < 2 hours |

### M3: 日志可诊断

| 检查项 | 通过标准 |
|---|---|
| SwanLab 日志齐全 | actor/loss, kl_loss, reward_mean, response_length, num_turns |
| 无 NaN | 所有 metric 在 5 step 内无 NaN |
| num_turns 合理 | 平均 5-15 turn |
| checkpoint 可保存 | step 5 时能产出可 load 的 LoRA |

**M3 通过后, 开启 500 step 正式 vanilla GRPO, 进入 `vanilla_grpo_diagnosis.md` 的产出阶段。**

---

## §6 风险与降级预案

### 6.1 vLLM multi-turn + tool parsing 不稳定

**表现**: rollout 时 `tool_calls` 字段为 None 但 content 里有 `<tool_call>` 标签。

**降级**: 切 SGLang (`actor_rollout_ref.rollout.name` 从 `"vllm"` 改为 `"sglang"`)。

### 6.2 72B-AWQ user sim 被 GRPO rollout 压崩

**表现**: GPU 的 72B vLLM server OOM / 响应超时。

**降级**:
- Plan A: `max-num-seqs=2`, 牺牲吞吐换稳定
- Plan B: group_size 4→2, 对 GRPO variance 不利但放大 reward 稀疏信号
- Plan C: user sim 切到更小模型

### 6.3 KL 初始爆炸

**表现**: step 1-2 的 `kl_loss` > 1.0。

**降级**: 确认 ref model 指向 SFT checkpoint (而非 base), 或将 `kl_loss_coef` 临时降到 0.001。

### 6.4 contextvar 边界情况

**场景 A (跨线程调用)**: 如果 ToolAgentLoop 内部通过 `run_in_executor` 把 Tool.execute 调到另一个线程, contextvar 可能丢失。

**检测**: 在 `start_interaction` 和 `Tool.execute` 里打印 `id(env)`, 对照是否一致。

**降级**: 加 ownership check — state 里存 `request_id`, Tool.execute 验证。

---

## §7 明确排除的事 (不做清单)

1. 不自己实现 AgentLoopBase (复用 veRL ToolAgentLoop)
2. 不做 reward shaping (vanilla GRPO 用纯 outcome reward)
3. 不做 turn-level advantage (后续改进内容)
4. 不做 PRM (后续改进内容)
5. 不测 retail (只关注 airline)
6. 不换 Qwen2.5 家族
7. 不改 `pass_k_eval.run_eval` (复用现有评测代码)

---

## 附录 A: 锁定参数表

| 参数 | 值 | 可变更条件 |
|---|---|---|
| RL 框架 | veRL v0.6.1 | 硬阻塞才切 |
| Rollout backend | vLLM | 按 §6.1 切 SGLang |
| Policy model | Qwen2.5-7B-Instruct + SFT LoRA merged | 不变 |
| Ref model | 同 policy 初始值 | 不变 |
| User sim | Qwen2.5-72B-Instruct-AWQ @ port 8001 | 按 §6.2 降级 |
| Group size | 4 (mock) / 8 (full) | 显存不足降到 2 |
| Actor lr | 5e-6 | 不变 |
| KL loss coef | 0.01 | 按 §6.3 临时降到 0.001 |
| Max prompt length | 4096 (mock) / 8192 (full) | 不变 |
| Max response length | 12288 | 不变 |
| Rollout temperature | 0.7 | 不变 |
| Rollout top_p | 0.9 | 不变 |
| 污染处理 | reward=0 + terminate | 不变 |
| env 共享机制 | contextvars 隐式共享 | 硬阻塞时切方案 C 变体 |
| Parquet 列 | 不含 traj_uid | 不变 |

## 附录 B: Day 1-3 可执行命令

```bash
# ===== Day 1: 环境 + 配置 =====
# 1. 搭建环境
bash setup.sh
conda activate agentrl

# 2. 生成 tool config
python scripts/train/grpo/gen_tool_config.py \
    --env airline \
    --output configs/tool_config/tau_bench_airline_tools.yaml

# 3. 生成训练 parquet
python scripts/train/grpo/build_grpo_parquet.py \
    --seen-task-ids "0,1,2,...,39" \
    --output-train experiments/vanilla_mock/train.parquet \
    --output-val experiments/vanilla_mock/val.parquet

# ===== Day 2: Mock GRPO 5 step =====
# 前置: 启动 72B user sim + 7B policy vLLM servers

# Mock GRPO
bash scripts/train/mock/run_vanilla_grpo_mock.sh 2>&1 | tee experiments/vanilla_mock/training.log

# ===== Day 3: 验证 =====
# 1. 检查 NaN
grep -E "nan|NaN" experiments/vanilla_mock/training.log || echo "[PASS] no NaN"

# 2. 验证 checkpoint
python scripts/test/merge_fsdp_to_hf.py --verify \
    --path experiments/vanilla_mock/checkpoints/step_5
```

## 附录 C

完成后需要产出的文档:
- `docs/vanilla_grpo/vanilla_grpo_diagnosis.md` — 诊断 4 类核心问题 (reward 稀疏 / credit misassignment / 长度-entropy 漂移 / KL 失控)
- 本文档与 `vanilla_grpo_diagnosis.md` 的边界: **本文档定义 pipeline 怎么搭, diagnosis 记录跑起来之后观察到什么**
