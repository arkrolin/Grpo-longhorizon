# Vanilla GRPO 工程优化

> 记录在 2x A800 上跑 vanilla GRPO 的工程优化技巧。

---

## 1. TP=2 显存分布

GPU0+GPU1 做 Tensor Parallelism (TP=2), 7B 模型的 vLLM pool + FSDP all_gather + logits 峰值同时落在 2 张卡上, 比单卡承担更低峰值。

## 2. bypass_mode + calculate_log_probs

vLLM 在 rollout 时计算 log_probs, `bypass_mode=true` 跳过 FSDP actor 重算 `compute_log_prob`, 节省 20-40GB 峰值显存。

## 3. use_fused_kernels

CUDA 融合内核将 logits + pd 峰值从 ~28GB 降到 ~2GB, 在 cross_entropy_loss 内完成计算。

## 4. 显存调优

| 参数 | 值 | 说明 |
|---|---|---|
| `gpu_memory_utilization` | 0.50 | 给 FSDP 留空间 |
| `max_num_seqs` | 12 | 并发数 |
| `ppo_micro_batch_size_per_gpu` | 2 | 保守值 |
| `ref.log_prob_micro_batch_size_per_gpu` | 4 | ref 计算用 |

## 5. 数据集迭代

`total_epochs: 50` 让 40 行 parquet 能产生 500 step: 40 x 50 / 4 (batch_size) = 500。

## 6. Per-step 耗时估算

| 阶段 | 耗时 | 占比 |
|---|---|---|
| Rollout | ~720s | 86% |
| Ref log_prob | ~27s | 3% |
| Actor update | ~93s | 11% |
| **Total** | **~840s** | **100%** |

500 步预计 ~117 小时 (~5 天)。
