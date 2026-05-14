# SFT 数据收集优化

> 记录使用 Qwen2.5-72B-Instruct-AWQ 收集 SFT 训练数据的工程细节。

*(待 SFT 阶段实施时填充)*

---

## 关键约束

- Context length: 16K (AWQ 在 >16K 时有 CUDA 非法内存访问)
- Quantization: awq_marlin (native AWQ 在 24K+ 有内核 bug)
- Best-of-N sampling: 16 (补偿长时间轨迹的过滤损失)
- Max tokens per step: 768 (防止截断 JSON tool call)

## GPU 部署

- Policy @ GPU0 (4 seqs, 8K-14K context)
- User Sim @ GPU1 (8 seqs, 2K-4K context)

## 级联故障链

当 max_tokens=512 太紧时: 截断 JSON tool call → 无 tool_calls 被解析 → 模型被当作 respond → user sim 困惑 → 交互延长 → context 超过 14K → 截断 → 污染 → 轨迹被丢弃。
