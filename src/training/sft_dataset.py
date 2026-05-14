"""
SFT Dataset: 把 OpenAI 格式的 multi-turn trajectory 转成 Qwen2.5 训练样本

核心方法 ("渲染两次取 diff"):
  对每条 trajectory，遍历 messages 的 assistant turn:
    full_ids   = tokenize(apply_chat_template(messages[:i+1], add_generation_prompt=False))
    prefix_ids = tokenize(apply_chat_template(messages[:i],   add_generation_prompt=True))
    full_ids 的 [len(prefix_ids):] 部分就是这一轮 assistant 的所有 token
  只有 assistant turn 计入 loss，user/system/tool turn 全部 mask
"""
from __future__ import annotations
import json
from typing import Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


IGNORE_INDEX = -100


def build_supervised_example(
    messages: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    tools: Optional[list[dict]] = None,
    max_length: int = 8192,
) -> Optional[dict]:
    """把一条 trajectory 渲染成 (input_ids, labels, attention_mask)"""
    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_indices:
        return None

    try:
        full_text = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False,
        )
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    except Exception as e:
        print(f"[skip] apply_chat_template 失败: {type(e).__name__}: {e}")
        return None

    if len(full_ids) > max_length:
        return None

    labels = [IGNORE_INDEX] * len(full_ids)

    for ai in assistant_indices:
        try:
            prefix_text = tokenizer.apply_chat_template(
                messages[:ai], tools=tools, tokenize=False,
                add_generation_prompt=True,
            )
            with_assistant_text = tokenizer.apply_chat_template(
                messages[:ai + 1], tools=tools,
                tokenize=False, add_generation_prompt=False,
            )
        except Exception as e:
            print(f"[skip] prefix 渲染失败 ai={ai}: {type(e).__name__}: {e}")
            return None

        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        with_assistant_ids = tokenizer(with_assistant_text, add_special_tokens=False)["input_ids"]

        start = len(prefix_ids)
        end = len(with_assistant_ids)

        if end > len(full_ids) or start >= len(full_ids):
            continue
        actual_end = min(end, len(full_ids))
        for j in range(start, actual_end):
            labels[j] = full_ids[j]

    n_label_tokens = sum(1 for x in labels if x != IGNORE_INDEX)
    if n_label_tokens < 5:
        return None

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
        "n_label_tokens": n_label_tokens,
        "n_total_tokens": len(full_ids),
    }


class TrajectorySFTDataset(Dataset):
    """从 train.jsonl 读 trajectory，渲染成训练样本"""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: PreTrainedTokenizerBase,
        tools: Optional[list[dict]] = None,
        max_length: int = 8192,
        verbose: bool = True,
    ):
        self.tokenizer = tokenizer
        self.tools = tools
        self.max_length = max_length

        raw = []
        with open(jsonl_path) as f:
            for line in f:
                raw.append(json.loads(line))

        self.examples: list[dict] = []
        n_skipped_empty, n_skipped_long, n_skipped_other = 0, 0, 0

        for r in raw:
            msgs = r["messages"]
            ex = build_supervised_example(msgs, tokenizer, tools=tools, max_length=max_length)
            if ex is None:
                try:
                    full_text = tokenizer.apply_chat_template(
                        msgs, tools=tools, tokenize=False, add_generation_prompt=False)
                    if len(tokenizer(full_text)["input_ids"]) > max_length:
                        n_skipped_long += 1
                    else:
                        n_skipped_empty += 1
                except Exception:
                    n_skipped_other += 1
                continue
            ex["task_id"] = r.get("task_id", -1)
            self.examples.append(ex)

        if verbose:
            print(f"[Dataset] 加载 {jsonl_path}")
            print(f"  原始 trajectory:   {len(raw)}")
            print(f"  保留 example:      {len(self.examples)}")
            print(f"  丢弃-超长:         {n_skipped_long}")
            print(f"  丢弃-无 label:     {n_skipped_empty}")
            print(f"  丢弃-其他:         {n_skipped_other}")
            if self.examples:
                avg_total = sum(e["n_total_tokens"] for e in self.examples) / len(self.examples)
                avg_label = sum(e["n_label_tokens"] for e in self.examples) / len(self.examples)
                print(f"  平均总 token:       {avg_total:.0f}")
                print(f"  平均 label token:   {avg_label:.0f} ({avg_label/avg_total:.1%})")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "labels": torch.tensor(ex["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(ex["attention_mask"], dtype=torch.long),
        }


def collate_fn_padding(batch: list[dict], pad_token_id: int) -> dict:
    """右 padding 到 batch 内最长长度"""
    max_len = max(b["input_ids"].size(0) for b in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bs, max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        labels[i, :L] = b["labels"]
        attention_mask[i, :L] = b["attention_mask"]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
