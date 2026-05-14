"""
合并 LoRA adapter 到 base 模型
用法:
    python scripts/train/sft/merge_lora.py \
        --base models/Qwen2.5-7B-Instruct \
        --adapter experiments/sft_lora \
        --out experiments/sft_lora_merged
"""
import argparse
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"加载 base: {args.base}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    print(f"加载 adapter: {args.adapter}")
    model = PeftModel.from_pretrained(base, args.adapter)

    print("合并中...")
    merged = model.merge_and_unload()
    print(f"保存到: {args.out}")
    merged.save_pretrained(args.out, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    tokenizer.save_pretrained(args.out)

    for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "vocab.json", "merges.txt"]:
        src = os.path.join(args.base, fname)
        dst = os.path.join(args.out, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)

    print(f"\nDone. Merged model: {args.out}")


if __name__ == "__main__":
    main()
