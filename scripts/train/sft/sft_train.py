"""
LoRA SFT 训练
基于 transformers + peft，用 TrajectorySFTDataset (已处理好 loss mask 的 multi-turn 数据)

关键设计:
- LoRA r=16, alpha=32, target_modules 覆盖 Qwen2.5 全 linear
- bf16 训练 + gradient checkpointing
- 只对 assistant turn 计算 loss

用法:
    python scripts/train/sft/sft_train.py --config configs/train/sft/sft_airline_lora.yaml
"""
import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent
while not (_PROJECT_ROOT / "src").is_dir():
    _PROJECT_ROOT = _PROJECT_ROOT.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from functools import partial

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, TaskType, get_peft_model

from src.training.sft_dataset import TrajectorySFTDataset, collate_fn_padding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"加载 tokenizer: {cfg['model']['name_or_path']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    train_ds = TrajectorySFTDataset(
        jsonl_path=cfg["data"]["train_jsonl"],
        tokenizer=tokenizer,
        tools=None,
        max_length=cfg["data"]["max_length"],
    )
    if len(train_ds) == 0:
        raise RuntimeError("训练集为空，先运行 collect_sft_data.py")

    eval_ds = None
    if cfg["data"].get("eval_jsonl"):
        eval_ds = TrajectorySFTDataset(
            jsonl_path=cfg["data"]["eval_jsonl"],
            tokenizer=tokenizer,
            tools=None,
            max_length=cfg["data"]["max_length"],
        )

    print(f"加载 base 模型: {cfg['model']['name_or_path']}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name_or_path"],
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["model"].get("attn_impl", "flash_attention_2"),
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"].get("dropout", 0.05),
        bias="none",
        target_modules=cfg["lora"]["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    output_dir = cfg["output"]["dir"]
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train_config.yaml"), "w") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    targs = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["train"]["num_epochs"],
        per_device_train_batch_size=cfg["train"]["per_device_batch_size"],
        gradient_accumulation_steps=cfg["train"]["grad_accum_steps"],
        learning_rate=cfg["train"]["lr"],
        lr_scheduler_type=cfg["train"].get("lr_scheduler", "cosine"),
        warmup_ratio=cfg["train"].get("warmup_ratio", 0.03),
        weight_decay=cfg["train"].get("weight_decay", 0.0),
        max_grad_norm=cfg["train"].get("max_grad_norm", 1.0),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg["train"].get("logging_steps", 5),
        save_strategy=cfg["train"].get("save_strategy", "epoch"),
        save_total_limit=cfg["train"].get("save_total_limit", 3),
        eval_strategy="epoch" if eval_ds is not None else "no",
        report_to="none",
        run_name=cfg["train"].get("run_name", "sft_airline_lora"),
        seed=cfg["train"].get("seed", 42),
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    callbacks = []
    logger_cfg = cfg.get("logger", {})
    if logger_cfg.get("backend") == "swanlab":
        from swanlab.integration.transformers import SwanLabCallback
        swanlab_cb = SwanLabCallback(
            project=logger_cfg.get("project", "Grpo-longhorizon"),
            experiment_name=cfg["train"].get("run_name", "sft_airline_lora"),
        )
        callbacks.append(swanlab_cb)
        print(f"[logger] swanlab enabled")

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=train_ds, eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=partial(collate_fn_padding, pad_token_id=tokenizer.pad_token_id),
        callbacks=callbacks,
    )

    train_result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    summary = {
        "train_loss": train_result.training_loss,
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "n_train_examples": len(train_ds),
    }
    with open(os.path.join(output_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print("=== SFT 训练完成 ===")
    print(f"LoRA adapter: {output_dir}")
    print(f"Next: python scripts/train/sft/merge_lora.py --base {cfg['model']['name_or_path']} --adapter {output_dir} --out {output_dir}_merged")


if __name__ == "__main__":
    main()
