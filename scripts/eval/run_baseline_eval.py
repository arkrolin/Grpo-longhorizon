"""
Baseline 评测入口: 评测 vanilla Qwen2.5-7B-Instruct 在 tau-bench airline 上的表现
用法:
    # Step 1: 先启动 vLLM server
    bash scripts/vllm_server/7b.sh   # terminal 1: policy (GPU 0)
    bash scripts/vllm_server/72b.sh  # terminal 2: user sim (GPU 1)

    # Step 2: 跑评测
    python scripts/eval/run_baseline_eval.py --config configs/baseline_airline.yaml

    # Smoke test (快速验证):
    python scripts/eval/run_baseline_eval.py --config configs/baseline_airline.yaml --tiny
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import yaml
import os

from src.envs.tau_bench_wrapper import TauBenchWrapper
from src.models.vllm_policy import VLLMPolicy
from src.evaluation.pass_k_eval import run_eval

os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--tiny", action="store_true",
                        help="快速 smoke test: 只跑 2 个任务,每个采 2 次")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.tiny:
        cfg["eval"]["num_tasks"] = 2
        cfg["eval"]["num_samples_per_task"] = 2
        cfg["eval"]["num_workers"] = 2
        cfg["output"]["dir"] += "_tiny"

    wrapper = TauBenchWrapper(
        env_name=cfg["env"]["name"],
        user_strategy=cfg["env"]["user_strategy"],
        user_model=cfg["env"]["user_model"],
        user_provider=cfg["env"]["user_provider"],
        user_base_url=cfg["env"].get("user_base_url"),
        task_split=cfg["env"]["task_split"],
    )

    shared_policy = VLLMPolicy(**cfg["policy"])

    def policy_factory():
        return shared_policy

    report = run_eval(
        wrapper=wrapper,
        policy_factory=policy_factory,
        num_tasks=cfg["eval"]["num_tasks"],
        num_samples_per_task=cfg["eval"]["num_samples_per_task"],
        max_turns=cfg["eval"]["max_turns"],
        num_workers=cfg["eval"]["num_workers"],
        output_dir=cfg["output"]["dir"],
    )

    print(f"\n报告已保存到: {cfg['output']['dir']}/eval_report.json")


if __name__ == "__main__":
    main()
