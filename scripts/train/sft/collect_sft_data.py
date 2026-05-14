"""
SFT 数据采集: 用 Qwen2.5-72B-Instruct-AWQ 在 tau-bench airline 上 best-of-N 采集 SFT 数据

设计:
1. 72B-AWQ 当 policy 跑 trajectory 采集 (GPU 0, port 8000)
2. user simulator 也用 72B-AWQ (GPU 1, port 8001)
3. 每个 task 跑 best_of=16 次，保留 success=True 的干净 trajectory
4. 被截断污染的 trajectory 进 contaminated 桶，永不进 train.jsonl
5. 断点续跑：每个 task 一个 jsonl

用法:
    bash scripts/vllm_server/72b.sh   # GPU 0: 72B policy (port 8000)
    bash scripts/vllm_server/72b.sh   # GPU 1: 72B user sim (port 8001, 改端口)
    python scripts/train/sft/collect_sft_data.py --config configs/train/sft/sft_collect_airline.yaml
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
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
from tqdm import tqdm

from src.envs.tau_bench_wrapper import TauBenchWrapper, TrajectoryResult
from src.models.vllm_policy import VLLMPolicy

os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def make_policy(cfg: dict, temperature: float) -> VLLMPolicy:
    return VLLMPolicy(
        model_name=cfg["policy"]["model_name"],
        base_url=cfg["policy"]["base_url"],
        api_key="EMPTY",
        temperature=temperature,
        top_p=cfg["policy"]["top_p"],
        max_tokens=cfg["policy"]["max_tokens"],
    )


def collect_one_task(task_idx: int, wrapper: TauBenchWrapper, cfg: dict, output_dir: Path) -> dict:
    out_file = output_dir / f"task_{task_idx:04d}.jsonl"
    meta_file = output_dir / f"task_{task_idx:04d}.meta.json"
    contaminated_file = output_dir / f"task_{task_idx:04d}_contaminated.jsonl"

    if meta_file.exists():
        with open(meta_file) as f:
            return json.load(f)

    best_of_n = cfg["collect"]["best_of_n"]
    max_turns = cfg["collect"]["max_turns"]
    temps = cfg["collect"]["temperatures"]
    assert len(temps) == best_of_n

    successes: list[tuple[TrajectoryResult, int, float]] = []
    contaminated: list[tuple[TrajectoryResult, int, float]] = []
    all_attempts_summary = []

    for sample_idx in range(best_of_n):
        temp = temps[sample_idx]
        policy = make_policy(cfg, temperature=temp)
        try:
            traj = wrapper.run_single_task(task_idx, policy, max_turns=max_turns)
        except Exception as e:
            all_attempts_summary.append({
                "sample_idx": sample_idx, "temperature": temp,
                "success": False, "reward": 0.0,
                "num_turns": 0, "num_tool_calls": 0,
                "error": f"OUTER_EXCEPTION: {type(e).__name__}: {e}",
            })
            continue

        is_contaminated = traj.was_contaminated_from_turn is not None
        all_attempts_summary.append({
            "sample_idx": sample_idx, "temperature": temp,
            "success": traj.success, "reward": traj.reward,
            "num_turns": traj.num_turns, "num_tool_calls": traj.num_tool_calls,
            "error": traj.error,
            "was_contaminated": is_contaminated,
            "contaminated_from_turn": traj.was_contaminated_from_turn,
        })

        if is_contaminated:
            contaminated.append((traj, sample_idx, temp))
        elif traj.success:
            successes.append((traj, sample_idx, temp))

    with open(out_file, "w") as f:
        for traj, sample_idx, temp in successes:
            f.write(json.dumps({
                "task_id": traj.task_id, "sample_idx": sample_idx,
                "temperature": temp, "success": traj.success,
                "reward": traj.reward, "num_turns": traj.num_turns,
                "num_tool_calls": traj.num_tool_calls,
                "messages": traj.raw_messages,
            }, ensure_ascii=False) + "\n")

    with open(contaminated_file, "w") as f:
        for traj, sample_idx, temp in contaminated:
            f.write(json.dumps({
                "task_id": traj.task_id, "sample_idx": sample_idx,
                "temperature": temp, "success": traj.success,
                "reward": traj.reward, "num_turns": traj.num_turns,
                "num_tool_calls": traj.num_tool_calls,
                "was_contaminated_from_turn": traj.was_contaminated_from_turn,
                "messages": traj.raw_messages,
            }, ensure_ascii=False) + "\n")

    meta = {
        "task_id": task_idx, "best_of_n": best_of_n,
        "num_successes": len(successes), "num_contaminated": len(contaminated),
        "any_success": len(successes) > 0,
        "attempts": all_attempts_summary,
    }
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--task-range", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.tiny:
        cfg["collect"]["best_of_n"] = 2
        cfg["collect"]["temperatures"] = [0.0, 0.8]
        cfg["output"]["dir"] = cfg["output"]["dir"] + "_tiny"

    output_dir = Path(cfg["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "collect_config.yaml", "w") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    wrapper = TauBenchWrapper(
        env_name=cfg["env"]["name"],
        user_strategy=cfg["env"]["user_strategy"],
        user_model=cfg["env"]["user_model"],
        user_provider=cfg["env"]["user_provider"],
        user_base_url=cfg["env"].get("user_base_url"),
        task_split=cfg["env"]["task_split"],
    )

    if args.task_range:
        if ":" in args.task_range:
            lo, hi = args.task_range.split(":")
            task_ids = list(range(int(lo), int(hi)))
        else:
            task_ids = [int(x) for x in args.task_range.split(",")]
    else:
        total = wrapper.get_num_tasks()
        task_ids = list(range(2)) if args.tiny else list(range(total))

    print(f"=== SFT 数据采集 ===")
    print(f"env:        {cfg['env']['name']}")
    print(f"policy:     {cfg['policy']['model_name']} @ {cfg['policy']['base_url']}")
    print(f"user sim:   {cfg['env']['user_model']} @ {cfg['env'].get('user_base_url')}")
    print(f"tasks:      {len(task_ids)}")
    print(f"best_of_n:  {cfg['collect']['best_of_n']}")
    print(f"output:     {output_dir}")

    t0 = time.time()
    num_workers = cfg["collect"]["num_workers"]
    all_meta: list[dict] = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(collect_one_task, t, wrapper, cfg, output_dir): t
            for t in task_ids
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Collecting"):
            t = futures[fut]
            try:
                meta = fut.result()
                all_meta.append(meta)
            except Exception as e:
                print(f"[ERROR] task {t} 整体失败: {e}")

    all_meta.sort(key=lambda x: x["task_id"])
    num_tasks_with_success = sum(1 for m in all_meta if m["any_success"])
    total_successes = sum(m["num_successes"] for m in all_meta)
    total_contaminated = sum(m["num_contaminated"] for m in all_meta)
    dropped_tasks = [m["task_id"] for m in all_meta if not m["any_success"]]

    # seen / unseen split
    holdout_size = cfg["collect"].get("holdout_size", 0)
    if holdout_size > 0 and len(task_ids) > holdout_size:
        stride = len(task_ids) / holdout_size
        holdout_ids = sorted({task_ids[int(i * stride)] for i in range(holdout_size)})
        holdout_ids = sorted(set(holdout_ids))[:holdout_size]
        seen_ids = [t for t in task_ids if t not in holdout_ids]
    else:
        holdout_ids, seen_ids = [], list(task_ids)

    split_file = output_dir / "split.json"
    with open(split_file, "w") as f:
        json.dump({
            "seen_task_ids": seen_ids, "unseen_task_ids": holdout_ids,
            "split_strategy": "stratified_by_stride", "total_tasks": len(task_ids),
        }, f, indent=2)

    train_file = output_dir / "train.jsonl"
    holdout_file = output_dir / "holdout_train.jsonl"
    n_train_traj, n_holdout_traj = 0, 0
    with open(train_file, "w") as f_train, open(holdout_file, "w") as f_hold:
        for t in task_ids:
            tf = output_dir / f"task_{t:04d}.jsonl"
            if not tf.exists():
                continue
            target_f = f_train if t in seen_ids else f_hold
            with open(tf) as fin:
                for line in fin:
                    target_f.write(line)
                    if t in seen_ids:
                        n_train_traj += 1
                    else:
                        n_holdout_traj += 1

    summary = {
        "env": cfg["env"]["name"],
        "policy_model": cfg["policy"]["model_name"],
        "best_of_n": cfg["collect"]["best_of_n"],
        "num_tasks_attempted": len(all_meta),
        "num_tasks_with_success": num_tasks_with_success,
        "total_success_trajectories": total_successes,
        "total_contaminated_trajectories": total_contaminated,
        "dropped_tasks": dropped_tasks,
        "seen_task_ids": seen_ids,
        "unseen_task_ids": holdout_ids,
        "n_train_trajectories": n_train_traj,
        "n_holdout_trajectories": n_holdout_traj,
        "elapsed_seconds": time.time() - t0,
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print()
    print("=== 采集完成 ===")
    print(f"task 覆盖率: {num_tasks_with_success}/{len(all_meta)}")
    print(f"成功 trajectory: {total_successes}")
    print(f"训练轨迹 → {train_file} ({n_train_traj} 条)")
    print(f"seen: {len(seen_ids)}, unseen: {len(holdout_ids)}")
    print(f"耗时: {summary['elapsed_seconds']:.0f}s")


if __name__ == "__main__":
    main()
