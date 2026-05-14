# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

GRPO (Group Relative Policy Optimization) training for long-horizon multi-tool conversational agents on the tau-bench airline benchmark. Trains Qwen2.5-7B-Instruct with LoRA using veRL v0.6.1 + vLLM V1, with a Qwen2.5-72B-Instruct-AWQ user simulator. Requires 2x NVIDIA A800-80GB.

## Environment

```bash
conda activate agentrl
export VLLM_USE_V1=1 HF_HUB_OFFLINE=1 OPENAI_API_KEY=dummy
```

Install: `bash setup.sh` (uses uv with tsinghua mirrors).

## Core architecture: contextvar-based env sharing

The central design decision (documented in `docs/vanilla_grpo/verl_rollout_design.md` §2.2):

- `TauBenchInteraction` (`src/envs/tau_bench_interaction.py`) creates a fresh tau-bench env per trajectory and stores it in `contextvars.ContextVar`. It drives the user simulator via `env.step(RESPOND_ACTION)`.
- `TauBenchToolBase` subclasses (`src/envs/tau_bench_tools.py`, 14 static classes like `TauBench_book_reservation_Tool`) read the env from the same contextvar and call `env.step(Action)`.
- veRL's `ToolAgentLoop` runs each trajectory in its own asyncio task, so contextvars are naturally isolated across concurrent rollouts.
- Static tool classes exist because dynamic `type()` generation breaks cloudpickle serialization in Ray/FSDP scenarios.

## veRL three-layer extension model

| Abstraction | Project implementation | Role |
|---|---|---|
| `BaseInteraction` | `src/envs/tau_bench_interaction.py::TauBenchInteraction` | User sim replies, contamination detection, outcome reward |
| `BaseTool` | `src/envs/tau_bench_tools.py::TauBenchToolBase` + 14 static subclasses | Tool schema + execution via env |
| AgentLoop | Reused: veRL's built-in `ToolAgentLoop` | Trajectory orchestration |

The project does NOT implement a custom AgentLoop.

## Key scripts and flows

**SFT pipeline:**
1. Start 72B vLLM servers: `bash scripts/vllm_server/72b.sh` (policy on port 8000, user sim on port 8001)
2. Collect data: `python scripts/train/sft/collect_sft_data.py --config configs/train/sft/sft_collect_airline.yaml`
3. Train LoRA: `python scripts/train/sft/sft_train.py --config configs/train/sft/sft_airline_lora.yaml`
4. Merge: `python scripts/train/sft/merge_lora.py --base models/Qwen2.5-7B-Instruct --adapter experiments/sft_lora --out experiments/sft_lora_merged`

**GRPO data prep:**
```bash
python scripts/train/grpo/gen_tool_config.py   # generates configs/tool_config/tau_bench_airline_tools.yaml
python scripts/train/grpo/build_grpo_parquet.py --seen-task-ids "0,1,...,39" --output-train experiments/vanilla_mock/train.parquet --output-val experiments/vanilla_mock/val.parquet
```
Parquet rows: train = seen tasks only, val = all 50 tasks tagged seen/unseen. Each row has `prompt`, `extra_info` (task_id, split, interaction_kwargs), `data_source`, `reward_model`, `ability`.

**GRPO training:**
- Mock (3-5 step pipeline validation, single GPU): `bash scripts/train/mock/run_vanilla_grpo_mock.sh`
- Full (500 step, TP=2 dual GPU): `bash scripts/train/grpo/run_vanilla.sh`

Training entry point: `python -m verl.trainer.main_ppo --config-path=configs --config-name=<config_name>`

**Evaluation:**
- Start 7B policy server: `bash scripts/vllm_server/7b.sh` (port 8000)
- Baseline eval: `python scripts/eval/run_baseline_eval.py --config configs/baseline_airline.yaml`
- Batch eval across checkpoints: `bash scripts/eval/eval_vanilla.sh`

## Configuration

Hydra-based (Hydra + OmegaConf). Config hierarchy:
```
configs/
  train/grpo/vanilla_grpo.yaml       # Full 500-step GRPO (TP=2)
  train/mock/mock_grpo.yaml           # 3-step mock for pipeline validation
  train/sft/sft_airline_lora.yaml     # LoRA SFT training
  train/sft/sft_collect_airline.yaml  # SFT data collection
  tool_config/tau_bench_airline_tools.yaml   # Auto-generated, 14 tool entries
  interaction_config/tau_bench_airline.yaml  # Points to TauBenchInteraction class
  baseline_airline.yaml               # Baseline eval config
```

GRPO configs inherit from veRL's `ppo_trainer` via `defaults: [ppo_trainer, _self_]`. Key training knobs: `rollout.n` (group size), `actor.optim.lr`, `actor.kl_loss_coef`, `rollout.temperature`, `trainer.total_training_steps`.

## Running tests

```bash
pytest src/envs/tests/test_reward_design.py -v
```

## Important constraints

- **No reward shaping in vanilla GRPO**: reward mode is `"binary"` (pure outcome 0/1). Process reward (PRM-Lite) functions exist in `tau_bench_interaction.py` but are gated behind `reward_mode`. The test file tests those PRM functions.
- **Contamination detection**: assistant outputs containing `<tool_response>` or `</tool_response>` (forbidden template tokens) immediately terminate the trajectory with reward=0.
- **Loop detection**: trajectories are terminated if the same (tool_name, arguments) pair repeats 3+ times in a 20-call window (`tau_bench_wrapper.py:163-170`).
- **Date grounding**: system prompt anchors dates to 2024-05-15 because Qwen2.5-7B defaults unqualified dates to 2023.
- **Seen/unseen split**: train set contains only "seen" task IDs (those the 72B teacher successfully collected SFT data for). Eval reports split metrics for covered/uncovered/unseen.
- Models are stored in `models/` (gitignored), experiment outputs in `experiments/` (gitignored except `.gitkeep`).
- `src/models/vllm_policy.py` is imported by eval scripts but does not yet exist in the repo — it is a pending implementation.
