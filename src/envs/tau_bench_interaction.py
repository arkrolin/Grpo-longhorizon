"""
TauBenchInteraction: veRL BaseInteraction 的 τ-bench 实现。

职责:
1. 每条 trajectory 创建独立的 τ-bench env 实例(task_id 从 interaction_kwargs 传入)
2. 把 env 和 state 绑到当前 asyncio task 的 contextvar(让 Tool 能读到)
3. 驱动 user simulator(通过 env.step(RESPOND_ACTION))
4. 检测污染 trajectory(assistant 输出含 forbidden template token),直接终止

Vanilla GRPO 使用 reward_mode="binary" (纯 outcome reward 0/1)。
PRM-Lite 等后续改进通过 reward_mode 切换。
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from verl.interactions.base import BaseInteraction

from src.envs.tau_bench_context import (
    CURRENT_TAU_ENV,
    CURRENT_TAU_STATE,
    CURRENT_ASSISTANT_CONTENT,
    make_initial_state,
)

def record_assistant_content(content: str) -> None:
    """ToolAgentLoop 在调用 tool.execute 前记录当前 turn 的 assistant content。
    TauBenchTool.execute 读取此值存入 action_history，用于 cheap reasoning 检测。"""
    CURRENT_ASSISTANT_CONTENT.set(content)


logger = logging.getLogger(__name__)

# 与 src/models/vllm_policy.py 的 FORBIDDEN_TEMPLATE_TOKENS 保持一致
FORBIDDEN_TEMPLATE_TOKENS = ["</tool_response>", "<tool_response>"]


def _has_forbidden_token(content: str) -> bool:
    if not content:
        return False
    return any(tok in content for tok in FORBIDDEN_TEMPLATE_TOKENS)


def _extract_latest_assistant_content(messages: list[dict]) -> str:
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "assistant":
            return m.get("content", "") or ""
    return ""


class TauBenchInteraction(BaseInteraction):
    """τ-bench user simulator 在 veRL 侧的适配层。"""

    def __init__(self, config: dict):
        super().__init__(config)
        self.env_name: str = config.get("env_name", "airline")
        self.user_strategy: str = config.get("user_strategy", "llm")
        self.user_model: str = config.get(
            "user_model", "Qwen/Qwen2.5-72B-Instruct-AWQ"
        )
        self.user_provider: str = config.get("user_provider", "openai")
        self.user_base_url: str = config.get(
            "user_base_url", "http://localhost:8001/v1"
        )
        self.task_split: str = config.get("task_split", "test")
        self.max_turns: int = int(config.get("max_turns", 30))

        # Vanilla GRPO: binary reward only
        self.reward_mode: str = config.get("reward_mode", "binary")
        logger.info(f"[TauBenchInteraction] reward_mode={self.reward_mode}")

        self._instance_dict: dict[str, dict] = {}

    def _compute_reward(self, state: dict) -> float:
        """Binary outcome reward: success=1.0, failure=0.0"""
        return 1.0 if state["total_reward"] >= 1.0 else 0.0

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        task_id: int = 0,
        **kwargs,
    ) -> str:
        """
        ToolAgentLoop 里每条 trajectory 开始时调用一次。
        在这里创建 env 实例并绑定到 contextvar。

        Args:
            instance_id: ToolAgentLoop 生成的 request_id (trajectory-unique uuid)。
            task_id: 从 parquet 的 extra_info.interaction_kwargs.task_id 读出的 task index。
        """
        if instance_id is None:
            instance_id = str(uuid.uuid4())

        from tau_bench.envs import get_env

        task_id_int = int(task_id)
        env = get_env(
            env_name=self.env_name,
            user_strategy=self.user_strategy,
            user_model=self.user_model,
            user_provider=self.user_provider,
            user_api_base=self.user_base_url,
            task_split=self.task_split,
            task_index=task_id_int,
        )
        env.reset(task_index=task_id_int)

        state = make_initial_state(task_id_int)

        # 绑定到当前 asyncio task 的 context
        CURRENT_TAU_ENV.set(env)
        CURRENT_TAU_STATE.set(state)

        self._instance_dict[instance_id] = {"env": env, "state": state}

        logger.debug(
            f"[start_interaction] instance={instance_id[:8]} task_id={task_id_int} "
            f"env_id={id(env)}"
        )
        return instance_id

    async def generate_response(
        self,
        instance_id: str,
        messages: list[dict[str, Any]],
        **kwargs,
    ) -> tuple[bool, str, float, dict[str, Any]]:
        """
        被 ToolAgentLoop 在 AgentState.INTERACTING 触发
        (assistant 输出了不带 tool_calls 的 message)。

        Returns:
            (should_terminate, user_response_content, reward, metadata)
        """
        entry = self._instance_dict.get(instance_id)
        if entry is None:
            raise RuntimeError(
                f"[CRITICAL] TauBenchInteraction.generate_response called for "
                f"instance_id={instance_id} but no corresponding entry found."
            )

        env = entry["env"]
        state = entry["state"]

        # Defensive re-set contextvar
        CURRENT_TAU_ENV.set(env)
        CURRENT_TAU_STATE.set(state)

        assistant_content = _extract_latest_assistant_content(messages)

        # 污染检测: reward=0 + terminate
        if _has_forbidden_token(assistant_content):
            state["contaminated"] = True
            state["done"] = True
            logger.info(
                f"[generate_response] FORBIDDEN_TOKEN detected in task "
                f"{state['task_id']}, terminating with reward=0"
            )
            return (
                True, "", 0.0,
                {
                    "contaminated": True,
                    "reason": "forbidden_template_token",
                    "total_reward": state["total_reward"],
                    "num_turns": state["num_user_turns"] + state["num_tool_calls"],
                    "task_id": state["task_id"],
                },
            )

        # 正常路径: 驱动 user simulator
        from tau_bench.types import Action, RESPOND_ACTION_NAME

        try:
            action = Action(
                name=RESPOND_ACTION_NAME,
                kwargs={"content": assistant_content},
            )
            step_res = env.step(action)
        except Exception as e:
            logger.warning(
                f"[generate_response] env.step(RESPOND) failed for task "
                f"{state['task_id']}: {type(e).__name__}: {e}"
            )
            state["done"] = True
            return (
                True, "", 0.0,
                {
                    "error": "respond_exception",
                    "reason": f"{type(e).__name__}: {e}",
                    "task_id": state["task_id"],
                },
            )

        inc_reward = float(getattr(step_res, "reward", 0.0))
        is_done = bool(getattr(step_res, "done", False))
        state["total_reward"] += inc_reward
        state["num_user_turns"] += 1

        total_turns = state["num_user_turns"] + state["num_tool_calls"]

        # 终止条件: env 说 done / 超 max_turns
        if is_done or total_turns >= self.max_turns:
            state["done"] = True
            final_score = self._compute_reward(state)
            return (
                True, "", final_score,
                {
                    "total_reward": state["total_reward"],
                    "num_turns": total_turns,
                    "num_tool_calls": state["num_tool_calls"],
                    "num_user_turns": state["num_user_turns"],
                    "task_id": state["task_id"],
                    "reason": "done" if is_done else "max_turns",
                },
            )

        # 继续交互: 返回 user reply
        user_reply = str(getattr(step_res, "observation", ""))
        return (
            False, user_reply, 0.0,
            {
                "turn": total_turns,
                "num_tool_calls": state["num_tool_calls"],
                "task_id": state["task_id"],
            },
        )

    async def calculate_score(self, instance_id: str, **kwargs) -> float:
        """返回 0/1 outcome reward."""
        entry = self._instance_dict.get(instance_id)
        if entry is None:
            return 0.0
        return 1.0 if entry["state"]["total_reward"] >= 1.0 else 0.0

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        """Trajectory 结束时清理 _instance_dict 避免内存泄漏"""
        self._instance_dict.pop(instance_id, None)
