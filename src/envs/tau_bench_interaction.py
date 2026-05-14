"""
TauBenchInteraction: veRL BaseInteraction 的 τ-bench 实现。

职责:
1. 每条 trajectory 创建独立的 τ-bench env 实例(task_id 从 interaction_kwargs 传入)
2. 把 env 和 state 绑到当前 asyncio task 的 contextvar(让 Tool 能读到)
3. 驱动 user simulator(通过 env.step(RESPOND_ACTION))
4. 检测污染 trajectory(assistant 输出含 forbidden template token),直接终止
5. 支持多种 reward_mode: binary / partial_credit / prm

Vanilla GRPO 使用 reward_mode="binary" (纯 outcome reward 0/1)。
prm 引入 process reward + anti-hacking rules 提升训练信号质量。
"""
from __future__ import annotations

import json
import logging
import re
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


# ============================================================================
# Reward computation functions (PRM v5 + anti-hacking rules)
# ============================================================================

_READ_TOOLS = frozenset({
    "list_all_airports", "search_direct_flight", "search_onestop_flight",
    "get_user_details", "get_reservation_details", "calculate",
})
_WRITE_TOOLS = frozenset({
    "book_reservation", "cancel_reservation", "update_reservation_baggages",
    "update_reservation_passengers", "update_reservation_flights", "send_certificate",
})
_ESCALATION_TOOLS = frozenset({"transfer_to_human_agents"})
_THINK_TOOLS = frozenset({"think", "implicit_think"})

_PARAM_PATTERNS = {
    "reservation_id": re.compile(r'^[A-Z0-9]{6}$'),
    "user_id": re.compile(r'^[a-z]+_[a-z]+_[0-9]+$'),
    "payment_id": re.compile(r'^(credit_card|gift_card|certificate)_[0-9]+$'),
    "flight_number": re.compile(r'^[A-Z]{3}[0-9]{3}$'),
    "origin": re.compile(r'^[A-Z]{3}$'),
    "destination": re.compile(r'^[A-Z]{3}$'),
    "date": re.compile(r'^\d{4}-\d{2}-\d{2}$'),
}

_PLACEHOLDER_KEYWORDS = frozenset({
    "previous", "unknown", "placeholder", "none", "null", "n/a",
    "any", "some", "first", "last", "default", "example", "sample",
    "test", "dummy", "temp", "temporary",
})

# P12: Thinking feature gating — key logical reasoning markers
# These regex patterns detect whether the model is actually *reasoning*
# (hypothesis testing, error analysis, conditional logic) vs. writing filler.
_THINKING_FEATURE_PATTERNS = [
    re.compile(r'假设|假如|如果'),               # hypothesis / conditional
    re.compile(r'那么|因此|所以|因为'),            # logical consequence
    re.compile(r'错误|不对|重新|再试|修正'),       # error detection & correction
    re.compile(r'首先.*然后|第一步|第二步|接下来'),  # step-by-step planning
    re.compile(r'需要|必须|应该|不能|不可以'),      # constraint reasoning
    re.compile(r'检查|验证|确认|对比'),             # verification
]
_THINK_CONTENT_MIN_LENGTH = 50  # P11: minimum chars for think to be considered valid

# P10: Repeated failure penalty exponential base
_CONSECUTIVE_ERROR_PENALTY_BASE = 0.1  # first consecutive: -0.1, second: -0.2, third: -0.4
_CONSECUTIVE_ERROR_PENALTY_MAX = -0.8


def _param_str(params: dict) -> str:
    return json.dumps(params, sort_keys=True, ensure_ascii=False).lower()


def _is_placeholder_param(field_name: str, value: Any) -> bool:
    if not isinstance(value, str):
        return False
    lower = value.lower()
    if any(kw in lower for kw in _PLACEHOLDER_KEYWORDS):
        return True
    for key, pattern in _PARAM_PATTERNS.items():
        if key in field_name.lower():
            if not pattern.match(value):
                return True
            return False
    return False


def _has_placeholder(params: dict) -> bool:
    for field_name, value in params.items():
        if _is_placeholder_param(field_name, value):
            return True
    return False


def _is_redundant(action_history: list[dict], current_tool: str, current_params: dict, window: int = 3) -> bool:
    current_sig = (current_tool, _param_str(current_params))
    for prev in action_history[-window:]:
        prev_tool = prev.get("tool", "")
        if prev_tool in _THINK_TOOLS:
            continue
        prev_sig = (prev_tool, prev.get("param_str", ""))
        if prev_sig == current_sig:
            return True
    return False


def _count_consecutive_errors(action_history: list[dict], up_to_index: int) -> int:
    """P10: Count consecutive tool-call errors ending at up_to_index (inclusive).
    Only counts non-think steps with is_error=True. Resets on success or think step."""
    count = 0
    for i in range(up_to_index, -1, -1):
        action = action_history[i]
        if action.get("tool") in _THINK_TOOLS:
            continue
        if action.get("is_error", False):
            count += 1
        else:
            break
    return count


def _has_thinking_features(content: str) -> bool:
    """P12: Check if content contains at least one logical reasoning marker."""
    if not content:
        return False
    return any(pattern.search(content) for pattern in _THINKING_FEATURE_PATTERNS)


def _check_format_compliance(assistant_content: str) -> bool:
    """B8: Check if the assistant turn follows the hermes format:
    reasoning text + <tool_call>...</tool_call> closed loop.
    Returns True if format is compliant (non-empty reasoning + valid tool_call XML)."""
    if not assistant_content:
        return False
    has_tool_call = "<tool_call>" in assistant_content and "</tool_call>" in assistant_content
    if not has_tool_call:
        # Pure text response (no tool calls): format is compliant if non-empty
        return len(assistant_content.strip()) > 0
    # With tool calls: need reasoning text BEFORE the first <tool_call>
    tc_pos = assistant_content.find("<tool_call>")
    reasoning_text = assistant_content[:tc_pos].strip() if tc_pos >= 0 else ""
    return len(reasoning_text) > 0


def _compute_reasoning_quality_score(action_history: list[dict]) -> float:
    """
    PRM v5: rule-based per-step reasoning quality scorer with anti-hacking.
    Key design principles:
    1. Mean-based (not sum-based) to avoid long-trajectory penalty flattening
    2. Penalize "busy but wrong" via exponential consecutive-error penalty (P10)
    3. Reward signal concentrated in high-value actions (data chain, recovery)
    4. Force genuine reasoning via think-content quality gates (P11, P12)
    5. Reward format discipline to stabilize structured tool-calling (B8)
    """
    if not action_history:
        return 0.0

    per_step_scores = []

    for i, action in enumerate(action_history):
        tool = action["tool"]
        params = action.get("parameters", {})
        pstr = action.get("param_str", "")
        content = action.get("content", "")
        score = 0.0

        # --- Core Penalties ---

        # P1: Placeholder penalty (schema-based)
        if tool not in _THINK_TOOLS and _has_placeholder(params):
            score += (-0.05 if tool in _WRITE_TOOLS else -0.03)

        # P2: Redundancy (same tool+params in last 3 steps)
        if tool not in _THINK_TOOLS and _is_redundant(action_history[:i], tool, params, window=3):
            score -= 0.03

        # P3: Error repetition vs recovery
        if i >= 1 and tool not in _THINK_TOOLS:
            prev = action_history[i - 1]
            if prev.get("is_error", False):
                prev_sig = (prev.get("tool", ""), prev.get("param_str", ""))
                curr_sig = (tool, pstr)
                if curr_sig == prev_sig:
                    score -= 0.04
                else:
                    score += 0.05

        # P4: Escalation penalty (layered: did we even try to gather info?)
        if tool in _ESCALATION_TOOLS:
            has_done_read = any(
                prev.get("tool") in _READ_TOOLS
                for prev in action_history[:i]
            )
            score += (-0.10 if not has_done_read else -0.05)

        # P10: Repeated failure penalty — exponential, like Action Cost
        # Each consecutive error doubles the penalty: -0.1, -0.2, -0.4, capped at -0.8
        if tool not in _THINK_TOOLS and action.get("is_error", False):
            consecutive_errors = _count_consecutive_errors(action_history[:i + 1], i)
            if consecutive_errors >= 1:
                penalty = _CONSECUTIVE_ERROR_PENALTY_BASE * (2 ** (consecutive_errors - 1))
                score += max(penalty, _CONSECUTIVE_ERROR_PENALTY_MAX)

        # --- Positive Incentives ---

        # B1: Data chain (parameter value appeared in previous extracted entities)
        if i >= 1 and tool not in _THINK_TOOLS and params:
            seen_entities = set()
            for prev in action_history[:i]:
                for ent_list in prev.get("extracted_entities", {}).values():
                    seen_entities.update(ent_list)
            used = any(isinstance(v, str) and v in seen_entities for v in params.values())
            if used:
                score += (0.08 if tool in _WRITE_TOOLS else 0.04)

        # B2: First read exploration (diverse info gathering)
        if tool in _READ_TOOLS:
            seen_reads = set(
                prev["tool"] for prev in action_history[:i]
                if prev.get("tool") in _READ_TOOLS
            )
            if tool not in seen_reads:
                score += 0.01

        # B4/B5: Think bonus with anti-hacking + P11/P12 quality gates
        if tool in _THINK_TOOLS:
            think_bonus = 0.0
            # Anti-hacking structural checks
            is_consecutive = i >= 1 and action_history[i - 1].get("tool") in _THINK_TOOLS
            is_last_step = i == len(action_history) - 1
            is_before_bad_action = False
            if i + 1 < len(action_history):
                next_action = action_history[i + 1]
                next_tool = next_action.get("tool", "")
                next_params = next_action.get("parameters", {})
                is_before_bad_action = _has_placeholder(next_params) or _is_redundant(
                    action_history[:i + 1], next_tool, next_params, window=3
                )
            if is_consecutive or is_last_step or is_before_bad_action:
                pass  # structural anti-hacking: no bonus
            else:
                think_bonus = 0.01

            # P11: Token length gating — think content too short → bonus zeroed
            if len(content) < _THINK_CONTENT_MIN_LENGTH:
                think_bonus = 0.0

            # P12: Thinking feature gating — no logical markers → bonus downgraded
            if think_bonus > 0 and not _has_thinking_features(content):
                think_bonus = 0.0  # no logical reasoning detected, strip bonus

            score += think_bonus

        # P9: Cheap reasoning penalty — content too short before tool call
        if tool not in _THINK_TOOLS:
            if 0 < len(content) < 30:
                score -= 0.02

        # B8: Format compliance reward — perfect <think>...</think><tool_call>...</tool_call> loop
        # Small "posture score" for getting the structure right regardless of outcome
        if tool not in _THINK_TOOLS:
            if _check_format_compliance(content):
                score += 0.005

        per_step_scores.append(score)

    mean_score = sum(per_step_scores) / len(per_step_scores) if per_step_scores else 0.0

    # --- Trajectory-level adjustments (not averaged) ---

    # P5: No reasoning penalty
    think_count = sum(1 for a in action_history if a["tool"] in _THINK_TOOLS)
    if think_count == 0 and len(action_history) >= 3:
        mean_score -= 0.05

    # P11 trajectory-level: if ALL think steps are below the length gate,
    # apply additional "no genuine thinking" penalty
    think_contents = [a.get("content", "") for a in action_history if a["tool"] in _THINK_TOOLS]
    if think_contents and all(len(c) < _THINK_CONTENT_MIN_LENGTH for c in think_contents):
        mean_score -= 0.03

    # P12 trajectory-level: if no think step has any logical feature marker,
    # apply "reasoning poverty" penalty
    if think_contents and not any(_has_thinking_features(c) for c in think_contents):
        mean_score -= 0.02

    # B7: Read tool diversity bonus
    all_reads = set(a["tool"] for a in action_history if a.get("tool") in _READ_TOOLS)
    if len(all_reads) >= 3:
        mean_score += 0.01

    # P8: Length penalty
    length_threshold = 8
    length_penalty_per_step = -0.01
    if len(action_history) > length_threshold:
        mean_score += length_penalty_per_step * (len(action_history) - length_threshold)

    return float(max(-0.5, min(0.5, mean_score)))


def _compute_binary_reward(state: dict) -> float:
    return 1.0 if state["total_reward"] >= 1.0 else 0.0


def _compute_partial_credit_reward(state: dict) -> float:
    if state["total_reward"] >= 1.0:
        return 1.0
    turn_ratio = min(state["num_user_turns"] / 8.0, 1.0)
    tool_ratio = min(state["num_tool_calls"] / 5.0, 1.0)
    surrender = 0.3 if state.get("transferred_to_human", False) else 0.0
    history = state.get("action_history", [])
    if history:
        error_count = sum(1 for a in history if a.get("done") and a["inc_reward"] <= 0)
        success_ratio = 1.0 - (error_count / len(history))
    else:
        success_ratio = 0.0
    raw = 0.3 * turn_ratio + 0.3 * tool_ratio + 0.4 * success_ratio
    score = 0.3 * raw - surrender
    return max(0.0, min(score, 0.3))


def _compute_prm_reward(state: dict) -> float:
    outcome = 1.0 if state["total_reward"] >= 1.0 else 0.0
    history = state.get("action_history", [])
    process_score = _compute_reasoning_quality_score(history)
    return outcome + 0.3 * process_score


_REWARD_FUNCTIONS = {
    "binary": _compute_binary_reward,
    "partial_credit": _compute_partial_credit_reward,
    "prm": _compute_prm_reward,
}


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

        # Reward mode dispatch
        self.reward_mode: str = config.get("reward_mode", "binary")
        if self.reward_mode not in _REWARD_FUNCTIONS:
            raise ValueError(
                f"Unknown reward_mode '{self.reward_mode}'. "
                f"Valid: {list(_REWARD_FUNCTIONS.keys())}"
            )
        self._compute_reward = _REWARD_FUNCTIONS[self.reward_mode]
        logger.info(f"[TauBenchInteraction] reward_mode={self.reward_mode}")

        self._instance_dict: dict[str, dict] = {}

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        task_id: int = 0,
        **kwargs,
    ) -> str:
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
        entry = self._instance_dict.get(instance_id)
        if entry is None:
            raise RuntimeError(
                f"[CRITICAL] TauBenchInteraction.generate_response called for "
                f"instance_id={instance_id} but no corresponding entry found."
            )

        env = entry["env"]
        state = entry["state"]

        CURRENT_TAU_ENV.set(env)
        CURRENT_TAU_STATE.set(state)

        assistant_content = _extract_latest_assistant_content(messages)

        # Record implicit think for PRM: assistant text > 100 chars
        if assistant_content and len(assistant_content) > 100:
            last_action = state["action_history"][-1] if state["action_history"] else None
            is_duplicate = (
                last_action
                and last_action.get("tool") == "implicit_think"
                and last_action.get("content", "") == assistant_content[:300]
            )
            if not is_duplicate:
                state["action_history"].append({
                    "tool": "implicit_think",
                    "parameters": {},
                    "param_str": "",
                    "inc_reward": 0,
                    "done": False,
                    "is_error": False,
                    "extracted_entities": {},
                    "content": assistant_content[:300],
                })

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
                    "reward_mode": self.reward_mode,
                    "transferred_to_human": state.get("transferred_to_human", False),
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

    async def calculate_score(self, instance_id: str, **kwargs) -> float | dict:
        """Turn-level score using configured reward_mode.
        Returns dict with score, outcome_score, process_score for flexible consumption.
        """
        entry = self._instance_dict.get(instance_id)
        if entry is None:
            return {"score": 0.0, "outcome_score": 0.0, "process_score": 0.0}
        state = entry["state"]
        outcome = 1.0 if state["total_reward"] >= 1.0 else 0.0
        process = _compute_reasoning_quality_score(state.get("action_history", []))

        if self.reward_mode == "binary":
            score = outcome
        else:
            score = outcome + 0.3 * process

        return {"score": score, "outcome_score": outcome, "process_score": process}

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        """Trajectory 结束时清理 _instance_dict 避免内存泄漏"""
        self._instance_dict.pop(instance_id, None)
