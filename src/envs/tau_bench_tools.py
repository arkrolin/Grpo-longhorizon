"""
TauBenchToolBase + 14 个 τ-bench airline tool 的静态子类。

设计要点(见 design doc §3.1):
- 14 个独立子类,veRL 按 class_name 实例化时一个 schema 对应一个类
- 静态定义在本文件中,避免 cloudpickle 序列化动态类的坑(Ray/FSDP 多进程场景)
- 启动时有一致性校验: verify_tool_classes_match_env() 检查静态类名与 env.tools_info 完全对齐
- Tool 本身 stateless, env 通过 contextvar 从当前 asyncio task 获取
"""
from __future__ import annotations

import logging
import re
import sys
from typing import Any, Optional
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op

from src.envs.tau_bench_context import (
    CURRENT_TAU_ENV,
    CURRENT_TAU_STATE,
    CURRENT_ASSISTANT_CONTENT,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Entity extraction patterns (for data-chain detection in PRM-Lite)
# ============================================================================

_ENTITY_PATTERNS = {
    "reservation_id": re.compile(r'\b[A-Z0-9]{6}\b'),
    "user_id": re.compile(r'\b[a-z]+_[a-z]+_[0-9]+\b'),
    "payment_id": re.compile(r'\b(?:credit_card|gift_card|certificate)_[0-9]+\b'),
    "flight_number": re.compile(r'\b[A-Z]{3}[0-9]{3}\b'),
    "date": re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),
}


def _extract_entities(obs: str) -> dict[str, list[str]]:
    """从 observation 中提取关键 entity，用于 data chain 检测。"""
    entities: dict[str, list[str]] = {k: [] for k in _ENTITY_PATTERNS}
    if not obs or obs.startswith("Error:"):
        return entities
    for key, pattern in _ENTITY_PATTERNS.items():
        matches = pattern.findall(obs)
        seen = set()
        entities[key] = [m for m in matches if not (m in seen or seen.add(m))]
    return entities


# ============================================================================
# 基类
# ============================================================================

class TauBenchToolBase(BaseTool):
    """
    τ-bench tool 的基类。14 个子类都继承它,不重写任何方法。
    self.name 由 BaseTool.__init__ 从 tool_schema.function.name 设置,
    Tool.execute 用 self.name 构造 τ-bench Action。
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """veRL 每次 tool call 都会新建一个 instance_id,create 是 no-op。"""
        return instance_id or str(uuid4()), ToolResponse()

    @rollout_trace_op
    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any],
        **kwargs,
    ) -> tuple[ToolResponse, float, dict]:
        """
        1. 从 contextvar 拿当前 trajectory 的 env(Interaction.start_interaction 设置)
        2. 调 env.step(Action(tool_name, parameters))
        3. observation 回传给模型,inc_reward 累计到 state

        step-level reward 永远返回 0.0: reward 走 Interaction 的 outcome
        """
        env = CURRENT_TAU_ENV.get()
        state = CURRENT_TAU_STATE.get()

        if env is None or state is None:
            raise RuntimeError(
                f"[CRITICAL] TauBench env/state missing from contextvar for tool "
                f"'{self.name}'. This means Interaction.start_interaction did not "
                f"run in the same asyncio task as this Tool.execute call."
            )

        from tau_bench.types import Action

        try:
            action = Action(name=self.name, kwargs=parameters)
            step_res = env.step(action)
        except Exception as e:
            err_msg = f"Error: {type(e).__name__}: {e}"
            logger.warning(f"[Tool.execute] {self.name} raised: {err_msg}")
            return (
                ToolResponse(text=err_msg),
                0.0,
                {"error": "env_step_exception", "tool": self.name, "detail": str(e)},
            )

        obs = str(getattr(step_res, "observation", ""))
        inc_reward = float(getattr(step_res, "reward", 0.0))
        is_done = bool(getattr(step_res, "done", False))

        state["total_reward"] += inc_reward
        state["num_tool_calls"] += 1
        if is_done:
            state["done"] = True

        # Track action history for process reward (PRM-Lite)
        import json as _json
        assistant_content = CURRENT_ASSISTANT_CONTENT.get()
        state["action_history"].append({
            "tool": self.name,
            "parameters": parameters,
            "param_str": _json.dumps(parameters, sort_keys=True, ensure_ascii=False).lower(),
            "inc_reward": inc_reward,
            "done": is_done,
            "is_error": bool(obs and obs.startswith("Error:")),
            "extracted_entities": _extract_entities(obs),
            "content": assistant_content or "",
        })
        if self.name == "transfer_to_human_agents":
            state["transferred_to_human"] = True

        return (
            ToolResponse(text=obs),
            0.0,  # step reward = 0 (baseline)
            {"inc_reward": inc_reward, "done": is_done, "tool": self.name},
        )

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        pass


# ============================================================================
# 14 个静态子类 — 一个 schema 一个类
#
# 为什么静态定义而不是 type() 动态生成:
#   - cloudpickle(Ray/FSDP 跨进程)对动态类的序列化是 best-effort
#   - 14 行样板代码换 100% pickle 可靠性
#
# 若 τ-bench 加/减 tool,启动时 verify_tool_classes_match_env() 会报错
# ============================================================================

class TauBench_book_reservation_Tool(TauBenchToolBase): pass
class TauBench_calculate_Tool(TauBenchToolBase): pass
class TauBench_cancel_reservation_Tool(TauBenchToolBase): pass
class TauBench_get_reservation_details_Tool(TauBenchToolBase): pass
class TauBench_get_user_details_Tool(TauBenchToolBase): pass
class TauBench_list_all_airports_Tool(TauBenchToolBase): pass
class TauBench_search_direct_flight_Tool(TauBenchToolBase): pass
class TauBench_search_onestop_flight_Tool(TauBenchToolBase): pass
class TauBench_send_certificate_Tool(TauBenchToolBase): pass
class TauBench_think_Tool(TauBenchToolBase): pass
class TauBench_transfer_to_human_agents_Tool(TauBenchToolBase): pass
class TauBench_update_reservation_baggages_Tool(TauBenchToolBase): pass
class TauBench_update_reservation_flights_Tool(TauBenchToolBase): pass
class TauBench_update_reservation_passengers_Tool(TauBenchToolBase): pass


# ============================================================================
# 一致性校验
# ============================================================================

AIRLINE_TOOL_NAMES = [
    "book_reservation",
    "calculate",
    "cancel_reservation",
    "get_reservation_details",
    "get_user_details",
    "list_all_airports",
    "search_direct_flight",
    "search_onestop_flight",
    "send_certificate",
    "think",
    "transfer_to_human_agents",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
]


def get_tool_class_by_name(tool_name: str) -> type[TauBenchToolBase]:
    """根据 tool_name 查对应的类。scripts/train/grpo/gen_tool_config.py 用。"""
    cls_name = f"TauBench_{tool_name}_Tool"
    module = sys.modules[__name__]
    if not hasattr(module, cls_name):
        raise KeyError(
            f"No tool class {cls_name} defined in {__name__}. "
            f"If tau-bench added a new tool '{tool_name}', add a static class here."
        )
    return getattr(module, cls_name)


def verify_tool_classes_match_env(
    env_name: str = "airline",
    task_index: int = 0,
) -> list[str]:
    """
    验证本模块定义的 14 个静态类和 env.tools_info 一一对应,不多不少。
    应在 gen_tool_config.py 启动时调用,不一致立刻报错。
    """
    from tau_bench.envs import get_env

    env = get_env(
        env_name=env_name,
        user_strategy="llm",
        user_model="dummy",
        user_provider="openai",
        task_split="test",
        task_index=task_index,
    )
    env_tool_names = sorted(t["function"]["name"] for t in env.tools_info)
    static_tool_names = sorted(AIRLINE_TOOL_NAMES)

    missing_in_static = set(env_tool_names) - set(static_tool_names)
    extra_in_static = set(static_tool_names) - set(env_tool_names)

    errors = []
    if missing_in_static:
        errors.append(f"Tools in env but no static class: {sorted(missing_in_static)}")
    if extra_in_static:
        errors.append(f"Static classes but not in env: {sorted(extra_in_static)}")

    if errors:
        raise AssertionError(
            "Static tool classes out of sync with tau-bench env:\n  " +
            "\n  ".join(errors) +
            f"\nUpdate AIRLINE_TOOL_NAMES and static class definitions in {__file__}."
        )

    for tn in AIRLINE_TOOL_NAMES:
        cls = get_tool_class_by_name(tn)
        assert issubclass(cls, TauBenchToolBase), f"{cls} is not TauBenchToolBase subclass"

    logger.info(
        f"Tool class <-> env consistency check PASSED: {len(env_tool_names)} tools matched."
    )
    return env_tool_names
