"""
Hint System with Curriculum for τ-bench GRPO Training (Exp 5).

When all rollouts in a group fail (all outcome = 0), the 72B user model generates
a small hint about what INFORMATION is needed, not what tool calls to make.
Hints are added to the prompt with a curriculum: hint probability decays from 1.0
to 0.0 over the training steps as the policy learns to reason independently.

Anti-hacking protections:
1. Hint prompt instructs 72B to describe INFORMATION NEEDED, not tool calls
2. Hint inclusion probability linearly decays from 1.0 → 0.0 over training
3. Anti-latching: pause hints for a task after 3 consecutive failures
4. No hints during validation
5. Length validation: discard hints < 10 or > 500 chars
6. [HINT] prefix makes usage measurable in logs
"""
from __future__ import annotations

import asyncio
import logging
import random
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

HINT_SYSTEM_PROMPT = (
    "You are helping a weaker model learn to solve airline customer service tasks. "
    "A group of attempts on this task all failed. Your job is to provide one short, "
    "strategic hint that explains WHAT INFORMATION the model should look for first.\n\n"
    "RULES:\n"
    "- Describe the INFORMATION NEEDED, not the specific tool calls to make.\n"
    "- Keep it under 500 characters.\n"
    "- Do NOT write tool_call XML or JSON.\n"
    "- Do NOT give the answer directly.\n"
    "- Focus on the FIRST step the model should take.\n"
    "- If the task involves checking a user's reservations, say 'check the user's "
    "reservations' rather than 'call get_reservation_details'."
)


class CurriculumScheduler:
    """Linear decay scheduler for hint probability."""

    def __init__(
        self,
        total_steps: int = 300,
        start_prob: float = 1.0,
        end_prob: float = 0.0,
    ):
        self.total_steps = total_steps
        self.start_prob = start_prob
        self.end_prob = end_prob
        self.current_step = 0

    def get_probability(self, step: int | None = None) -> float:
        if step is not None:
            self.current_step = step
        progress = min(self.current_step / max(self.total_steps, 1), 1.0)
        return self.start_prob + (self.end_prob - self.start_prob) * progress

    def should_include_hint(self, step: int | None = None) -> bool:
        return random.random() < self.get_probability(step)

    def step_forward(self):
        self.current_step += 1


class HintGenerator:
    """Generates hints using the 72B user simulator model."""

    def __init__(
        self,
        base_url: str = "http://localhost:8001/v1",
        model: str = "Qwen/Qwen2.5-72B-Instruct-AWQ",
        min_length: int = 10,
        max_length: int = 500,
        max_consecutive_failures: int = 3,
    ):
        self.base_url = base_url
        self.model = model
        self.min_length = min_length
        self.max_length = max_length
        self.max_consecutive_failures = max_consecutive_failures

        self._cache: dict[int, str] = {}  # task_id → hint text
        self._consecutive_failures: dict[int, int] = defaultdict(int)
        self._last_hint_step: dict[int, int] = {}  # task_id → last step hint was used
        self._step: int = 0

    def set_step(self, step: int):
        self._step = step

    def get_hint(self, task_id: int) -> Optional[str]:
        """Return hint for task_id, or None if no hint available / anti-latched."""
        if task_id in self._cache:
            if self._consecutive_failures[task_id] >= self.max_consecutive_failures:
                return None
            return self._cache[task_id]
        return None

    def mark_failure(self, task_id: int):
        """Called when a group of rollouts for task_id all fail."""
        self._consecutive_failures[task_id] += 1

    def mark_success(self, task_id: int):
        """Called when at least one rollout in the group succeeds. Resets latch."""
        if task_id in self._consecutive_failures:
            self._consecutive_failures[task_id] = 0

    async def generate_hint(self, task_id: int, task_instruction: str) -> Optional[str]:
        """
        Call 72B user model to generate a hint for the given task.
        Returns the hint text if valid, None otherwise.
        """
        import openai

        if task_id in self._cache:
            return self._cache[task_id]

        # Anti-latching: don't generate if too many consecutive failures
        if self._consecutive_failures[task_id] >= self.max_consecutive_failures:
            logger.info(f"[HintGenerator] Anti-latch: paused hints for task {task_id}")
            return None

        client = openai.AsyncOpenAI(base_url=self.base_url, api_key="dummy")

        user_message = f"Task instruction: {task_instruction}\n\nAll attempts on this task failed. Provide a hint."

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": HINT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=200,
                temperature=0.3,
            )
            hint_text = response.choices[0].message.content or ""

            # Validate
            if not hint_text or len(hint_text.strip()) < self.min_length:
                logger.warning(f"[HintGenerator] Hint too short ({len(hint_text)} chars) for task {task_id}")
                return None
            if len(hint_text) > self.max_length:
                hint_text = hint_text[:self.max_length]
            if "<tool_call>" in hint_text or "</tool_call>" in hint_text:
                logger.warning(f"[HintGenerator] Hint contains forbidden XML for task {task_id}")
                return None

            self._cache[task_id] = hint_text
            self._last_hint_step[task_id] = self._step
            logger.info(f"[HintGenerator] Generated hint for task {task_id}: {hint_text[:80]}...")
            return hint_text

        except Exception as e:
            logger.warning(f"[HintGenerator] Failed to generate hint for task {task_id}: {type(e).__name__}: {e}")
            return None

    async def generate_hint_sync(
        self, task_id: int, task_instruction: str, loop: asyncio.AbstractEventLoop
    ) -> Optional[str]:
        """Non-blocking wrapper using run_in_executor."""
        return await self.generate_hint(task_id, task_instruction)
