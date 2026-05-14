"""
VLLMPolicy: 封装 OpenAI-compatible client, 指向本地 vLLM server.
用于独立评测(Phase 1) — 不依赖 veRL.
"""

import json
import re
from typing import Optional
from openai import OpenAI

# 正则表达式：用于抠出 Qwen 在标签外输出废话时的工具指令
TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

# Assistant 绝不应该输出这些模板标记
FORBIDDEN_TEMPLATE_TOKENS = ["</tool_response>", "<tool_response>"]


class OpenAICompatibleDict(dict):
    """万能兼容类：让字典支持 .content 和 .tool_calls 属性访问"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


class VLLMPolicy:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        tools: Optional[list[dict]] = None,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.tools = tools
        self.was_truncated = False

    def set_tools(self, tools: list[dict]):
        self.tools = tools

    def _truncate_messages(self, messages: list, max_chars: int = 35000) -> list:
        """
        主动截断：保留 system + 最近交互，逐步丢弃旧轮次。
        阈值 35000 字符 ≈ 11-12K content tokens.
        """
        system_msgs = [
            m for m in messages if isinstance(m, dict) and m.get("role") == "system"
        ]
        other_msgs = [
            m
            for m in messages
            if not (isinstance(m, dict) and m.get("role") == "system")
        ]

        def _count_chars(msgs):
            total = 0
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                total += len(str(m.get("content", "")))
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        func = tc.get("function", {})
                        total += len(str(func.get("arguments", "")))
                        total += len(str(func.get("name", "")))
                if m.get("role") == "tool":
                    total += len(str(m.get("tool_call_id", "")))
                    total += len(str(m.get("name", "")))
            return total

        before_chars = _count_chars(messages)
        if before_chars <= max_chars:
            return messages

        self.was_truncated = True
        print(
            f"[TRUNCATE] Triggered: {before_chars} chars > {max_chars} threshold. n_msgs={len(messages)}"
        )

        kept = list(other_msgs)
        while len(kept) > 3:
            removed = kept.pop(0)
            after_chars = _count_chars(system_msgs + kept)
            if after_chars <= max_chars:
                print(
                    f"[TRUNCATE] Reduced to {after_chars} chars, kept {len(kept)} non-system msgs"
                )
                return system_msgs + kept

        after_chars = _count_chars(system_msgs + kept)
        if after_chars > max_chars and kept:
            last_msg = kept[-1]
            excess = after_chars - max_chars
            content = str(last_msg.get("content", ""))
            new_len = max(len(content) - excess - 100, 500)
            last_msg["content"] = content[:new_len] + "\n[CONTENT_TRUNCATED]"
            print(f"[TRUNCATE] Content-truncated last msg to {new_len} chars.")
            return system_msgs + kept

        return system_msgs + kept

    def __call__(self, messages: list) -> OpenAICompatibleDict:
        """接收 OpenAI 格式 messages, 返回 assistant message (可能含 tool_calls)."""
        self.was_truncated = False

        # 1. 深度清洗消息格式
        sanitized = []
        for m in messages:
            role, content = "user", ""
            if isinstance(m, dict):
                role, content = m.get("role", "user"), m.get("content", "")
            elif isinstance(m, (list, tuple)) and len(m) == 2:
                role = "user" if m[0] in ["observation", "user"] else "assistant"
                content = str(m[1])

            # 过滤环境内部泄露的 Task 对象信息
            if "task=Task(" in str(content):
                continue

            new_msg = {"role": role, "content": str(content)}
            if role == "assistant" and m.get("tool_calls"):
                new_msg["tool_calls"] = m["tool_calls"]
            if role == "tool":
                new_msg["tool_call_id"] = m.get("tool_call_id", "")
                new_msg["name"] = m.get("name", "")

            # 合并连续的同角色消息(不含 tool_calls 的 user/assistant 消息)
            can_merge = (
                sanitized
                and sanitized[-1]["role"] == role
                and role in ("user", "assistant")
                and "tool_calls" not in sanitized[-1]
                and "tool_calls" not in new_msg
                and "tool_call_id" not in new_msg
            )
            if can_merge:
                sanitized[-1]["content"] += "\n" + str(content)
            else:
                sanitized.append(new_msg)

        # 2. 主动截断
        sanitized = self._truncate_messages(sanitized, max_chars=35000)

        # 3. 发送请求
        kwargs = dict(
            model=self.model_name,
            messages=sanitized,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
        if self.tools:
            kwargs["tools"] = self.tools
            kwargs["tool_choice"] = "auto"

        try:
            resp = self.client.chat.completions.create(**kwargs)
            raw_msg = resp.choices[0].message
            content = raw_msg.content or ""

            # 4. 检测 forbidden template tokens
            for forbidden in FORBIDDEN_TEMPLATE_TOKENS:
                if forbidden in content:
                    print(
                        f"[FORBIDDEN] Detected '{forbidden}' in assistant content, marking contaminated"
                    )
                    self.was_truncated = True
                    break

            # 5. 解析工具调用 (带正则回退)
            final_tool_calls = []
            if raw_msg.tool_calls:
                for tc in raw_msg.tool_calls:
                    final_tool_calls.append(
                        OpenAICompatibleDict(
                            id=tc.id,
                            type="function",
                            function=OpenAICompatibleDict(
                                name=tc.function.name, arguments=tc.function.arguments
                            ),
                        )
                    )
            elif "<tool_call>" in content:
                matches = TOOL_CALL_PATTERN.findall(content)
                for i, m_str in enumerate(matches):
                    try:
                        d = json.loads(m_str.strip())
                        final_tool_calls.append(
                            OpenAICompatibleDict(
                                id=f"manual_{i}",
                                type="function",
                                function=OpenAICompatibleDict(
                                    name=d.get("name"),
                                    arguments=json.dumps(d.get("arguments", {})),
                                ),
                            )
                        )
                    except:
                        continue

            return OpenAICompatibleDict(
                role="assistant", content=content, tool_calls=final_tool_calls
            )

        except Exception as e:
            err_str = str(e)
            err_lower = err_str.lower()
            print(f"Policy Error: {err_str}")

            # Context 超限: 确定性错误, 立刻中止
            if "maximum context length" in err_lower or "context length" in err_lower:
                n_msgs = len(messages)
                total_chars = sum(
                    len(str(m.get("content", "")))
                    for m in messages
                    if isinstance(m, dict)
                )
                raise RuntimeError(
                    f"[CONTEXT_LENGTH_EXCEEDED] n_msgs={n_msgs}, est_chars={total_chars}: {err_str}"
                ) from e

            # 其他错误: 返回假 assistant 让 trajectory 有机会继续
            return OpenAICompatibleDict(
                role="assistant", content=f"Error: {err_str}", tool_calls=[]
            )
