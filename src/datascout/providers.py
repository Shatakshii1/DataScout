"""LLM provider abstraction for DataScout."""
import asyncio 
import random
import re
from groq import RateLimitError
import os
import json
from types import SimpleNamespace

from groq import AsyncGroq


class GroqProvider:

    def __init__(self):
        self.client = AsyncGroq(
            api_key=os.environ["GROQ_API_KEY"],
            max_retries=1,
            timeout=60.0
        )

        self.messages = self

    def convert_tools(self, tools):
        """Convert MCP tool schemas into Groq function schemas."""

        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"]
                }
            }
            for tool in tools
        ]

    def convert_messages(self, messages, system=None):
        """Convert DataScout conversation history into Groq format."""

        converted = []

        if system:
            converted.append({
                "role": "system",
                "content": system
            })

        for message in messages:

            role = message["role"]
            content = message["content"]

            if isinstance(content, str):
                converted.append({
                    "role": role,
                    "content": content
                })
                continue

            if role == "assistant":

                text = []
                tool_calls = []

                for block in content:

                    if block["type"] == "text":
                        text.append(block["text"])

                    elif block["type"] == "tool_use":
                        tool_calls.append({
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(
                                    block["input"]
                                )
                            }
                        })

                assistant = {
                    "role": "assistant",
                    "content": "\n".join(text) or None
                }

                if tool_calls:
                    assistant["tool_calls"] = tool_calls

                converted.append(assistant)

            elif role == "user":

                for block in content:

                    if block["type"] == "tool_result":

                        result = block["content"]

                        if block.get("is_error"):
                            result = f"Tool error: {result}"

                        converted.append({
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": result
                        })

        return converted

    async def create(
        self,
        model,
        messages,
        max_tokens=2048,
        system=None,
        tools=None,
        tool_choice=None
    ):
        """Execute a Groq request using DataScout's agent interface."""

        kwargs = {
            "model": model,
            "messages": self.convert_messages(
                messages, system
            ),
            "temperature": 0,
            "max_completion_tokens": max_tokens
        }

        if tools and tool_choice != {"type": "none"}:
            kwargs["tools"] = self.convert_tools(tools)
            kwargs["tool_choice"] = "auto"

        max_attempts = 6

        for attempt in range(max_attempts):

            try:
                response = await self.client.chat.completions.create(
                    **kwargs
                )
                break

            except RateLimitError as e:

                if attempt == max_attempts - 1:
                    raise

                error_message = str(e)

                match = re.search(
                    r"try again in ([0-9.]+)s",
                    error_message,
                    re.IGNORECASE
                )

                retry_after = e.response.headers.get(
                    "retry-after"
                )

                try:
                    server_wait = float(retry_after)
                except (TypeError, ValueError):
                    server_wait = (
                        float(match.group(1))
                        if match else 0
                    )

                if server_wait > 120:
                    raise

                backoff = 2 ** (attempt + 1)

                wait_time = (
                    max(server_wait, backoff)
                    + random.uniform(1, 3)
                )

                print(
                    f"Rate limit reached. "
                    f"Retrying in {wait_time:.1f}s "
                    f"(attempt {attempt + 2}/{max_attempts})",
                    flush=True
                )

                await asyncio.sleep(wait_time)

        choice = response.choices[0]
        message = choice.message

        blocks = []

        if message.content:
            blocks.append(
                SimpleNamespace(
                    type="text",
                    text=message.content
                )
            )

        if message.tool_calls:

            if choice.finish_reason == "length":
                raise RuntimeError("Incomplete tool call")

            for call in message.tool_calls:

                blocks.append(
                    SimpleNamespace(
                        type="tool_use",
                        id=call.id,
                        name=call.function.name,
                        input=json.loads(
                            call.function.arguments
                        )
                    )
                )

        if not blocks:
            raise RuntimeError(
                "Groq returned no text or tool calls"
            )

        if message.tool_calls:
            stop_reason = "tool_use"

        elif choice.finish_reason == "length":
            stop_reason = "max_tokens"

        else:
            stop_reason = "end_turn"

        return SimpleNamespace(
            content=blocks,
            stop_reason=stop_reason,
            usage=SimpleNamespace(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens
            )
        )

    async def close(self):
        await self.client.close()


def get_provider(provider):

    if provider == "groq":
        return GroqProvider()

    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        return AsyncAnthropic(
            max_retries=2,
            timeout=60.0
        )

    raise ValueError(
        f"Unsupported provider: {provider}"
    )