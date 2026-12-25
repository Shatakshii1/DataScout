"""LLM provider abstraction for DataScout."""

import asyncio
import json
import logging
import os
import random
import re
from types import SimpleNamespace

from groq import AsyncGroq, BadRequestError, RateLimitError

logger = logging.getLogger(__name__)


GENERATION_RETRIES = 2


class GenerationFailure(RuntimeError):
    """A recognized generation failure exhausted its recovery budget."""

    def __init__(self, reason, tokens_in, tokens_out):
        self.reason = reason
        self.input_tokens = tokens_in
        self.output_tokens = tokens_out
        super().__init__(f"Groq generation failed after three attempts ({reason})")


class EmptyGroqResponse(GenerationFailure):
    """No usable text or tool calls on the last attempt."""

    def __init__(self, reason, tokens_in, tokens_out):
        self.finish_reason = reason
        super().__init__("empty_response", tokens_in, tokens_out)


class GroqProvider:
    def __init__(self):
        self.client = AsyncGroq(
            api_key=os.environ["GROQ_API_KEY"],
            max_retries=1,
            timeout=60.0,
        )
        self.messages = self

    def convert_tools(self, tools):
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tools
        ]

    def convert_messages(self, messages, system=None):
        converted = []
        if system:
            converted.append({"role": "system", "content": system})
        for message in messages:
            role, content = message["role"], message["content"]
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
            elif role == "assistant":
                text, calls = [], []
                for block in content:
                    if block["type"] == "text":
                        text.append(block["text"])
                    elif block["type"] == "tool_use":
                        calls.append({
                            "id": block["id"],
                            "type": "function",
                            "function": {
                                "name": block["name"],
                                "arguments": json.dumps(block["input"]),
                            },
                        })
                assistant = {"role": role, "content": "\n".join(text) or None}
                if calls:
                    assistant["tool_calls"] = calls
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
                            "content": result,
                        })
        return converted

    async def create(
        self, model, messages, max_tokens=2048, system=None,
        tools=None, tool_choice=None,
    ):
        kwargs = {
            "model": model,
            "messages": self.convert_messages(messages, system),
            "temperature": 0,
            "max_completion_tokens": max_tokens,
        }
        if tools and tool_choice != {"type": "none"}:
            kwargs["tools"] = self.convert_tools(tools)
            kwargs["tool_choice"] = "auto"

        tokens_in = tokens_out = 0
        empty_count = generation_retries = rate_errors = 0
        usage_complete = True
        while True:
            try:
                response = await self.client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                body = getattr(exc, "body", None)
                body = body if isinstance(body, dict) else {}
                detail = body.get("error") or body
                code = detail.get("code") if isinstance(detail, dict) else None
                code = code or getattr(exc, "code", None)
                # Reject unwanted calls without parsing or executing their arguments.
                disabled_call = (
                    code == "tool_use_failed"
                    and tool_choice == {"type": "none"}
                    and isinstance(detail, dict)
                    and "tool choice is none" in str(detail.get("message", "")).lower()
                )
                if code != "output_parse_failed" and not disabled_call:
                    raise
                usage_complete = False
                if generation_retries >= GENERATION_RETRIES:
                    raise GenerationFailure(code, tokens_in, tokens_out) from None
                logger.warning("Groq %s. Generation retry %d/%d", code,
                               generation_retries + 1, GENERATION_RETRIES)
                await asyncio.sleep(2 ** generation_retries)
                generation_retries += 1
                continue
            except RateLimitError as exc:
                rate_errors += 1
                if rate_errors >= 6:
                    raise
                header = exc.response.headers.get("retry-after")
                try:
                    server_wait = float(header)
                except (TypeError, ValueError):
                    match = re.search(
                        r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s",
                        str(exc), re.IGNORECASE,
                    )
                    server_wait = (
                        60 * int(match[1] or 0) + float(match[2])
                        if match else 0
                    )
                if server_wait > 120:
                    raise
                delay = max(server_wait, 2 ** rate_errors) + random.uniform(1, 3)
                logger.warning("Groq rate limit. Retrying in %.1fs", delay)
                await asyncio.sleep(delay)
                continue

            usage = getattr(response, "usage", None)
            prompt = getattr(usage, "prompt_tokens", None)
            completion = getattr(usage, "completion_tokens", None)
            if prompt is None or completion is None:
                usage_complete = False
                logger.warning("Groq usage missing. Token totals are partial.")
            tokens_in += prompt or 0
            tokens_out += completion or 0

            choices = getattr(response, "choices", None)
            choice = choices[0] if choices else None
            reason = getattr(choice, "finish_reason", None) if choice else "no_choices"
            message = getattr(choice, "message", None)
            text = getattr(message, "content", None)
            calls = getattr(message, "tool_calls", None) or []

            # Do not retry refusals, filtered outputs or incomplete tool calls.
            if reason == "content_filter" or getattr(message, "refusal", None):
                raise RuntimeError("Groq response filtered or refused")
            if calls and reason == "length":
                raise RuntimeError("Incomplete tool call")

            blocks = []
            if text and text.strip():
                blocks.append(SimpleNamespace(type="text", text=text))
            for call in calls:
                blocks.append(SimpleNamespace(
                    type="tool_use",
                    id=call.id,
                    name=call.function.name,
                    input=json.loads(call.function.arguments),
                ))

            if blocks:
                stop = "tool_use" if calls else (
                    "max_tokens" if reason == "length" else "end_turn"
                )
                return SimpleNamespace(
                    content=blocks,
                    stop_reason=stop,
                    usage=SimpleNamespace(
                        input_tokens=tokens_in,
                        output_tokens=tokens_out,
                        complete=usage_complete,
                    ),
                    empty_retries=empty_count,
                    generation_retries=generation_retries,
                )

            # Keep the original request unchanged. No message is appended here.
            details = getattr(usage, "completion_tokens_details", None)
            logger.warning(
                "Groq empty response on attempt %d/3 finish_reason=%s prompt_tokens=%s "
                "completion_tokens=%s reasoning_tokens=%s max_completion_tokens=%s",
                generation_retries + 1, reason, prompt, completion,
                getattr(details, "reasoning_tokens", None), max_tokens,
            )
            if generation_retries >= GENERATION_RETRIES:
                raise EmptyGroqResponse(reason, tokens_in, tokens_out)
            empty_count += 1
            await asyncio.sleep(2 ** generation_retries)
            generation_retries += 1

    async def close(self):
        await self.client.close()


def get_provider(provider):
    if provider == "groq":
        return GroqProvider()
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        return AsyncAnthropic(max_retries=2, timeout=60.0)
    raise ValueError(f"Unsupported provider: {provider}")
