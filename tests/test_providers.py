"""Offline Groq adapter tests. No credentials or API calls required."""

from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from groq import RateLimitError
from datascout import providers

pytestmark = pytest.mark.asyncio

TOOLS = [{"name": "lookup", "description": "Find data", "input_schema": {"type": "object"}}]
CALL = NS(id="a", function=NS(name="lookup", arguments='{"ticker":"AMD"}'))


def response(text=None, reason="stop", calls=None):
    message = NS(content=text, tool_calls=calls)
    return NS(
        choices=[NS(message=message, finish_reason=reason)],
        usage=NS(prompt_tokens=10, completion_tokens=4),
    )


@pytest.fixture
def adapter(monkeypatch):
    create = AsyncMock()
    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setenv("GROQ_API_KEY", "offline-test")
    monkeypatch.setattr(providers, "AsyncGroq", Mock(return_value=client))
    monkeypatch.setattr(providers.asyncio, "sleep", AsyncMock())
    return providers.GroqProvider(), create


async def test_valid_text(adapter):
    provider, create = adapter
    create.return_value = response("Answer")
    res = await provider.messages.create("model", [])
    assert res.content[0].text == "Answer"
    assert res.stop_reason == "end_turn"
    assert res.empty_retries == 0
    create.assert_awaited_once()


@pytest.mark.parametrize("kind", ["empty", "spaces", "no_choices", "length"])
async def test_recovery(adapter, kind, caplog):
    provider, create = adapter
    first = response()
    if kind == "spaces":
        first = response("   ")
    if kind == "no_choices":
        first.choices = []
    if kind == "length":
        first = response(reason="length")
    create.side_effect = [first, response("OK")]
    history = [{"role": "user", "content": "private question"}]
    res = await provider.create("model", history, tools=TOOLS)
    assert len(history) == 1
    assert create.await_count == 2
    assert create.await_args_list[0] == create.await_args_list[1]
    assert create.await_args.kwargs["max_completion_tokens"] == 2048
    assert (res.usage.input_tokens, res.usage.output_tokens) == (20, 8)
    assert res.empty_retries == 1
    assert "finish_reason=" in caplog.text
    assert "private question" not in caplog.text


async def test_two_empty_responses_stop(adapter):
    provider, create = adapter
    create.side_effect = [response(), response(), response("unreachable")]
    with pytest.raises(providers.EmptyGroqResponse) as exc:
        await provider.create("model", [])
    assert create.await_count == 2
    assert exc.value.input_tokens == 20
    assert exc.value.output_tokens == 8


async def test_tool_only(adapter):
    provider, create = adapter
    create.return_value = response(None, "tool_calls", [CALL])
    res = await provider.create("model", [], tools=TOOLS)
    assert res.content[0].input == {"ticker": "AMD"}
    assert res.stop_reason == "tool_use"
    create.assert_awaited_once()


async def test_truncated_text(adapter):
    provider, create = adapter
    create.return_value = response("partial", "length")
    res = await provider.create("model", [])
    assert res.stop_reason == "max_tokens"
    create.assert_awaited_once()


async def test_incomplete_tool_call(adapter):
    provider, create = adapter
    create.return_value = response(None, "length", [CALL])
    with pytest.raises(RuntimeError, match="Incomplete tool call"):
        await provider.create("model", [])
    create.assert_awaited_once()


async def test_filter(adapter):
    provider, create = adapter
    create.return_value = response(reason="content_filter")
    with pytest.raises(RuntimeError, match="filtered"):
        await provider.create("model", [])
    create.assert_awaited_once()


async def test_correction_keeps_tools_disabled(adapter):
    provider, create = adapter
    create.side_effect = [response(), response("OK")]
    await provider.create("model", [], tools=TOOLS, tool_choice={"type": "none"})
    assert all("tools" not in c.kwargs for c in create.await_args_list)


async def test_missing_usage(adapter, caplog):
    provider, create = adapter
    first = response()
    first.usage = None
    create.side_effect = [first, response("OK")]
    res = await provider.create("model", [])
    assert res.usage.input_tokens == 10
    assert not res.usage.complete
    assert "partial" in caplog.text


async def test_long_rate_limit(adapter):
    provider, create = adapter
    http = httpx.Response(429, request=httpx.Request("POST", "https://example.org"))
    create.side_effect = RateLimitError(
        "Please try again in 14m24s", response=http, body=None
    )
    with pytest.raises(RateLimitError):
        await provider.create("model", [])
    create.assert_awaited_once()
