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


async def test_three_empty_responses_stop(adapter):
    provider, create = adapter
    create.side_effect = [response(), response(), response(), response("unreachable")]
    with pytest.raises(providers.EmptyGroqResponse) as exc:
        await provider.create("model", [])
    assert create.await_count == 3
    assert exc.value.input_tokens == 30
    assert exc.value.output_tokens == 12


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


def bad_request(code="output_parse_failed", nested=True):
    http = httpx.Response(400, request=httpx.Request("POST", "https://example.org"))
    body = {"code": code, "message": "synthetic"}
    return providers.BadRequestError(
        "bad request", response=http, body={"error": body} if nested else body
    )


@pytest.mark.parametrize("nested", [False, True])
async def test_parse_recovery(adapter, nested):
    provider, create = adapter
    create.side_effect = [bad_request(nested=nested), response("OK")]
    result = await provider.create("model", [])
    assert result.content[0].text == "OK"
    assert not result.usage.complete
    assert result.generation_retries == 1
    assert create.await_args_list[0] == create.await_args_list[1]


async def test_mixed_failures_share_budget(adapter):
    provider, create = adapter
    create.side_effect = [bad_request(), response(), bad_request(), response("unused")]
    with pytest.raises(providers.GenerationFailure) as exc:
        await provider.create("model", [])
    assert exc.value.reason == "output_parse_failed"
    assert create.await_count == 3
    assert exc.value.input_tokens == 10
    assert [c.args[0] for c in providers.asyncio.sleep.await_args_list] == [1, 2]


async def test_unrelated_bad_request_stops(adapter):
    provider, create = adapter
    create.side_effect = bad_request("invalid_schema")
    with pytest.raises(providers.BadRequestError):
        await provider.create("model", [])
    create.assert_awaited_once()


def sample_row(i):
    return dict(id=f"demo{i}", question="synthetic", category="text",
                split="dev", expected={})


async def test_eval_continues_after_parse_failure(adapter, monkeypatch):
    from datascout import finance_eval as ev
    provider, create = adapter
    create.side_effect = [bad_request() for _ in range(3)] + [response("OK")]

    async def ask(question):
        result = await provider.create("model", [])
        return NS(answer=result.content[0].text, steps=1, trace=[], status="ok",
                  input_tokens=10, output_tokens=4, latency_s=1.0)

    session = NS(reset=Mock(), ask=ask)
    grade = Mock(return_value={"passed": True, "components": {"grounded": True}})
    monkeypatch.setattr(ev, "question_checks", grade)
    snapshots = []
    results = await ev.run_agent_eval(
        [sample_row(1), sample_row(2)], {}, session,
        on_question_complete=lambda rows: snapshots.append(list(rows)),
    )
    assert [len(snapshot) for snapshot in snapshots] == [1, 2]
    assert session.reset.call_count == 2
    grade.assert_called_once()
    assert results[0]["status"] == "provider_failure"
    assert results[0]["passed"] is False
    assert results[1]["passed"] is True
    assert "provider_failure" in ev.render_failures(results)
    summary = ev.summarize(results)
    assert summary["overall"][0] == summary["completion_rate"] == 0.5
    assert summary["conditional_pass_rate"] == 1
    assert summary["components"]["grounded"][0] == 1
    assert "demo1" not in ev.render_summary(summary, "Evaluation")


async def test_all_generation_failures():
    from datascout import finance_eval as ev
    session = NS(reset=Mock(), ask=AsyncMock(side_effect=providers.EmptyGroqResponse("stop", 0, 0)))
    results = await ev.run_agent_eval([sample_row(1)], {}, session)
    summary = ev.summarize(results)
    assert summary["completion_rate"] == summary["overall"][0] == 0
    assert summary["conditional_pass_rate"] is None
    assert "N/A" in ev.render_summary(summary, "Evaluation")


async def test_programming_error_propagates():
    from datascout import finance_eval as ev
    session = NS(reset=Mock(), ask=AsyncMock(side_effect=RuntimeError("bug")))
    with pytest.raises(RuntimeError, match="bug"):
        await ev.run_agent_eval([sample_row(1)], {}, session)
