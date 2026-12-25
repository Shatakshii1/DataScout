import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from groq import BadRequestError
from datascout.providers import GenerationFailure, GroqProvider


def rejected(message="Tool choice is none, but model called a tool"):
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid"))
    return BadRequestError(message, response=response, body={"error": {
        "code": "tool_use_failed", "message": message, "failed_generation": "never execute"
    }})


def run(create, disabled=True):
    provider = GroqProvider.__new__(GroqProvider)
    provider.client = NS(chat=NS(completions=NS(create=create)))
    with patch("datascout.providers.asyncio.sleep", new=AsyncMock()):
        return asyncio.run(provider.create(
            "example", [{"role": "user", "content": "Summarize"}],
            tools=[{"name": "lookup", "description": "Read", "input_schema": {"type": "object"}}],
            tool_choice={"type": "none"} if disabled else None,
        ))


def test_retry_without_enabling_tools():
    result = NS(choices=[NS(finish_reason="stop", message=NS(content="Done"))],
                usage=NS(prompt_tokens=5, completion_tokens=2))
    create = AsyncMock(side_effect=[rejected(), result])
    response = run(create)
    assert response.content[0].text == "Done"
    assert not response.usage.complete
    assert create.await_count == 2
    assert all("tools" not in call.kwargs for call in create.await_args_list)


def test_disabled_tool_exhaustion():
    create = AsyncMock(side_effect=rejected())
    with pytest.raises(GenerationFailure) as error:
        run(create)
    assert error.value.reason == "tool_use_failed"
    assert create.await_count == 3


@pytest.mark.parametrize("disabled,message", [
    (False, "Tool choice is none, but model called a tool"),
    (True, "Invalid tool schema"),
])
def test_other_tool_errors_propagate(disabled, message):
    create = AsyncMock(side_effect=rejected(message))
    with pytest.raises(BadRequestError):
        run(create, disabled)
    assert create.await_count == 1
