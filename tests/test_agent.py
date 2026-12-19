"""Agent loop tested end-to-end against the REAL MCP server with a scripted fake LLM (no API key / network)."""
import copy
import sys
from types import SimpleNamespace as NS

import pytest
from mcp import StdioServerParameters

from datascout.agent import AgentSession, server_env


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def text(t):
    return NS(type="text", text=t)


def resp(content, stop, i=100, o=20):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=i, output_tokens=o))


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = self

    async def create(self, **kw):
        self.calls.append(copy.deepcopy(kw))  # snapshot, like a real request being serialized
        return self.script.pop(0)


@pytest.fixture
def params(indexed):
    return StdioServerParameters(command=sys.executable, args=["-m", "datascout.mcp_server"], env=server_env())


async def test_agent_searches_then_answers(params):
    llm = FakeLLM([
        resp([text("Let me search."), tool_use("t1", "search_documents", query="dead letter queue replay", k=3)], "tool_use"),
        resp([text("Replay failed records after the fix [dead_letter_queues.md § Storing and replaying].")], "end_turn"),
    ])
    async with AgentSession(llm=llm, server_params=params) as agent:
        assert {t["name"] for t in agent.tools} >= {"search_documents", "get_document"}
        res = await agent.ask("How do I replay failed events?")
    assert res.status == "ok" and res.steps == 2
    assert res.tool_calls == [{"name": "search_documents", "input": {"query": "dead letter queue replay", "k": 3}}]
    assert res.input_tokens == 200 and res.output_tokens == 40
    assert "dead_letter_queues.md" in res.answer
    # second LLM call must contain the tool_result carrying real retrieved text
    tool_result = llm.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "t1"
    assert "dead_letter_queues.md" in tool_result["content"] and not tool_result["is_error"]


async def test_tool_error_is_passed_back_not_raised(params):
    llm = FakeLLM([
        resp([tool_use("t1", "get_document", doc_id="missing.md")], "tool_use"),
        resp([text("That document does not exist.")], "end_turn"),
    ])
    async with AgentSession(llm=llm, server_params=params) as agent:
        res = await agent.ask("open missing.md")
    tr = llm.calls[1]["messages"][-1]["content"][0]
    assert tr["is_error"] is True and "list_documents" in tr["content"]
    assert res.status == "ok"


async def test_step_budget_forces_final_answer(params):
    looping = [resp([tool_use(f"t{i}", "corpus_stats")], "tool_use") for i in range(3)]
    llm = FakeLLM(looping + [resp([text("Best effort answer.")], "end_turn")])
    async with AgentSession(llm=llm, server_params=params, max_steps=3) as agent:
        res = await agent.ask("loop forever")
    assert res.status == "max_steps" and res.answer == "Best effort answer."
    assert llm.calls[-1]["tool_choice"] == {"type": "none"}


async def test_history_persists_across_turns_and_runs_are_logged(params, indexed):
    store, _, _ = indexed
    llm = FakeLLM([resp([text("one")], "end_turn"), resp([text("two")], "end_turn")])
    async with AgentSession(llm=llm, server_params=params) as agent:
        await agent.ask("first")
        await agent.ask("second")
        assert [m["role"] for m in agent.messages] == ["user", "assistant", "user", "assistant"]
        agent.reset()
        assert agent.messages == []
    # the second request resent the whole history (the API is stateless)
    assert len(llm.calls[1]["messages"]) == 3
    runs = store.recent_runs(5)
    assert len(runs) == 2 and runs[0]["question"] == "second"
