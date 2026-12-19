"""Spawns the real server as a subprocess and talks to it over stdio, like Claude Desktop would."""
import json
import sys

import pytest
from mcp import Client, StdioServerParameters

from datascout.agent import server_env


@pytest.fixture
def params(indexed, db_path, monkeypatch):
    return StdioServerParameters(command=sys.executable, args=["-m", "datascout.mcp_server"], env=server_env())


async def test_lists_tools_with_schemas_and_annotations(params):
    async with Client(params) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert {"search_documents", "get_document", "list_documents", "corpus_stats"} <= set(tools)
    s = tools["search_documents"]
    assert s.input_schema["required"] == ["query"]
    assert "description" in s.input_schema["properties"]["query"]
    assert s.annotations.read_only_hint is True


async def test_search_tool_returns_cited_chunks(params):
    async with Client(params) as c:
        r = await c.call_tool("search_documents", {"query": "snapshots time travel", "k": 3})
    assert not r.is_error
    hits = r.structured_content["result"]
    assert hits[0]["doc_id"] == "iceberg_tables.md" and hits[0]["section"]


async def test_unknown_document_gives_model_readable_error(params):
    async with Client(params) as c:
        r = await c.call_tool("get_document", {"doc_id": "nope.md"})
    assert r.is_error
    assert "list_documents" in r.content[0].text  # ToolError message reaches the client


async def test_resource_template_and_prompt(params):
    async with Client(params) as c:
        res = await c.read_resource("doc://dbt_testing.md")
        prompt = await c.get_prompt("cited_answer", {"question": "why?"})
    assert "generic tests" in res.contents[0].text.lower()
    assert "why?" in json.dumps(prompt.model_dump(), default=str)


async def test_server_does_not_receive_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("DATASCOUT_DB", "x.db")
    env = server_env()
    assert "ANTHROPIC_API_KEY" not in env and env["DATASCOUT_DB"] == "x.db"
