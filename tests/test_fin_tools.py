"""Finance tools through the REAL MCP server (stdio subprocess), then the agent loop on top with a scripted model."""
import copy
import json
import sys
from types import SimpleNamespace as NS

import pytest
from mcp import Client, StdioServerParameters

from datascout.agent import AgentSession, server_env
from datascout.embeddings import HashEmbedder
from datascout.filings import build_section_docs
from datascout.ingest import ingest


@pytest.fixture
def fin_indexed(fin, tmp_path):
    store, client, _ = fin
    out = tmp_path / "filings"
    for t in ("ACME", "BETA"):
        build_section_docs(client, store, t, (2023, 2025), out)
    ingest(store, HashEmbedder(), out)
    return store


@pytest.fixture
def params(fin_indexed):
    return StdioServerParameters(command=sys.executable, args=["-m", "datascout.mcp_server"], env=server_env())


async def call(params, name, args):
    async with Client(params) as c:
        return await c.call_tool(name, args)


async def test_finance_tools_are_listed_with_enum_schema(params):
    async with Client(params) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert {"get_financial_metric", "list_financial_coverage", "search_filings"} <= set(tools)
    metric_schema = tools["get_financial_metric"].input_schema["properties"]["metric"]
    assert set(metric_schema["enum"]) == {"revenue", "rd_expense", "operating_income"}
    assert tools["get_financial_metric"].annotations.read_only_hint is True


async def test_metric_tool_returns_values_dates_yoy_and_source(params):
    r = await call(params, "get_financial_metric",
                   {"ticker": "acme", "metric": "rd_expense", "start_fiscal_year": 2022, "end_fiscal_year": 2025})
    assert not r.is_error
    out = r.structured_content
    assert [row["fiscal_year"] for row in out["rows"]] == [2023, 2024, 2025]
    assert out["missing_fiscal_years"] == [2022] and "NOT available" in out["note"]
    fy25 = out["rows"][2]
    assert (fy25["period_start"], fy25["period_end"]) == ("2024-01-29", "2025-02-02")
    assert fy25["value"] == 3100 and fy25["prior_value"] == 2450 and fy25["change_pct"] == 26.53
    assert fy25["source"]["accession"] == "0001000001-25-000010"
    assert out["rows"][1]["restated"] is True and "restatement_note" in out


async def test_unavailable_data_is_reported_not_invented(params):
    r = await call(params, "get_financial_metric",
                   {"ticker": "GAMA", "metric": "revenue", "start_fiscal_year": 2023, "end_fiscal_year": 2025})
    assert not r.is_error
    assert r.structured_content["rows"] == [] and r.structured_content["missing_fiscal_years"] == [2023, 2024, 2025]


async def test_bad_inputs_give_actionable_errors(params):
    r = await call(params, "get_financial_metric",
                   {"ticker": "TSLA", "metric": "revenue", "start_fiscal_year": 2023, "end_fiscal_year": 2024})
    assert r.is_error and "ACME" in r.content[0].text and "BETA" in r.content[0].text
    bad_metric = await call(params, "get_financial_metric",
                            {"ticker": "ACME", "metric": "ebitda", "start_fiscal_year": 2023, "end_fiscal_year": 2024})
    assert bad_metric.is_error
    reversed_range = await call(params, "get_financial_metric",
                                {"ticker": "ACME", "metric": "revenue", "start_fiscal_year": 2025, "end_fiscal_year": 2023})
    assert reversed_range.is_error


async def test_coverage_tool_shows_the_gap(params):
    out = (await call(params, "list_financial_coverage", {})).structured_content
    assert set(out["companies"]) == {"ACME", "BETA", "GAMA"}
    assert "revenue" not in out["companies"]["GAMA"]["metrics"]           # abstention is possible because gaps are visible
    assert out["companies"]["ACME"]["metrics"]["revenue"] == [2023, 2024, 2025]


async def test_search_filings_respects_filters_and_returns_citation_fields(params):
    r = await call(params, "search_filings", {"query": "why research and development expense changed",
                                              "tickers": ["BETA"], "fiscal_years": [2025], "items": ["7"], "k": 3})
    hits = r.structured_content["result"]
    assert hits and all(h["ticker"] == "BETA" and h["fiscal_year"] == 2025 and h["item"] == "7" for h in hits)
    assert hits[0]["accession"] and hits[0]["source_url"].startswith("https://www.sec.gov/")
    assert "cloud platform engineering" in hits[0]["text"]


async def test_get_document_works_with_nested_filing_ids_and_resource_template(params):
    doc = (await call(params, "get_document", {"doc_id": "ACME/FY2024/10-K_item-1A.md"})).structured_content
    assert doc["meta"]["ticker"] == "ACME" and "foundry" in doc["body"]
    async with Client(params) as c:
        res = await c.read_resource("doc://ACME/FY2025/10-K_item-7.md")
    assert "AI accelerator" in res.contents[0].text


# ---- agent on top (scripted model, real tools) ----------------------------------------
class FakeLLM:
    def __init__(self, script):
        self.script, self.calls, self.messages = list(script), [], self

    async def create(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        return self.script.pop(0)


def R(content, stop):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=50, output_tokens=10))


async def test_agent_gets_numbers_from_tool_and_explanations_from_filings(params):
    llm = FakeLLM([
        R([NS(type="tool_use", id="a", name="get_financial_metric", input={
            "ticker": "ACME", "metric": "rd_expense", "start_fiscal_year": 2025, "end_fiscal_year": 2025})], "tool_use"),
        R([NS(type="tool_use", id="b", name="search_filings", input={
            "query": "reasons R&D expense changed", "tickers": ["ACME"], "fiscal_years": [2025], "items": ["7"], "k": 2})], "tool_use"),
        R([NS(type="text", text="ACME R&D rose 26.53% (SEC XBRL, 0001000001-25-000010) [ACME FY2025 10-K Item 7].")], "end_turn"),
    ])
    async with AgentSession(llm=llm, server_params=params) as agent:
        assert "get_financial_metric" in {t["name"] for t in agent.tools}
        res = await agent.ask("How did ACME R&D change in FY2025 and why?")
    assert [c["name"] for c in res.tool_calls] == ["get_financial_metric", "search_filings"] and res.status == "ok"
    numbers = json.loads(llm.calls[1]["messages"][-1]["content"][0]["content"])
    assert numbers["rows"][0]["change_pct"] == 26.53                       # the model is handed the computed value
    text_hits = json.loads(llm.calls[2]["messages"][-1]["content"][0]["content"])
    assert text_hits and text_hits[0]["ticker"] == "ACME"
    assert "do not give investment advice" in llm.calls[0]["system"] or "not give investment advice" in llm.calls[0]["system"]

async def test_invalid_filing_items_are_rejected(params):
    invalid_items = [
        "Risk Factors",
        "Item 1",
        "7.1",
    ]

    for item in invalid_items:
        result = await call(
            params,
            "search_filings",
            {
                "query": "business risks",
                "items": [item],
                "k": 3,
            },
        )

        assert result.is_error


async def test_document_search_returns_filing_citations(params):
    result = await call(
        params,
        "search_documents",
        {
            "query": "cloud platform engineering",
            "k": 5,
        },
    )

    assert not result.is_error

    hits = result.structured_content["result"]

    assert hits

    filing_hits = [
        hit for hit in hits
        if hit.get("ticker") and hit.get("item")
    ]

    assert filing_hits

    for hit in filing_hits:
        expected = (
            f"[{hit['ticker']} FY{hit['fiscal_year']} "
            f"{hit['form']} Item {hit['item']}]"
        )

        assert hit["citation"] == expected