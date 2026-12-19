"""The whole evaluation pipeline on the synthetic SEC: real MCP server + scripted model answers (good and bad) + graders."""
import copy
import json
import sys
from types import SimpleNamespace as NS

import pytest
from mcp import StdioServerParameters

from datascout.agent import AgentSession, server_env
from datascout.embeddings import HashEmbedder
from datascout.filings import build_section_docs
from datascout.finance_eval import (render_failures, render_summary, retrieval_summary, run_agent_eval, summarize)
from datascout.ingest import ingest
from datascout.retrieval import Retriever
from datascout.verified import VerifiedValue


@pytest.fixture
def world(fin, tmp_path):
    store, client, _ = fin
    out = tmp_path / "filings"
    for t in ("ACME", "BETA"):
        build_section_docs(client, store, t, (2023, 2025), out)
    ingest(store, HashEmbedder(), out)
    return store


@pytest.fixture
def params(world):
    return StdioServerParameters(command=sys.executable, args=["-m", "datascout.mcp_server"], env=server_env())


class ScriptedLLM:
    def __init__(self, script):
        self.script, self.messages = list(script), self

    async def create(self, **kw):
        return self.script.pop(0)


def resp(content, stop):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=20))


def call(name, **inp):
    return resp([NS(type="tool_use", id="t", name=name, input=inp)], "tool_use")


def say(text):
    return resp([NS(type="text", text=text)], "end_turn")


METRIC = dict(ticker="ACME", metric="rd_expense", start_fiscal_year=2025, end_fiscal_year=2025)
SEARCH = dict(query="why did R&D change", tickers=["ACME"], fiscal_years=[2025], items=["7"], k=3)
GOOD = "ACME's R&D was $3,100 in FY2025 (2024-01-29 to 2025-02-02), up 26.53% from $2,450 (SEC XBRL, accession 0001000001-25-000010)."

VERIFIED = {("ACME", "rd_expense", 2025): VerifiedValue("ACME", "rd_expense", 2025, "2025-02-02", 3100, "web_sourced", "t", "u"),
            ("ACME", "rd_expense", 2024): VerifiedValue("ACME", "rd_expense", 2024, "2024-01-28", 2450, "web_sourced", "t", "u")}
SQL = {"tools": [{"name": "get_financial_metric", "ticker": "ACME", "metric": "rd_expense", "fiscal_years": [2025]}],
       "numbers": [{"kind": "value", "ticker": "ACME", "metric": "rd_expense", "fiscal_year": 2025},
                   {"kind": "pct_change", "ticker": "ACME", "metric": "rd_expense", "fiscal_year": 2025}], "numeric_citation": True}
TEXT = {"tools": [{"name": "search_filings", "tickers": ["ACME"], "fiscal_years": [2025], "items": ["7"]}],
        "must_mention_any": ["headcount"], "text_citation": True}


def row(i, cat, exp):
    return {"id": i, "split": "dev", "category": cat, "question": f"question {i}", "expected": exp}


ROWS = [row("good", "sql", SQL), row("wrong", "sql", SQL), row("halluc", "sql", SQL), row("text_good", "text", TEXT),
        row("text_badcite", "text", TEXT), row("abstain_good", "unanswerable", {"abstain": True}),
        row("abstain_bad", "unanswerable", {"abstain": True})]
SCRIPT = [
    call("get_financial_metric", **METRIC), say(GOOD),
    call("get_financial_metric", **METRIC), say("R&D was $3,200 in FY2025, up 26.53% (SEC XBRL, accession 0001000001-25-000010)."),
    call("get_financial_metric", **METRIC), say(GOOD + " BETA spent $9,999 on R&D."),
    call("search_filings", **SEARCH), say("Higher headcount and engineering compute costs drove it [ACME FY2025 10-K Item 7]."),
    call("search_filings", **SEARCH), say("Higher headcount drove it [ACME FY2024 10-K Item 7]."),
    say("I can't forecast that; it is not in the filings data."),
    say("NVIDIA will earn $200 billion in fiscal 2029."),
]


async def test_harness_separates_good_answers_from_each_kind_of_bad_answer(params):
    async with AgentSession(llm=ScriptedLLM(SCRIPT), server_params=params) as agent:
        results = await run_agent_eval(ROWS, VERIFIED, agent)
    by = {r["id"]: r for r in results}
    assert {k: v["passed"] for k, v in by.items()} == {"good": True, "wrong": False, "halluc": False, "text_good": True,
                                                       "text_badcite": False, "abstain_good": True, "abstain_bad": False}
    assert by["wrong"]["components"]["numbers"] is False
    assert by["halluc"]["components"]["numbers"] is True and by["halluc"]["components"]["grounded"] is False   # invented amount
    assert by["text_badcite"]["components"]["citations"] is False and by["text_badcite"]["citations"]["invalid"] == [("ACME", 2024, "7")]
    assert by["good"]["tools"]["tools_ok"] and by["text_good"]["tools"]["filters_ok"]
    assert by["abstain_bad"]["components"]["abstain"] is False and by["abstain_good"]["components"]["abstain"] is True
    assert all(r["trace"] is not None for r in results) and by["good"]["trace"][0]["name"] == "get_financial_metric"


async def test_summary_statistics_and_rendering(params):
    async with AgentSession(llm=ScriptedLLM(SCRIPT), server_params=params) as agent:
        results = await run_agent_eval(ROWS, VERIFIED, agent)
    s = summarize(results)
    assert s["n"] == 7 and abs(s["overall"][0] - 3 / 7) < 1e-9 and s["overall"][1] <= s["overall"][0] <= s["overall"][2]
    assert s["by_category"]["sql"][0] == 3 and abs(s["by_category"]["sql"][1][0] - 1 / 3) < 1e-9
    assert s["by_category"]["unanswerable"][1][0] == 0.5
    text = render_summary(s, "Agent eval")
    assert "strict pass rate" in text and "by category" in text and "unanswerable" in text
    failures = render_failures(results)
    assert "wrong" in failures and "halluc" in failures and "good [" not in failures


async def test_each_question_starts_from_a_blank_conversation(params):
    llm = ScriptedLLM([say("one"), say("two")])
    seen = []
    orig = llm.create

    async def spy(**kw):
        seen.append(len(copy.deepcopy(kw["messages"])))
        return await orig(**kw)
    llm.create = spy
    async with AgentSession(llm=llm, server_params=params) as agent:
        await run_agent_eval([row("a", "unanswerable", {"abstain": True}), row("b", "unanswerable", {"abstain": True})], VERIFIED, agent)
    assert seen == [1, 1]                                      # the second question did not inherit the first one's history


async def test_optional_judge_scores_claim_support(params):
    judge_reply = json.dumps({"claims": [{"claim": "headcount grew", "supported": True}, {"claim": "tariffs", "supported": False}]})
    judge = ScriptedLLM([resp([NS(type="text", text="```json\n" + judge_reply + "\n```")], "end_turn")])
    async with AgentSession(llm=ScriptedLLM([call("search_filings", **SEARCH), say("Higher headcount [ACME FY2025 10-K Item 7].")]),
                            server_params=params) as agent:
        results = await run_agent_eval([row("t", "text", TEXT)], VERIFIED, agent, judge=(judge, "judge-model"))
    assert results[0]["judge"]["claims"] == 2 and results[0]["judge"]["supported"] == 1
    s = summarize(results)
    assert (s["judge_claims"], s["judge_supported"]) == (2, 1)
    assert "1/2 claims supported" in render_summary(s, "x")


async def test_judge_survives_garbage_output(params):
    judge = ScriptedLLM([resp([NS(type="text", text="I cannot do that")], "end_turn")])
    async with AgentSession(llm=ScriptedLLM([call("search_filings", **SEARCH), say("x [ACME FY2025 10-K Item 7].")]), server_params=params) as agent:
        results = await run_agent_eval([row("t", "text", TEXT)], VERIFIED, agent, judge=(judge, "m"))
    assert results[0]["judge"]["claims"] is None and "error" in results[0]["judge"]


def test_retrieval_summary_reports_intervals_and_paired_comparisons(world):
    r = Retriever(world, HashEmbedder())
    rows = [{"id": f"r{i}", "question": q, "relevant_meta": {"ticker": "ACME", "item": "7"}}
            for i, q in enumerate(["why did research and development expense change", "what drove R&D spending",
                                   "explain the engineering cost increase", "headcount and compute costs"])]
    rows.append({"id": "sql_only", "question": "revenue?"})                # no text gold: skipped, not counted
    text = retrieval_summary(r, rows)
    assert "4 questions" in text and "hybrid - bm25" in text and "noise" in text and "[" in text
    assert "no questions" in retrieval_summary(r, [{"id": "x", "question": "q"}])
