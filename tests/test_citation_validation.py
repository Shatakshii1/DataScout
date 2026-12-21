import json
from types import SimpleNamespace as NS

import pytest

from datascout.agent import (
    AgentSession,
    validate_citations,
)


FINANCIAL_CITATION = (
    "(SEC XBRL, accession 0001045810-26-000021)"
)

FILING_CITATION = "[NVDA FY2025 10-K Item 1A]"


def financial_trace():
    return [{
        "name": "get_financial_metric",
        "input": {
            "ticker": "NVDA",
            "metric": "revenue",
        },
        "is_error": False,
        "output": json.dumps({
            "rows": [{
                "value": 130500000000,
                "fiscal_year": 2025,
                "source": {
                    "accession": "0001045810-26-000021"
                },
                "citation": FINANCIAL_CITATION,
            }]
        }),
    }]


def filing_trace():
    return [{
        "name": "search_filings",
        "input": {},
        "is_error": False,
        "output": json.dumps([{
            "ticker": "NVDA",
            "fiscal_year": 2025,
            "form": "10-K",
            "item": "1A",
            "text": "Supply chain disruptions may affect production.",
            "citation": FILING_CITATION,
        }]),
    }]


def test_valid_financial_citation():
    result = validate_citations(
        f"Revenue was $130.5 billion. {FINANCIAL_CITATION}",
        financial_trace(),
    )

    assert result["valid"]
    assert result["applicable"]


def test_missing_financial_citation():
    result = validate_citations(
        "Revenue was $130.5 billion.",
        financial_trace(),
    )

    assert not result["valid"]
    assert "missing_financial_citation" in result["errors"]


def test_fabricated_accession():
    result = validate_citations(
        "Revenue was $130.5 billion. "
        "(SEC XBRL, accession 0000000000-25-000999)",
        financial_trace(),
    )

    assert not result["valid"]
    assert "unsupported_accession" in result["errors"]


def test_valid_filing_citation():
    result = validate_citations(
        f"Supply chain risks exist. {FILING_CITATION}",
        filing_trace(),
    )

    assert result["valid"]


def test_wrong_fiscal_year():
    result = validate_citations(
        "Supply chain risks exist. [NVDA FY2024 10-K Item 1A]",
        filing_trace(),
    )

    assert not result["valid"]
    assert "unsupported_filing" in result["errors"]


def test_internal_reference():
    result = validate_citations(
        "Revenue increased. 【get_financial_metric】",
        financial_trace(),
    )

    assert not result["valid"]
    assert "internal_reference" in result["errors"]


def test_abstention_without_evidence():
    result = validate_citations(
        "The requested data is unavailable.",
        [],
    )

    assert result["valid"]
    assert not result["applicable"]


def test_combined_requires_both_citations():
    result = validate_citations(
        f"Revenue increased. {FINANCIAL_CITATION}",
        financial_trace() + filing_trace(),
    )

    assert not result["valid"]
    assert "missing_filing_citation" in result["errors"]


def test_unicode_citation():
    result = validate_citations(
        "Revenue increased. "
        "(SEC XBRL, accession\u202f0001045810\u201126\u2011000021)",
        financial_trace(),
    )

    assert result["valid"]


class FakeLLM:

    def __init__(self, answers):
        self.answers = list(answers)
        self.messages = self
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.answers.pop(0)


def response(content, stop):
    return NS(
        content=content,
        stop_reason=stop,
        usage=NS(
            input_tokens=100,
            output_tokens=20,
        ),
    )


def tool_request():
    return response(
        [
            NS(
                type="tool_use",
                id="t1",
                name="get_financial_metric",
                input={
                    "ticker": "NVDA",
                    "metric": "revenue",
                    "start_fiscal_year": 2025,
                    "end_fiscal_year": 2025,
                },
            )
        ],
        "tool_use",
    )


def answer_response(answer):
    return response(
        [NS(type="text", text=answer)],
        "end_turn",
    )


def build_agent(tmp_path, llm):
    settings = NS(
        db_path=tmp_path / "test.db",
        model="fake-model",
        provider="fake",
        max_agent_steps=5,
    )

    agent = AgentSession(
        settings=settings,
        llm=llm,
        enable_correction=True,
    )

    async def fake_tool(block):
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": financial_trace()[0]["output"],
            "is_error": False,
        }

    agent._run_tool = fake_tool

    return agent


@pytest.mark.asyncio
async def test_successful_corrective_retry(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response("Revenue was $130.5 billion."),
        answer_response(
            f"Revenue was $130.5 billion. {FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert result.status == "ok"
    assert result.correction_attempted
    assert result.correction_succeeded
    assert result.citation_validation["final"]["valid"]
    assert result.input_tokens == 300
    assert result.output_tokens == 60
    assert result.correction_input_tokens == 100
    assert result.correction_output_tokens == 20
    assert len(llm.calls) == 3
    assert llm.calls[-1]["tool_choice"] == {"type": "none"}


@pytest.mark.asyncio
async def test_failed_retry_stops_after_one_attempt(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response("Revenue was $130.5 billion."),
        answer_response("Revenue was $130.5 billion."),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert result.status == "citation_failed"
    assert result.correction_attempted
    assert not result.correction_succeeded
    assert len(llm.calls) == 3


@pytest.mark.asyncio
async def test_valid_answer_does_not_retry(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response(
            f"Revenue was $130.5 billion. {FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert result.status == "ok"
    assert not result.correction_attempted
    assert len(llm.calls) == 2
@pytest.mark.asyncio
async def test_reject_changed_financial_value(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response("Revenue was $130.5 billion."),
        answer_response(
            f"Revenue was $135 billion. {FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert result.correction_attempted
    assert not result.correction_succeeded
    assert result.status == "citation_failed"
    assert "$130.5 billion" in result.answer
    assert "$135 billion" not in result.answer


@pytest.mark.asyncio
async def test_reject_changed_financial_unit(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response("Revenue was $130.5 billion."),
        answer_response(
            f"Revenue was $130.5 million. {FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert not result.correction_succeeded
    assert result.status == "citation_failed"
    assert "billion" in result.answer


@pytest.mark.asyncio
async def test_reject_changed_fiscal_year(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response("Revenue was $130.5 billion in FY2025."),
        answer_response(
            f"Revenue was $130.5 billion in FY2024. "
            f"{FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert not result.correction_succeeded
    assert "FY2025" in result.answer


@pytest.mark.asyncio
async def test_replace_internal_reference_safely(tmp_path):
    llm = FakeLLM([
        tool_request(),
        answer_response(
            "Revenue was $130.5 billion. 【get_financial_metric】"
        ),
        answer_response(
            f"Revenue was $130.5 billion. {FINANCIAL_CITATION}"
        ),
    ])

    agent = build_agent(tmp_path, llm)

    result = await agent.ask("What was NVIDIA revenue?")

    assert result.correction_succeeded
    assert result.status == "ok"
    assert FINANCIAL_CITATION in result.answer

def apply_guard(question, answer, trace):
    from datascout.agent import _extract_citation_evidence
    from datascout.answer_guard import guard_answer
    return guard_answer(question, answer, trace, _extract_citation_evidence(trace))


def record(name, output):
    return {"name": name, "output": json.dumps(output), "is_error": False}


def test_annual_coverage_is_not_a_value():
    trace = [record("list_financial_coverage", {"notes": ["All values are annual."]})]
    question = "What was first quarter revenue?"
    answer, action = apply_guard(question, "$5,400 million", trace)
    assert action == "quarterly_unavailable" and "$" not in answer
    assert apply_guard(question, "Unavailable", trace) == ("Unavailable", None)
    assert apply_guard("What is revenue?", "$12", trace)[1] == "coverage_only"


def test_exact_amendment():
    trace = [record("search_filings", [dict(ticker="ABC", fiscal_year=2024,
                                            form="10-K/A", item="7", text="Expenses")])]
    assert apply_guard("", "(ABC FY2024 10‑K/A Item 7)", trace)[0] == "[ABC FY2024 10-K/A Item 7]"
    for bad in ["(ABC FY2024 10-K Item 7)", "(ABC FY2025 10-K/A Item 7)"]:
        assert apply_guard("", bad, trace) == (bad, None)


@pytest.mark.parametrize("variant", ["ok", "wrong_value", "wrong_year", "wrong_pct",
                                     "ambiguous", "wrong_company", "error", "multiple"])
def test_link_sources(variant):
    question = "How did ABC R&D change in 2024?"
    answer = ("ABC R&D rose to $12.9 billion in 2024【get_financial_metric】. "
              "Pay rose 32% and compute rose 100%【search_filings】.")
    hit = dict(ticker="ABC", fiscal_year=2024, form="10-K", item="7",
               text="Research and development expenses: pay rose 32% and compute 100%.")
    hits = [hit]
    row = dict(value=12914000000, fiscal_year=2024, source={"accession": "0000000001-25-000001"})
    if variant == "wrong_value":
        row["value"] = 99
    if variant == "wrong_year":
        row["fiscal_year"] = 2023
    if variant == "wrong_pct":
        answer = answer.replace("32%", "33%")
    if variant == "ambiguous":
        hits.append(dict(hit, form="10-K/A"))
    if variant == "wrong_company":
        hit["ticker"] = "XYZ"
    trace = [record("get_financial_metric", dict(ticker="ABC", metric="rd_expense",
                                                unit="USD", rows=[row])),
             record("search_filings", hits)]
    if variant == "error":
        trace[1]["is_error"] = True
    if variant == "multiple":
        trace.append(trace[0])
    fixed, action = apply_guard(question, answer, trace)
    if variant == "ok":
        assert validate_citations(fixed, trace)["valid"]
        assert "0000000001-25-000001" in fixed and "[ABC FY2024 10-K Item 7]" in fixed
        assert apply_guard(question, fixed, trace) == (fixed, None)
    else:
        assert (fixed, action) == (answer, None)


@pytest.mark.asyncio
async def test_guard_updates_history(tmp_path):
    call = tool_request()
    call.content[0].name = "list_financial_coverage"
    call.content[0].input = {}
    agent = build_agent(tmp_path, FakeLLM([call, answer_response("It was $999 million.")]))

    async def coverage(block):
        return {"type": "tool_result", "tool_use_id": block.id, "is_error": False,
                "content": json.dumps({"notes": ["All financial values are annual."]})}

    agent._run_tool = coverage
    result = await agent.ask("What was Q1 revenue?")
    assert "$999" not in result.answer
    assert result.citation_validation["guard_action"] == "quarterly_unavailable"
    assert agent.messages[-1]["content"][0]["text"] == result.answer


@pytest.mark.parametrize("variant", ["ok", "swapped", "rate", "missing", "year", "duplicate",
                                     "wrong_metric", "negative", "ambiguous", "wrong_company"])
def test_comparison_citations(variant):
    question = "Which grew revenue faster in fiscal 2025, Alpha or Beta?"
    answer = ("- Alpha: 2024 revenue $60.9 b → 2025 revenue $130.5 b, a 114.2 % increase"
              "【assistant to=get_financial_metric†rows[1].citation】\n"
              "- Beta: $34.6 billion, up 34.34%【get_financial_metric】.")
    changes = {"swapped": ("60.9", "130.5"), "rate": ("114.2", "34.34"),
               "year": ("2024", "2023"), "negative": ("114.2", "-114.2"),
               "ambiguous": ("Alpha:", "Alpha and Beta:"), "wrong_company": ("Alpha:", "Beta:")}
    if variant in changes:
        answer = answer.replace(*changes[variant])

    def result(company, prior, current, change, accession):
        row = dict(fiscal_year=2025, value=current, prior_value=prior,
                   change_pct=change, source={"accession": accession})
        return record("get_financial_metric", dict(ticker=company[:2].upper(),
                      company=company.upper() + " CORP", unit="USD", rows=[row],
                      metric="rd_expense" if variant == "wrong_metric" else "revenue"))

    a, b = "0000000001-26-000001", "0000000002-26-000002"
    trace = [result("Beta", 25785e6, 34639e6, 34.34, b),
             result("Alpha", 60922e6, 130497e6, 114.2, a)]
    if variant == "duplicate":
        trace.append(trace[0])
    if variant == "missing":
        trace.pop()
    fixed, action = apply_guard(question, answer, trace)
    if variant == "ok":
        assert a in fixed.splitlines()[0] and b in fixed.splitlines()[1]
        assert validate_citations(fixed, trace)["valid"]
    else:
        assert (fixed, action) == (answer, None)
