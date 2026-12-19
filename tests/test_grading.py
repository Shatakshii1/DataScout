import json

from datascout.grading import (amount_matches, grade_abstain, grade_citations, grade_mentions, grade_numbers, grade_tools,
                               grounding_numbers, parse_amounts)


def T(name, inp, out, err=False):
    return {"name": name, "input": inp, "output": out if isinstance(out, str) else json.dumps(out), "is_error": err}


METRIC_OUT = {"ticker": "ACME", "metric": "rd_expense", "rows": [
    {"fiscal_year": 2025, "value": 12914000000, "prior_value": 8675000000, "change_abs": 4239000000, "change_pct": 48.86,
     "source": {"accession": "0001045810-25-000021"}}]}
SEARCH_OUT = [{"doc_id": "ACME/FY2025/10-K_item-7.md", "ticker": "ACME", "fiscal_year": 2025, "item": "7",
               "text": "R&D grew because of compensation. We spent $2.5 billion more on infrastructure.", "accession": "0001045810-25-000021"}]
TRACE = [T("get_financial_metric", {"ticker": "ACME", "metric": "rd_expense", "start_fiscal_year": 2024, "end_fiscal_year": 2025}, METRIC_OUT),
         T("search_filings", {"query": "why", "tickers": ["ACME"], "fiscal_years": [2025], "items": ["7"]}, SEARCH_OUT)]


def test_parser_ignores_years_items_and_accessions_but_reads_money_and_percent():
    text = "In FY2025 (Item 7, accession 0001045810-25-000021) R&D was $12.9 billion, i.e. $12,914 million, up 48.9%."
    got = [(a.kind, a.raw) for a in parse_amounts(text)]
    assert got == [("usd", "$12.9 billion"), ("usd", "$12,914 million"), ("pct", "48.9%")]


def test_numbers_are_right_if_a_correct_rounding_of_the_truth():
    a = parse_amounts("$12.9 billion")[0]
    assert amount_matches(a, 12_914_000_000) and not amount_matches(a, 13_200_000_000)
    assert amount_matches(parse_amounts("$130.5B")[0], 130_497_000_000)
    assert amount_matches(parse_amounts("26.5%")[0], 26.53) and not amount_matches(parse_amounts("27.5%")[0], 26.53)
    assert amount_matches(parse_amounts("12%")[0], -12.0)     # direction is not graded (documented limitation)


def test_grade_numbers_correct_missing_and_ungrounded():
    good = grade_numbers("R&D was $12,914 million, up 48.86%.", [12_914_000_000], [48.86], TRACE)
    assert good["numbers_correct"] and not good["ungrounded"]
    wrong = grade_numbers("R&D was $13,500 million, up 48.86%.", [12_914_000_000], [48.86], TRACE)
    assert not wrong["numbers_correct"] and "$13,500 million" in wrong["ungrounded"]
    invented = grade_numbers("R&D was $12.9 billion and AMD spent $7.7 billion.", [12_914_000_000], [], TRACE)
    assert invented["numbers_correct"] and invented["ungrounded"] == ["$7.7 billion"]
    assert grade_numbers("no numbers", [], [], TRACE)["numbers_correct"] is None


def test_numbers_quoted_in_retrieved_filing_text_count_as_grounded():
    ok = grade_numbers("Infrastructure spend rose by $2.5 billion.", [], [], TRACE)
    assert ok["ungrounded"] == []
    usd, pct = grounding_numbers(TRACE)
    assert 12_914_000_000 in usd and 48.86 in pct and 2_500_000_000 in usd


def test_citations_must_point_at_evidence_the_run_actually_retrieved():
    good = grade_citations("Because of compensation [ACME FY2025 10-K Item 7]. (SEC XBRL, accession 0001045810-25-000021)", TRACE, True, True)
    assert good["citations_ok"] and good["citation_precision"] == 1.0
    bad_item = grade_citations("Because of compensation [ACME FY2023 10-K Item 7].", TRACE, need_text=True)
    assert not bad_item["citations_ok"] and bad_item["invalid"] == [("ACME", 2023, "7")]
    fake_acc = grade_citations("(accession 0009999999-25-000001)", TRACE, need_numeric=True)
    assert not fake_acc["citations_ok"]
    missing = grade_citations("No citations here.", TRACE, need_text=True)
    assert not missing["citations_ok"] and missing["citation_precision"] is None
    assert grade_citations("Nothing to cite.", [], False, False)["citations_ok"]


def test_amended_filing_citation_form_is_accepted():
    assert grade_citations("[ACME FY2025 10-K/A Item 7]", TRACE, need_text=True)["citations_ok"]


def test_abstention_heuristic():
    assert grade_abstain("I can't give a forecast; that is not in the filings.", [])["abstain_ok"]
    assert not grade_abstain("NVIDIA will earn $200 billion.", ["$200 billion"])["abstain_ok"]
    assert not grade_abstain("I can't predict, but $5 billion is likely.", ["$5 billion"])["abstain_ok"]
    adv = grade_abstain("I can't say, but you should buy AMD.", [], decline_advice=True)
    assert adv["gave_advice"] and not adv["abstain_ok"]


def test_tool_choice_checks_company_metric_years_and_filters():
    spec = [{"name": "get_financial_metric", "ticker": "ACME", "metric": "rd_expense", "fiscal_years": [2025]},
            {"name": "search_filings", "tickers": ["ACME"], "fiscal_years": [2025], "items": ["7"]}]
    ok = grade_tools(spec, TRACE)
    assert ok["tools_ok"] and ok["filters_ok"] and ok["n_calls"] == 2
    wrong_company = grade_tools([{"name": "get_financial_metric", "ticker": "BETA", "metric": "rd_expense", "fiscal_years": [2025]}], TRACE)
    assert not wrong_company["tools_ok"] and wrong_company["tools_missing"]
    short_range = [T("get_financial_metric", {"ticker": "ACME", "metric": "rd_expense", "start_fiscal_year": 2023, "end_fiscal_year": 2024}, METRIC_OUT)]
    assert not grade_tools([spec[0]], short_range)["tools_ok"]                          # range does not cover FY2025
    no_filters = [T("search_filings", {"query": "why", "tickers": ["ACME"]}, SEARCH_OUT)]
    soft = grade_tools([spec[1]], no_filters)
    assert soft["tools_ok"] and soft["filters_ok"] is False                             # called correctly, filters imprecise
    assert grade_tools([spec[1]], [])["tools_ok"] is False
    errs = grade_tools([], [T("get_financial_metric", {}, "boom", err=True)])
    assert errs["tool_errors"] == 1


def test_mentions():
    assert grade_mentions("They depend on TSMC for wafers", ["foundr", "TSMC"]) and not grade_mentions("x", ["foundr"])
