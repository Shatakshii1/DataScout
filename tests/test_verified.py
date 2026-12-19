import csv
from pathlib import Path

import pytest

from datascout.cli import main
from datascout.finance_eval import resolve_gold
from datascout.splits import load_questions
from datascout.verified import VerifiedValue, load_verified, validate

ROOT = Path(__file__).resolve().parents[1]


def V(t, m, fy, end, usd):
    return VerifiedValue(t, m, fy, end, usd, "web_sourced", "sec_primary", "http://x")


def test_shipped_ground_truth_is_complete_and_consistent():
    ver = load_verified(ROOT / "eval" / "verified_values.csv")
    assert len(ver) == 27
    assert {k[0] for k in ver} == {"NVDA", "AMD", "MSFT"} and {k[2] for k in ver} == {2023, 2024, 2025}
    assert ver[("NVDA", "revenue", 2025)].value_usd == 130_497_000_000
    assert ver[("AMD", "operating_income", 2023)].value_usd == 401_000_000
    assert all(v.source_url.startswith("http") for v in ver.values())
    # period ends are year-consistent with the fiscal-year label (end_year rule)
    assert all(v.period_end.startswith(str(v.fiscal_year)) for v in ver.values())


def test_shipped_questions_reference_only_verified_gold_and_valid_tools():
    rows = load_questions(ROOT / "eval" / "fin_questions.jsonl")
    ver = load_verified(ROOT / "eval" / "verified_values.csv")
    metrics = {"revenue", "rd_expense", "operating_income"}
    for r in rows:
        resolve_gold(r["expected"], ver)                       # raises if gold references an unverified value
        for t in r["expected"].get("tools", []):
            assert t["name"] in ("get_financial_metric", "search_filings")
            if t["name"] == "get_financial_metric":
                assert t["metric"] in metrics and t["ticker"] in {"NVDA", "AMD", "MSFT"}
        assert set(r.get("relevant_meta", {})) <= {"ticker", "fiscal_year", "item", "form"}
        if r["category"] == "unanswerable":
            assert r["expected"]["abstain"] is True
    cats = {r["category"] for r in rows}
    assert cats == {"sql", "text", "combined", "unanswerable"}
    test_share = sum(r["split"] == "test" for r in rows) / len(rows)
    assert 0.25 <= test_share <= 0.45


def test_validate_reports_every_failure_mode(fin):
    store, _, _ = fin
    ver = {
        ("ACME", "rd_expense", 2025): V("ACME", "rd_expense", 2025, "2025-02-02", 3100),      # match
        ("ACME", "rd_expense", 2024): V("ACME", "rd_expense", 2024, "2024-01-28", 2450),      # match (restated value is used)
        ("ACME", "rd_expense", 2023): V("ACME", "rd_expense", 2023, "2023-01-29", 2001),      # value mismatch
        ("BETA", "revenue", 2025): V("BETA", "revenue", 2025, "2025-06-29", 281000),          # period mismatch
        ("GAMA", "revenue", 2024): V("GAMA", "revenue", 2024, "2024-12-31", 700),             # missing in db (custom tag)
    }
    out = {r.key: r for r in validate(store, ver)}
    assert out[("ACME", "rd_expense", 2025)].ok and out[("ACME", "rd_expense", 2024)].ok
    assert out[("ACME", "rd_expense", 2023)].outcome == "value_mismatch" and "tag=" in out[("ACME", "rd_expense", 2023)].detail
    assert out[("BETA", "revenue", 2025)].outcome == "period_mismatch"
    assert out[("GAMA", "revenue", 2024)].outcome == "missing_in_db"
    assert [r.key[0] for r in validate(store, ver, ["BETA"])] == ["BETA"]


def test_validate_cli_exit_code_and_output(fin, tmp_path, capsys):
    p = tmp_path / "v.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "metric", "fiscal_year", "period_end", "value_usd_millions", "status", "source_tier", "source_url", "note"])
        w.writerow(["ACME", "rd_expense", 2025, "2025-02-02", "0.0031", "web_sourced", "sec_primary", "http://x", ""])
    main(["fin", "validate", "--verified", str(p)])
    out = capsys.readouterr().out
    assert "OK" in out and "1/1 match" in out and "web_sourced" in out
    with p.open("a", newline="") as f:
        csv.writer(f).writerow(["ACME", "rd_expense", 2023, "2023-01-29", "0.0099", "hand_verified", "sec_primary", "http://x", ""])
    with pytest.raises(SystemExit) as e:
        main(["fin", "validate", "--verified", str(p)])
    assert e.value.code == 1 and "FAIL" in capsys.readouterr().out


def test_bad_status_is_rejected(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("ticker,metric,fiscal_year,period_end,value_usd_millions,status,source_tier,source_url,note\n"
                 "ACME,revenue,2025,2025-02-02,1,guessed,x,http://x,\n")
    with pytest.raises(ValueError, match="Bad status"):
        load_verified(p)
