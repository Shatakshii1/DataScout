from datetime import date

import pytest
from sec_fixtures import ACME, ACME_FACTS, BETA, BETA_FACTS, GAMA, GAMA_FACTS

from datascout.facts import extract_observations, fiscal_year_for, resolve


def acme_resolved():
    return {(r.metric, r.fiscal_year): r for r in resolve(extract_observations(ACME, ACME_FACTS), "end_year")}


def test_extract_keeps_only_annual_usd_10k_us_gaap():
    obs = extract_observations(ACME, ACME_FACTS)
    assert {o.form for o in obs} == {"10-K"}
    assert {o.unit for o in obs} == {"USD"}
    assert all(o.value != 999999 for o in obs)                       # EUR fact ignored
    assert all(o.period_end not in ("2024-04-28", "2024-10-27") for o in obs)  # quarterly + 9-month YTD ignored


def test_custom_taxonomy_tag_is_not_substituted():
    obs = extract_observations(GAMA, GAMA_FACTS)
    assert "revenue" not in {o.metric for o in obs}                  # only exists as gama:NetSales


def test_53_week_year_is_accepted():
    rd = acme_resolved()[("rd_expense", 2025)]
    assert (rd.period_start, rd.period_end) == ("2024-01-29", "2025-02-02")  # 371 days


def test_fiscal_year_comes_from_period_not_from_sec_fy_field():
    # the FY2025 10-K stamps its FY2023 comparative with fy=2025; we must still label it 2023
    obs = [o for o in extract_observations(ACME, ACME_FACTS) if o.metric == "rd_expense" and o.period_end == "2023-01-29"]
    assert {o.fy_reported for o in obs} == {2023, 2024, 2025}
    assert acme_resolved()[("rd_expense", 2023)].fiscal_year == 2023


def test_tag_switch_leaves_no_hole():
    rev = acme_resolved()
    assert rev[("revenue", 2023)].tag == "SalesRevenueNet" and rev[("revenue", 2023)].value == 26000
    assert rev[("revenue", 2024)].tag == "Revenues"


def test_restatement_uses_latest_filing_and_is_flagged():
    r = acme_resolved()[("rd_expense", 2024)]
    assert r.value == 2450 and r.restated and r.n_versions == 2
    assert r.accession == "0001000001-25-000010"


def test_identical_comparatives_are_not_restatements():
    r = acme_resolved()[("rd_expense", 2023)]    # reported in three filings with the same value
    assert r.value == 2000 and not r.restated and r.n_versions == 1


def test_fiscal_year_labels_for_each_company_calendar():
    for cik, facts, expect in ((BETA, BETA_FACTS, {2023, 2024, 2025}), (GAMA, GAMA_FACTS, {2023, 2024, 2025})):
        years = {r.fiscal_year for r in resolve(extract_observations(cik, facts), "end_year")}
        assert years == expect


def test_fiscal_year_rules():
    assert fiscal_year_for("2025-01-26", "end_year") == 2025
    assert fiscal_year_for("2023-01-01", "end_year_early_jan_prev") == 2022
    assert fiscal_year_for("2023-12-30", "end_year_early_jan_prev") == 2023
    assert fiscal_year_for(date(2024, 6, 30), "end_year") == 2024
    with pytest.raises(ValueError):
        fiscal_year_for("2024-06-30", "nope")
